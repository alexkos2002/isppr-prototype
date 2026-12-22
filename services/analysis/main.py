"""analysis — контекст «Аналіз КТ»: детекція й класифікація сторонніх тіл,
сегментація серця. Обробник черги analysis.jobs масштабується горизонтально.
У прототипі моделі nnU-Net замінено детермінованим порогово-морфологічним
сегментатором ctlib з тим самим контрактом (серія -> знахідки + маски)."""
import io
import os
import time

import numpy as np
from fastapi import Depends

import ctlib
from core import SERVICE, consume, create_app, get_bytes, log, publish, put_bytes, require

app = create_app("analysis")
MODEL = {"detector": "threshold-cc v1 (замінник nnU-Net)", "segmenter": "hu-morph v1 (замінник 3D nnU-Net MM-WHS)",
         "input": "CT, HU, int16, (Z,Y,X)", "outputs": ["foreign_bodies", "blood", "myo", "effusion"]}
STATS = {"processed": 0, "last_ms": None}


@app.get("/api/v1/analysis/model")
def model_info(user=Depends(require())):
    return MODEL | {"replica": os.environ.get("HOSTNAME"), **STATS}


def handle(evt):
    t0 = time.perf_counter()
    case_id = evt["case_id"]
    try:
        vol = ctlib.from_npy_bytes(get_bytes(evt["volume_ref"])).astype(np.float32)
        t1 = time.perf_counter()
        fbs, lab = ctlib.detect_foreign_bodies(vol)
        seg = ctlib.segment_heart(vol, lab > 0)
        seg["fb"] = lab > 0
        t2 = time.perf_counter()
        buf = io.BytesIO()
        np.savez_compressed(buf, **{k: np.packbits(v) for k, v in seg.items()}, shape=np.array(vol.shape))
        masks_ref = put_bytes("masks", f"{case_id}.npz", buf.getvalue())
        z = int(round(fbs[0]["centroid_vox"][0])) if fbs else vol.shape[0] // 2
        preview_ref = put_bytes("previews", f"{case_id}.png", ctlib.preview_png(vol, seg, z), "image/png")
        t3 = time.perf_counter()
    except Exception as e:
        log.exception("analysis failed")
        publish("analysis.failed", {"case_id": case_id, "error": str(e)})
        return
    timings = {"load_ms": round((t1 - t0) * 1000), "infer_ms": round((t2 - t1) * 1000),
               "store_ms": round((t3 - t2) * 1000), "replica": os.environ.get("HOSTNAME", SERVICE)}
    STATS["processed"] += 1
    STATS["last_ms"] = round((t3 - t0) * 1000)
    publish("analysis.segmentation.ready", {
        "case_id": case_id, "findings": fbs, "masks_ref": masks_ref, "preview_ref": preview_ref,
        "spacing": evt.get("spacing", list(ctlib.SPACING)), "registered_at": evt.get("registered_at"),
        "volume_ml": {k: round(float(v.sum() * np.prod(ctlib.SPACING) / 1000), 1) for k, v in seg.items()},
        "timings": timings})


consume("analysis.jobs", ["case.registered"], handle, prefetch=1)
