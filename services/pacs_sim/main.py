"""pacs-sim — імітація PACS госпіталю зі спрощеним інтерфейсом DICOMweb
(QIDO-RS для пошуку, WADO-RS для отримання серії). Дослідження генеруються
фантомом із фізично змодельованими металевими артефактами."""
import threading
import uuid

import numpy as np
from fastapi import HTTPException, Response
from pydantic import BaseModel

import ctlib
from core import create_app, now

app = create_app("pacs-sim")
STUDIES: dict[str, dict] = {}
NAMES = ["Іваненко Петро", "Коваль Андрій", "Шевчук Олег", "Мельник Ігор", "Бондар Сергій", "Ткаченко Юрій",
         "Кравчук Денис", "Олійник Роман", "Лисенко Віктор", "Гнатюк Тарас", "Савчук Максим", "Руденко Артем"]
SCENARIOS = [("myocardium", 0), ("cavity", 0), ("pericardium", 70), ("extracardiac", 0), (None, 0),
             ("myocardium", 40), ("cavity", 0), ("pericardium", 0), ("myocardium", 0), ("extracardiac", 0),
             ("cavity", 30), ("myocardium", 90)]


class NewStudy(BaseModel):
    location: str | None = "myocardium"
    effusion_ml: float = 0
    seed: int | None = None
    fragment_mm: float = 5.0


def create_study(location, effusion_ml, seed, fragment_mm=5.0, name=None):
    seed = seed if seed is not None else int(uuid.uuid4().int % 10_000)
    hu, masks, truth = ctlib.make_phantom(seed, location, effusion_ml, fragment_mm)
    vol = ctlib.simulate_scan(hu, masks["fb"], seed=seed)
    uid = "1.2.826.0.1.3680043.10.1." + str(uuid.uuid4().int % 10 ** 12)
    STUDIES[uid] = {
        "meta": {"0020000D": uid, "00100010": name or NAMES[seed % len(NAMES)],
                 "00100020": f"MIL-{seed:05d}", "00080020": now().strftime("%Y%m%d"), "00080060": "CT",
                 "00081030": "КТ ОГК з контрастуванням", "00280030": list(ctlib.SPACING[1:]),
                 "00180050": ctlib.SPACING[0], "shape": list(vol.shape)},
        "volume": ctlib.to_npy_bytes(np.round(vol).astype(np.int16)),
        "truth": truth,
    }
    return uid


def seed_all():
    for i, (loc, eff) in enumerate(SCENARIOS):
        create_study(loc, eff, seed=100 + i, name=NAMES[i])


threading.Thread(target=seed_all, daemon=True).start()


@app.get("/dicomweb/studies")
def qido():
    return [v["meta"] for v in STUDIES.values()]


@app.get("/dicomweb/studies/{uid}/metadata")
def metadata(uid: str):
    if uid not in STUDIES:
        raise HTTPException(404, "study not found")
    return STUDIES[uid]["meta"]


@app.get("/dicomweb/studies/{uid}/volume")
def wado(uid: str):
    if uid not in STUDIES:
        raise HTTPException(404, "study not found")
    return Response(STUDIES[uid]["volume"], media_type="application/octet-stream")


@app.post("/admin/studies", status_code=201)
def admin_create(body: NewStudy):
    return {"study_uid": create_study(body.location, body.effusion_ml, body.seed, body.fragment_mm)}


@app.get("/admin/studies/{uid}/truth")
def truth(uid: str):
    if uid not in STUDIES:
        raise HTTPException(404, "study not found")
    return STUDIES[uid]["truth"]
