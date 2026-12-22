"""synthesis — контекст «Синтез КТ-даних»: генерація синтетичних КТ із
відомою розміткою (фантом -> radon -> артефакти -> iradon). Завдання генерації
оркеструє сам сервіс; результат публікується подією synthesis.batch.ready."""
import io
import threading
import uuid
from datetime import datetime

import numpy as np
from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import JSON, DateTime, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

import ctlib
from core import Base, create_app, log, make_db, now, publish, put_bytes, require

app = create_app("synthesis")
engine, Session = make_db("synthesis")


class SynthesisJob(Base):
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(16))     # queued | running | done | failed
    params: Mapped[dict] = mapped_column(JSON)
    produced: Mapped[int] = mapped_column(Integer, default=0)
    items: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


Base.metadata.create_all(engine)


class JobIn(BaseModel):
    count: int = Field(4, ge=1, le=50)
    locations: list[str] = ["myocardium", "cavity", "pericardium", "extracardiac"]
    photons: float = Field(1e5, ge=1e3, le=1e7)
    seed: int = 1000


def run_job(job_id: str, p: JobIn):
    with Session.begin() as s:
        s.get(SynthesisJob, job_id).status = "running"
    items = []
    try:
        for i in range(p.count):
            seed = p.seed + i
            loc = p.locations[i % len(p.locations)]
            hu, masks, truth = ctlib.make_phantom(seed, loc, effusion_ml=float((seed * 37) % 90))
            vol = ctlib.simulate_scan(hu, masks["fb"], seed=seed, photons=p.photons)
            key = f"{job_id}/{i:03d}"
            vref = put_bytes("synthetic", key + ".npy", ctlib.to_npy_bytes(np.round(vol).astype(np.int16)))
            buf = io.BytesIO()
            np.savez_compressed(buf, **{k: np.packbits(v) for k, v in masks.items()}, shape=np.array(vol.shape))
            mref = put_bytes("synthetic", key + "_labels.npz", buf.getvalue())
            z = int(round(truth["fragments"][0]["centroid_mm"][0] / ctlib.SPACING[0])) if truth["fragments"] else 24
            pref = put_bytes("synthetic", key + ".png", ctlib.preview_png(vol, None, z), "image/png")
            items.append({"volume_ref": vref, "labels_ref": mref, "preview_ref": pref, "truth": truth})
            with Session.begin() as s:
                j = s.get(SynthesisJob, job_id)
                j.produced, j.items = i + 1, list(items)
        with Session.begin() as s:
            j = s.get(SynthesisJob, job_id)
            j.status, j.finished_at = "done", now()
        publish("synthesis.batch.ready", {"job_id": job_id, "items": items})
    except Exception as e:
        log.exception("synthesis failed")
        with Session.begin() as s:
            s.get(SynthesisJob, job_id).status = "failed"
        publish("synthesis.failed", {"job_id": job_id, "error": str(e)})


def job_out(j: SynthesisJob):
    return {"id": j.id, "status": j.status, "params": j.params, "produced": j.produced,
            "created_at": j.created_at, "finished_at": j.finished_at}


@app.post("/api/v1/synthesis/jobs", status_code=202)
def create_job(body: JobIn, user=Depends(require("admin", "radiologist"))):
    bad = set(body.locations) - set(ctlib.LOCATIONS)
    if bad:
        raise HTTPException(422, f"unknown locations {bad}")
    j = SynthesisJob(id=str(uuid.uuid4()), status="queued", params=body.model_dump(), created_at=now())
    with Session.begin() as s:
        s.add(j)
    threading.Thread(target=run_job, args=(j.id, body), daemon=True).start()
    return job_out(j)


@app.get("/api/v1/synthesis/jobs/{job_id}")
def get_job(job_id: str, user=Depends(require())):
    with Session() as s:
        j = s.get(SynthesisJob, job_id)
        if not j:
            raise HTTPException(404, "job not found")
        return job_out(j)
