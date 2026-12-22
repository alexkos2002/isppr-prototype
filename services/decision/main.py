"""decision — контекст «Оцінювання ризиків і підтримка рішень»: просторові
ознаки (EDT), нечіткі правила ризиків міграції й тампонади, рекомендація тактики,
оркестрована сага підтвердження рішення лікарем."""
import io
import os
import time
import uuid
from datetime import datetime

import httpx
import numpy as np
from fastapi import Depends, HTTPException
from typing import Literal

from pydantic import BaseModel, Field
from scipy import ndimage as ndi
from sqlalchemy import JSON, DateTime, Float, String, select
from sqlalchemy.orm import Mapped, mapped_column

import ctlib
from core import (INTERNAL_TOKEN, Base, consume, create_app, first_time, get_bytes, log, make_db, now,
                  publish, require)

REGISTRY_URL = os.environ.get("REGISTRY_URL", "http://registry:8002")
app = create_app("decision")
engine, Session = make_db("decision")


class Recommendation(Base):
    __tablename__ = "recommendations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    status: Mapped[str] = mapped_column(String(24))   # awaiting_review | confirming | approved | overridden
    tactic: Mapped[str] = mapped_column(String(40))
    risk_migration: Mapped[float] = mapped_column(Float)
    risk_tamponade: Mapped[float] = mapped_column(Float)
    rules: Mapped[list] = mapped_column(JSON)
    features: Mapped[list] = mapped_column(JSON)
    effusion_ml: Mapped[float] = mapped_column(Float)
    decided_tactic: Mapped[str | None] = mapped_column(String(40), nullable=True)
    decided_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


Base.metadata.create_all(engine)

TACTICS = {
    "emergency_surgery": "Екстрене втручання: декомпресія перикарда й видалення тіла",
    "urgent_removal": "Невідкладне видалення тіла (ризик міграції/емболії)",
    "planned_removal": "Планове видалення за рішенням консиліуму",
    "observation": "Динамічне спостереження, контроль КТ",
    "no_cardiac_fb": "Сторонніх тіл у ділянці серця не виявлено",
}


def ramp(x, a, b):
    return float(np.clip((x - a) / (b - a), 0.0, 1.0))


def features_for(fb, masks, spacing):
    z, y, x = [int(round(v)) for v in fb["centroid_vox"]]
    fbm = masks["fb"]
    d_blood = ndi.distance_transform_edt(~masks["blood"], sampling=spacing)
    d_heart = ndi.distance_transform_edt(~masks["heart"], sampling=spacing)
    lab, _ = ndi.label(fbm)
    comp = lab == lab[z, y, x] if lab[z, y, x] else fbm
    # оболонка 2–4 вокселі: зона одразу біля металу виключена із сегментації через артефакти
    shell = ndi.binary_dilation(comp, iterations=4) & ~ndi.binary_dilation(comp, iterations=2)
    in_cavity = float(masks["blood"][shell].mean())
    in_myo = float(masks["myo"][shell].mean())
    return {"centroid_mm": fb["centroid_mm"], "volume_mm3": fb["volume_mm3"], "kind": fb["kind"],
            "dist_cavity_mm": round(float(d_blood[comp].min()), 1),
            "dist_heart_mm": round(float(d_heart[comp].min()), 1),
            "cavity_contact": round(in_cavity, 2), "myocardium_contact": round(in_myo, 2),
            "location": ("cavity" if in_cavity > 0.5 else "myocardium" if in_myo > 0.3
                         else "pericardium" if d_heart[comp].min() <= 6 else "extracardiac")}


def assess(features, effusion_ml):
    """Нечіткі правила + дерево рішень. Повертає (tactic, migration, tamponade, rules)."""
    rules, mig, tam = [], 0.0, ramp(effusion_ml, 20, 80)
    if tam > 0:
        rules.append(f"Випіт {effusion_ml:.0f} мл → ризик тампонади {tam:.2f}")
    for f in features:
        near_cav = 1 - ramp(f["dist_cavity_mm"], 2, 10)
        small = 1 - ramp(f["volume_mm3"], 60, 400)
        m = max(f["cavity_contact"], min(near_cav, small) * 0.7)
        if m > mig:
            mig = m
        if f["location"] == "cavity":
            rules.append("Тіло в порожнині серця → висока ймовірність міграції")
        elif f["location"] == "myocardium" and near_cav > 0.5:
            rules.append(f"Тіло в міокарді на {f['dist_cavity_mm']} мм від порожнини → ризик проникнення")
        t2 = min(f["myocardium_contact"], 1 - ramp(f["dist_cavity_mm"], 0, 6)) * 0.8
        if t2 > tam:
            tam = t2
            rules.append("Перетин міокарда поблизу порожнини → ризик кровотечі в перикард")
    cardiac = [f for f in features if f["location"] != "extracardiac"]
    if not cardiac:
        tactic = "no_cardiac_fb"
    elif tam >= 0.7:
        tactic = "emergency_surgery"
    elif mig >= 0.6:
        tactic = "urgent_removal"
    elif any(f["location"] in ("myocardium", "pericardium") for f in cardiac):
        tactic = "planned_removal" if max(f["volume_mm3"] for f in cardiac) > 30 else "observation"
    else:
        tactic = "observation"
    return tactic, round(mig, 2), round(tam, 2), rules


def rec_out(r: Recommendation):
    return {"id": r.id, "case_id": r.case_id, "status": r.status, "tactic": r.tactic,
            "tactic_text": TACTICS[r.tactic], "risk_migration": r.risk_migration,
            "risk_tamponade": r.risk_tamponade, "rules": r.rules, "features": r.features,
            "effusion_ml": r.effusion_ml, "decided_tactic": r.decided_tactic, "decided_by": r.decided_by,
            "created_at": r.created_at, "decided_at": r.decided_at}


def on_segmentation(evt):
    with Session() as s:
        if s.scalars(select(Recommendation).where(Recommendation.case_id == evt["case_id"])).first():
            with Session.begin() as s2:
                first_time(s2, evt["event_id"])
            return
    t0 = time.perf_counter()
    z = np.load(io.BytesIO(get_bytes(evt["masks_ref"])))
    shape = tuple(z["shape"])
    n = int(np.prod(shape))
    masks = {k: np.unpackbits(z[k])[:n].reshape(shape).astype(bool) for k in ("blood", "myo", "heart",
                                                                              "effusion", "fb")}
    spacing = evt.get("spacing") or list(ctlib.SPACING)
    feats = [features_for(fb, masks, spacing) for fb in evt["findings"]]
    eff = float(evt.get("volume_ml", {}).get("effusion", 0.0))
    tactic, mig, tam, rules = assess(feats, eff)
    ms = round((time.perf_counter() - t0) * 1000)
    with Session.begin() as s:
        if not first_time(s, evt["event_id"]):
            return
        r = Recommendation(id=str(uuid.uuid4()), case_id=evt["case_id"], status="awaiting_review", tactic=tactic,
                           risk_migration=mig, risk_tamponade=tam, rules=rules, features=feats, effusion_ml=eff,
                           created_at=now())
        s.add(r)
    publish("decision.recommendation.ready", {"case_id": r.case_id, "recommendation": rec_out(r) | {"assess_ms": ms}})


consume("decision.inbox", ["analysis.segmentation.ready"], on_segmentation, prefetch=4)


@app.get("/api/v1/decision/recommendations")
def list_recs(case_id: str | None = None, user=Depends(require())):
    with Session() as s:
        q = select(Recommendation).order_by(Recommendation.created_at.desc())
        if case_id:
            q = q.where(Recommendation.case_id == case_id)
        return [rec_out(r) for r in s.scalars(q.limit(100)).all()]


@app.get("/api/v1/decision/recommendations/{rid}")
def get_rec(rid: str, user=Depends(require())):
    with Session() as s:
        r = s.get(Recommendation, rid)
        if not r:
            raise HTTPException(404, "recommendation not found")
        return rec_out(r)


Tactic = Literal["emergency_surgery", "urgent_removal", "planned_removal", "observation", "no_cardiac_fb"]


class ReviewIn(BaseModel):
    action: Literal["accept", "override"]
    tactic: Tactic | None = Field(None, description="Обов'язкова для override")
    comment: str = ""


@app.post("/api/v1/decision/recommendations/{rid}/review", summary="Рішення лікаря щодо рекомендації",
          responses={404: {"description": "Рекомендацію не знайдено"},
                     409: {"description": "Рекомендація в стані confirming"},
                     503: {"description": "Висновок не записано в registry, рішення компенсовано"}})
def review(rid: str, body: ReviewIn, user=Depends(require("radiologist", "surgeon"))):
    """Оркестрована сага: (1) зарезервувати рішення локально, (2) записати висновок
    у registry з повторними спробами, (3) зафіксувати або компенсувати."""
    if body.action not in ("accept", "override") or (body.action == "override" and body.tactic not in TACTICS):
        raise HTTPException(422, "action must be accept|override with valid tactic")
    with Session.begin() as s:
        r = s.get(Recommendation, rid)
        if not r:
            raise HTTPException(404, "recommendation not found")
        if r.status in ("approved", "overridden"):
            return rec_out(r)
        if r.status != "awaiting_review":
            raise HTTPException(409, f"recommendation is {r.status}")
        r.status = "confirming"                                   # крок 1
        tactic = r.tactic if body.action == "accept" else body.tactic
        case_id = r.case_id
    payload = {"recommendation_id": rid, "tactic": tactic, "action": body.action, "decided_by": user["sub"],
               "comment": body.comment}
    ok, err = False, None
    for attempt in range(3):                                      # крок 2
        try:
            resp = httpx.put(f"{REGISTRY_URL}/api/v1/registry/internal/cases/{case_id}/conclusion",
                             json=payload, headers={"X-Internal-Token": INTERNAL_TOKEN}, timeout=2.0)
            if resp.status_code < 300:
                ok = True
                break
            err = f"registry {resp.status_code}: {resp.text[:120]}"
            if resp.status_code < 500:
                break
        except httpx.HTTPError as e:
            err = f"registry unavailable: {e.__class__.__name__}"
        time.sleep(0.5 * (attempt + 1))
    with Session.begin() as s:                                    # крок 3
        r = s.get(Recommendation, rid)
        if ok:
            r.status = "approved" if body.action == "accept" else "overridden"
            r.decided_tactic, r.decided_by, r.decided_at = tactic, user["sub"], now()
        else:
            r.status = "awaiting_review"                          # компенсація
        out = rec_out(r)
    if not ok:
        log.warning("saga compensated for %s: %s", rid, err)
        raise HTTPException(503, f"conclusion not stored, decision rolled back ({err})")
    publish("case.concluded", {"case_id": case_id, "recommendation_id": rid, "tactic": tactic,
                               "action": body.action, "features": out["features"]})
    return out
