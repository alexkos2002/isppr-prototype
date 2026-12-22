"""registry — контекст «Реєстр кейсів»: імпорт серій із PACS через захисний
шар (ACL), анонімізація, життєвий цикл кейсу, висновки, контроль терміну аналізу."""
import hashlib
import hmac
import os
import threading
import time
import uuid
from datetime import datetime

import httpx
from fastapi import Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy import JSON, DateTime, ForeignKey, String, select
from sqlalchemy.orm import Mapped, mapped_column

from core import (Base, consume, create_app, first_time, get_bytes, internal, log, make_db, now, publish,
                  put_bytes, require)

PACS_URL = os.environ.get("PACS_URL", "http://pacs-sim:8104")
PSEUDO_KEY = os.environ.get("PSEUDO_KEY", "pseudo-key").encode()
DEADLINE_S = float(os.environ.get("ANALYSIS_DEADLINE_S", "60"))

app = create_app("registry")
engine, Session = make_db("registry")


class Case(Base):
    __tablename__ = "cases"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    institution_id: Mapped[str] = mapped_column(String(32), index=True)
    study_key: Mapped[str] = mapped_column(String(64), index=True)     # HMAC від StudyInstanceUID
    pseudo_id: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(20))
    study_date: Mapped[str] = mapped_column(String(8))
    description: Mapped[str] = mapped_column(String(200))
    volume_ref: Mapped[str] = mapped_column(String(200))
    spacing: Mapped[list] = mapped_column(JSON)
    findings: Mapped[list | None] = mapped_column(JSON, nullable=True)
    preview_ref: Mapped[str | None] = mapped_column(String(200), nullable=True)
    recommendation: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    conclusion: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    analyzed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    recommended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CaseEvent(Base):
    __tablename__ = "case_events"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id"), index=True)
    kind: Mapped[str] = mapped_column(String(60))
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


Base.metadata.create_all(engine)


# ------------------------------------------------------------ ACL до PACS
class PacsAdapter:
    """Anticorruption layer: перекладає теги DICOM у модель предметної області."""

    def __init__(self, base: str):
        self.base = base

    def list_studies(self):
        r = httpx.get(f"{self.base}/dicomweb/studies", timeout=10)
        r.raise_for_status()
        return [self._to_domain(m) for m in r.json()]

    def fetch(self, uid: str):
        m = httpx.get(f"{self.base}/dicomweb/studies/{uid}/metadata", timeout=10)
        if m.status_code == 404:
            raise HTTPException(404, "study not found in PACS")
        m.raise_for_status()
        v = httpx.get(f"{self.base}/dicomweb/studies/{uid}/volume", timeout=30)
        v.raise_for_status()
        return self._to_domain(m.json()), v.content

    @staticmethod
    def _to_domain(m: dict) -> dict:
        return {"study_uid": m["0020000D"], "patient_name": m["00100010"], "patient_id": m["00100020"],
                "study_date": m["00080020"], "modality": m["00080060"], "description": m["00081030"],
                "spacing": [m["00180050"], *m["00280030"]], "shape": m["shape"]}


pacs = PacsAdapter(PACS_URL)


def pseudo(value: str, n=12) -> str:
    return hmac.new(PSEUDO_KEY, value.encode(), hashlib.sha256).hexdigest()[:n]


def add_event(s, case_id, kind, detail=None):
    s.add(CaseEvent(case_id=case_id, kind=kind, detail=detail or {}, at=now()))


def case_out(c: Case, full=False):
    d = {"id": c.id, "pseudo_id": c.pseudo_id, "status": c.status, "study_date": c.study_date,
         "description": c.description, "created_at": c.created_at,
         "n_foreign_bodies": None if c.findings is None else len(c.findings),
         "tactic": (c.conclusion or {}).get("tactic") or (c.recommendation or {}).get("tactic"),
         "latency_s": round((c.recommended_at - c.created_at).total_seconds(), 2) if c.recommended_at else None}
    if full:
        d.update(findings=c.findings, recommendation=c.recommendation, conclusion=c.conclusion,
                 spacing=c.spacing, analyzed_at=c.analyzed_at, recommended_at=c.recommended_at)
    return d


# ------------------------------------------------------------ API
class ImportIn(BaseModel):
    study_uid: str


@app.get("/api/v1/registry/pacs/studies")
def pacs_studies(user=Depends(require("radiologist", "surgeon", "admin"))):
    imported = set()
    with Session() as s:
        imported = set(s.scalars(select(Case.study_key).where(Case.institution_id == user["inst"])).all())
    out = []
    for st in pacs.list_studies():
        out.append({"study_uid": st["study_uid"], "patient": st["patient_name"], "study_date": st["study_date"],
                    "description": st["description"], "imported": pseudo(st["study_uid"], 32) in imported})
    return out


@app.post("/api/v1/registry/cases", status_code=202)
def import_case(body: ImportIn, response: Response, user=Depends(require("radiologist", "admin"))):
    key = pseudo(body.study_uid, 32)
    with Session() as s:
        ex = s.scalars(select(Case).where(Case.study_key == key, Case.institution_id == user["inst"])).first()
        if ex:                                    # ідемпотентний повторний імпорт
            response.status_code = 200
            return case_out(ex)
    study, raw = pacs.fetch(body.study_uid)
    case_id = str(uuid.uuid4())
    ref = put_bytes("studies", f"{case_id}.npy", raw)          # без персональних даних
    with Session.begin() as s:
        c = Case(id=case_id, institution_id=user["inst"], study_key=key, pseudo_id=pseudo(study["patient_id"]),
                 status="analyzing", study_date=study["study_date"], description=study["description"],
                 volume_ref=ref, spacing=study["spacing"], created_at=now())
        s.add(c)
        add_event(s, case_id, "case.registered", {"by": user["sub"]})
    publish("case.registered", {"case_id": case_id, "volume_ref": ref, "spacing": study["spacing"],
                                "institution_id": user["inst"], "registered_at": c.created_at.isoformat()})
    return case_out(c)


@app.get("/api/v1/registry/cases")
def list_cases(user=Depends(require())):
    with Session() as s:
        rows = s.scalars(select(Case).where(Case.institution_id == user["inst"])
                         .order_by(Case.created_at.desc())).all()
        return [case_out(c) for c in rows]


def _get(s, case_id, user) -> Case:
    c = s.get(Case, case_id)
    if c is None or c.institution_id != user["inst"]:
        raise HTTPException(404, "case not found")
    return c


@app.get("/api/v1/registry/cases/{case_id}")
def get_case(case_id: str, user=Depends(require())):
    with Session() as s:
        return case_out(_get(s, case_id, user), full=True)


@app.get("/api/v1/registry/cases/{case_id}/events")
def case_events(case_id: str, user=Depends(require())):
    with Session() as s:
        _get(s, case_id, user)
        rows = s.scalars(select(CaseEvent).where(CaseEvent.case_id == case_id).order_by(CaseEvent.id)).all()
        return [{"kind": e.kind, "detail": e.detail, "at": e.at} for e in rows]


@app.get("/api/v1/registry/cases/{case_id}/preview")
def preview(case_id: str, token: str = ""):
    # зображення відкривається тегом <img>, тому токен передається параметром запиту
    from core import current_user
    user = current_user("Bearer " + token)
    with Session() as s:
        c = _get(s, case_id, user)
        if not c.preview_ref:
            raise HTTPException(404, "no preview yet")
        ref = c.preview_ref
    return Response(get_bytes(ref), media_type="image/png")


class ConclusionIn(BaseModel):
    recommendation_id: str
    tactic: str
    action: str
    decided_by: str
    comment: str = ""


@app.put("/api/v1/registry/internal/cases/{case_id}/conclusion", dependencies=[Depends(internal)])
def put_conclusion(case_id: str, body: ConclusionIn):
    with Session.begin() as s:
        c = s.get(Case, case_id)
        if c is None:
            raise HTTPException(404, "case not found")
        if c.conclusion and c.conclusion.get("recommendation_id") == body.recommendation_id:
            return case_out(c)                                       # повтор того самого кроку саги
        if c.status not in ("recommended", "delayed"):
            raise HTTPException(409, f"case is {c.status}")
        c.conclusion = body.model_dump() | {"at": now().isoformat()}
        c.status = "concluded"
        add_event(s, case_id, "case.concluded", {"tactic": body.tactic, "by": body.decided_by})
        return case_out(c)


# ------------------------------------------------------------ події
def on_event(evt):
    with Session.begin() as s:
        if not first_time(s, evt["event_id"]):
            return
        c = s.get(Case, evt["case_id"])
        if c is None:
            return
        t = evt["type"]
        if t == "analysis.segmentation.ready":
            c.findings, c.preview_ref, c.analyzed_at = evt["findings"], evt.get("preview_ref"), now()
            if c.status in ("analyzing", "delayed"):
                c.status = "analyzed"
            add_event(s, c.id, t, {"n": len(evt["findings"]), "timings": evt.get("timings")})
        elif t == "decision.recommendation.ready":
            c.recommendation = evt["recommendation"]
            c.recommended_at = now()
            if c.status in ("analyzing", "analyzed", "delayed"):
                c.status = "recommended"
            add_event(s, c.id, t, {"tactic": evt["recommendation"]["tactic"]})
        elif t == "analysis.failed":
            c.status = "failed"
            add_event(s, c.id, t, {"error": evt.get("error")})


consume("registry.inbox", ["analysis.segmentation.ready", "analysis.failed", "decision.recommendation.ready"],
        on_event, prefetch=10)


def watchdog():
    """Контроль цільового часу аналізу (60 с за Lean Canvas)."""
    while True:
        time.sleep(5)
        try:
            late = []
            with Session.begin() as s:
                for c in s.scalars(select(Case).where(Case.status == "analyzing")).all():
                    if (now() - c.created_at).total_seconds() > DEADLINE_S:
                        c.status = "delayed"
                        add_event(s, c.id, "case.analysis.delayed", {"deadline_s": DEADLINE_S})
                        late.append(c.id)
            for cid in late:
                publish("case.analysis.delayed", {"case_id": cid, "deadline_s": DEADLINE_S})
        except Exception as e:
            log.warning("watchdog: %s", e)


threading.Thread(target=watchdog, daemon=True).start()
