"""education — контекст «Навчання лікарів»: навчальні кейси із синтетичних
(synthesis.batch.ready) і верифікованих клінічних кейсів (case.concluded),
спроби інтернів та їх оцінювання."""
import uuid
from datetime import datetime

from fastapi import Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy import JSON, DateTime, Float, ForeignKey, String, select
from sqlalchemy.orm import Mapped, mapped_column

from core import Base, consume, create_app, first_time, get_bytes, make_db, now, require

app = create_app("education")
engine, Session = make_db("education")


class TrainingCase(Base):
    __tablename__ = "training_cases"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source: Mapped[str] = mapped_column(String(16))          # synthetic | clinical
    source_ref: Mapped[str] = mapped_column(String(200))
    preview_ref: Mapped[str | None] = mapped_column(String(200), nullable=True)
    answer_location: Mapped[str | None] = mapped_column(String(20), nullable=True)
    answer_tactic: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Attempt(Base):
    __tablename__ = "attempts"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("training_cases.id"))
    username: Mapped[str] = mapped_column(String(64))
    location: Mapped[str] = mapped_column(String(20))
    tactic: Mapped[str | None] = mapped_column(String(40), nullable=True)
    score: Mapped[float] = mapped_column(Float)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


Base.metadata.create_all(engine)


def on_event(evt):
    with Session.begin() as s:
        if not first_time(s, evt["event_id"]):
            return
        if evt["type"] == "synthesis.batch.ready":
            for it in evt["items"]:
                s.add(TrainingCase(id=str(uuid.uuid4()), source="synthetic", source_ref=it["volume_ref"],
                                   preview_ref=it["preview_ref"], answer_location=it["truth"]["location"] or "none",
                                   created_at=now()))
        elif evt["type"] == "case.concluded":
            locs = [f["location"] for f in evt.get("features", [])]
            s.add(TrainingCase(id=str(uuid.uuid4()), source="clinical", source_ref=f"case:{evt['case_id']}",
                               answer_location=locs[0] if locs else "none", answer_tactic=evt["tactic"],
                               created_at=now()))


consume("education.inbox", ["synthesis.batch.ready", "case.concluded"], on_event, prefetch=10)


@app.get("/api/v1/education/cases")
def list_cases(user=Depends(require())):
    with Session() as s:
        rows = s.scalars(select(TrainingCase).order_by(TrainingCase.created_at.desc()).limit(200)).all()
        return [{"id": c.id, "source": c.source, "has_preview": bool(c.preview_ref), "created_at": c.created_at}
                for c in rows]


@app.get("/api/v1/education/cases/{cid}/preview")
def preview(cid: str, token: str = ""):
    from core import current_user
    current_user("Bearer " + token)
    with Session() as s:
        c = s.get(TrainingCase, cid)
        if not c or not c.preview_ref:
            raise HTTPException(404, "no preview")
        return Response(get_bytes(c.preview_ref), media_type="image/png")


class AttemptIn(BaseModel):
    location: str
    tactic: str | None = None


@app.post("/api/v1/education/cases/{cid}/attempts", status_code=201)
def attempt(cid: str, body: AttemptIn, user=Depends(require("intern", "radiologist", "surgeon"))):
    with Session.begin() as s:
        c = s.get(TrainingCase, cid)
        if not c:
            raise HTTPException(404, "training case not found")
        score = 0.7 * (body.location == c.answer_location)
        score += 0.3 * (c.answer_tactic is None or body.tactic == c.answer_tactic)
        a = Attempt(id=str(uuid.uuid4()), case_id=cid, username=user["sub"], location=body.location,
                    tactic=body.tactic, score=round(score, 2), at=now())
        s.add(a)
        return {"id": a.id, "score": a.score, "correct_location": c.answer_location,
                "correct_tactic": c.answer_tactic}
