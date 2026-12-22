"""identity — контекст «Доступ і користувачі»: установи, користувачі, ролі,
видача JWT, журнал аудиту входів."""
import hashlib

from fastapi import Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import ForeignKey, String, select
from sqlalchemy.orm import Mapped, mapped_column

from core import Base, create_app, current_user, issue_token, make_db, now

app = create_app("identity")
engine, Session = make_db("identity")


class Institution(Base):
    __tablename__ = "institutions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    license_tier: Mapped[str] = mapped_column(String(20), default="clinical")


class User(Base):
    __tablename__ = "users"
    username: Mapped[str] = mapped_column(String(64), primary_key=True)
    full_name: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(20))          # radiologist | surgeon | intern | admin
    institution_id: Mapped[str] = mapped_column(ForeignKey("institutions.id"))
    password_sha256: Mapped[str] = mapped_column(String(64))


class AuditRecord(Base):
    __tablename__ = "audit"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(40))
    at: Mapped[str] = mapped_column(String(40))


def h(p: str) -> str:
    return hashlib.sha256(p.encode()).hexdigest()


Base.metadata.create_all(engine)
with Session.begin() as s:
    if not s.get(Institution, "mh-kyiv"):
        s.add(Institution(id="mh-kyiv", name="Військовий госпіталь (демо)"))
        s.flush()
        for u, n, r in (("rad1", "Радіолог (демо)", "radiologist"), ("surg1", "Кардіохірург (демо)", "surgeon"),
                        ("intern1", "Лікар-інтерн (демо)", "intern"), ("admin", "Адміністратор", "admin")):
            s.add(User(username=u, full_name=n, role=r, institution_id="mh-kyiv", password_sha256=h("demo")))
        s.add(Institution(id="ch-dnipro", name="Клінічна лікарня (демо)"))
        s.flush()
        s.add(User(username="rad2", full_name="Радіолог іншої установи", role="radiologist",
                   institution_id="ch-dnipro", password_sha256=h("demo")))


class LoginIn(BaseModel):
    username: str
    password: str


@app.post("/api/v1/identity/token")
def token(body: LoginIn):
    with Session.begin() as s:
        u = s.get(User, body.username)
        ok = u is not None and u.password_sha256 == h(body.password)
        s.add(AuditRecord(username=body.username, action="login" if ok else "login_failed", at=now().isoformat()))
    if not ok:
        raise HTTPException(401, "bad credentials")
    return {"access_token": issue_token(u.username, u.role, u.institution_id), "token_type": "bearer",
            "role": u.role, "full_name": u.full_name}


@app.get("/api/v1/identity/me")
def me(user: dict = Depends(current_user)):
    with Session() as s:
        u = s.get(User, user["sub"])
        inst = s.get(Institution, u.institution_id)
        return {"username": u.username, "full_name": u.full_name, "role": u.role,
                "institution": {"id": inst.id, "name": inst.name, "license_tier": inst.license_tier}}


@app.get("/api/v1/identity/audit")
def audit(user: dict = Depends(current_user)):
    if user["role"] != "admin":
        raise HTTPException(403, "admin only")
    with Session() as s:
        rows = s.scalars(select(AuditRecord).order_by(AuditRecord.id.desc()).limit(50)).all()
        return [{"username": r.username, "action": r.action, "at": r.at} for r in rows]
