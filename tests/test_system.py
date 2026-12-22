"""Модульні (на рівні API сервісу) і наскрізний тести розгорнутої системи.
Запуск: docker compose up -d && pytest -q tests/test_system.py"""
import os
import time

import httpx
import pytest

GW = os.environ.get("GW", "http://localhost:8080/api/v1")
PACS = os.environ.get("PACS", "http://localhost:8104")


def login(user, pw="demo"):
    r = httpx.post(f"{GW}/identity/token", json={"username": user, "password": pw})
    r.raise_for_status()
    return {"Authorization": "Bearer " + r.json()["access_token"]}


@pytest.fixture(scope="session")
def rad():
    return login("rad1")


def new_study(location="myocardium", effusion_ml=0, seed=None):
    r = httpx.post(f"{PACS}/admin/studies", json={"location": location, "effusion_ml": effusion_ml, "seed": seed},
                   timeout=30)
    r.raise_for_status()
    return r.json()["study_uid"]


def import_and_wait(h, uid, status=("recommended",), timeout=60):
    c = httpx.post(f"{GW}/registry/cases", json={"study_uid": uid}, headers=h, timeout=30).json()
    t = time.time()
    while time.time() - t < timeout:
        cur = httpx.get(f"{GW}/registry/cases/{c['id']}", headers=h).json()
        if cur["status"] in status:
            return cur
        time.sleep(0.3)
    raise AssertionError(f"case {c['id']} stuck in {cur['status']}")


# ---------------------------------------------------------------- identity
def test_login_and_me(rad):
    me = httpx.get(f"{GW}/identity/me", headers=rad).json()
    assert me["role"] == "radiologist" and me["institution"]["id"] == "mh-kyiv"


def test_bad_password_and_missing_token():
    assert httpx.post(f"{GW}/identity/token", json={"username": "rad1", "password": "x"}).status_code == 401
    assert httpx.get(f"{GW}/registry/cases").status_code == 401


def test_role_check_intern_cannot_import():
    h = login("intern1")
    assert httpx.post(f"{GW}/registry/cases", json={"study_uid": "x"}, headers=h).status_code == 403


# ---------------------------------------------------------------- gateway
def test_internal_paths_are_not_published():
    r = httpx.put(f"{GW}/registry/internal/cases/x/conclusion", json={})
    assert r.status_code == 404


# ---------------------------------------------------------------- registry
def test_import_is_idempotent(rad):
    uid = new_study(seed=501)
    a = httpx.post(f"{GW}/registry/cases", json={"study_uid": uid}, headers=rad)
    b = httpx.post(f"{GW}/registry/cases", json={"study_uid": uid}, headers=rad)
    assert a.status_code == 202 and b.status_code == 200 and a.json()["id"] == b.json()["id"]


def test_unknown_study_404(rad):
    assert httpx.post(f"{GW}/registry/cases", json={"study_uid": "1.2.3"}, headers=rad).status_code == 404


def test_anonymization_and_tenant_isolation(rad):
    case = import_and_wait(rad, new_study(seed=502))
    assert "patient" not in str(case).lower() and "MIL-" not in str(case)
    other = login("rad2")
    assert httpx.get(f"{GW}/registry/cases/{case['id']}", headers=other).status_code == 404


# ---------------------------------------------------------------- analysis + decision
@pytest.mark.parametrize("location,expected", [("cavity", "urgent_removal"), ("extracardiac", "no_cardiac_fb")])
def test_tactic_by_location(rad, location, expected):
    case = import_and_wait(rad, new_study(location, seed=510 + len(location)))
    assert case["recommendation"]["tactic"] == expected


def test_no_foreign_body(rad):
    case = import_and_wait(rad, new_study(None, seed=520))
    assert case["findings"] == [] and case["recommendation"]["tactic"] == "no_cardiac_fb"


def test_effusion_raises_tamponade_risk(rad):
    case = import_and_wait(rad, new_study("pericardium", effusion_ml=90, seed=521))
    assert case["recommendation"]["risk_tamponade"] >= 0.7
    assert case["recommendation"]["tactic"] == "emergency_surgery"


# ---------------------------------------------------------------- наскрізний
def test_end_to_end_case_lifecycle(rad):
    """PACS -> registry -> analysis -> decision -> лікар -> registry -> education."""
    uid = new_study("myocardium", seed=530)
    truth = httpx.get(f"{PACS}/admin/studies/{uid}/truth").json()
    case = import_and_wait(rad, uid)
    assert case["latency_s"] < 60
    f = case["findings"][0]["centroid_mm"]
    t = truth["fragments"][0]["centroid_mm"]
    assert sum((a - b) ** 2 for a, b in zip(f, t)) ** 0.5 < 3.0          # похибка локалізації < 3 мм
    assert case["recommendation"]["features"][0]["location"] == "myocardium"
    rid = case["recommendation"]["id"]
    surg = login("surg1")
    r = httpx.post(f"{GW}/decision/recommendations/{rid}/review", json={"action": "accept"}, headers=surg)
    assert r.status_code == 200 and r.json()["status"] == "approved"
    again = httpx.post(f"{GW}/decision/recommendations/{rid}/review", json={"action": "accept"}, headers=surg)
    assert again.status_code == 200                                      # повтор не змінює результат
    assert httpx.get(f"{GW}/registry/cases/{case['id']}", headers=rad).json()["status"] == "concluded"
    kinds = [e["kind"] for e in httpx.get(f"{GW}/registry/cases/{case['id']}/events", headers=rad).json()]
    assert kinds == ["case.registered", "analysis.segmentation.ready", "decision.recommendation.ready",
                     "case.concluded"]
    time.sleep(1.5)
    edu = httpx.get(f"{GW}/education/cases", headers=login("intern1")).json()
    assert any(c["source"] == "clinical" for c in edu)


def test_override_requires_valid_tactic(rad):
    case = import_and_wait(rad, new_study("myocardium", seed=540))
    rid = case["recommendation"]["id"]
    r = httpx.post(f"{GW}/decision/recommendations/{rid}/review", json={"action": "override", "tactic": "x"},
                   headers=rad)
    assert r.status_code == 422


def test_synthesis_feeds_education(rad):
    j = httpx.post(f"{GW}/synthesis/jobs", json={"count": 3, "seed": 7000}, headers=rad).json()
    for _ in range(100):
        st = httpx.get(f"{GW}/synthesis/jobs/{j['id']}", headers=rad).json()
        if st["status"] == "done":
            break
        time.sleep(0.3)
    assert st["status"] == "done" and st["produced"] == 3
    time.sleep(1.5)
    h = login("intern1")
    edu = [c for c in httpx.get(f"{GW}/education/cases", headers=h).json() if c["source"] == "synthetic"]
    assert len(edu) >= 3
    r = httpx.post(f"{GW}/education/cases/{edu[0]['id']}/attempts", json={"location": "myocardium"}, headers=h)
    assert r.status_code == 201 and 0 <= r.json()["score"] <= 1
