"""Експерименти для перевірки прикладного значення поділу на мікросервіси.
Запуск: python tests/experiments.py latency|outage|scaling|saga|discovery
Результати зберігаються в tests/results/<назва>.json"""
import json
import os
import statistics as st
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GW = "http://localhost:8080/api/v1"
PACS = "http://localhost:8104"


def sh(*a):
    return subprocess.run(["docker", "compose", *a], cwd=ROOT, capture_output=True, text=True, timeout=300)


def login(u="rad1"):
    return {"Authorization": "Bearer " + httpx.post(f"{GW}/identity/token",
                                                    json={"username": u, "password": "demo"}).json()["access_token"]}


def new_study(loc="myocardium", eff=0, seed=None):
    return httpx.post(f"{PACS}/admin/studies", json={"location": loc, "effusion_ml": eff, "seed": seed},
                      timeout=60).json()["study_uid"]


def imp(h, uid):
    return httpx.post(f"{GW}/registry/cases", json={"study_uid": uid}, headers=h, timeout=30).json()["id"]


def case(h, cid):
    return httpx.get(f"{GW}/registry/cases/{cid}", headers=h, timeout=10).json()


def queue_depth(name):
    """Точна довжина черги з rabbitmqctl (статистика HTTP API оновлюється із запізненням)."""
    out = subprocess.run(["docker", "compose", "exec", "-T", "rabbitmq", "rabbitmqctl", "-q", "list_queues",
                          "name", "messages"], cwd=ROOT, capture_output=True, text=True).stdout
    for line in out.splitlines():
        p = line.split()
        if len(p) == 2 and p[0] == name:
            return int(p[1])
    return None


def wait_all(h, ids, status="recommended", timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        sts = [case(h, i)["status"] for i in ids]
        if all(s == status for s in sts):
            return time.time() - t0
        time.sleep(0.5)
    raise RuntimeError(Counter(sts))


def save(name, data):
    os.makedirs(os.path.join(ROOT, "tests", "results"), exist_ok=True)
    data["at"] = datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(ROOT, "tests", "results", f"{name}.json"), "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(json.dumps(data, ensure_ascii=False, indent=2)[:3000])


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


# --------------------------------------------------------------------------- 1
def latency(n_per_loc=5):
    """Час від імпорту до рекомендації і точність замінника моделей за еталоном фантома."""
    h = login()
    rows = []
    for i, loc in enumerate(["cavity", "myocardium", "pericardium", "extracardiac"] * n_per_loc):
        uid = new_study(loc, seed=2000 + i)
        truth = httpx.get(f"{PACS}/admin/studies/{uid}/truth").json()
        cid = imp(h, uid)
        wait_all(h, [cid], timeout=120)
        c = case(h, cid)
        ev = {e["kind"]: ts(e["at"]) for e in httpx.get(f"{GW}/registry/cases/{cid}/events", headers=h).json()}
        f = c["findings"][0] if c["findings"] else None
        err = None
        if f:
            err = sum((a - b) ** 2 for a, b in zip(f["centroid_mm"], truth["fragments"][0]["centroid_mm"])) ** .5
        seg = [e for e in httpx.get(f"{GW}/registry/cases/{cid}/events", headers=h).json()
               if e["kind"] == "analysis.segmentation.ready"][0]["detail"]["timings"]
        rows.append({"truth": loc, "pred": c["recommendation"]["features"][0]["location"] if f else "missed",
                     "tactic": c["recommendation"]["tactic"], "latency_s": c["latency_s"],
                     "to_segmentation_s": round(ev["analysis.segmentation.ready"] - ev["case.registered"], 3),
                     "to_recommendation_s": round(ev["decision.recommendation.ready"] - ev["case.registered"], 3),
                     "infer_ms": seg["infer_ms"], "loc_error_mm": round(err, 2) if err is not None else None})
    lat = [r["latency_s"] for r in rows]
    conf = Counter((r["truth"], r["pred"]) for r in rows)
    save("latency", {"n": len(rows), "median_s": st.median(lat), "p95_s": sorted(lat)[int(0.95 * len(lat)) - 1],
                     "max_s": max(lat), "median_infer_ms": st.median(r["infer_ms"] for r in rows),
                     "median_loc_error_mm": st.median(r["loc_error_mm"] for r in rows if r["loc_error_mm"] is not None),
                     "confusion": {f"{a}->{b}": v for (a, b), v in sorted(conf.items())}, "rows": rows})


# --------------------------------------------------------------------------- 2
def outage(n=5):
    """Зупинка analysis і decision: імпорт приймається, події чекають у стійких чергах."""
    h = login()
    uids = [new_study("myocardium", seed=3000 + i) for i in range(n)]
    sh("stop", "analysis", "decision")
    t0 = time.time()
    ids = [imp(h, u) for u in uids]
    reg_ok = httpx.get(f"{GW}/registry/cases", headers=h).status_code
    time.sleep(6)                                    # статистика RabbitMQ оновлюється кожні 5 с
    depth_down = queue_depth("analysis.jobs")
    time.sleep(70)                                   # перевищити ціль 60 с -> watchdog
    statuses_down = Counter(case(h, i)["status"] for i in ids)
    down_s = time.time() - t0
    sh("start", "analysis", "decision")
    t1 = time.time()
    rec = wait_all(h, ids, timeout=300)
    save("outage", {"cases": n, "registry_http_during_outage": reg_ok, "queue_depth_during_outage": depth_down,
                    "statuses_after_70s": dict(statuses_down), "outage_s": round(down_s, 1),
                    "recovered_in_s": round(rec, 1), "recovered_from_restart_s": round(time.time() - t1, 1),
                    "recommended_after_recovery": sum(case(h, i)["status"] == "recommended" for i in ids)})


# --------------------------------------------------------------------------- 3
def scaling(jobs=60, replicas=(1, 2, 4), decision=1, name="scaling"):
    h = login()
    res = []
    for r in replicas:
        uids = [new_study(["cavity", "myocardium", "extracardiac"][i % 3], seed=4000 + 100 * r + i)
                for i in range(jobs)]
        sh("stop", "analysis")
        ids = [imp(h, u) for u in uids]
        time.sleep(6)
        depth0 = queue_depth("analysis.jobs")
        t0 = time.time()
        sh("up", "-d", "--no-build", "--no-recreate", "--scale", f"analysis={r}", "--scale", f"decision={decision}",
           "analysis", "decision")
        sh("start", "analysis")
        samples = []
        while True:
            el = time.time() - t0
            sts = Counter(case(h, i)["status"] for i in ids)
            samples.append({"t_s": round(el, 1), "queue": queue_depth("analysis.jobs"),
                            "done": sts.get("recommended", 0)})
            if sts.get("recommended", 0) == jobs or el > 900:
                break
            time.sleep(2)
        res.append({"replicas": r, "decision_replicas": decision, "jobs": jobs, "queue_before": depth0, "total_s": round(time.time() - t0, 1),
                    "throughput_per_min": round(jobs / (time.time() - t0) * 60, 1), "samples": samples})
    sh("up", "-d", "--no-build", "--no-recreate", "--scale", "analysis=1", "--scale", "decision=1", "analysis",
       "decision")
    save(name, {"runs": res, "cpu_count": os.cpu_count()})


# --------------------------------------------------------------------------- 4
def saga():
    h, surg = login(), login("surg1")
    cid = imp(h, new_study("cavity", seed=5000))
    wait_all(h, [cid])
    rid = case(h, cid)["recommendation"]["id"]
    sh("stop", "registry")
    t0 = time.time()
    r1 = httpx.post(f"{GW}/decision/recommendations/{rid}/review", json={"action": "accept"}, headers=surg,
                    timeout=30)
    t_fail = time.time() - t0
    after = httpx.get(f"{GW}/decision/recommendations/{rid}", headers=surg).json()["status"]
    sh("start", "registry")
    time.sleep(12)
    r2 = httpx.post(f"{GW}/decision/recommendations/{rid}/review", json={"action": "accept"}, headers=surg,
                    timeout=30)
    save("saga", {"first_status": r1.status_code, "first_detail": r1.json().get("detail"),
                  "first_duration_s": round(t_fail, 2), "recommendation_after_compensation": after,
                  "second_status": r2.status_code, "second_state": r2.json().get("status"),
                  "case_status": case(h, cid)["status"]})


# --------------------------------------------------------------------------- 5
def discovery(duration=60, at=10):
    h = login()

    def ip():
        out = subprocess.run(["docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                              "isppr-registry-1"], capture_output=True, text=True).stdout.strip()
        return out
    ip_before = ip()   # стару адресу після зупинки займає інший контейнер, тож registry отримає нову
    codes, timeline, stop = Counter(), [], threading.Event()

    def load():
        cli = httpx.Client(timeout=5)
        while not stop.is_set():
            t = time.time()
            try:
                c = cli.get(f"{GW}/registry/cases", headers=h).status_code
            except httpx.HTTPError:
                c = 0
            codes[c] += 1
            timeline.append((round(t - t_start, 2), c))
            time.sleep(0.1)

    t_start = time.time()
    th = threading.Thread(target=load)
    th.start()
    time.sleep(at)
    sh("stop", "registry")
    filler = subprocess.run(["docker", "run", "-d", "--rm", "--network", "isppr_default", "--ip", ip_before,
                             "--name", "ip-filler", "nginx:1.27-alpine"], capture_output=True, text=True)
    sh("up", "-d", "--no-build", "--force-recreate", "--no-deps", "registry")
    t_recreated = time.time() - t_start
    ip_after = ip()
    time.sleep(duration - at)
    stop.set()
    th.join()
    subprocess.run(["docker", "rm", "-f", "ip-filler"], capture_output=True)
    errs = [t for t, c in timeline if c != 200]
    first_ok_after = next((t for t, c in timeline if t > t_recreated and c == 200), None)
    save("discovery", {"ip_before": ip_before, "ip_after": ip_after, "requests": sum(codes.values()),
                       "codes": {str(k): v for k, v in codes.items()}, "recreated_at_s": round(t_recreated, 1),
                       "errors_window_s": [min(errs), max(errs)] if errs else None,
                       "first_200_after_recreate_s": first_ok_after})


def scaling_decision():
    scaling(replicas=(4,), decision=2, name="scaling_decision2")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
