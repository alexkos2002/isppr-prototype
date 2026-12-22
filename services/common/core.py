"""Спільна інфраструктура сервісів: конфігурація, БД (схема на сервіс),
брокер подій RabbitMQ, JWT, об'єктне сховище, метрики Prometheus."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone

import jwt
import pika
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

SERVICE = os.environ.get("SERVICE_NAME", "service")
log = logging.getLogger(SERVICE)
logging.basicConfig(level=logging.INFO, format=f"%(asctime)s {SERVICE} %(levelname)s %(message)s")

JWT_SECRET = os.environ.get("JWT_SECRET", "dev-secret-change-me")
INTERNAL_TOKEN = os.environ.get("INTERNAL_TOKEN", "dev-internal")
AMQP_URL = os.environ.get("AMQP_URL", "amqp://guest:guest@rabbitmq:5672/%2F")
EXCHANGE = "isppr.events"


def now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------- БД
class Base(DeclarativeBase):
    pass


def make_db(schema: str):
    url = os.environ.get("DATABASE_URL", f"postgresql+psycopg://{schema}:{schema}@postgres:5432/isppr")
    eng = create_engine(url, pool_pre_ping=True, connect_args={"options": f"-csearch_path={schema}"})
    for _ in range(60):
        try:
            with eng.begin() as c:
                if not c.execute(text("SELECT 1 FROM information_schema.schemata WHERE schema_name = :s"),
                                 {"s": schema}).first():
                    c.execute(text(f"CREATE SCHEMA {schema}"))
                c.execute(text("CREATE TABLE IF NOT EXISTS processed_events (event_id varchar(64) PRIMARY KEY, "
                               "processed_at timestamptz DEFAULT now())"))
            break
        except Exception as e:  # БД ще стартує
            log.warning("db not ready: %s", e)
            time.sleep(2)
    return eng, sessionmaker(eng, expire_on_commit=False)


def first_time(session, event_id: str) -> bool:
    """Ідемпотентний споживач: True, якщо подію ще не обробляли (у тій самій транзакції)."""
    r = session.execute(text("INSERT INTO processed_events(event_id) VALUES (:e) ON CONFLICT DO NOTHING"),
                        {"e": event_id})
    return r.rowcount == 1


# ---------------------------------------------------------------- брокер
EVENTS_PUBLISHED = Counter("isppr_events_published_total", "Опубліковані події", ["service", "key"])
EVENTS_CONSUMED = Counter("isppr_events_consumed_total", "Оброблені події", ["service", "key"])
_pub_lock = threading.Lock()
_pub_conn = {"ch": None}


def _connect():
    params = pika.URLParameters(AMQP_URL)
    params.heartbeat = 30
    while True:
        try:
            conn = pika.BlockingConnection(params)
            ch = conn.channel()
            ch.exchange_declare(EXCHANGE, "topic", durable=True)
            return conn, ch
        except Exception as e:
            log.warning("amqp not ready: %s", e)
            time.sleep(2)


def publish(key: str, payload: dict) -> dict:
    evt = {"event_id": str(uuid.uuid4()), "type": key, "source": SERVICE,
           "occurred_at": now().isoformat(), **payload}
    body = json.dumps(evt, default=str).encode()
    with _pub_lock:
        for attempt in range(3):
            try:
                if _pub_conn["ch"] is None or _pub_conn["ch"].is_closed:
                    _pub_conn["conn"], _pub_conn["ch"] = _connect()
                    _pub_conn["ch"].confirm_delivery()
                _pub_conn["ch"].basic_publish(EXCHANGE, key, body, pika.BasicProperties(
                    delivery_mode=2, content_type="application/json", message_id=evt["event_id"]))
                break
            except Exception as e:
                log.warning("publish retry %s: %s", attempt, e)
                _pub_conn["ch"] = None
                time.sleep(0.5)
        else:
            raise RuntimeError("broker unavailable")
    EVENTS_PUBLISHED.labels(SERVICE, key).inc()
    return evt


def consume(queue: str, keys: list[str], handler, prefetch: int = 1):
    """Стійка черга споживача; підтвердження лише після успішної обробки (at-least-once)."""
    def run():
        while True:
            try:
                conn, ch = _connect()
                ch.queue_declare(queue, durable=True)
                for k in keys:
                    ch.queue_bind(queue, EXCHANGE, k)
                ch.basic_qos(prefetch_count=prefetch)

                def cb(ch_, method, props, body):
                    evt = json.loads(body)
                    try:
                        handler(evt)
                        EVENTS_CONSUMED.labels(SERVICE, method.routing_key).inc()
                        ch_.basic_ack(method.delivery_tag)
                    except Exception:
                        log.exception("handler failed for %s", evt.get("type"))
                        time.sleep(1)
                        ch_.basic_nack(method.delivery_tag, requeue=True)

                ch.basic_consume(queue, cb)
                log.info("consuming %s <- %s", queue, keys)
                ch.start_consuming()
            except Exception as e:
                log.warning("consumer %s reconnect: %s", queue, e)
                time.sleep(2)

    threading.Thread(target=run, daemon=True, name=f"consumer-{queue}").start()


# ---------------------------------------------------------------- безпека
def issue_token(sub: str, role: str, inst: str, ttl_s: int = 8 * 3600) -> str:
    t = int(time.time())
    return jwt.encode({"sub": sub, "role": role, "inst": inst, "iat": t, "exp": t + ttl_s}, JWT_SECRET, "HS256")


def current_user(authorization: str = Header(default="")) -> dict:
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing bearer token")
    try:
        return jwt.decode(authorization[7:], JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(401, "invalid token")


def require(*roles):
    def dep(user: dict = Depends(current_user)):
        if roles and user["role"] not in roles:
            raise HTTPException(403, "role not allowed")
        return user
    return dep


def internal(x_internal_token: str = Header(default="")):
    if x_internal_token != INTERNAL_TOKEN:
        raise HTTPException(403, "internal endpoint")


# ---------------------------------------------------------------- сховище
def storage():
    from minio import Minio
    cli = Minio(os.environ.get("S3_ENDPOINT", "s3:9000"), access_key=os.environ.get("S3_ACCESS", "isppr"),
                secret_key=os.environ.get("S3_SECRET", "isppr-secret"), secure=False)
    return cli


def put_bytes(bucket: str, key: str, data: bytes, ctype="application/octet-stream"):
    import io
    cli = storage()
    for _ in range(30):
        try:
            if not cli.bucket_exists(bucket):
                cli.make_bucket(bucket)
            break
        except Exception as e:
            log.warning("s3 not ready: %s", e)
            time.sleep(2)
    cli.put_object(bucket, key, io.BytesIO(data), len(data), content_type=ctype)
    return f"{bucket}/{key}"


def get_bytes(ref: str) -> bytes:
    bucket, key = ref.split("/", 1)
    r = storage().get_object(bucket, key)
    try:
        return r.read()
    finally:
        r.close()
        r.release_conn()


# ---------------------------------------------------------------- застосунок
REQ_LAT = Histogram("isppr_http_request_seconds", "Тривалість HTTP-запитів", ["service", "path"])


def create_app(title: str) -> FastAPI:
    app = FastAPI(title=title, version="1.0.0", openapi_url="/openapi.json")

    @app.middleware("http")
    async def timing(request: Request, call_next):
        t = time.perf_counter()
        resp = await call_next(request)
        route = request.scope.get("route")
        REQ_LAT.labels(SERVICE, getattr(route, "path", "other")).observe(time.perf_counter() - t)
        return resp

    @app.get("/healthz", include_in_schema=False)
    def healthz():
        return {"service": SERVICE, "status": "ok", "host": os.environ.get("HOSTNAME")}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
