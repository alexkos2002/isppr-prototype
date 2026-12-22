# Прототип ІСППР «Сторонні тіла серця» (ЛР3)

Мікросервісний прототип системи підтримки рішень при видаленні сторонніх тіл із серця.

## Запуск

```bash
docker compose up -d --build
```

Вебзастосунок: http://localhost:8080 (користувачі `rad1`, `surg1`, `intern1`, `admin`, `rad2`; пароль `demo`).
RabbitMQ: http://localhost:15672 (isppr/isppr), Prometheus: http://localhost:9090.

## Структура

- `services/common` — спільний модуль: БД, брокер, JWT, S3, метрики (`core.py`); фантоми КТ, артефакти, аналіз (`ctlib.py`)
- `services/{identity,registry,analysis,decision,synthesis,education,pacs_sim}` — сервіси (FastAPI)
- `web/` — вебзастосунок; `deploy/nginx` — шлюз; `deploy/postgres` — схеми й ролі
- `deploy/k8s/isppr.yaml` — маніфести Kubernetes (у середовищі розробки не запускалися)
- `api/*.openapi.yaml` — специфікації OpenAPI 3.1, згенеровані з коду
- `tests/test_system.py` — тести через шлюз; `tests/experiments.py` — експерименти; `tests/results` — результати

## Тести й експерименти

```bash
pip install pytest httpx
pytest -v tests/test_system.py
python tests/experiments.py latency   # також: saga, outage, scaling, scaling_decision, discovery
```

## Обмеження

Нейромережеві моделі nnU-Net замінено порогово-морфологічним аналізатором з тим самим контрактом;
дані — синтетичні фантоми з фізично змодельованими металевими артефактами. Прототип не є медичним виробом.
