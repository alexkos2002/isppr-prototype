FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONPATH=/app/common
# SERVICE_NAME обирає каталог сервісу, PORT — порт
CMD ["sh", "-c", "exec uvicorn main:app --app-dir /app/${SERVICE_DIR:-$SERVICE_NAME} --host 0.0.0.0 --port ${PORT} --no-access-log"]
