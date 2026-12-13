FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=8000

COPY src/sunmart_api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs ./configs
COPY artifacts/models/xgboost_final ./artifacts/models/xgboost_final

EXPOSE 8000

CMD ["sh", "-c", "uvicorn sunmart_api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
