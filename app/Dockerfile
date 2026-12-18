# Build from the repository root:
#   docker build -f app/Dockerfile -t elliptic-api .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FROZEN_MODEL_PATH=/app/models/xgboost_smote_frozen.joblib \
    DRIFT_REFERENCE_PATH=/app/configs/drift_reference.json

WORKDIR /app

# XGBoost's CPU wheel needs OpenMP's runtime on slim Debian images.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY app/requirements-api.txt ./requirements-api.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements-api.txt

COPY app/ ./app/
COPY src/ ./src/
COPY configs/drift_reference.json ./configs/drift_reference.json
COPY models/xgboost_smote_frozen.joblib ./models/xgboost_smote_frozen.joblib

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
