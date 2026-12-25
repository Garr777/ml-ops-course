FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d AS builder

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements-service.txt requirements.lock.txt ./
RUN pip install --no-cache-dir --no-compile --prefix=/install -r requirements-service.txt -c requirements.lock.txt \
    && find /install -type d -name tests -prune -exec rm -rf {} + \
    && PYTHONPATH=/install/lib/python3.11/site-packages python -c "import fastapi, httpx, mlflow.sklearn, pandas, prometheus_client, sklearn.ensemble, sklearn.linear_model, sklearn.compose, sklearn.impute, uvicorn"

FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d AS runtime

RUN useradd --create-home --uid 10001 appuser \
    && pip uninstall --yes --root-user-action=ignore setuptools wheel pip

WORKDIR /app
COPY --from=builder /install /usr/local

COPY src/ ./src/
COPY params.yaml ./params.yaml
COPY models/ ./models/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LOG_LEVEL=INFO

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:8000/health').json()['model_loaded'] else 1)"]

CMD ["uvicorn", "src.service.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
