from __future__ import annotations

import time
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.config import feature_columns, load_params
from src.data.prepare import clean
from src.logging_setup import setup_logging
from src.service import request_id
from src.service.explain import NOTES, explain_row
from src.service.metrics import MODEL_LOADED, PROBA, observe
from src.service.model_loader import holder
from src.service.schemas import (
    BatchPrediction,
    BatchRequest,
    Contribution,
    Customer,
    Explanation,
    HealthResponse,
    Prediction,
    ReloadRequest,
    ReloadResponse,
)

log = setup_logging()
request_id.install()


@lru_cache(maxsize=1)
def settings() -> dict[str, Any]:
    return load_params()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        holder.load()
    except Exception as exc:
        log.error("не удалось загрузить модель: %s", exc)
    MODEL_LOADED.set(holder.loaded)
    yield


app = FastAPI(title="Churn Prediction Service", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request_id.pick(request.headers.get(request_id.HEADER))
    token = request_id.current.set(rid)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers[request_id.HEADER] = rid
        return response
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        log.info("%s %s -> %s за %.1f мс", request.method, request.url.path, status, elapsed)
        request_id.current.reset(token)


def to_frame(customers: list[Customer]) -> pd.DataFrame:
    df = pd.DataFrame([c.model_dump() for c in customers])
    df["total_charges"] = df["total_charges"].astype(float)
    return clean(df)[feature_columns(settings())]


def require_model() -> None:
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")


def predict_many(customers: list[Customer], variant: str) -> list[Prediction]:
    require_model()
    model, version = holder.variant(variant)
    threshold = settings()["evaluate"]["threshold"]
    probabilities = model.predict_proba(to_frame(customers))[:, 1]
    for p in probabilities:
        PROBA.labels(variant).observe(p)
    return [
        Prediction(
            churn_probability=round(float(p), 6),
            churn=int(p >= threshold),
            threshold=threshold,
            model_version=version,
        )
        for p in probabilities
    ]


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if holder.loaded else "degraded",
        model_loaded=holder.loaded,
        model_version=holder.version,
    )


@app.get("/metrics", tags=["service"])
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/reload", response_model=ReloadResponse, tags=["service"])
def reload_model(request: ReloadRequest | None = None) -> ReloadResponse:
    previous = holder.version
    settings.cache_clear()
    try:
        holder.load(request.canary_share if request else None)
    except Exception as exc:
        log.error("перезагрузка не удалась, остаётся %s: %s", previous, exc)
        raise HTTPException(status_code=503, detail=f"Модель не перезагружена: {exc}") from exc
    MODEL_LOADED.set(holder.loaded)
    return ReloadResponse(previous_version=previous, model_version=holder.version, details=holder.details())


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(customer: Customer) -> Prediction:
    variant = holder.pick(customer.customer_id)
    with observe("predict", variant):
        return predict_many([customer], variant)[0]


@app.post("/predict/batch", response_model=BatchPrediction, tags=["inference"])
def predict_batch(batch: BatchRequest) -> BatchPrediction:
    groups: dict[str, list[int]] = {}
    for i, customer in enumerate(batch.items):
        groups.setdefault(holder.pick(customer.customer_id), []).append(i)
    answers: dict[int, Prediction] = {}
    for variant, indexes in groups.items():
        with observe("predict_batch", variant):
            predictions = predict_many([batch.items[i] for i in indexes], variant)
        answers.update(zip(indexes, predictions, strict=True))
    items = [answers[i] for i in range(len(batch.items))]
    return BatchPrediction(items=items, count=len(items))


@app.post("/explain", response_model=Explanation, tags=["inference"])
def explain(customer: Customer) -> Explanation:
    variant = holder.pick(customer.customer_id)
    with observe("explain", variant):
        require_model()
        model, version = holder.variant(variant)
        row = to_frame([customer])
        method, top = explain_row(model, row)
        return Explanation(
            churn_probability=round(float(model.predict_proba(row)[0, 1]), 6),
            method=method,
            note=NOTES[method],
            top_features=[Contribution(feature=f, contribution=v) for f, v in top],
            model_version=version,
        )
