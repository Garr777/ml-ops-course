from __future__ import annotations

import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "prediction_requests_total", "Число запросов предсказания", ["endpoint", "status", "variant"]
)
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Время обработки запроса",
    ["endpoint", "variant"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.3, 0.5, 1.0, 2.5),  # 0.3 — граница SLO
)
PROBA = Histogram(
    "prediction_probability",
    "Распределение предсказанных вероятностей",
    ["variant"],
    buckets=[i / 20 for i in range(21)],
)
MODEL_LOADED = Gauge("model_loaded", "1 — модель загружена, 0 — нет")


@contextmanager
def observe(endpoint: str, variant: str = "champion"):
    start = time.perf_counter()
    status = "error"
    try:
        yield
        status = "ok"
    finally:
        REQUESTS.labels(endpoint, status, variant).inc()
        LATENCY.labels(endpoint, variant).observe(time.perf_counter() - start)
