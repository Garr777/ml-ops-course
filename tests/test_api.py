from __future__ import annotations

import copy
import logging

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from src.config import TARGET
from src.data.prepare import clean
from src.service import app as app_module
from src.service.schemas import EXAMPLE
from src.train import build_pipeline

VALID = dict(EXAMPLE)


@pytest.fixture(scope="module")
def client(trained_pipeline):
    patch = pytest.MonkeyPatch()
    patch.setattr(app_module.holder, "model", trained_pipeline)
    patch.setattr(app_module.holder, "version", "test:fixture")
    patch.setattr(app_module.holder, "load", lambda *a: None)
    with TestClient(app_module.app) as c:
        yield c
    patch.undo()


def test_health_reports_model(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True, "model_version": "test:fixture"}


def test_predict_returns_valid_probability(client):
    response = client.post("/predict", json=VALID)
    body = response.json()
    assert response.status_code == 200
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn"] == int(body["churn_probability"] >= body["threshold"])
    assert body["model_version"]


def test_missing_field_returns_422(client):
    payload = {k: v for k, v in VALID.items() if k != "tenure_months"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "tenure_months" in response.text


@pytest.mark.parametrize(
    ("field", "value"),
    [("tenure_months", -5), ("monthly_charges", 5000), ("has_tech_support", 2)],
)
def test_out_of_range_returns_422(client, field, value):
    response = client.post("/predict", json={**VALID, field: value})
    assert response.status_code == 422
    assert field in response.text


def test_unknown_category_returns_422(client):
    assert client.post("/predict", json={**VALID, "contract_type": "lifetime"}).status_code == 422


def test_batch_matches_single_predictions(client):
    other = {**VALID, "tenure_months": 60, "contract_type": "two_year"}
    batch = client.post("/predict/batch", json={"items": [VALID, other]}).json()
    assert batch["count"] == 2
    assert batch["items"] == [client.post("/predict", json=x).json() for x in (VALID, other)]


@pytest.mark.parametrize("size", [0, 1001])
def test_batch_size_is_limited(client, size):
    assert client.post("/predict/batch", json={"items": [VALID] * size}).status_code == 422


def test_missing_total_charges_is_filled_like_in_training(client):
    filled = {**VALID, "total_charges": VALID["monthly_charges"] * VALID["tenure_months"]}
    empty = {**VALID, "total_charges": None}
    assert client.post("/predict", json=empty).json() == client.post("/predict", json=filled).json()


def test_explain_returns_top5_sorted(client):
    body = client.post("/explain", json=VALID).json()
    values = [abs(x["contribution"]) for x in body["top_features"]]
    assert body["method"] == "linear_contribution"
    assert len(values) == 5
    assert values == sorted(values, reverse=True)


def test_explain_is_honest_about_trees(client, params, raw_df, cols, monkeypatch):
    cfg = copy.deepcopy(params)
    cfg["train"]["model"] = "gradient_boosting"
    df = clean(raw_df)
    pipe = build_pipeline(cfg).fit(df[cols], df[TARGET])
    monkeypatch.setattr(app_module.holder, "model", pipe)
    assert client.post("/explain", json=VALID).json()["method"] == "global_importance"


def test_request_id_is_kept_and_logged(client, caplog):
    from src.service.request_id import RequestIdFilter

    caplog.handler.addFilter(RequestIdFilter())
    with caplog.at_level(logging.INFO):
        response = client.get("/health", headers={"X-Request-ID": "call-42"})
    assert response.headers["X-Request-ID"] == "call-42"
    assert any(getattr(r, "request_id", None) == "call-42" for r in caplog.records)


def test_request_id_is_generated(client):
    first, second = (client.get("/health").headers["X-Request-ID"] for _ in range(2))
    assert first
    assert first != second


def test_without_model_returns_503(client, monkeypatch):
    monkeypatch.setattr(app_module.holder, "model", None)
    assert client.get("/health").json()["status"] == "degraded"
    assert client.post("/predict", json=VALID).status_code == 503


def test_metrics_count_requests_and_errors(client, monkeypatch):
    def value(status):
        labels = {"endpoint": "predict", "status": status, "variant": "champion"}
        return REGISTRY.get_sample_value("prediction_requests_total", labels) or 0

    ok, errors = value("ok"), value("error")
    client.post("/predict", json=VALID)
    monkeypatch.setattr(app_module.holder, "model", None)
    client.post("/predict", json=VALID)
    assert (value("ok"), value("error")) == (ok + 1, errors + 1)

    text = client.get("/metrics").text
    assert 'prediction_latency_seconds_bucket{endpoint="predict",le="0.3",variant="champion"}' in text
    assert "model_loaded" in text


def test_canary_routing_is_stable_and_proportional(client, trained_pipeline, monkeypatch):
    holder = app_module.holder
    monkeypatch.setattr(holder, "challenger", trained_pipeline)
    monkeypatch.setattr(holder, "challenger_version", "test:canary")
    monkeypatch.setattr(holder, "canary_share", 0.1)
    ids = [f"C{i:07d}" for i in range(5000)]
    first = [holder.pick(i) for i in ids]
    assert first == [holder.pick(i) for i in ids]
    assert first.count("canary") / len(ids) == pytest.approx(0.1, abs=0.02)
    assert holder.pick(None) == "champion"

    lucky = ids[first.index("canary")]
    usual = ids[first.index("champion")]
    items = [{**VALID, "customer_id": x} for x in (lucky, usual)]
    versions = ["test:canary", "test:fixture"]
    batch = client.post("/predict/batch", json={"items": items}).json()["items"]
    assert [p["model_version"] for p in batch] == versions
    single = [client.post("/predict", json=x).json()["model_version"] for x in items]
    assert single == versions
