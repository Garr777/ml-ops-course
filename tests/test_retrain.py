from __future__ import annotations

import pytest

pytest.importorskip("prefect")

from src.flows.retrain import canary_problems, check_quality, variant_stats

GOOD = {"requests": 900, "error_share": 0.0, "p95": 0.05}


@pytest.fixture
def cfg(params):
    return params["retrain"]


def test_healthy_canary_passes(cfg):
    assert canary_problems(GOOD, {**GOOD, "requests": 100}, cfg) == []


@pytest.mark.parametrize(
    "bad",
    [{"error_share": 0.2}, {"p95": 1.0}, {"requests": 3}, {"p95": float("inf")}],
)
def test_bad_canary_is_rejected(cfg, bad):
    assert canary_problems(GOOD, {**GOOD, **bad}, cfg)


def test_stats_use_only_new_requests():
    def counters(ok, errors, fast, total):
        requests, latency = "prediction_requests_total", "prediction_latency_seconds_bucket"
        return {
            (requests, "canary", "ok"): ok,
            (requests, "canary", "error"): errors,
            (latency, "canary", "0.05"): fast,
            (latency, "canary", "+Inf"): total,
        }

    stats = variant_stats(counters(10, 10, 0, 20), counters(109, 11, 100, 120), "canary")
    assert stats == {"requests": 100, "error_share": 0.01, "p95": 0.05}


def test_broken_export_is_not_a_reason_to_retrain(cfg, tmp_path, raw_df):
    path = tmp_path / "fresh.csv"
    raw_df.assign(monthly_charges=None).to_csv(path, index=False)
    assert "пропусков" in check_quality.fn(str(path), cfg)[0]
    raw_df.head(100).to_csv(path, index=False)
    assert "строк" in check_quality.fn(str(path), cfg)[0]
    raw_df.to_csv(path, index=False)
    assert check_quality.fn(str(path), cfg) == []
