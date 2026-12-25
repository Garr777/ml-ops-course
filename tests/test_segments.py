from __future__ import annotations

import pytest

from src.config import TARGET
from src.data.prepare import clean
from src.monitoring.drift import build_report, summarize
from src.segments import segment_metrics, weak_segments


def test_gate_catches_one_broken_segment(params, holdout_df):
    df = clean(holdout_df)
    cfg = params["evaluate"]
    proba = df[TARGET].astype(float)
    assert weak_segments(segment_metrics(df, proba, cfg), cfg) == []

    fiber = df["internet_service"] == "fiber"
    proba[fiber] = 1 - proba[fiber]
    weak = {r["segment"] for r in weak_segments(segment_metrics(df, proba, cfg), cfg)}
    assert "fiber" in weak
    assert "dsl" not in weak


@pytest.mark.slow
def test_drift_is_found_only_when_it_exists(params, cols, raw_df, holdout_df):
    from src.data.generate import generate

    share = params["monitoring"]["drift_share"]
    reference = clean(raw_df)
    same = summarize(build_report(reference, clean(holdout_df), cols, share))
    moved = summarize(build_report(reference, clean(generate(2000, 9, drift=True)), cols, share))
    assert not same["dataset_drift"]
    assert same["drifted_columns"] == []
    assert moved["dataset_drift"]
    assert "monthly_charges" in moved["drifted_columns"]
