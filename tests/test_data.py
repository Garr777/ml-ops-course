from __future__ import annotations

import pandas as pd
import pytest

from src.config import TARGET, feature_columns
from src.data.generate import generate
from src.data.prepare import clean, split
from src.data.validate import run_checks


def test_schema_is_complete(raw_df, params):
    missing = set(feature_columns(params) + [TARGET]) - set(raw_df.columns)
    assert not missing, f"в датасете нет колонок: {missing}"


def test_target_is_not_degenerate(raw_df):
    rate = raw_df[TARGET].mean()
    assert 0.05 < rate < 0.60, f"подозрительный churn rate: {rate:.3f}"


def test_generation_is_reproducible():
    pd.testing.assert_frame_equal(generate(n=500, seed=123), generate(n=500, seed=123))


@pytest.mark.parametrize(
    ("column", "low", "high"),
    [("tenure_months", 1, 72), ("monthly_charges", 15, 180), ("num_support_calls", 0, 100)],
)
def test_values_are_in_range(raw_df, column, low, high):
    assert raw_df[column].between(low, high).all()


def test_customers_are_unique(raw_df):
    assert not raw_df["customer_id"].duplicated().any()


def test_clean_fills_gaps_without_dropping_rows(raw_df):
    assert raw_df["total_charges"].isna().any()
    cleaned = clean(raw_df)
    assert len(cleaned) == len(raw_df)
    assert not cleaned.isna().any().any()

    gap = raw_df["total_charges"].isna()
    expected = (raw_df["monthly_charges"] * raw_df["tenure_months"])[gap].round(2)
    pd.testing.assert_series_equal(cleaned.loc[gap, "total_charges"], expected, check_names=False)


def test_clean_keeps_everything_else_untouched(raw_df):
    other = raw_df.columns.drop("total_charges")
    pd.testing.assert_frame_equal(clean(raw_df)[other], raw_df[other])


def test_split_is_deterministic_and_stratified(raw_df, params):
    df = clean(raw_df)
    first, second = split(df, params), split(df, params)
    for name, part in first.items():
        pd.testing.assert_frame_equal(part, second[name])
        assert part[TARGET].mean() == pytest.approx(df[TARGET].mean(), abs=0.005)


def test_split_parts_do_not_overlap(raw_df, params):
    parts = split(clean(raw_df), params)
    ids = pd.concat([p["customer_id"] for p in parts.values()])
    assert len(ids) == len(raw_df)
    assert ids.is_unique


def test_validation_catches_broken_data(raw_df, params):
    cfg = {**params["validate"], "min_rows": 100}
    good = clean(raw_df)
    assert all(run_checks(good, cfg).values())

    duplicated = pd.concat([good, good.head(1)])
    assert not run_checks(duplicated, cfg)["нет дублей по клиенту"]
    assert not run_checks(good.assign(churn=0), cfg)["доля оттока осмысленна"]
    assert not run_checks(good.assign(tenure_months=-1), cfg)["стаж в допустимом диапазоне"]
