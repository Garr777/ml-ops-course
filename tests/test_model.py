from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.config import TARGET
from src.data.prepare import clean
from src.train import MODELS, build_model, build_pipeline


def mean_risk(pipe, base: pd.DataFrame, **overrides) -> float:
    return pipe.predict_proba(base.assign(**overrides))[:, 1].mean()


@pytest.fixture(scope="module")
def customers(holdout_df, cols):
    return clean(holdout_df)[cols]


def test_more_support_calls_increase_churn_risk(trained_pipeline, customers):
    calm = mean_risk(trained_pipeline, customers, num_support_calls=0)
    angry = mean_risk(trained_pipeline, customers, num_support_calls=8)
    assert angry > calm


def test_long_contract_reduces_churn_risk(trained_pipeline, customers):
    monthly = mean_risk(trained_pipeline, customers, contract_type="month-to-month")
    two_year = mean_risk(trained_pipeline, customers, contract_type="two_year")
    assert two_year < monthly


def test_tech_support_reduces_churn_risk(trained_pipeline, customers):
    """Ловит перепутанные местами бинарные признаки: они идут passthrough, без имён и проверок."""
    without = mean_risk(trained_pipeline, customers, has_tech_support=0)
    with_support = mean_risk(trained_pipeline, customers, has_tech_support=1)
    assert with_support < without


def test_probabilities_are_valid(trained_pipeline, customers):
    proba = trained_pipeline.predict_proba(customers)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
    assert proba.std() > 0.01, "модель выдаёт почти константу"


def test_quality_on_unseen_customers(trained_pipeline, holdout_df, customers):
    auc = roc_auc_score(holdout_df[TARGET], trained_pipeline.predict_proba(customers)[:, 1])
    assert auc > 0.70, f"ROC-AUC {auc:.3f}"


def test_retraining_gives_same_predictions(trained_pipeline, params, raw_df, cols, customers):
    df = clean(raw_df)
    again = build_pipeline(params).fit(df[cols], df[TARGET])
    np.testing.assert_array_equal(trained_pipeline.predict_proba(customers), again.predict_proba(customers))


def test_prediction_is_row_independent(trained_pipeline, customers):
    alone = trained_pipeline.predict_proba(customers.head(1))[0, 1]
    in_batch = trained_pipeline.predict_proba(customers.head(50))[0, 1]
    assert abs(alone - in_batch) < 1e-9


def test_duplicate_row_does_not_change_prediction(trained_pipeline, customers):
    row = customers.head(1)
    proba = trained_pipeline.predict_proba(pd.concat([row, row], ignore_index=True))[:, 1]
    assert abs(proba[0] - proba[1]) < 1e-12


def test_extra_column_does_not_change_prediction(trained_pipeline, customers):
    extended = customers.assign(favourite_color="green", churn=1)
    np.testing.assert_array_equal(
        trained_pipeline.predict_proba(customers), trained_pipeline.predict_proba(extended)
    )


def test_batch_inference_is_fast_enough(trained_pipeline, customers):
    batch = customers.sample(1000, replace=True, random_state=0)
    start = time.perf_counter()
    trained_pipeline.predict_proba(batch)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"инференс 1000 строк занял {elapsed:.2f} с"


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_model_from_config_learns(name, params, raw_df, holdout_df, cols, customers):
    cfg = copy.deepcopy(params)
    cfg["train"]["model"] = name
    df = clean(raw_df)
    pipe = build_pipeline(cfg).fit(df[cols], df[TARGET])
    assert roc_auc_score(holdout_df[TARGET], pipe.predict_proba(customers)[:, 1]) > 0.70


def test_unknown_model_name_is_rejected(params):
    cfg = copy.deepcopy(params)
    cfg["train"]["model"] = "xgboost"
    with pytest.raises(ValueError, match="xgboost"):
        build_model(cfg)
