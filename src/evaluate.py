"""Стадия evaluate: метрики на отложенном тесте и порог качества.

Завершается с кодом 1, если ROC-AUC ниже evaluate.min_roc_auc: деградация
модели — такой же повод остановить CI, как упавший тест.
"""

from __future__ import annotations

import sys

import joblib
import pandas as pd
from sklearn.metrics import roc_curve

from src.config import TARGET, feature_columns, load_params, resolve, save_json
from src.logging_setup import setup_logging
from src.train import compute_metrics

log = setup_logging()


# 200 точек хватает для графика и не раздувает JSON в Git.
ROC_POINTS = 200


def roc_points(y_true, proba) -> list[dict[str, float]]:
    fpr, tpr, _ = roc_curve(y_true, proba)
    step = max(1, len(fpr) // ROC_POINTS)
    return [{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr[::step], tpr[::step], strict=True)]


def main() -> None:
    params = load_params()
    cfg = params["evaluate"]
    test_df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    pipe = joblib.load(resolve("models/model.joblib"))

    proba = pipe.predict_proba(test_df[feature_columns(params)])[:, 1]
    metrics = compute_metrics(test_df[TARGET], proba, cfg["threshold"])

    gate = cfg["min_roc_auc"]
    passed = metrics["roc_auc"] >= gate
    save_json(
        {
            "metrics": metrics,
            "threshold": cfg["threshold"],
            "min_roc_auc": gate,
            "passed": passed,
        },
        "reports/eval_metrics.json",
    )
    save_json(roc_points(test_df[TARGET], proba), "reports/roc.json")
    log.info("тест (%d строк): %s", len(test_df), {k: round(v, 4) for k, v in metrics.items()})
    if not passed:
        log.error("ROC-AUC %.4f ниже порога %.4f", metrics["roc_auc"], gate)
        sys.exit(1)


if __name__ == "__main__":
    main()
