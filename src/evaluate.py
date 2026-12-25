from __future__ import annotations

import sys

import joblib
import pandas as pd
from sklearn.metrics import roc_curve

from src.config import TARGET, feature_columns, load_params, resolve, save_json
from src.logging_setup import setup_logging
from src.segments import segment_metrics, weak_segments
from src.train import compute_metrics

log = setup_logging()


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
    segments = segment_metrics(test_df, proba, cfg)
    weak = weak_segments(segments, cfg)
    passed = metrics["roc_auc"] >= gate and not weak
    save_json({"segments": segments}, "reports/segments.json")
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
    if metrics["roc_auc"] < gate:
        log.error("ROC-AUC %.4f ниже порога %.4f", metrics["roc_auc"], gate)
    for row in weak:
        log.error(
            "сегмент %s=%s (%d строк): ROC-AUC %.4f ниже порога %.4f",
            row["kind"],
            row["segment"],
            row["size"],
            row["roc_auc"],
            cfg["min_roc_auc_segment"],
        )
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
