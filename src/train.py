"""Стадия train: train/val -> models/model.joblib и reports/train_metrics.json.

Запуск: python -m src.train
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import TARGET, feature_columns, load_params, resolve
from src.features import build_preprocessor
from src.logging_setup import setup_logging

log = setup_logging()

MODELS = {
    "logreg": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}


def build_model(params: dict[str, Any]):
    """Модель по имени из params["train"]["model"] с гиперпараметрами из одноимённой секции."""
    name = params["train"]["model"]
    if name not in MODELS:
        raise ValueError(f"неизвестная модель {name!r}, доступны: {sorted(MODELS)}")
    return MODELS[name](random_state=params["seed"], **params["train"].get(name, {}))


def build_pipeline(params: dict[str, Any]) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(params)),
            ("model", build_model(params)),
        ]
    )


def compute_metrics(y_true, proba) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, proba >= 0.5)),
    }


def main() -> None:
    params = load_params()
    processed = resolve(params["data"]["processed_dir"])
    train_df = pd.read_csv(processed / "train.csv")
    val_df = pd.read_csv(processed / "val.csv")
    cols = feature_columns(params)

    pipe = build_pipeline(params)
    pipe.fit(train_df[cols], train_df[TARGET])
    metrics = compute_metrics(val_df[TARGET], pipe.predict_proba(val_df[cols])[:, 1])

    for folder in ("models", "reports"):
        resolve(folder).mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, resolve("models/model.joblib"))
    with open(resolve("reports/train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    log.info("%s: %s", params["train"]["model"], {k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
