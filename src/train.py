"""Стадия train: train/val -> models/model.joblib и reports/train_metrics.json.

Запуск: python -m src.train
"""

from __future__ import annotations

import platform
import subprocess
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import TARGET, feature_columns, load_params, resolve, save_json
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


def git_sha() -> str:
    """Короткий хеш текущего коммита. В копии без .git обучение падать не должно."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=resolve("."),
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def compute_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, proba >= threshold)),
    }


def main() -> None:
    params = load_params()
    # Страховка: сами модели получают random_state явно.
    np.random.seed(params["seed"])
    processed = resolve(params["data"]["processed_dir"])
    train_df = pd.read_csv(processed / "train.csv")
    val_df = pd.read_csv(processed / "val.csv")
    cols = feature_columns(params)

    pipe = build_pipeline(params)
    pipe.fit(train_df[cols], train_df[TARGET])
    proba = pipe.predict_proba(val_df[cols])[:, 1]
    metrics = compute_metrics(val_df[TARGET], proba, params["evaluate"]["threshold"])

    for folder in ("models", "reports"):
        resolve(folder).mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, resolve("models/model.joblib"))
    save_json(metrics, "reports/train_metrics.json")
    meta = {
        "model": params["train"]["model"],
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "features": cols,
        "metrics": metrics,
    }
    save_json(meta, "models/model_meta.json")
    log.info("%s: %s", params["train"]["model"], {k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
