"""Стадия train: train/val -> models/model.joblib и reports/train_metrics.json.

Запуск:
    python -m src.train               # с логированием в MLflow
    python -m src.train --no-mlflow   # так запускают dvc repro и CI
"""

from __future__ import annotations

import argparse
import platform
import subprocess
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import (
    PARAMS_PATH,
    TARGET,
    feature_columns,
    load_params,
    resolve,
    save_json,
    tracking_uri,
)
from src.features import build_preprocessor
from src.logging_setup import setup_logging

log = setup_logging()

MODELS = {
    "logreg": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}


@dataclass
class TrainResult:
    pipe: Pipeline
    metrics: dict[str, float]
    y_val: pd.Series
    proba: np.ndarray
    input_example: pd.DataFrame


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


def data_md5(path: str = "data/raw/churn.csv") -> str:
    """Хеш сырых данных из dvc.lock: git sha не меняется, если данные подменили без коммита."""
    try:
        with open(resolve("dvc.lock"), encoding="utf-8") as f:
            lock = yaml.safe_load(f)
        for out in lock["stages"]["generate"]["outs"]:
            if out["path"] == path:
                return out["md5"]
    except (OSError, KeyError):
        pass
    return "unknown"


def compute_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, proba >= threshold)),
    }


def fit(params: dict[str, Any]) -> TrainResult:
    """Обучение и метрики на валидации. На диск ничего не пишет."""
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
    return TrainResult(pipe, metrics, val_df[TARGET], proba, train_df[cols].head(5))


def log_figures(result: TrainResult, threshold: float) -> None:
    import matplotlib

    matplotlib.use("Agg")  # без этого упадёт в среде без дисплея
    import matplotlib.pyplot as plt
    import mlflow
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(result.y_val, result.proba, ax=ax)
    mlflow.log_figure(fig, "roc_curve.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(result.y_val, result.proba >= threshold, ax=ax)
    ax.set_title(f"threshold = {threshold}")
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)


def log_to_mlflow(params: dict[str, Any], result: TrainResult) -> None:
    # Импорт внутри функции: обучение работает и там, где MLflow не установлен.
    import mlflow
    import mlflow.sklearn

    cfg = params["mlflow"]
    mlflow.set_tracking_uri(tracking_uri(params))
    mlflow.set_experiment(cfg["experiment_name"])

    name = params["train"]["model"]
    threshold = params["evaluate"]["threshold"]
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"model": name, "seed": params["seed"], "threshold": threshold})
        mlflow.log_params({f"{name}.{k}": v for k, v in params["train"][name].items()})
        mlflow.log_metrics(result.metrics)
        mlflow.set_tag("git_sha", git_sha())
        mlflow.set_tag("data_md5", data_md5())
        mlflow.log_artifact(str(PARAMS_PATH))
        log_figures(result, threshold)
        mlflow.sklearn.log_model(
            result.pipe,
            artifact_path="model",
            input_example=result.input_example,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучить модель")
    parser.add_argument("--no-mlflow", action="store_true", help="обучить без логирования в MLflow")
    args = parser.parse_args()

    params = load_params()
    result = fit(params)

    resolve("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(result.pipe, resolve("models/model.joblib"))
    save_json(result.metrics, "reports/train_metrics.json")
    meta = {
        "model": params["train"]["model"],
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "features": feature_columns(params),
        "metrics": result.metrics,
    }
    save_json(meta, "models/model_meta.json")
    log.info("%s: %s", meta["model"], {k: round(v, 4) for k, v in result.metrics.items()})

    if params["mlflow"]["enabled"] and not args.no_mlflow:
        log_to_mlflow(params, result)


if __name__ == "__main__":
    main()
