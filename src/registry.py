from __future__ import annotations

import warnings

import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import roc_auc_score

from src.config import TARGET
from src.logging_setup import setup_logging

log = setup_logging()
warnings.filterwarnings("ignore", category=FutureWarning, module="mlflow|src")


def alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def version_auc(name: str, version: str, data: pd.DataFrame, cols: list[str]) -> float:
    model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    return float(roc_auc_score(data[TARGET], model.predict_proba(data[cols])[:, 1]))


def set_champion(client: MlflowClient, name: str, version: str) -> None:
    client.transition_model_version_stage(name, version, "Production", archive_existing_versions=True)
    client.set_registered_model_alias(name, "champion", version)
    log.info("%s: @champion и Production -> версия %s", name, version)


def set_challenger(client: MlflowClient, name: str, version: str) -> None:
    client.transition_model_version_stage(name, version, "Staging")
    client.set_registered_model_alias(name, "challenger", version)
    log.info("%s: @challenger и Staging -> версия %s", name, version)
