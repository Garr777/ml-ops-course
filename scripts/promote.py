from __future__ import annotations

import argparse
import sys
import warnings

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import roc_auc_score

from src.config import TARGET, feature_columns, load_params, resolve, tracking_uri
from src.logging_setup import setup_logging

log = setup_logging()
warnings.filterwarnings("ignore", category=FutureWarning)


def champion_version(client: MlflowClient, name: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, "champion").version)
    except MlflowException:
        return None


def test_auc(name: str, version: str, test: pd.DataFrame, cols: list[str]) -> float:
    model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    return float(roc_auc_score(test[TARGET], model.predict_proba(test[cols])[:, 1]))


def assign(client: MlflowClient, name: str, version: str) -> None:
    client.transition_model_version_stage(name, version, "Production", archive_existing_versions=True)
    client.set_registered_model_alias(name, "champion", version)
    log.info("%s: @champion и Production -> версия %s", name, version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнить кандидата с чемпионом и промоутнуть")
    parser.add_argument("--version", help="версия-кандидат, по умолчанию последняя")
    parser.add_argument("--rollback", metavar="VERSION", help="вернуть версию без сравнения")
    parser.add_argument("--min-gain", type=float, help="минимальный прирост ROC-AUC")
    args = parser.parse_args()

    params = load_params()
    name = params["mlflow"]["registered_model_name"]
    mlflow.set_tracking_uri(tracking_uri(params))
    client = MlflowClient()

    if args.rollback:
        assign(client, name, args.rollback)
        return

    versions = [int(v.version) for v in client.search_model_versions(f"name='{name}'")]
    if not versions:
        sys.exit(f"в реестре нет модели {name}: запустите make train")
    candidate = args.version or str(max(versions))
    current = champion_version(client, name)
    if candidate == current:
        log.info("версия %s уже чемпион", candidate)
        return

    cols = feature_columns(params)
    test = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    new_auc = test_auc(name, candidate, test, cols)
    if current is None:
        log.info("чемпиона нет, кандидат v%s: ROC-AUC %.4f", candidate, new_auc)
        gate = params["evaluate"]["min_roc_auc"]
        if new_auc < gate:
            sys.exit(f"кандидат ниже порога качества {gate}")
        assign(client, name, candidate)
        return

    min_gain = params["promotion"]["min_gain"] if args.min_gain is None else args.min_gain
    old_auc = test_auc(name, current, test, cols)
    gain = new_auc - old_auc
    log.info("v%s: %.4f, чемпион v%s: %.4f, прирост %+.4f", candidate, new_auc, current, old_auc, gain)
    if gain < min_gain:
        log.warning("прирост меньше %.4f — чемпион остаётся", min_gain)
        sys.exit(1)
    assign(client, name, candidate)


if __name__ == "__main__":
    main()
