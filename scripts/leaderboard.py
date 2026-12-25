"""Собрать reports/LEADERBOARD.md из MLflow: топ-5 прогонов по ROC-AUC на валидации."""

from __future__ import annotations

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import load_params, resolve, tracking_uri
from src.logging_setup import setup_logging

log = setup_logging()
TOP = 5
MISSING = "—"
SERVICE_PARAMS = {"model", "seed", "threshold"}


def champion(cfg: dict):
    """Версия модели под алиасом @champion или None, если реестр пуст."""
    try:
        return MlflowClient().get_model_version_by_alias(cfg["registered_model_name"], "champion")
    except MlflowException:
        return None


def cell(row: pd.Series, column: str) -> str:
    """Дыра в отчёте должна быть видна: прогон без git_sha невоспроизводим."""
    value = row.get(column)
    return MISSING if value is None or pd.isna(value) or value == "unknown" else str(value)


def hyperparams(row: pd.Series) -> str:
    parts = []
    for column in sorted(c for c in row.index if c.startswith("params.")):
        name = column.removeprefix("params.")
        if name not in SERVICE_PARAMS and cell(row, column) != MISSING:
            parts.append(f"{name.split('.')[-1]}={row[column]}")
    return ", ".join(parts) or MISSING


def main() -> None:
    params = load_params()
    cfg = params["mlflow"]
    mlflow.set_tracking_uri(tracking_uri(params))
    runs = mlflow.search_runs(
        experiment_names=[cfg["experiment_name"]],
        order_by=["metrics.roc_auc DESC"],
    )
    if runs.empty:
        raise SystemExit("в MLflow нет прогонов: запустите make experiments")

    current = champion(cfg)
    champ_id = current.run_id if current else None
    top = runs.head(TOP)
    # Чемпион обязан быть в отчёте, даже если по метрике он не в топ-5.
    if champ_id and champ_id not in set(top.run_id):
        top = pd.concat([top, runs[runs.run_id == champ_id]])

    lines = [
        "# Таблица лидеров",
        "",
        f"Собрано `make leaderboard` из MLflow, эксперимент `{cfg['experiment_name']}`, "
        f"прогонов всего: {len(runs)}.",
        "Метрики — на валидации. 🏆 — модель, которая сейчас в реестре под алиасом `@champion`.",
        "",
        "| | Модель | Параметры | ROC-AUC | PR-AUC | git_sha | Дата | run_id |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in top.iterrows():
        mark = f"🏆 v{current.version}" if row.run_id == champ_id else ""
        lines.append(
            f"| {mark} | {cell(row, 'params.model')} | {hyperparams(row)} "
            f"| {row['metrics.roc_auc']:.4f} | {row['metrics.pr_auc']:.4f} "
            f"| {cell(row, 'tags.git_sha')} | {row.start_time:%Y-%m-%d %H:%M} | `{row.run_id[:8]}` |"
        )
    if not champ_id:
        lines += ["", "Чемпион не назначен: в реестре нет алиаса `@champion`."]
    resolve("reports/LEADERBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("reports/LEADERBOARD.md: %d строк, всего прогонов %d", len(top), len(runs))


if __name__ == "__main__":
    main()
