"""Стадия validate: заслон между подготовкой данных и обучением.

Код возврата 1, если нарушено хоть одно правило, — тогда DVC не запустит train.
"""

from __future__ import annotations

import sys

import pandas as pd

from src.config import TARGET, load_params, resolve, save_json
from src.logging_setup import setup_logging

log = setup_logging()

CHECKS = {
    "строк не меньше минимума": lambda df, p: len(df) >= p["min_rows"],
    "доля пропусков в норме": lambda df, p: df.isna().mean().max() <= p["max_missing_share"],
    "доля оттока осмысленна": lambda df, p: p["target_rate"][0] < df[TARGET].mean() < p["target_rate"][1],
    "нет дублей по клиенту": lambda df, p: not df["customer_id"].duplicated().any(),
    "стаж в допустимом диапазоне": lambda df, p: df["tenure_months"].between(*p["tenure_range"]).all(),
}


def run_checks(df: pd.DataFrame, cfg: dict) -> dict[str, bool]:
    return {name: bool(check(df, cfg)) for name, check in CHECKS.items()}


def main() -> None:
    params = load_params()
    df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "train.csv")
    results = run_checks(df, params["validate"])
    for name, ok in results.items():
        (log.info if ok else log.error)("%s: %s", "OK  " if ok else "FAIL", name)

    failed = [name for name, ok in results.items() if not ok]
    save_json(
        {
            "passed": [name for name, ok in results.items() if ok],
            "failed": failed,
            "n_failed": len(failed),
        },
        "reports/validation.json",
    )
    if failed:
        log.error("данные не прошли проверку, обучение запускать нельзя")
        sys.exit(1)


if __name__ == "__main__":
    main()
