"""Стадия prepare: сырой CSV -> train/val/test.

Два запуска подряд дают одинаковые файлы: сплит зафиксирован сидом из params.yaml.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import TARGET, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Заполняет пропуски total_charges оценкой «тариф x стаж».

    dropna() выбросил бы целый сегмент клиентов, которых модель потом встретит в проде.
    Вход не изменяется — возвращается копия.
    """
    df = df.copy()
    estimate = (df["monthly_charges"] * df["tenure_months"]).round(2)
    df["total_charges"] = df["total_charges"].fillna(estimate)
    return df


def split(df: pd.DataFrame, params: dict) -> dict[str, pd.DataFrame]:
    """Сначала отделяем тест, затем валидацию от остатка."""
    d, seed = params["data"], params["seed"]
    train_val, test = train_test_split(
        df, test_size=d["test_size"], random_state=seed, stratify=df[TARGET]
    )
    # val_size задан в долях от всего датасета, а отделяем от остатка — пересчитываем.
    val_ratio = d["val_size"] / (1.0 - d["test_size"])
    train, val = train_test_split(
        train_val, test_size=val_ratio, random_state=seed, stratify=train_val[TARGET]
    )
    return {"train": train, "val": val, "test": test}


def main() -> None:
    params = load_params()
    d = params["data"]
    df = clean(pd.read_csv(resolve(d["raw_path"])))

    out_dir = resolve(d["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in split(df, params).items():
        part.to_csv(out_dir / f"{name}.csv", index=False)
        log.info("%-5s: %6d строк, доля оттока %.4f", name, len(part), part[TARGET].mean())


if __name__ == "__main__":
    main()
