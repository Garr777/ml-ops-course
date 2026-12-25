"""Построение препроцессора признаков.

Препроцессор едет в одном Pipeline с моделью: сервис получает ровно ту же
обработку, что была при обучении, и training/serving skew невозможен.
"""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(params: dict[str, Any]) -> ColumnTransformer:
    """ColumnTransformer по спискам колонок из params["features"]."""
    f = params["features"]
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            # ignore: новый тариф в проде даёт предсказание, а не 500-ю ошибку.
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, f["numeric"]),
            ("categorical", categorical, f["categorical"]),
            ("binary", "passthrough", f["binary"]),
        ]
    )
