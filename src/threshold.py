"""Подбор порога по валидации: печатает порог с максимальным F1 и соседние варианты.

Порог — продуктовое решение, поэтому скрипт не меняет params.yaml сам.
"""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()

CANDIDATES = (0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def best_threshold(y_true, proba) -> float:
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[f1[:-1].argmax()])


def main() -> None:
    params = load_params()
    val = pd.read_csv(resolve(params["data"]["processed_dir"]) / "val.csv")
    pipe = joblib.load(resolve("models/model.joblib"))
    y, proba = val[TARGET], pipe.predict_proba(val[feature_columns(params)])[:, 1]

    best = round(best_threshold(y, proba), 3)
    for t in sorted({*CANDIDATES, best}):
        pred = proba >= t
        log.info(
            "порог %.3f: precision %.3f, recall %.3f, f1 %.3f%s",
            t,
            precision_score(y, pred),
            recall_score(y, pred),
            f1_score(y, pred),
            "  <- лучший F1" if t == best else "",
        )


if __name__ == "__main__":
    main()
