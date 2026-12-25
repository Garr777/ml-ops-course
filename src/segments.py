from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET


def segment_keys(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.Series]:
    edges = cfg["tenure_edges"]
    labels = [f"{low + 1}–{high} мес." for low, high in zip(edges[:-1], edges[1:], strict=True)]
    return {
        "contract_type": df["contract_type"],
        "internet_service": df["internet_service"],
        "стаж": pd.cut(df["tenure_months"], edges, labels=labels, include_lowest=True).astype(str),
    }


def segment_metrics(df: pd.DataFrame, proba, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    scores = pd.Series(proba, index=df.index)
    rows = []
    for kind, keys in segment_keys(df, cfg).items():
        for name, group in df.groupby(keys):
            if group[TARGET].nunique() < 2:
                continue
            rows.append(
                {
                    "kind": kind,
                    "segment": str(name),
                    "size": len(group),
                    "churn_rate": float(group[TARGET].mean()),
                    "roc_auc": float(roc_auc_score(group[TARGET], scores[group.index])),
                }
            )
    return rows


def weak_segments(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        r for r in rows if r["size"] > cfg["min_segment_size"] and r["roc_auc"] < cfg["min_roc_auc_segment"]
    ]
