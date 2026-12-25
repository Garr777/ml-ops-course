from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

from src.config import TARGET, feature_columns, load_params, resolve, save_json
from src.data.prepare import clean
from src.logging_setup import setup_logging

log = setup_logging()
warnings.filterwarnings("ignore")


def build_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], drift_share: float):
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.pipeline.column_mapping import ColumnMapping
    from evidently.report import Report

    presets = [DataDriftPreset(drift_share=drift_share)]
    keep = [c for c in columns if c in reference.columns and c in current.columns]
    mapping = ColumnMapping(target=None)
    if TARGET in reference.columns and TARGET in current.columns:
        presets.append(TargetDriftPreset())
        keep.append(TARGET)
        mapping = ColumnMapping(target=TARGET, task="classification")

    report = Report(metrics=presets)
    report.run(reference_data=reference[keep], current_data=current[keep], column_mapping=mapping)
    return report


def summarize(report) -> dict:
    metrics = [m["result"] for m in report.as_dict()["metrics"]]
    results = metrics[0]
    columns = next(m["drift_by_columns"] for m in metrics if "drift_by_columns" in m)
    return {
        "dataset_drift": bool(results["dataset_drift"]),
        "share_of_drifted_columns": float(results["share_of_drifted_columns"]),
        "n_drifted_columns": int(results["number_of_drifted_columns"]),
        "drifted_columns": sorted(n for n, i in columns.items() if i["drift_detected"]),
        "columns": {
            name: {
                "test": info["stattest_name"],
                "score": round(float(info["drift_score"]), 4),
                "drift": bool(info["drift_detected"]),
            }
            for name, info in sorted(columns.items())
        },
    }


def main() -> None:
    params = load_params()
    parser = argparse.ArgumentParser(description="Сравнить свежие данные с обучающими")
    parser.add_argument("--current", required=True)
    parser.add_argument("--reference", default=f"{params['data']['processed_dir']}/train.csv")
    parser.add_argument("--out", default="reports/drift")
    args = parser.parse_args()

    reference = pd.read_csv(resolve(args.reference))
    current = clean(pd.read_csv(resolve(args.current)))
    report = build_report(reference, current, feature_columns(params), params["monitoring"]["drift_share"])
    summary = {"rows": len(current), **summarize(report)}

    html = resolve(f"{args.out}.html")
    html.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(html))
    save_json(summary, f"{args.out}.json")
    log.info(
        "%s: дрейф датасета %s, признаки (%d): %s",
        Path(args.current).name,
        "обнаружен" if summary["dataset_drift"] else "не обнаружен",
        summary["n_drifted_columns"],
        json.dumps(summary["drifted_columns"]),
    )


if __name__ == "__main__":
    main()
