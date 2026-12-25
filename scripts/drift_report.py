from __future__ import annotations

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET, feature_columns, load_params, resolve
from src.data.generate import generate
from src.data.prepare import clean
from src.monitoring.drift import build_report, summarize
from src.segments import segment_keys, segment_metrics

ROWS = 5000


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def main() -> None:
    params = load_params()
    cfg = params["evaluate"]
    cols = feature_columns(params)
    processed = resolve(params["data"]["processed_dir"])
    train, val, test = (pd.read_csv(processed / f"{n}.csv") for n in ("train", "val", "test"))
    model = joblib.load(resolve(params["service"]["model_path"]))

    def auc(df: pd.DataFrame) -> float:
        return roc_auc_score(df[TARGET], model.predict_proba(df[cols])[:, 1])

    def drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
        return summarize(build_report(reference, current, cols, params["monitoring"]["drift_share"]))

    rows = []
    slices = [("train против val", val)]
    for share, seed in ((0.0, 1), (0.25, 2), (0.5, 3), (1.0, 4)):
        moved = int(ROWS * share)
        parts = [generate(ROWS - moved, seed)] if moved < ROWS else []
        parts += [generate(moved, seed + 100, drift=True)] if moved else []
        slices.append((f"{share:.0%} дрейфовых строк", clean(pd.concat(parts, ignore_index=True))))
    for name, df in slices:
        d = drift(train, df)
        rows.append(
            [
                name,
                str(len(df)),
                f"{d['share_of_drifted_columns']:.2f}",
                ", ".join(d["drifted_columns"]) or "—",
                "да" if d["dataset_drift"] else "нет",
                f"{auc(df):.4f}",
            ]
        )
    header = ["Срез", "Строк", "Доля дрейфующих", "Признаки", "Дрейф датасета", "ROC-AUC"]
    print(table(header, rows), "\n")

    fresh = clean(pd.read_csv(resolve("data/raw/fresh.csv")))
    total = auc(test)
    keys_train, keys_fresh = segment_keys(train, cfg), segment_keys(fresh, cfg)
    on_test = segment_metrics(test, model.predict_proba(test[cols])[:, 1], cfg)
    on_fresh = segment_metrics(fresh, model.predict_proba(fresh[cols])[:, 1], cfg)
    fresh_auc = {(r["kind"], r["segment"]): r["roc_auc"] for r in on_fresh}
    rows = []
    for r in on_test:
        kind, name = r["kind"], r["segment"]
        d = drift(train[keys_train[kind] == name], fresh[keys_fresh[kind] == name])
        rows.append(
            [
                f"{kind}: {name}",
                str(r["size"]),
                f"{r['churn_rate']:.1%}",
                f"{r['roc_auc']:.4f}",
                f"{r['roc_auc'] - total:+.4f}",
                f"{fresh_auc[kind, name]:.4f}",
                ", ".join(d["drifted_columns"]) or "—",
            ]
        )
    header = ["Сегмент", "Размер", "Отток", "ROC-AUC", "Отклонение", "ROC-AUC на дрейфовых"]
    print(table([*header, "Дрейфующие признаки"], rows), "\n")
    print(f"общий ROC-AUC: тест {total:.4f}, дрейфовые данные {auc(fresh):.4f}")


if __name__ == "__main__":
    main()
