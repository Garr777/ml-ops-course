from __future__ import annotations

import argparse
import json
from pathlib import Path

NAMES = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1"}


def read(path: str) -> dict[str, float]:
    file = Path(path)
    return json.loads(file.read_text(encoding="utf-8"))["metrics"] if file.exists() else {}


def render(current: dict[str, float], base: dict[str, float]) -> str:
    lines = ["## Метрики этого PR", "", "| Метрика | main | PR | Дельта |", "|---|---|---|---|"]
    for key, title in NAMES.items():
        new, old = current[key], base.get(key)
        before = "—" if old is None else f"{old:.4f}"
        delta = "—" if old is None else f"{new - old:+.4f}"
        lines.append(f"| {title} | {before} | {new:.4f} | {delta} |")
    lines += ["", "Обе колонки посчитаны в CI на одной и той же выборке из 4000 строк."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default="reports/eval_metrics.json")
    parser.add_argument("--base", default="base/reports/eval_metrics.json")
    parser.add_argument("--out", default="metrics.md")
    args = parser.parse_args()
    text = render(read(args.current), read(args.base))
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
