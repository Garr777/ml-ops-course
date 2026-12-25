"""Прогнать сетку из experiments/grid.yaml с логированием в MLflow.

Файлы models/ и reports/ не трогает: они принадлежат пайплайну DVC.
"""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor

import yaml

from src.config import load_params, resolve
from src.train import fit, log, log_to_mlflow


def run(task: tuple[str, dict]) -> str:
    name, cfg = task
    params = copy.deepcopy(load_params())
    params["train"]["model"] = name
    params["train"][name] = cfg
    result = fit(params)
    log_to_mlflow(params, result)
    return f"{name} {cfg}: ROC-AUC {result.metrics['roc_auc']:.4f}"


def main() -> None:
    grid = yaml.safe_load(resolve("experiments/grid.yaml").read_text(encoding="utf-8"))
    tasks = [(name, cfg) for name, configs in grid.items() for cfg in configs]
    # Первый прогон — отдельно: он создаёт эксперимент, иначе процессы создадут его наперегонки.
    log.info(run(tasks[0]))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for line in pool.map(run, tasks[1:]):
            log.info(line)


if __name__ == "__main__":
    main()
