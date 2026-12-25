from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import mlflow
import pandas as pd
from mlflow import MlflowClient
from prefect import flow, get_run_logger, task
from prometheus_client.parser import text_string_to_metric_families

from src.config import TARGET, feature_columns, load_params, resolve, save_json, tracking_uri
from src.data.generate import generate
from src.data.prepare import clean
from src.registry import alias_version, set_challenger, set_champion, version_auc
from src.train import TrainResult, build_pipeline, compute_metrics, log_to_mlflow

FRESH = "data/raw/fresh.csv"


def run_module(*args: str) -> None:
    subprocess.run([sys.executable, "-m", *args], check=True, cwd=resolve("."))


@task(retries=2, retry_delay_seconds=30)
def collect_fresh_data(out: str = FRESH) -> str:
    run_module("src.data.generate", "--drift", "--out", out, "--n", "5000")
    return out


@task
def check_quality(current_csv: str, cfg: dict[str, Any]) -> list[str]:
    df = pd.read_csv(resolve(current_csv))
    problems = []
    if len(df) < cfg["min_rows"]:
        problems.append(f"строк {len(df)} < {cfg['min_rows']}")
    missing = float(df.isna().mean().max())
    if missing > cfg["max_missing_share"]:
        problems.append(f"доля пропусков {missing:.3f} > {cfg['max_missing_share']}")
    return problems


@task
def check_drift(current_csv: str) -> dict[str, Any]:
    run_module("src.monitoring.drift", "--current", current_csv)
    return json.loads(resolve("reports/drift.json").read_text(encoding="utf-8"))


@task
def retrain(current_csv: str, params: dict[str, Any]) -> tuple[str, pd.DataFrame]:
    subprocess.run([sys.executable, "-m", "dvc", "repro"], check=True, cwd=resolve("."))
    cols = feature_columns(params)
    base = pd.read_csv(resolve(params["data"]["processed_dir"]) / "train.csv")
    fresh = clean(pd.read_csv(resolve(current_csv)))
    holdout = fresh.sample(frac=params["retrain"]["holdout_share"], random_state=params["seed"])
    train = pd.concat([base, fresh.drop(holdout.index)], ignore_index=True)

    pipe = build_pipeline(params).fit(train[cols], train[TARGET])
    proba = pipe.predict_proba(holdout[cols])[:, 1]
    metrics = compute_metrics(holdout[TARGET], proba, params["evaluate"]["threshold"])
    result = TrainResult(pipe, metrics, holdout[TARGET], proba, train[cols].head(5))
    version = log_to_mlflow(params, result, register=True, tags={"source": "retrain-flow"})
    return version, holdout


@task
def compare(candidate: str, holdout: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    name, cols = params["mlflow"]["registered_model_name"], feature_columns(params)
    champion = alias_version(MlflowClient(), name, "champion")
    new = version_auc(name, candidate, holdout, cols)
    old = version_auc(name, champion, holdout, cols) if champion else 0.0
    return {
        "candidate": candidate,
        "champion": champion,
        "new_roc_auc": round(new, 6),
        "old_roc_auc": round(old, 6),
        "gain": round(new - old, 6),
    }


def reload_service(url: str, canary_share: float) -> dict[str, Any]:
    response = httpx.post(f"{url}/reload", json={"canary_share": canary_share}, timeout=60)
    response.raise_for_status()
    return response.json()["details"]


def read_counters(url: str) -> dict[tuple, float]:
    text = httpx.get(f"{url}/metrics", timeout=10).text
    return {
        (s.name, s.labels["variant"], s.labels.get("status") or s.labels.get("le")): s.value
        for family in text_string_to_metric_families(text)
        for s in family.samples
        if s.labels.get("endpoint") == "predict" and not s.name.endswith("_created")
    }


def variant_stats(before: dict, after: dict, variant: str) -> dict[str, float]:
    delta = {k: v - before.get(k, 0) for k, v in after.items() if k[1] == variant}
    requests = {k[2]: v for k, v in delta.items() if k[0] == "prediction_requests_total"}
    total = sum(requests.values())
    buckets = sorted(
        (float(k[2]), v) for k, v in delta.items() if k[0] == "prediction_latency_seconds_bucket"
    )
    p95 = next((le for le, count in buckets if total and count >= 0.95 * total), float("inf"))
    return {
        "requests": total,
        "error_share": requests.get("error", 0) / total if total else 0.0,
        "p95": p95,
    }


def canary_problems(champion: dict, canary: dict, cfg: dict[str, Any]) -> list[str]:
    problems = []
    if canary["requests"] < cfg["min_canary_requests"]:
        problems.append(f"мало запросов на канарейке: {canary['requests']:.0f}")
    if canary["error_share"] > champion["error_share"] + cfg["max_error_share_gain"]:
        problems.append(f"доля ошибок {canary['error_share']:.3f}")
    if canary["p95"] > max(champion["p95"] * cfg["max_p95_ratio"], cfg["max_p95_seconds"]):
        problems.append(f"p95 {canary['p95']} с")
    return problems


def send_traffic(url: str, seconds: float, seed: int) -> None:
    customers = clean(generate(n=5000, seed=seed, drift=True)).drop(columns=[TARGET])
    deadline = time.time() + seconds
    with httpx.Client(base_url=url, timeout=10) as client:
        for record in customers.to_dict("records"):
            if time.time() > deadline:
                break
            client.post("/predict", json=record)


@task
def canary(version: str, url: str, params: dict[str, Any]) -> list[str]:
    log, cfg = get_run_logger(), params["retrain"]
    set_challenger(MlflowClient(), params["mlflow"]["registered_model_name"], version)
    try:
        details = reload_service(url, cfg["canary_share"])
        if details["challenger"] is None:
            return ["сервис не загрузил канарейку"]
        before = read_counters(url)
        send_traffic(url, cfg["canary_seconds"], params["seed"])
        after = read_counters(url)
    except httpx.HTTPError as exc:
        return [f"сервис недоступен: {exc}"]
    champion, candidate = (variant_stats(before, after, v) for v in ("champion", "canary"))
    log.info("чемпион %s, канарейка %s", champion, candidate)
    return canary_problems(champion, candidate, cfg)


@task
def finish(version: str, promoted: bool, url: str, params: dict[str, Any]) -> None:
    client, name = MlflowClient(), params["mlflow"]["registered_model_name"]
    if promoted:
        set_champion(client, name, version)
        client.delete_registered_model_alias(name, "challenger")
    try:
        reload_service(url, 0.0)
    except httpx.HTTPError as exc:
        get_run_logger().warning("сервис не ответил на /reload: %s", exc)


def record(outcome: str, **details: Any) -> str:
    row = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "outcome": outcome, **details}
    with open(resolve("reports/retrain_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return outcome


@flow(name="churn-retrain")
def retrain_flow(
    service_url: str = "http://localhost:8000",
    min_gain: float | None = None,
    current: str | None = None,
) -> str:
    log, params = get_run_logger(), load_params()
    min_gain = params["promotion"]["min_gain"] if min_gain is None else min_gain
    mlflow.set_tracking_uri(tracking_uri(params))

    fresh = current or collect_fresh_data()
    problems = check_quality(fresh, params["retrain"])
    if problems:
        log.error("данные похожи на сбой выгрузки: %s — не переобучаем", problems)
        return record("skipped", reason=problems)

    drift = check_drift(fresh)
    drifted = drift["drifted_columns"]
    if not drift["dataset_drift"]:
        log.info("дрейфа нет — переобучение не требуется")
        return record("skipped", reason=["нет дрейфа"], drifted_columns=drifted)
    log.info("дрейф в %s признаках: %s", drift["n_drifted_columns"], drifted)

    version, holdout = retrain(fresh, params)
    result = compare(version, holdout, params)
    details = {**result, "min_gain": min_gain, "drifted_columns": drifted}
    if result["gain"] < min_gain:
        log.warning(
            "новая модель не лучше (прирост %.4f < %.4f) — прод не трогаем",
            result["gain"],
            min_gain,
        )
        return record("rejected", reason=["прирост меньше min_gain"], **details)

    problems = canary(version, service_url, params)
    finish(version, not problems, service_url, params)
    if problems:
        log.warning("канарейка не прошла: %s — трафик возвращён чемпиону", problems)
        return record("rejected", reason=problems, **details)

    save_json(result, "reports/production_metrics.json")
    log.info("версия %s промоутнута, прирост ROC-AUC %.4f", version, result["gain"])
    return record("promoted", **details)


def main() -> None:
    parser = argparse.ArgumentParser(description="Переобучение по причине, а не по расписанию")
    parser.add_argument("--current", help="готовый CSV вместо сбора свежих данных")
    parser.add_argument("--min-gain", type=float)
    parser.add_argument("--service-url", default="http://localhost:8000")
    parser.add_argument("--serve", action="store_true", help="проверять дрейф каждую ночь в 3:00")
    args = parser.parse_args()
    options = {
        "service_url": args.service_url,
        "min_gain": args.min_gain,
        "current": args.current,
    }
    if args.serve:
        retrain_flow.serve(name="nightly-retrain", cron="0 3 * * *", parameters=options)
        return
    print("исход:", retrain_flow(**options))


if __name__ == "__main__":
    main()
