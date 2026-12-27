from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from typing import Any

import joblib

from src.config import feature_columns, load_params, resolve, tracking_uri
from src.logging_setup import setup_logging

log = setup_logging()

os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")


class SignatureMismatch(RuntimeError):
    pass


def check_features(actual: set[str], params: dict[str, Any]) -> None:
    expected = set(feature_columns(params))
    if actual != expected:
        raise SignatureMismatch(
            "сигнатура модели разошлась с params.yaml: "
            f"лишние в модели {sorted(actual - expected)}, "
            f"недостающие {sorted(expected - actual)}"
        )


class ModelHolder:
    def __init__(self) -> None:
        self.model = None
        self.version = "not-loaded"
        self.info: dict[str, Any] = {}
        self.challenger = None
        self.challenger_version: str | None = None
        self.canary_share = float(os.getenv("CANARY_SHARE", "0"))

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self, canary_share: float | None = None) -> None:
        params = load_params()
        if canary_share is not None:
            self.canary_share = canary_share
        self._load_champion(params)
        self._load_challenger(params)

    def _load_champion(self, params: dict[str, Any]) -> None:
        if params["mlflow"]["enabled"] and self._try_registry(params):
            return
        self._load_local(params)

    def _try_registry(self, params: dict[str, Any]) -> bool:
        try:
            model, version, info = self._from_registry(params, params["service"]["model_alias"])
        except SignatureMismatch:
            raise
        except Exception as exc:
            log.warning("MLflow Registry недоступен (%s), берём локальный файл", exc)
            return False
        self.model, self.version, self.info = model, version, info
        log.info("загружена модель %s", version)
        return True

    def _load_challenger(self, params: dict[str, Any]) -> None:
        self.challenger = self.challenger_version = None
        if self.canary_share <= 0 or self.info.get("source") != "registry":
            return
        alias = params["service"]["challenger_alias"]
        try:
            self.challenger, self.challenger_version, _ = self._from_registry(params, alias)
        except Exception as exc:
            log.warning("канарейка не загружена (%s), весь трафик идёт на чемпиона", exc)
            return
        log.info("канарейка %s получает %.0f%%", self.challenger_version, self.canary_share * 100)

    def pick(self, customer_id: str | None) -> str:
        if self.challenger is None or customer_id is None:
            return "champion"
        bucket = int(hashlib.md5(customer_id.encode()).hexdigest(), 16) % 100
        return "canary" if bucket < self.canary_share * 100 else "champion"

    def variant(self, name: str) -> tuple[Any, str]:
        challenger, version = self.challenger, self.challenger_version
        if name == "canary" and challenger is not None:
            return challenger, version
        return self.model, self.version

    def _from_registry(self, params: dict[str, Any], alias: str):
        import mlflow
        import mlflow.sklearn
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(tracking_uri(params))
        name = params["mlflow"]["registered_model_name"]
        client = MlflowClient()
        mv = client.get_model_version_by_alias(name, alias)
        uri = f"models:/{name}/{mv.version}"
        self.check_signature(uri, params)
        model = mlflow.sklearn.load_model(uri)
        info = {
            "source": "registry",
            "name": name,
            "alias": alias,
            "version": str(mv.version),
            "registered_at": datetime.fromtimestamp(mv.creation_timestamp / 1000, tz=UTC).isoformat(),
            "git_sha": client.get_run(mv.run_id).data.tags.get("git_sha", "unknown"),
        }
        return model, f"registry:{name}@{alias}/v{mv.version}", info

    def check_signature(self, model_uri: str, params: dict[str, Any]) -> None:
        import mlflow

        signature = mlflow.models.get_model_info(model_uri).signature
        if signature is None:
            log.warning("у модели %s нет сигнатуры — обучите с input_example", model_uri)
            return
        check_features({c.name for c in signature.inputs.inputs}, params)

    def _load_local(self, params: dict[str, Any]) -> None:
        path = resolve(params["service"]["model_path"])
        if not path.exists():
            path = resolve(params["service"]["builtin_model_path"])
        meta_path = path.with_name("model_meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        if "features" in meta:
            check_features(set(meta["features"]), params)
        self.model = joblib.load(path)
        name, sha = meta.get("model", "unknown"), meta.get("git_sha", "unknown")
        self.version = f"local:{name}@{sha}"
        self.info = {"source": "local", "name": name, "git_sha": sha}
        log.info("загружена модель %s", self.version)

    def details(self) -> dict[str, Any]:
        return {
            "model_version": self.version,
            **self.info,
            "challenger": self.challenger_version,
            "canary_share": self.canary_share if self.challenger is not None else 0.0,
        }


holder = ModelHolder()
