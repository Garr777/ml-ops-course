from __future__ import annotations

import copy
import json

import joblib
import pytest

from src.config import feature_columns
from src.service import model_loader
from src.service.model_loader import ModelHolder, SignatureMismatch


@pytest.fixture
def local_params(params, tmp_path, trained_pipeline, monkeypatch):
    cfg = copy.deepcopy(params)
    cfg["service"]["model_path"] = str(tmp_path / "model.joblib")
    joblib.dump(trained_pipeline, tmp_path / "model.joblib")
    meta = {"model": "logreg", "git_sha": "abc1234", "features": feature_columns(cfg)}
    (tmp_path / "model_meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(model_loader, "load_params", lambda: cfg)
    return cfg


def test_falls_back_to_local_file(local_params, monkeypatch):
    def broken(self, params, alias):
        raise ConnectionError("mlflow выключен")

    monkeypatch.setattr(ModelHolder, "_from_registry", broken)
    holder = ModelHolder()
    holder.load()
    assert holder.loaded
    assert holder.version == "local:logreg@abc1234"


def test_signature_mismatch_is_not_hidden_by_fallback(local_params, monkeypatch):
    def outdated(self, params, alias):
        raise SignatureMismatch("разошлась")

    monkeypatch.setattr(ModelHolder, "_from_registry", outdated)
    holder = ModelHolder()
    with pytest.raises(SignatureMismatch):
        holder.load()
    assert not holder.loaded


def test_local_model_with_other_features_is_rejected(local_params):
    local_params["mlflow"]["enabled"] = False
    local_params["features"]["binary"].append("fake_feature")
    with pytest.raises(SignatureMismatch, match="fake_feature"):
        ModelHolder().load()


def test_empty_models_dir_falls_back_to_builtin_model(local_params, tmp_path):
    local_params["mlflow"]["enabled"] = False
    local_params["service"]["builtin_model_path"] = local_params["service"]["model_path"]
    local_params["service"]["model_path"] = str(tmp_path / "empty" / "model.joblib")
    holder = ModelHolder()
    holder.load()
    assert holder.loaded
