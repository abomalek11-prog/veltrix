"""Model bundle: export from a real temporary registry, then serve without it."""

from __future__ import annotations

import json
import os
import shutil

import mlflow
import pytest
import yaml
from fastapi.testclient import TestClient
from smoke_models import CONFIG, demo_requests, register_demo_models

from veltrix.serving.app import create_app
from veltrix.serving.bundle import bundle_digest, export_bundle, make_portable
from veltrix.serving.model_store import BUNDLE_ENV, ModelEntry, ModelStore, ServingConfig


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = tmp_path_factory.mktemp("bundle")
    mp = pytest.MonkeyPatch()
    mp.chdir(root)
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    register_demo_models()
    export_bundle(CONFIG, root / "bundle")
    with TestClient(create_app(ModelStore.from_registry(CONFIG))) as c:
        expected = {p: c.post(p, json=b).json() for p, b in demo_requests().items()}
    yield root / "bundle", expected
    mp.undo()


@pytest.fixture
def bundle(exported, tmp_path):
    """A private copy, so a test may damage it."""
    return shutil.copytree(exported[0], tmp_path / "bundle")


def test_bundle_serves_the_same_answers_without_a_registry(exported, bundle, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///does-not-exist/mlflow.db")
    mlflow.set_tracking_uri("sqlite:///does-not-exist/mlflow.db")
    monkeypatch.setenv(BUNDLE_ENV, str(bundle))
    with TestClient(create_app(ModelStore.from_environment(CONFIG))) as c:
        assert c.get("/ready").status_code == 200
        for path, body in demo_requests().items():
            r = c.post(path, json=body)
            assert r.status_code == 200 and r.json() == exported[1][path]


def test_bundle_contains_no_path_of_the_training_machine(exported, bundle):
    # Regression: a Windows model_code_path made the leak model unloadable on Linux.
    for mlmodel in bundle.rglob("MLmodel"):
        text = mlmodel.read_text(encoding="utf-8")
        assert "file://" not in text and "C:" not in text and exported[0].parent.name not in text


@pytest.mark.parametrize(
    "code_path", [r"C:\repo\src\serving_model.py", "/repo/src/serving_model.py"]
)
def test_make_portable_handles_windows_and_linux_paths(tmp_path, code_path):
    spec = {"flavors": {"python_function": {"model_code_path": code_path}}}
    (tmp_path / "MLmodel").write_text(yaml.safe_dump(spec), encoding="utf-8")
    make_portable(tmp_path)
    out = yaml.safe_load((tmp_path / "MLmodel").read_text(encoding="utf-8"))
    assert out["flavors"]["python_function"]["model_code_path"] == "serving_model.py"


def test_model_without_production_version_is_recorded_not_exported(bundle):
    item = json.loads((bundle / "bundle.json").read_text())["models"]["pump-failure"]
    assert "no version" in item["reason"] and not (bundle / "pump-failure").exists()


@pytest.mark.parametrize("damage", ["change", "delete", "add"])
def test_damaged_model_is_not_loaded(bundle, damage):
    target = bundle / "leak-detector" / "MLmodel"
    if damage == "change":
        target.write_text(target.read_text() + "\n# edited")
    elif damage == "delete":
        target.unlink()
    else:
        (target.parent / "extra.py").write_text("raise SystemExit")
    store = ModelStore.from_bundle(CONFIG, bundle)
    assert "checksums" in store.get("leak-detector").reason
    assert store.get("demand-h1").ready and not store.ready


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_bundle_is_readable_by_other_users(exported):
    # Regression: folders were mode 700, so the container's user saw them as empty.
    for p in (exported[0], *exported[0].rglob("*")):
        assert p.stat().st_mode & 0o777 == (0o755 if p.is_dir() else 0o644), p


def test_unreadable_model_is_reported_as_such(bundle):
    shutil.rmtree(bundle / "leak-detector")
    store = ModelStore.from_bundle(CONFIG, bundle)
    assert "cannot read bundle files" in store.get("leak-detector").reason


def test_missing_bundle_starts_but_is_not_ready(tmp_path):
    with TestClient(create_app(ModelStore.from_bundle(CONFIG, tmp_path / "nope"))) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        assert "no readable model bundle" in c.get("/v1/models").json()[0]["reason"]


def test_failed_export_keeps_the_previous_bundle(exported, bundle):
    before = bundle_digest(bundle)
    cfg = ServingConfig(models={"x": ModelEntry(registered_name="does-not-exist")})
    with pytest.raises(SystemExit, match="required models"):
        export_bundle(cfg, bundle)
    assert bundle_digest(bundle) == before


def test_export_refuses_to_overwrite_an_unrelated_folder(tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit, match="refusing"):
        export_bundle(CONFIG, tmp_path)
    assert (tmp_path / "notes.txt").exists()


def test_export_that_fails_during_the_swap_keeps_the_previous_bundle(bundle, monkeypatch):
    before = bundle_digest(bundle)

    def full_disk(src, dst):
        raise OSError("no space left on device")

    monkeypatch.setattr(shutil, "move", full_disk)
    with pytest.raises(OSError, match="no space"):
        export_bundle(CONFIG, bundle)
    assert bundle_digest(bundle) == before
    assert ModelStore.from_bundle(CONFIG, bundle).get("demand-h1").ready


@pytest.mark.parametrize(
    "manifest",
    ["[1, 2]", '{"models": [1]}', '{"models": {"demand-h1": {"version": "1"}}}'],
)
def test_manifest_of_another_shape_starts_but_is_not_ready(tmp_path, manifest):
    (tmp_path / "bundle.json").write_text(manifest, encoding="utf-8")
    store = ModelStore.from_bundle(CONFIG, tmp_path)
    assert not store.get("demand-h1").ready and store.get("demand-h1").reason
