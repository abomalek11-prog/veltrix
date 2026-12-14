"""Leak detector: packaging as a pyfunc model from code, feature parity, API."""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from veltrix.features.anomaly import ANOMALY_FEATURES, build_anomaly_features
from veltrix.models.anomaly.detectors import CombinedRule
from veltrix.models.anomaly.packaging import log_leak_model, select_detector
from veltrix.serving.app import create_app
from veltrix.serving.features import LEAK_HISTORY_HOURS, leak_features
from veltrix.serving.model_store import ModelEntry, ModelStore, ServingConfig

START = pd.Timestamp("2025-01-01")
DAYS = 70
LEAK_FROM = START + pd.Timedelta(days=60)  # +35 % flow from day 60 on
THRESHOLD = 2.5


def _hourly(leak: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(3)
    idx = pd.date_range(START, periods=DAYS * 24, freq="h", name="hour")
    demand = 100 * (1 + 0.5 * np.sin(2 * np.pi * (idx.hour - 6) / 24)) + 20
    flow = demand + rng.normal(0, 2, len(idx))
    if leak:
        flow = flow + np.where(idx >= LEAK_FROM, 35.0, 0.0)  # leaks add a constant flow
    pressure = 40 - 0.01 * flow + rng.normal(0, 0.1, len(idx))
    return pd.DataFrame({"Z1": flow}, index=idx), pd.DataFrame({"Z1": pressure}, index=idx)


def _features(leak: bool) -> pd.DataFrame:
    return build_anomaly_features(*_hourly(leak))


def _window(series: pd.Series, origin: pd.Timestamp) -> list[float]:
    return series.loc[:origin].tail(LEAK_HISTORY_HOURS).tolist()


# --- Selection ----------------------------------------------------------------------


def test_select_detector_uses_validation_recall_then_precision():
    results = {
        "flow_rule": {"val": {"event_recall": 0.8, "episode_precision": 0.6}},
        "combined_rule": {"val": {"event_recall": 0.8, "episode_precision": 0.7}},
        "isolation_forest": {"val": {"event_recall": 0.6, "episode_precision": 0.9}},
    }
    assert select_detector(results) == "combined_rule"


# --- Feature parity -----------------------------------------------------------------


@pytest.mark.parametrize("hour", [3, 4, 14, 23])  # 03:00 needs the oldest data
def test_leak_features_equal_training_features(hour):
    flow, pressure = _hourly(leak=True)
    full = build_anomaly_features(flow, pressure)
    origin = START + pd.Timedelta(days=65, hours=hour)
    expected = full[full["hour"] == origin][ANOMALY_FEATURES].reset_index(drop=True)
    got = leak_features("Z1", origin, _window(flow["Z1"], origin), _window(pressure["Z1"], origin))
    assert expected["mnf_ratio"].notna().all()  # the check must cover a real reference
    pd.testing.assert_frame_equal(got, expected, check_exact=False)


def test_leak_features_without_pressure():
    flow, _ = _hourly(leak=False)
    origin = START + pd.Timedelta(days=65, hours=10)
    x = leak_features("Z1", origin, _window(flow["Z1"], origin), None)
    assert np.isnan(x.loc[0, "pressure_resid168"]) and not np.isnan(x.loc[0, "mnf_ratio"])


# --- Registry: package, register, serve ---------------------------------------------------


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    root = tmp_path_factory.mktemp("leak-registry")
    mp = pytest.MonkeyPatch()
    mp.chdir(root)
    uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    mp.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("test-leak")
    train = _features(leak=False)
    detector = CombinedRule().fit(train)
    with mlflow.start_run():
        version = log_leak_model(detector, THRESHOLD, train, "veltrix-leak-detector")
    mlflow.MlflowClient().set_registered_model_alias("veltrix-leak-detector", "production", version)
    yield {"root": root, "detector": detector, "version": version}
    mp.undo()


def test_packaged_model_matches_the_training_detector(registry):
    model = mlflow.pyfunc.load_model(f"models:/veltrix-leak-detector/{registry['version']}")
    x = _features(leak=True)[ANOMALY_FEATURES]
    out = model.predict(x)
    expected = registry["detector"].score(x)
    np.testing.assert_allclose(out["score"].to_numpy(), expected)
    np.testing.assert_array_equal(out["alarm"].to_numpy(), expected > THRESHOLD)


def test_packaged_model_contains_no_pickle(registry):
    path = mlflow.artifacts.download_artifacts(
        f"models:/veltrix-leak-detector/{registry['version']}"
    )
    files = [p.name for p in Path(path).rglob("*") if p.is_file()]
    assert not [f for f in files if f.endswith((".pkl", ".pickle", ".cloudpickle"))], files
    assert "leak_params.json" in files


CONFIG = ServingConfig(
    models={
        "leak-detector": ModelEntry(
            registered_name="veltrix-leak-detector",
            flavor="pyfunc",
            required_tags=["detector", "alarm_threshold"],
        )
    }
)


@pytest.fixture(scope="module")
def client(registry):
    with TestClient(create_app(ModelStore.from_registry(CONFIG))) as c:
        yield c


def _body(leak: bool, origin: pd.Timestamp, **overrides) -> dict:
    flow, pressure = _hourly(leak)
    body = {
        "zone": "Z1",
        "origin": origin.isoformat(),
        "flow": [round(v, 3) for v in _window(flow["Z1"], origin)],
        "pressure": [round(v, 3) for v in _window(pressure["Z1"], origin)],
    }
    body.update(overrides)
    return body


CHECK_AT = LEAK_FROM + pd.Timedelta(days=2, hours=3)  # night after a leak started


def test_leak_check_alarms_on_a_leak(client):
    r = client.post("/v1/leak/check", json=_body(leak=True, origin=CHECK_AT))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["alarm"] and body["score"] > body["alarm_threshold"] == THRESHOLD
    assert body["detector"] == "combined_rule"
    assert body["model"] == {"name": "veltrix-leak-detector", "version": "1"}
    assert body["features"]["flow_resid168_6h"] > 0.2


def test_leak_check_quiet_without_a_leak(client):
    body = client.post("/v1/leak/check", json=_body(leak=False, origin=CHECK_AT)).json()
    assert not body["alarm"]


def test_leak_check_pressure_is_optional(client):
    r = client.post("/v1/leak/check", json=_body(leak=True, origin=CHECK_AT, pressure=None))
    assert r.status_code == 200
    assert r.json()["features"]["pressure_resid168"] is None


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({"flow": [10.0] * 100}, f"at least {LEAK_HISTORY_HOURS}"),
        ({"zone": "north"}, "pattern"),
        ({"origin": "2025-03-03T03:15:00"}, "start of an hour"),
        ({"flow": [None] * 300 + [10.0] * (LEAK_HISTORY_HOURS - 300)}, "missing"),
    ],
)
def test_leak_check_rejects_bad_input(client, override, fragment):
    body = {**_body(leak=False, origin=CHECK_AT), **override}
    r = client.post("/v1/leak/check", json=body)
    assert r.status_code == 422 and fragment in r.text
