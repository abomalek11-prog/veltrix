"""API tests against a REAL temporary MLflow registry (SQLite in tmp_path).

Small models are trained on synthetic hourly data with the real feature code,
registered, and given the `production` alias, so loading, signatures and
aliases are exercised exactly as in the running service.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from veltrix.features.demand import feature_columns, make_supervised
from veltrix.features.maintenance import MAINTENANCE_FEATURES
from veltrix.serving.app import create_app
from veltrix.serving.features import HISTORY_HOURS, forecast_features
from veltrix.serving.model_store import ModelEntry, ModelStore, ServingConfig
from veltrix.tracking import log_sklearn_model

ZONES = ["Z1", "Z2", "Z3", "Z4"]
ORIGIN = datetime(2025, 2, 1, 8)  # inside the 40-day synthetic series


def _hourly(hours: int = 24 * 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=hours, freq="h", name="hour")
    daily = 1 + 0.4 * np.sin(2 * np.pi * (idx.hour - 6) / 24)
    return pd.DataFrame(
        {z: 50 * (i + 1) * daily + rng.normal(0, 2, hours) for i, z in enumerate(ZONES)},
        index=idx,
    )


def _register_demand(h: int) -> None:
    sup = make_supervised(_hourly(), h).dropna(subset=["target"])
    feats = feature_columns(sup)
    model = RandomForestRegressor(n_estimators=5, random_state=0).fit(sup[feats], sup["target"])
    with mlflow.start_run():
        v = log_sklearn_model(model, sup[feats].head(20), f"veltrix-demand-h{h}")
    mlflow.MlflowClient().set_registered_model_alias(f"veltrix-demand-h{h}", "production", v)


def _register_pump(tags: dict[str, str]) -> None:
    rng = np.random.default_rng(1)
    x = pd.DataFrame(
        rng.uniform(0, 10, (200, len(MAINTENANCE_FEATURES))), columns=MAINTENANCE_FEATURES
    )
    y = (x["vib_7d"] > 7).astype(int)
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(x, y)
    with mlflow.start_run():
        v = log_sklearn_model(model, x.head(20), "veltrix-pump-failure", tags)
    mlflow.MlflowClient().set_registered_model_alias("veltrix-pump-failure", "production", v)


CONFIG = ServingConfig(
    models={
        "demand-h1": ModelEntry(registered_name="veltrix-demand-h1"),
        "demand-h24": ModelEntry(registered_name="veltrix-demand-h24"),
        "pump-failure": ModelEntry(
            registered_name="veltrix-pump-failure",
            required=False,
            required_tags=["alert_threshold", "horizon_days"],
        ),
    }
)


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    """Two demand models in production; NO production pump model (like the real registry)."""
    root = tmp_path_factory.mktemp("registry")
    mp = pytest.MonkeyPatch()
    mp.chdir(root)
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("test-serving")
    _register_demand(1)
    _register_demand(24)
    yield root
    mp.undo()


@pytest.fixture(scope="module")
def client(registry):
    with TestClient(create_app(ModelStore.from_registry(CONFIG))) as c:
        yield c


def _history(zone: str = "Z2", origin: datetime = ORIGIN) -> list[float]:
    s = _hourly()[zone]
    return s.loc[: pd.Timestamp(origin)].tail(HISTORY_HOURS).round(3).tolist()


def _forecast_body(**overrides) -> dict:
    body = {"zone": "Z2", "origin": ORIGIN.isoformat(), "history": _history()}
    body.update(overrides)
    return body


# --- Training/serving parity --------------------------------------------------------


@pytest.mark.parametrize("h", [1, 24])
def test_serving_features_equal_training_features(h):
    hourly = _hourly()
    sup = make_supervised(hourly, h)
    feats = feature_columns(sup)
    expected = sup[(sup["origin"] == pd.Timestamp(ORIGIN)) & (sup["zone"] == "Z3")][feats]
    history = hourly["Z3"].loc[: pd.Timestamp(ORIGIN)].tail(HISTORY_HOURS).tolist()
    got = forecast_features("Z3", ORIGIN, history, h, feats)
    pd.testing.assert_frame_equal(got, expected.reset_index(drop=True), check_exact=False)


def test_serving_features_keep_missing_hours_as_nan():
    hourly = _hourly()
    history = hourly["Z1"].loc[: pd.Timestamp(ORIGIN)].tail(HISTORY_HOURS).tolist()
    history[-2] = None
    feats = feature_columns(make_supervised(hourly, 1))
    x = forecast_features("Z1", ORIGIN, history, 1, feats)
    assert np.isnan(x.loc[0, "y_lag1"])  # not 0, not silently interpolated


# --- Ops endpoints ------------------------------------------------------------------


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_ready_ignores_optional_models(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["models"] == {"demand-h1": True, "demand-h24": True, "pump-failure": False}


def test_models_report_versions_and_reasons(client):
    by_key = {m["key"]: m for m in client.get("/v1/models").json()}
    assert by_key["demand-h1"]["version"] == "1" and by_key["demand-h1"]["ready"]
    assert "no version" in by_key["pump-failure"]["reason"]


def test_request_id_is_echoed(client):
    r = client.get("/health", headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123"
    assert float(r.headers["x-process-time-ms"]) >= 0


# --- Forecast -----------------------------------------------------------------------


def test_forecast_both_horizons(client):
    r = client.post("/v1/forecast/demand", json=_forecast_body())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_kind"] == "SIMULATED"
    assert [p["horizon_h"] for p in body["forecasts"]] == [1, 24]
    p1 = body["forecasts"][0]
    assert p1["target_time"] == (ORIGIN + timedelta(hours=1)).isoformat()
    assert p1["model"] == {"name": "veltrix-demand-h1", "version": "1"}
    # Z2 flows are about 100 m3/h * daily factor (0.6 .. 1.4)
    assert 40 < p1["flow_m3h"] < 160


def test_forecast_matches_direct_model_call(client, registry):
    model = mlflow.sklearn.load_model("models:/veltrix-demand-h1/1")
    feats = feature_columns(make_supervised(_hourly(), 1))
    x = forecast_features("Z2", ORIGIN, _history(), 1, feats)
    r = client.post("/v1/forecast/demand", json=_forecast_body(horizons_h=[1]))
    assert r.json()["forecasts"][0]["flow_m3h"] == pytest.approx(model.predict(x)[0], abs=1e-3)


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({"zone": "Z9"}, "unknown zone"),
        ({"history": [10.0] * 100}, "at least 168"),
        ({"origin": "2025-02-01T08:30:00"}, "start of an hour"),
        ({"origin": "2025-02-01T08:00:00+02:00"}, "naive timestamp"),
        ({"history": [None] * 60 + [10.0] * 108}, "missing"),
        ({"history": [10.0] * 167 + [None]}, "origin hour"),
        ({"history": [-5.0] * 168}, "greater than or equal to 0"),
        ({"horizons_h": [6]}, "1 or 24"),
        ({"unexpected": 1}, "Extra inputs"),
    ],
)
def test_forecast_rejects_bad_input(client, override, fragment):
    r = client.post("/v1/forecast/demand", json=_forecast_body(**override))
    assert r.status_code == 422
    assert fragment in r.text


# --- Pump risk ----------------------------------------------------------------------


def _pump_body(vib: float = 9.0) -> dict:
    feats = {f: 1.0 for f in MAINTENANCE_FEATURES}
    feats.update(vib_7d=vib, temp_delta_7d=None)
    return {"pump_id": "P1", "origin": "2025-03-10T00:00:00", "features": feats}


def test_pump_risk_without_production_model_is_503(client):
    r = client.post("/v1/maintenance/pump-risk", json=_pump_body())
    assert r.status_code == 503
    assert r.json()["detail"]["model"] == "pump-failure"


def test_pump_risk_rejects_missing_feature(client):
    body = _pump_body()
    del body["features"]["vib_7d"]
    assert client.post("/v1/maintenance/pump-risk", json=body).status_code == 422


def test_pump_version_without_threshold_tag_is_not_served(registry):
    _register_pump(tags={})
    store = ModelStore.from_registry(CONFIG)
    assert not store.get("pump-failure").ready
    assert "alert_threshold" in store.get("pump-failure").reason


def test_pump_risk_with_production_model(registry):
    _register_pump(tags={"alert_threshold": "0.5", "horizon_days": "7"})
    with TestClient(create_app(ModelStore.from_registry(CONFIG))) as c:
        high = c.post("/v1/maintenance/pump-risk", json=_pump_body(vib=9.5)).json()
        low = c.post("/v1/maintenance/pump-risk", json=_pump_body(vib=1.0)).json()
    assert high["alert"] and not low["alert"]
    assert high["failure_probability"] > low["failure_probability"]
    assert high["horizon_days"] == 7 and high["model"]["version"] == "2"


def test_ready_fails_when_a_required_model_is_missing(registry):
    cfg = ServingConfig(models={"demand-h1": ModelEntry(registered_name="does-not-exist")})
    with TestClient(create_app(ModelStore.from_registry(cfg))) as c:
        assert c.get("/ready").status_code == 503
        assert c.get("/health").status_code == 200  # alive, just not ready
        assert c.post("/v1/forecast/demand", json=_forecast_body(horizons_h=[1])).status_code == 503


def test_loaded_models_predict_single_threaded(client):
    store = client.app.state.store
    assert store.get("demand-h1").model.n_jobs == 1
