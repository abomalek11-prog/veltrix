"""Tiny demo models for tests and for the CI container smoke test.

They are trained in seconds on a synthetic sine-wave demand, NOT on the
VELTRIX datasets. They prove that packaging and serving work; their accuracy
means nothing.

    python tests/smoke_models.py export <out folder>    # write a demo model bundle
    python tests/smoke_models.py check <base url>       # call a running service
    python tests/smoke_models.py check-monitoring <prometheus url> <grafana url>
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from veltrix.features.anomaly import build_anomaly_features
from veltrix.features.demand import feature_columns, make_supervised
from veltrix.models.anomaly.detectors import CombinedRule
from veltrix.models.anomaly.packaging import log_leak_model
from veltrix.serving.bundle import export_bundle
from veltrix.serving.features import HISTORY_HOURS, LEAK_HISTORY_HOURS
from veltrix.serving.model_store import load_serving_config
from veltrix.tracking import log_sklearn_model, tracking_uri

CONFIG = load_serving_config(Path(__file__).resolve().parents[1] / "configs" / "serving.yaml")


def _hourly() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2025-01-01", periods=24 * 60, freq="h", name="hour")
    daily = 1 + 0.4 * np.sin(2 * np.pi * (idx.hour - 6) / 24)
    return pd.DataFrame(
        {f"Z{i}": 50 * i * daily + rng.normal(0, 2, len(idx)) for i in range(1, 5)}, index=idx
    )


def register_demo_models() -> None:
    """Demand and leak models in production; no pump model, like the real registry."""
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("smoke")
    client, hourly = mlflow.MlflowClient(), _hourly()
    for h in (1, 24):
        sup = make_supervised(hourly, h).dropna(subset=["target"])
        x, name = sup[feature_columns(sup)], f"veltrix-demand-h{h}"
        model = RandomForestRegressor(n_estimators=5, random_state=0).fit(x, sup["target"])
        with mlflow.start_run():
            version = log_sklearn_model(model, x.head(20), name)
        client.set_registered_model_alias(name, "production", version)
    feats = build_anomaly_features(hourly, 40 - 0.01 * hourly)
    with mlflow.start_run():
        version = log_leak_model(CombinedRule().fit(feats), 2.5, feats, "veltrix-leak-detector")
    client.set_registered_model_alias("veltrix-leak-detector", "production", version)


def demo_requests() -> dict[str, dict]:
    z = _hourly()["Z1"].round(3)
    base = {"zone": "Z1", "origin": z.index[-1].isoformat()}
    return {
        "/v1/forecast/demand": {**base, "history": z.tail(HISTORY_HOURS).tolist()},
        "/v1/leak/check": {**base, "flow": z.tail(LEAK_HISTORY_HOURS).tolist()},
    }


def export(out: str) -> None:
    out_path = Path(out).resolve()
    # ignore_cleanup_errors: on Windows, SQLite may still hold mlflow.db open
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(Path(tmp) / 'mlflow.db').as_posix()}"
        cwd = os.getcwd()
        os.chdir(tmp)  # artifacts go to ./mlruns
        try:
            register_demo_models()
            export_bundle(CONFIG, out_path)
        finally:
            os.chdir(cwd)


def _call(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def check(base: str, timeout_s: int = 60) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            status, body = _call(f"{base}/ready")
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)
    print("/ready", status, body)
    assert status == 200, _call(f"{base}/v1/models")
    for path, req in demo_requests().items():
        status, body = _call(base + path, req)
        print(path, status, {k: v for k, v in body.items() if k != "features"})
        assert status == 200 and body["data_kind"] == "SIMULATED"
        bad, _ = _call(base + path, {**req, "origin": "2025-01-01T00:30:00"})
        assert bad == 422, f"{path} accepted an invalid origin"


def check_monitoring(prometheus: str, grafana: str, timeout_s: int = 90) -> None:
    """The API is scraped, and every query of the provisioned dashboard returns data."""

    def query(expr: str) -> list:
        url = f"{prometheus}/api/v1/query?query={urllib.parse.quote(expr)}"
        return _call(url)[1]["data"]["result"]

    def wait_for(what: str, test) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                if test():
                    return
            except (OSError, ValueError, KeyError):
                pass  # still starting
            assert time.monotonic() < deadline, f"timed out: {what}"
            time.sleep(1)

    wait_for("API scraped", lambda: query('up{job="veltrix-api"} == 1'))
    path = f"{grafana}/api/dashboards/uid/veltrix-api"
    wait_for("dashboard provisioned", lambda: _call(path)[0] == 200)
    for panel in _call(path)[1]["dashboard"]["panels"]:
        for target in panel["targets"]:
            # increase() and rate() need two scrapes after the first request
            wait_for(f"data for {panel['title']!r}", lambda e=target["expr"]: query(e))
        print("ok:", panel["title"])


if __name__ == "__main__":
    commands = {"export": export, "check": check, "check-monitoring": check_monitoring}
    commands[sys.argv[1]](*sys.argv[2:])
