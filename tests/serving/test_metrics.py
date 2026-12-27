"""/metrics and the prediction log, on the demo models."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from smoke_models import CONFIG, demo_requests, register_demo_models

from veltrix.serving.app import create_app
from veltrix.serving.model_store import ModelStore
from veltrix.serving.prediction_log import LOG_ENV

FORECAST, LEAK = "/v1/forecast/demand", "/v1/leak/check"


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("metrics")
    mp = pytest.MonkeyPatch()
    mp.chdir(root)
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    register_demo_models()
    yield ModelStore.from_registry(CONFIG)
    mp.undo()


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    monkeypatch.setenv(LOG_ENV, str(tmp_path / "logs" / "p.jsonl"))
    return tmp_path / "logs" / "p.jsonl"


@pytest.fixture
def client(store, log_path):
    with TestClient(create_app(store), raise_server_exceptions=False) as c:
        yield c


def _value(client, name: str, **labels: str) -> float | None:
    want = {f'{k}="{v}"' for k, v in labels.items()}
    for line in client.get("/metrics").text.splitlines():
        head, _, value = line.rpartition(" ")
        metric, _, rest = head.partition("{")
        if metric == name and want <= set(rest.rstrip("}").split(",")):
            return float(value)
    return None


def test_requests_are_counted_by_route_and_status(client):
    body = demo_requests()[FORECAST]
    client.post(FORECAST, json=body)
    client.post(FORECAST, json={**body, "zone": "Z99"})
    count = "veltrix_http_requests_total"
    assert _value(client, count, route=FORECAST, status="200") == 1
    assert _value(client, count, route=FORECAST, status="422") == 1
    assert _value(client, "veltrix_http_request_duration_seconds_count", route=FORECAST) == 2


def test_crash_is_counted_as_500(client, store, monkeypatch):
    monkeypatch.setattr(store.get("demand-h1"), "model", None)
    assert client.post(FORECAST, json=demo_requests()[FORECAST]).status_code == 500
    assert _value(client, "veltrix_http_requests_total", route=FORECAST, status="500") == 1


def test_callers_cannot_create_time_series(client):
    for i in range(5):
        client.get(f"/secret-{i}")
        client.post(LEAK, json={**demo_requests()[LEAK], "zone": f"Z{100 + i}"})
    text = client.get("/metrics").text
    assert "secret" not in text and "Z10" not in text
    assert _value(client, "veltrix_http_requests_total", route="unmatched", status="404") == 5
    assert _value(client, "veltrix_leak_checks_total", zone="other") == 5


def test_model_state_and_business_metrics(client):
    assert _value(client, "veltrix_model_ready", model="demand-h1", required="true") == 1
    assert _value(client, "veltrix_model_ready", model="pump-failure", required="false") == 0
    assert _value(client, "veltrix_model_info", model="leak-detector", version="1") == 1
    for path, body in demo_requests().items():
        client.post(path, json=body)
    assert _value(client, "veltrix_leak_checks_total", zone="Z1", alarm="false") == 1
    assert _value(client, "veltrix_input_missing_ratio_count", route=LEAK) == 1


def test_each_forecast_is_logged_with_its_inputs(client, log_path):
    body = demo_requests()[FORECAST]
    r = client.post(FORECAST, json=body, headers={"x-request-id": "abc"}).json()
    client.post(FORECAST, json={**body, "zone": "Z99"})  # rejected: no forecast to log
    rows = [json.loads(x) for x in log_path.read_text().splitlines()]
    assert [x["horizon_h"] for x in rows] == [1, 24]
    assert [x["prediction"] for x in rows] == [p["flow_m3h"] for p in r["forecasts"]]
    assert {x["request_id"] for x in rows} == {"abc"}
    assert rows[0]["features"]["y_lag0"] == pytest.approx(body["history"][-1])


def test_log_failure_does_not_fail_the_request(client, log_path):
    log_path.mkdir()  # the file cannot be opened
    assert client.post(FORECAST, json=demo_requests()[FORECAST]).status_code == 200


def test_no_log_unless_enabled(store, tmp_path, monkeypatch):
    monkeypatch.delenv(LOG_ENV, raising=False)
    with TestClient(create_app(store)) as c:
        assert c.post(FORECAST, json=demo_requests()[FORECAST]).status_code == 200
    assert not list(tmp_path.iterdir())
