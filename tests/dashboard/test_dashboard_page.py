"""The operations page shows model results: its embedded numbers must be the
ones in the reports, the configuration and the demo page."""

import json
import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from veltrix.serving.app import create_app
from veltrix.serving.features import HISTORY_HOURS, LEAK_HISTORY_HOURS
from veltrix.serving.model_store import ModelStore

ROOT = Path(__file__).resolve().parents[2]
PAGE = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")


def embedded(page: str) -> dict:
    return json.loads(re.search(r'id="data" type="application/json">(.*?)</script>', page, re.S)[1])


@pytest.fixture(scope="module")
def data() -> dict:
    return embedded(PAGE)


def test_every_series_covers_the_window(data):
    series = [s for z in data["zones"].values() for s in z.values()]
    series += [s for p in data["pumps"].values() for s in p.values()]
    series += [*data["tanks"].values(), *data["tank_out"].values()]
    assert {len(s) for s in series} == {data["hours"]}


def test_model_results_are_those_of_the_demo_page(data):
    demo = embedded((ROOT / "demo" / "index.html").read_text(encoding="utf-8"))
    for key in ("start", "hours", "threshold", "zones", "alarms", "test_year"):
        assert data[key] == demo[key], key


def test_history_is_long_enough_for_a_live_api_call(data):
    # At the first hour of the window the page must still be able to send
    # the 37 days the leak endpoint asks for.
    assert LEAK_HISTORY_HOURS > HISTORY_HOURS
    for zone in data["zones"]:
        assert len(data["history"][zone]["flow"]) + 1 == LEAK_HISTORY_HOURS


def test_network_is_the_simulated_one(data):
    cfg = yaml.safe_load((ROOT / "configs" / "simulator.yaml").read_text(encoding="utf-8"))
    net = data["network"]
    assert {z["id"]: z["tank"] for z in net["zones"]} == {
        z["zone_id"]: z["tank_id"] for z in cfg["zones"]
    }
    assert {p["id"]: p["tank"] for p in net["pumps"]} == {
        p["pump_id"]: p["tank_id"] for p in cfg["pumps"]
    }
    assert {t["id"]: t["capacity_m3"] for t in net["tanks"]} == {
        t["tank_id"]: t["capacity_m3"] for t in cfg["tanks"]
    }


def test_untrusted_sensors_exist_and_stay_inside_the_window(data):
    known = {s["id"] for s in data["sensors"]}
    assert len(known) == 28
    for q in data["quality"]:
        assert q["sensor"] in known and 0 <= q["from"] <= q["to"] < data["hours"]
        assert q["flag"] in {"missing", "out_of_range", "stuck"}


def test_headline_numbers_match_the_committed_reports(data):
    forecasting = json.loads((ROOT / "reports" / "forecasting_sim_v1.json").read_text("utf-8"))
    for h in forecasting["horizons"]:
        test = h["candidates"][h["best_model_on_val"]]["test"]
        assert data["reports"]["forecast"][str(h["horizon_h"])]["wape_pct"] == pytest.approx(
            test["wape_pct"], abs=0.001
        )
    maintenance = json.loads((ROOT / "reports" / "maintenance_sim_pm.json").read_text("utf-8"))
    events = maintenance["candidates"][maintenance["selected_on_val"]]["test"]["events"]
    gates = yaml.safe_load((ROOT / "configs" / "quality_gates.yaml").read_text(encoding="utf-8"))
    limit = next(
        r["value"]
        for r in gates["veltrix-pump-failure"]["absolute"]
        if r["metric"] == "test_false_episodes_per_pump_year"
    )
    shown = data["reports"]["pump"]
    assert shown["false_per_pump_year"] == events["false_episodes_per_pump_year"]
    assert shown["limit"] == limit and shown["false_per_pump_year"] > limit


def test_no_pump_risk_is_shown_without_a_production_model(data):
    assert data["models"]["pump-failure"]["version"] is None
    assert "failure_probability" not in PAGE and "/v1/maintenance" not in PAGE


def test_the_page_needs_nothing_from_the_internet():
    assert not re.search(r'(src|href)="https?://', PAGE)
    assert "cdn" not in PAGE.lower()


def test_the_api_serves_the_page_at_the_address_the_page_expects():
    with TestClient(create_app(ModelStore({}))) as client:
        r = client.get("/dashboard/")
    assert r.status_code == 200 and "VELTRIX operations" in r.text
    assert 'location.pathname.startsWith("/dashboard")' in PAGE
