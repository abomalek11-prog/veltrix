"""The demo page is shown to clients: its embedded numbers must match the reports."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def data() -> dict:
    page = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    return json.loads(re.search(r'id="data" type="application/json">(.*?)</script>', page, re.S)[1])


def test_every_series_covers_the_window(data):
    series = [s for z in data["zones"].values() for s in z.values()]
    series += [*data["tanks"].values(), *data["pumps"].values()]
    assert {len(s) for s in series} == {data["hours"]}


def test_headline_numbers_match_the_committed_report(data):
    report = json.loads((ROOT / "reports" / "anomaly_sim_long.json").read_text(encoding="utf-8"))
    test = report["detectors"]["combined_rule"]["test"]
    shown = data["test_year"]
    assert shown["by_type"] == test["by_type"]
    assert shown["false_per_zone_month"] == test["false_alarms_per_zone_month"]
    assert shown["detected"] / shown["events"] == pytest.approx(test["event_recall"], abs=0.001)


def test_alarm_starts_are_hours_above_the_threshold(data):
    for alarm in data["alarms"]:
        assert data["zones"][alarm["zone"]]["score"][alarm["from"]] > data["threshold"] - 0.005


def test_the_burst_in_the_title_is_alarmed_within_an_hour(data):
    burst = next(e for e in data["truth"] if e["type"] == "leak_burst")
    first = min(
        a["from"] for a in data["alarms"] if a["zone"] == burst["zone"] and a["to"] > burst["from"]
    )
    assert burst["zone"] == "Z2" and first + 1 - burst["from"] <= 1
