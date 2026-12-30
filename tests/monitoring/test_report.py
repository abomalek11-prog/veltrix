"""Monitoring job on synthetic flow: no change -> ok, a known change -> found."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from veltrix.monitoring import report
from veltrix.monitoring.replay import requests_for
from veltrix.monitoring.report import (
    build_report,
    in_window,
    load_config,
    read_log,
    season_reference,
)

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "configs" / "monitoring.yaml")
GATES = yaml.safe_load((ROOT / "configs" / "quality_gates.yaml").read_text(encoding="utf-8"))
START = pd.Timestamp("2025-10-06")


@pytest.fixture(scope="module")
def hourly() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", "2025-12-31", freq="h", name="hour")
    season = 1 + 0.5 * np.sin(2 * np.pi * idx.dayofyear / 365)
    daily = 1 + 0.4 * np.sin(2 * np.pi * idx.hour / 24)
    y = 100 * season * daily
    return pd.DataFrame({z: y + rng.normal(0, 5, len(idx)) for z in ("Z1", "Z2")}, index=idx)


def _log(hourly, days=14, input_scale=1.0, forecast_scale=1.0) -> pd.DataFrame:
    """A log as a near-perfect model would write it."""
    rows = []
    for h in (1, 24):
        for zone in hourly:
            for o in pd.date_range(START, periods=24 * days, freq="h"):
                t = o + pd.Timedelta(hours=h)
                rows.append(
                    {
                        "logged_at": "x",
                        "model": f"veltrix-demand-h{h}",
                        "version": "1",
                        "zone": zone,
                        "origin": o,
                        "target_time": t,
                        "horizon_h": h,
                        "prediction": (hourly.at[t, zone] + 1) * forecast_scale,
                        "y_lag0": hourly.at[o, zone] * input_scale,
                    }
                )
    return pd.DataFrame(rows)


def test_normal_weeks_are_ok(hourly):
    r = build_report(_log(hourly), hourly, CFG, GATES)
    assert r["status"] == "ok", r


def test_miscalibrated_meter_is_drift(hourly):
    r = build_report(_log(hourly, input_scale=1.4), hourly, CFG, GATES)
    assert {z["status"] for z in r["input_drift"]["zones"].values()} == {"drift"}
    assert {m["status"] for m in r["performance"].values()} == {"ok"}  # separate verdicts


def test_wrong_forecasts_are_degraded_without_drift(hourly):
    r = build_report(_log(hourly, forecast_scale=1.3), hourly, CFG, GATES)
    assert r["status"] == "attention"
    assert {m["status"] for m in r["performance"].values()} == {"degraded"}
    assert {z["status"] for z in r["input_drift"]["zones"].values()} == {"ok"}


def test_short_window_gives_no_verdict(hourly):
    assert build_report(_log(hourly, days=2), hourly, CFG, GATES)["status"] == "insufficient_data"


def test_season_reference_wraps_around_new_year():
    train = pd.DataFrame({"origin": pd.date_range("2024-01-01", "2024-12-31", freq="D")})
    now = pd.Series(pd.date_range("2025-12-25", "2026-01-07", freq="D"))
    months = set(season_reference(train, now, 30)["origin"].dt.month)
    assert {1, 12} <= months <= {11, 12, 1, 2}


def test_read_log_merges_rotated_files_and_repeated_requests(tmp_path):
    def line(at, value, origin="2025-10-06T00:00:00"):
        rec = {"logged_at": at, "zone": "Z1", "origin": origin, "horizon_h": 1}
        return json.dumps({**rec, "prediction": value, "features": {"y_lag0": 1.0}}) + "\n"

    (tmp_path / "p.jsonl.1").write_text(line("1", 10.0))
    (tmp_path / "p.jsonl").write_text(line("2", 20.0) + line("2", 5.0, "2025-10-06T01:00:00"))
    df = read_log(tmp_path / "p.jsonl")
    assert df["prediction"].tolist() == [20.0, 5.0] and "y_lag0" in df
    assert read_log(tmp_path / "none.jsonl").empty


def test_line_cut_off_by_a_killed_service_is_skipped(tmp_path, capsys):
    rec = {"logged_at": "1", "zone": "Z1", "origin": "2025-10-06T00:00:00", "horizon_h": 1}
    whole = json.dumps({**rec, "prediction": 10.0, "features": {"y_lag0": 1.0}})
    (tmp_path / "p.jsonl").write_text(whole + "\n" + whole[:40], encoding="utf-8")
    assert read_log(tmp_path / "p.jsonl")["prediction"].tolist() == [10.0]
    assert "skipped 1 unreadable line" in capsys.readouterr().err


def test_bad_argument_does_not_look_like_missing_data():
    with pytest.raises(SystemExit) as stop:
        report.main(["--no-such-flag"])
    assert stop.value.code != report.NO_VERDICT


def test_window_includes_its_start_and_excludes_its_end(hourly):
    w = in_window(_log(hourly, days=4), START + pd.Timedelta(days=3), 2)
    assert w["origin"].min() == START + pd.Timedelta(days=1)
    assert w["origin"].max() == START + pd.Timedelta(days=2, hours=23)


def test_missing_log_is_no_verdict_instead_of_a_model_problem(hourly, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "hourly_zone_flow", lambda *_: hourly)
    monkeypatch.setattr(report.pd, "read_parquet", lambda *_: None)
    assert report.main(["--log", str(tmp_path / "none.jsonl"), "--out", str(tmp_path)]) == 3


def test_replay_sends_history_up_to_the_origin_only(hourly):
    reqs = list(requests_for(hourly, START, 1, 2.0))
    assert len(reqs) == 2 * (24 + 4)
    body = reqs[0][1]
    assert body["history"][-1] == pytest.approx(2 * hourly.at[START, "Z1"], abs=0.001)


def test_threshold_and_training_end_match_the_training_config():
    split = yaml.safe_load((ROOT / "configs" / "forecasting.yaml").read_text("utf-8"))["split"]
    end = pd.Timestamp(split["val_start"]) - pd.Timedelta(hours=split["embargo_hours"])
    assert pd.Timestamp(CFG.training_end) == end
