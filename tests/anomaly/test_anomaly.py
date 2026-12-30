import json

import numpy as np
import pandas as pd
import pytest

from veltrix.evaluation.anomaly import choose_threshold, evaluate_alarms, leak_active
from veltrix.features.anomaly import (
    ANOMALY_FEATURES,
    build_anomaly_features,
    minimum_night_flow,
)
from veltrix.models.anomaly.alarms import alarm_episodes
from veltrix.models.anomaly.detectors import FlowRule, IsolationForestDetector

EV_COLS = ["event_id", "type", "asset_id", "start", "end", "magnitude"]


def hourly(days: int = 60, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h", name="hour")
    rng = np.random.default_rng(seed)
    base = 100 + 50 * np.sin(2 * np.pi * (idx.hour - 6) / 24)
    flow = pd.DataFrame({"Z1": base + rng.normal(0, 2, len(idx))}, index=idx)
    pressure = pd.DataFrame({"Z1": 30 - 0.02 * flow["Z1"]}, index=idx)
    return flow, pressure


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


# --- Features -----------------------------------------------------------------------


def test_anomaly_features_never_use_the_future():
    flow, pressure = hourly()
    cut = flow.index[900]
    f2, p2 = flow.copy(), pressure.copy()
    f2.loc[f2.index > cut] *= 5
    p2.loc[p2.index > cut] -= 20
    a = build_anomaly_features(flow, pressure)
    b = build_anomaly_features(f2, p2)
    past = a["hour"] <= cut
    pd.testing.assert_frame_equal(a.loc[past, ANOMALY_FEATURES], b.loc[past, ANOMALY_FEATURES])


def test_night_flow_is_known_only_after_the_night_ends():
    flow, _ = hourly(days=3)
    mnf = minimum_night_flow(flow["Z1"])
    # Night of Jan 2 uses 02:00 and 03:00, so it becomes known at 04:00
    assert ts("2024-01-02 04:00") in mnf.index
    expected = flow["Z1"].loc[["2024-01-02 02:00", "2024-01-02 03:00"]].mean()
    assert mnf.loc[ts("2024-01-02 04:00")] == pytest.approx(expected)


def test_leak_raises_flow_residual_and_mnf_ratio():
    flow, pressure = hourly(days=60)
    leak_start = flow.index[45 * 24]
    flow.loc[flow.index >= leak_start] += 15  # constant leak, m3/h
    f = build_anomaly_features(flow, pressure).set_index("hour")
    day_after = leak_start + pd.Timedelta(hours=30)
    assert f.loc[day_after, "flow_resid168_6h"] > 0.08
    assert f.loc[day_after, "mnf_ratio"] > 1.15


# --- Detectors --------------------------------------------------------------------------


def test_rule_is_one_sided_isolation_forest_is_not():
    flow, pressure = hourly(days=60)
    f = build_anomaly_features(flow, pressure).dropna().reset_index(drop=True)
    drop = f.iloc[[0]].copy()
    # Supply collapse (not a leak): flow AND pressure fall sharply.
    drop["flow_resid168"] = drop["flow_resid168_6h"] = -0.8
    drop["pressure_resid168"] = drop["pressure_resid168_6h"] = -20.0
    assert FlowRule().score(drop)[0] < 0
    iso = IsolationForestDetector(seed=0, n_estimators=50).fit(f)
    assert iso.score(drop)[0] > np.quantile(iso.score(f), 0.99)


# --- Alarms & evaluation ------------------------------------------------------------------


def test_episodes_merge_short_gaps():
    hours = pd.Series(pd.date_range("2024-01-01", periods=12, freq="h"))
    alarm = pd.Series([1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1], dtype=bool)
    ep = alarm_episodes(hours, pd.Series(["Z1"] * 12), alarm, merge_gap_h=2)
    # 0-1 and 4 merge (gap of 2 h); 10-11 is separate (gap of 5 h)
    assert len(ep) == 2
    assert ep.iloc[0]["start"] == hours[0] and ep.iloc[0]["end"] == hours[5]


def _frame(days: int = 10) -> pd.DataFrame:
    h = pd.date_range("2024-01-01", periods=days * 24, freq="h")
    return pd.DataFrame({"hour": h, "zone": "Z1"})


def test_evaluate_alarms_detection_delay_and_false_alarm_cause():
    frame = _frame()
    events = pd.DataFrame(
        [
            ("L1", "leak_burst", "Z1", ts("2024-01-03 10:00"), ts("2024-01-03 20:00"), 30.0),
            ("S1", "sensor_drift", "FT-Z1", ts("2024-01-07"), ts("2024-01-08"), 0.1),
        ],
        columns=EV_COLS,
    )
    alarm = np.zeros(len(frame), dtype=bool)
    alarm[(frame["hour"] >= ts("2024-01-03 12:00")) & (frame["hour"] < ts("2024-01-03 15:00"))] = (
        True
    )
    alarm[(frame["hour"] >= ts("2024-01-07 05:00")) & (frame["hour"] < ts("2024-01-07 07:00"))] = (
        True
    )
    related = {"Z1": ["Z1", "FT-Z1", "PT-Z1"]}
    r = evaluate_alarms(frame, alarm, events, related)
    assert r["by_type"]["leak_burst"] == {
        "events": 1,
        "detected": 1,
        "recall": 1.0,
        "median_delay_h": 3.0,  # the alarm of hour 12:00 exists at 13:00, 3 h after 10:00
    }
    assert r["episodes"] == 2 and r["false_episodes"] == 1
    assert r["false_alarm_causes"] == {"sensor_fault": 1}
    assert r["alarm_hours_share"] == round(5 / 240, 4)
    # 10 days minus the leak (10 h) and its grace period (24 h) can hold a false alarm.
    free_months = (240 - 34) / 730.5
    assert r["false_alarms_per_leak_free_zone_month"] == pytest.approx(1 / free_months, abs=1e-3)
    assert r["false_alarms_per_zone_month"] < r["false_alarms_per_leak_free_zone_month"]


def test_chance_level_shows_what_a_recall_is_worth():
    """A long leak is found by alarms at any time; a short one only by a timed alarm."""
    frame = _frame(days=100)
    events = pd.DataFrame(
        [
            ("G1", "leak_gradual", "Z1", ts("2024-01-10"), ts("2024-03-10"), 5.0),
            ("B1", "leak_burst", "Z1", ts("2024-03-20 10:00"), ts("2024-03-20 14:00"), 30.0),
        ],
        columns=EV_COLS,
    )
    alarm = np.zeros(len(frame), dtype=bool)
    alarm[(frame["hour"] >= ts("2024-02-01")) & (frame["hour"] < ts("2024-02-01 06:00"))] = True
    alarm[frame["hour"] == ts("2024-03-20 10:00")] = True
    r = evaluate_alarms(frame, alarm, events, {"Z1": ["Z1"]}, chance_shifts=300)
    gradual, burst = r["by_type"]["leak_gradual"], r["by_type"]["leak_burst"]
    assert gradual["recall"] == burst["recall"] == 1.0
    assert gradual["chance_recall"] > 0.5 and gradual["chance_p"] > 0.5  # proves little
    assert burst["chance_recall"] < 0.1 and burst["chance_p"] < 0.1  # proves a lot
    assert r["burst_recall"] == 1.0

    always = evaluate_alarms(
        frame, np.ones(len(frame), bool), events, {"Z1": ["Z1"]}, chance_shifts=20
    )
    # The episode metrics call this detector perfect. Only these two numbers object.
    assert always["event_recall"] == 1.0 and always["false_episodes"] == 0
    assert always["alarm_hours_share"] == 1.0
    assert always["by_type"]["leak_burst"]["chance_p"] == 1.0


def test_leak_active_marks_overlapping_hours():
    frame = _frame(days=1)
    ev = pd.DataFrame(
        [("L", "leak_gradual", "Z1", ts("2024-01-01 05:30"), ts("2024-01-01 07:00"), 1.0)],
        columns=EV_COLS,
    )
    active = leak_active(frame["hour"], frame["zone"], ev)
    assert frame.loc[active, "hour"].dt.hour.tolist() == [5, 6]


def test_threshold_respects_false_alarm_budget():
    frame = _frame(days=60)
    rng = np.random.default_rng(1)
    scores = rng.normal(0, 1, len(frame))
    events = pd.DataFrame(columns=EV_COLS)
    related = {"Z1": ["Z1"]}
    thr = choose_threshold(frame, scores, events, related, max_false_alarms_per_zone_month=1.0)
    r = evaluate_alarms(frame, scores > thr, events, related)
    assert r["false_alarms_per_zone_month"] <= 1.0


# --- Simulator duration override -------------------------------------------------------------


def test_days_override_is_recorded_in_manifest(tmp_path):
    from pathlib import Path

    from veltrix.simulator.__main__ import main

    root = Path(__file__).resolve().parents[2]
    main(
        [
            "--config",
            str(root / "configs" / "simulator.yaml"),
            "--days",
            "3",
            "--out",
            str(tmp_path / "sim"),
        ]
    )
    manifest = json.loads((tmp_path / "sim" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["days"] == 3
