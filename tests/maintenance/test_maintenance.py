import numpy as np
import pandas as pd
import pytest

from veltrix.evaluation.maintenance import event_metrics
from veltrix.features.maintenance import MAINTENANCE_FEATURES, build_maintenance_features
from veltrix.models.maintenance.labels import failure_labels
from veltrix.models.maintenance.train import MaintenanceConfig, split_rows

EV_COLS = ["event_id", "type", "asset_id", "start", "end", "magnitude"]
EMPTY_LOG = pd.DataFrame(columns=["pump_id", "date", "action", "failure"])


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def readings(days: int = 120, seed: int = 0, degrade_from: int | None = None) -> pd.DataFrame:
    """One pump, 15-min readings, running every other hour."""
    t = pd.date_range("2024-01-01", periods=days * 96, freq="15min")
    rng = np.random.default_rng(seed)
    running = t.hour % 2 == 0
    vib = np.where(running, 1.8 + rng.normal(0, 0.05, len(t)), 0.2)
    if degrade_from is not None:
        wear = np.clip((np.arange(len(t)) - degrade_from * 96) / (20 * 96), 0, 1)
        vib = np.where(running, vib * (1 + 3 * wear**2), vib)
    return pd.DataFrame(
        {
            "timestamp": t,
            "pump_id": "P1",
            "flow": np.where(running, 250.0, 0.0),
            "power": np.where(running, 60.0, 0.0),
            "vibration": vib,
            "temperature": np.where(running, 45.0, 20.0) + rng.normal(0, 0.2, len(t)),
        }
    )


# --- Features ---------------------------------------------------------------------


def test_features_never_use_the_future():
    r = readings()
    cut = ts("2024-03-15")
    r2 = r.copy()
    late = r2["timestamp"] >= cut
    r2.loc[late, ["vibration", "power", "temperature"]] *= 10
    log = pd.DataFrame([("P1", ts("2024-03-20"), "repair", True)], columns=EMPTY_LOG.columns)
    a = build_maintenance_features(r, EMPTY_LOG)
    b = build_maintenance_features(r2, log)  # future data AND a future repair
    past = a["origin"] <= cut
    pd.testing.assert_frame_equal(
        a.loc[past, MAINTENANCE_FEATURES], b.loc[past, MAINTENANCE_FEATURES]
    )


def test_origin_is_the_end_of_the_day():
    f = build_maintenance_features(readings(days=3), EMPTY_LOG)
    # Jan 1's data becomes a row at Jan 2 00:00
    assert f["origin"].min() == ts("2024-01-02")


def test_stopped_pump_has_no_condition_evidence():
    r = readings(days=10)
    r.loc[r["timestamp"].dt.day == 5, "flow"] = 0.0  # standby all day on Jan 5
    f = build_maintenance_features(r, EMPTY_LOG).set_index("origin")
    assert np.isnan(f.loc[ts("2024-01-06"), "vib_run"])
    assert f.loc[ts("2024-01-06"), "run_hours"] == 0


def test_days_since_repair_counts_only_earlier_repairs():
    log = pd.DataFrame([("P1", ts("2024-01-10"), "repair", True)], columns=EMPTY_LOG.columns)
    f = build_maintenance_features(readings(days=20), log).set_index("origin")
    assert np.isnan(
        f.loc[ts("2024-01-10"), "days_since_repair"]
    )  # repair at origin: not yet before it
    assert f.loc[ts("2024-01-15"), "days_since_repair"] == pytest.approx(5.0)


def test_degradation_raises_vibration_ratio():
    f = build_maintenance_features(readings(days=120, degrade_from=95), EMPTY_LOG)
    f = f.set_index("origin")
    assert f.loc[ts("2024-03-01"), "vib_ratio_ref"] == pytest.approx(1.0, abs=0.05)
    assert f.loc[ts("2024-04-25"), "vib_ratio_ref"] > 1.8


# --- Labels -----------------------------------------------------------------------


def _rows(days: int) -> pd.DataFrame:
    return pd.DataFrame({"pump_id": "P1", "origin": pd.date_range("2024-01-01", periods=days)})


def test_labels_window_down_time_and_censoring():
    ev = pd.DataFrame(
        [("F", "pump_failure", "P1", ts("2024-01-10 06:00"), ts("2024-01-12 12:00"), np.nan)],
        columns=EV_COLS,
    )
    out = failure_labels(_rows(30), ev, horizon_days=3, data_end=ts("2024-01-30"))
    y = out.set_index("origin")["y"]
    # failure at Jan 10 06:00 is within (origin, origin+3d] for origins Jan 8, 9, 10
    assert y[y == 1].index.tolist() == [ts("2024-01-08"), ts("2024-01-09"), ts("2024-01-10")]
    # Jan 11 and Jan 12 00:00 are inside the repair window: not at risk
    assert ts("2024-01-11") not in y.index and ts("2024-01-12") not in y.index
    # last origins whose 3-day window passes the data end are censored
    assert out["origin"].max() == ts("2024-01-27")


def test_train_rows_never_have_label_windows_in_validation():
    cfg = MaintenanceConfig.model_validate(
        {
            "dataset": "x",
            "raw": "x",
            "seed": 0,
            "horizon_days": 7,
            "split": {"val_start": "2024-03-01", "test_start": "2024-04-01"},
            "alerts": {"max_false_episodes_per_pump_year": 2, "warn_days": 14, "merge_gap_days": 2},
            "models": {},
        }
    )
    df = _rows(150).assign(y=0)
    parts = split_rows(df, cfg)
    assert (parts["train"]["origin"] + pd.Timedelta(days=7) < ts("2024-03-01")).all()
    assert (parts["val"]["origin"] + pd.Timedelta(days=7) < ts("2024-04-01")).all()


# --- Event metrics ------------------------------------------------------------------


def test_event_metrics_lead_time_and_false_alerts():
    frame = _rows(100)
    failures = pd.DataFrame(
        [("F", "pump_failure", "P1", ts("2024-02-20 08:00"), ts("2024-02-22"), np.nan)],
        columns=EV_COLS,
    )
    o = frame["origin"]
    alert = ((o >= ts("2024-02-15")) & (o <= ts("2024-02-20"))) | (
        (o >= ts("2024-03-20")) & (o <= ts("2024-03-21"))
    )
    r = event_metrics(frame, alert.to_numpy(), failures, warn_days=14, merge_gap_days=2)
    assert r["caught"] == 1
    assert r["median_lead_days"] == pytest.approx(5 + 8 / 24, abs=0.05)  # reported to 0.1 day
    assert r["alert_episodes"] == 2 and r["false_episodes"] == 1
