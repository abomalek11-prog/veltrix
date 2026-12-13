"""Daily pump-condition features, for Module C (predictive maintenance).

One row per (pump, origin). `origin` is midnight at the END of a day: the
moment that day's data is complete and a prediction can be made. Every
feature uses only readings before `origin` and maintenance records dated
before `origin`.

Condition only shows while a pump RUNS (a stopped pump has no load, so no
wear vibration and no heat). Daily aggregates are therefore computed over
running readings only. A standby pump that did not run that day gets NaN:
"no evidence", not "healthy".

Features:
  run_hours, run_hours_7d      how much the pump worked
  vib_run, vib_7d              vibration while running (mm/s, absolute ISO scale)
  vib_delta_7d                 vib_7d minus its value 7 days earlier (trend)
  vib_ratio_ref                vib_7d / the pump's own reference
  temp_7d, temp_delta_7d       bearing temperature while running, and its trend
  se_ratio_ref                 specific energy (kWh per m3) vs the pump's own
                               reference. A worn pump uses more power per m3.
  days_since_repair            age since the last repair in the maintenance log

The reference for "ratio" features is the median of days 30..90 before the
origin. Skipping the last 30 days keeps an ongoing degradation (14-60 days)
from becoming its own reference, the same idea as Module B's reference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REF_SKIP_DAYS = 30
REF_WINDOW_DAYS = 61  # days 30..90 before the origin
METRICS = ("flow", "power", "vibration", "temperature")

MAINTENANCE_FEATURES = [
    "run_hours",
    "run_hours_7d",
    "vib_run",
    "vib_7d",
    "vib_delta_7d",
    "vib_ratio_ref",
    "temp_7d",
    "temp_delta_7d",
    "se_ratio_ref",
    "days_since_repair",
]


def pump_readings(validated: pd.DataFrame, sensors: pd.DataFrame) -> pd.DataFrame:
    """Wide table: timestamp, pump_id, flow, power, vibration, temperature (ok readings only)."""
    ps = sensors[sensors["asset_type"] == "pump"]
    df = validated[validated["sensor_id"].astype(str).isin(set(ps["sensor_id"]))]
    df = df[df["quality_flag"].astype(str) == "ok"]
    meta = ps.set_index("sensor_id")[["asset_id", "metric"]]
    sid = df["sensor_id"].astype(str)
    long = pd.DataFrame(
        {
            "timestamp": df["timestamp"].to_numpy(),
            "pump_id": sid.map(meta["asset_id"]).to_numpy(),
            "metric": sid.map(meta["metric"]).to_numpy(),
            "value": df["value"].to_numpy(),
        }
    )
    wide = long.pivot_table(
        index=["timestamp", "pump_id"], columns="metric", values="value", aggfunc="first"
    )
    return wide.reindex(columns=list(METRICS)).reset_index()


def daily_pump_stats(readings: pd.DataFrame, step_hours: float = 0.25) -> pd.DataFrame:
    r = readings.copy()
    r["running"] = r["flow"] > 0
    r["day"] = r["timestamp"].dt.floor("D")
    run = r[r["running"]]
    g_all = r.groupby(["pump_id", "day"])
    g_run = run.groupby(["pump_id", "day"])
    out = pd.DataFrame({"run_hours": g_all["running"].sum() * step_hours})
    out["vib_run"] = g_run["vibration"].mean()
    out["temp_run"] = g_run["temperature"].mean()
    # Energy per volume: sum(power) / sum(flow) over the same running readings.
    both = run.dropna(subset=["power", "flow"])
    gb = both.groupby(["pump_id", "day"])
    out["spec_energy"] = gb["power"].sum() / gb["flow"].sum()
    return out


def _reference(x: pd.Series) -> pd.Series:
    return x.shift(REF_SKIP_DAYS).rolling(REF_WINDOW_DAYS, min_periods=10).median()


def _days_since_repair(origins: pd.DatetimeIndex, repairs: pd.Series) -> np.ndarray:
    """Point-in-time: only repairs dated strictly before the origin count."""
    rep = np.sort(repairs.to_numpy(dtype="datetime64[ns]"))
    o = origins.to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(rep, o, side="left") - 1
    out = np.full(len(o), np.nan)
    has = idx >= 0
    out[has] = (o[has] - rep[idx[has]]) / np.timedelta64(1, "D")
    return out


def build_maintenance_features(
    readings: pd.DataFrame, maintenance_log: pd.DataFrame
) -> pd.DataFrame:
    """Long table: pump_id, origin, <MAINTENANCE_FEATURES>."""
    daily = daily_pump_stats(readings)
    frames = []
    for pump, d in daily.groupby(level="pump_id"):
        d = d.droplevel("pump_id")
        full = pd.date_range(d.index.min(), d.index.max(), freq="D")
        d = d.reindex(full)
        f = pd.DataFrame(index=full)
        f["run_hours"] = d["run_hours"]
        f["run_hours_7d"] = d["run_hours"].rolling(7, min_periods=4).mean()
        f["vib_run"] = d["vib_run"]
        f["vib_7d"] = d["vib_run"].rolling(7, min_periods=2).mean()
        f["vib_delta_7d"] = f["vib_7d"] - f["vib_7d"].shift(7)
        f["vib_ratio_ref"] = f["vib_7d"] / _reference(d["vib_run"])
        f["temp_7d"] = d["temp_run"].rolling(7, min_periods=2).mean()
        f["temp_delta_7d"] = f["temp_7d"] - f["temp_7d"].shift(7)
        se_7d = d["spec_energy"].rolling(7, min_periods=2).mean()
        f["se_ratio_ref"] = se_7d / _reference(d["spec_energy"])
        # The day's data is complete at the next midnight: that is the origin.
        f.index = f.index + pd.Timedelta(days=1)
        repairs = maintenance_log.loc[
            (maintenance_log["pump_id"] == pump) & (maintenance_log["action"] == "repair"), "date"
        ]
        f["days_since_repair"] = _days_since_repair(f.index, repairs)
        f.insert(0, "origin", f.index)
        f.insert(0, "pump_id", pump)
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    # A power meter stuck at 0 is not flagged (0 is a legitimate "off" value,
    # see validation's stuck_ignore), so specific energy can be 0 and a ratio
    # against a 0 reference becomes inf. inf is "no usable evidence": NaN.
    out[MAINTENANCE_FEATURES] = out[MAINTENANCE_FEATURES].replace([np.inf, -np.inf], np.nan)
    return out
