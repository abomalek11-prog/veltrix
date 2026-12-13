"""Leak-signal features per (zone, hour), for Module B.

A leak adds water that leaves the zone after its inlet meter. So:
- zone inflow goes UP compared with what is normal for that hour,
- zone pressure goes slightly DOWN (more flow -> more pipe friction),
- the effect is clearest at NIGHT, when customers use little water.

Features (all from validated telemetry, all using data at or before hour t):

  flow_resid168      y[t] / y[t-168] - 1      change vs same hour last week
  flow_resid168_6h   6-hour trailing mean of the above (less noisy)
  pressure_resid168  p[t] - p[t-168]           (metres)
  pressure_resid168_6h
  mnf_ratio          last completed night's Minimum Night Flow divided by the
                     median MNF of nights 7..35 days earlier

Why compare with LAST WEEK and nights 7..35 days ago, not "the last few
hours/days"? A persistent leak quickly becomes the new normal for any
short-memory reference (the "absorption" problem of ADR-002). A reference
that skips the most recent week keeps the leak visible for longer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NIGHT_HOURS = (2, 3)  # 02:00-04:00 local time: lowest legitimate demand
MNF_REFERENCE_DAYS = (7, 35)  # reference nights: from 35 to 7 days before
SMOOTH_HOURS = 6

ANOMALY_FEATURES = [
    "flow_resid168",
    "flow_resid168_6h",
    "pressure_resid168",
    "pressure_resid168_6h",
    "mnf_ratio",
]


def minimum_night_flow(hourly_flow: pd.Series) -> pd.Series:
    """Mean flow over the night hours, one value per night.

    Indexed at the moment it becomes KNOWN (end of the night window), so
    as-of joins cannot use a night before it has finished.
    """
    night = hourly_flow[hourly_flow.index.hour.isin(NIGHT_HOURS)]
    per_day = night.groupby(night.index.normalize()).mean()
    per_day.index = per_day.index + pd.Timedelta(hours=max(NIGHT_HOURS) + 1)
    return per_day


def mnf_ratio_hourly(hourly_flow: pd.Series) -> pd.Series:
    mnf = minimum_night_flow(hourly_flow)
    lo, hi = MNF_REFERENCE_DAYS
    # Reference for night d: nights d-35 .. d-7 (shift by 7, window of 29 nights)
    reference = mnf.shift(lo).rolling(hi - lo + 1, min_periods=14).median()
    ratio = mnf / reference
    # As-of join: every hour gets the ratio of the latest night already finished.
    return ratio.reindex(hourly_flow.index, method="ffill")


def build_anomaly_features(
    hourly_flow: pd.DataFrame, hourly_pressure: pd.DataFrame
) -> pd.DataFrame:
    """Long table: hour, zone, <features>."""
    frames = []
    for zone in hourly_flow.columns:
        y = hourly_flow[zone]
        p = hourly_pressure[zone].reindex(y.index)
        f = pd.DataFrame({"hour": y.index, "zone": zone}, index=y.index)
        with np.errstate(divide="ignore", invalid="ignore"):
            f["flow_resid168"] = y / y.shift(168) - 1
        f["flow_resid168_6h"] = f["flow_resid168"].rolling(SMOOTH_HOURS, min_periods=3).mean()
        f["pressure_resid168"] = p - p.shift(168)
        f["pressure_resid168_6h"] = (
            f["pressure_resid168"].rolling(SMOOTH_HOURS, min_periods=3).mean()
        )
        f["mnf_ratio"] = mnf_ratio_hourly(y)
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out[ANOMALY_FEATURES] = out[ANOMALY_FEATURES].replace([np.inf, -np.inf], np.nan)
    return out
