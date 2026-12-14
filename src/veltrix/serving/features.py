"""Request -> model input, using the SAME feature code as training.

Training/serving skew is the most common silent failure of a deployed model:
the service computes a feature slightly differently from the training job
(another window, another missing-value rule), and predictions degrade with no
error anywhere. Here the service never re-implements a feature. It builds the
same hourly frame that training builds and calls `make_supervised`, then
takes the last row. A test checks that the result equals the training row for
the same history, value for value.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from veltrix.features.anomaly import ANOMALY_FEATURES, build_anomaly_features
from veltrix.features.demand import make_supervised

# make_supervised needs, at the origin hour t:
#   y_roll168               y[t-167 .. t]
#   y_same_hour_168h_before y[t + h - 168], the oldest value, needed for h = 1
# so 168 hourly values ending at the origin cover every horizon.
HISTORY_HOURS = 168


class FeatureError(ValueError):
    """The request is well-formed but cannot be turned into model input."""


def forecast_features(
    zone: str,
    origin: datetime,
    history: list[float | None],
    horizon_h: int,
    feature_names: list[str],
) -> pd.DataFrame:
    """One-row DataFrame with exactly the columns the model was trained on, in order."""
    if len(history) != HISTORY_HOURS:
        raise FeatureError(f"history must have {HISTORY_HOURS} hourly values")
    index = pd.date_range(end=pd.Timestamp(origin), periods=HISTORY_HOURS, freq="h", name="hour")
    values = np.array([np.nan if v is None else v for v in history], dtype=float)
    hourly = pd.DataFrame({zone: values}, index=index)

    row = make_supervised(hourly, horizon_h).iloc[[-1]].copy()

    # With one zone in the frame, make_supervised creates only that zone's
    # one-hot column. The model knows every zone it was trained on: set the rest to 0.
    for col in feature_names:
        if col.startswith("zone_"):
            row[col] = float(col == f"zone_{zone}")

    missing = [c for c in feature_names if c not in row.columns]
    if missing:
        raise FeatureError(f"cannot build model features {missing}")
    return row[feature_names].reset_index(drop=True)


def zones_of(feature_names: list[str]) -> list[str]:
    """Zones a forecasting model was trained on, from its one-hot input columns."""
    return sorted(c.removeprefix("zone_") for c in feature_names if c.startswith("zone_"))


# --- Leak detection ---------------------------------------------------------------

# build_anomaly_features needs, at hour t:
#   flow_resid168_6h   y[t-173 .. t]
#   mnf_ratio          the latest finished night (02:00-04:00) and the 29 nights
#                      from 35 to 7 nights before it. At worst (t = 03:00, so the
#                      latest finished night is yesterday's) the oldest night hour
#                      is t - 36 days - 1 h.
# 37 days of hourly values cover every case.
LEAK_HISTORY_HOURS = 37 * 24


def leak_features(
    zone: str,
    origin: datetime,
    flow: list[float | None],
    pressure: list[float | None] | None,
) -> pd.DataFrame:
    """One-row DataFrame of ANOMALY_FEATURES at `origin`, built with the training code."""
    if len(flow) != LEAK_HISTORY_HOURS:
        raise FeatureError(f"flow must have {LEAK_HISTORY_HOURS} hourly values")
    if pressure is not None and len(pressure) != LEAK_HISTORY_HOURS:
        raise FeatureError(f"pressure must have {LEAK_HISTORY_HOURS} hourly values")
    index = pd.date_range(
        end=pd.Timestamp(origin), periods=LEAK_HISTORY_HOURS, freq="h", name="hour"
    )

    def frame(values: list[float | None] | None) -> pd.DataFrame:
        if values is None:
            arr = np.full(LEAK_HISTORY_HOURS, np.nan)
        else:
            arr = np.array([np.nan if v is None else v for v in values], dtype=float)
        return pd.DataFrame({zone: arr}, index=index)

    feats = build_anomaly_features(frame(flow), frame(pressure))
    return feats[ANOMALY_FEATURES].iloc[[-1]].reset_index(drop=True)
