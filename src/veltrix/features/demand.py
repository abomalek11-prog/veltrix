"""Features and targets for zone demand forecasting (Module A).

TARGET: hourly mean of the MEASURED zone inlet flow (FT-<zone>), using only
readings flagged `ok`. Why measured flow and not "true consumption"?
- It is what exists in reality. True consumption is unobservable.
- It is what operations need: the tank and pumps must supply leaks too.
Consequence: leaks are part of the target. A long gradual leak slowly
becomes "normal" for a model that uses recent lags. That matters later,
when forecast residuals feed leak detection (Module B).

FORECAST SETUP (direct strategy):
    at origin hour t we know y[..t] and predict y[t + h]
    one model per horizon h (e.g. 1 h and 24 h).

Every feature uses y at times <= t only. A test perturbs the future and
checks that features do not change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROLLING_WINDOWS_H = (24, 168)
SEASONAL_LAGS_H = (24, 168)  # same hour yesterday / last week (relative to TARGET)
MIN_OK_READINGS_PER_HOUR = 2  # of 4 at 15-min resolution


def hourly_zone_flow(validated: pd.DataFrame, sensors: pd.DataFrame) -> pd.DataFrame:
    """Hourly mean zone inflow from trusted readings. index=hour, columns=zone_id.

    An hour with fewer than 2 trusted readings becomes NaN: a mean of one
    reading is too noisy to use as a training target.
    """
    return hourly_zone_metric(validated, sensors, "flow")


def hourly_zone_metric(validated: pd.DataFrame, sensors: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Hourly mean of one zone-level metric (flow, pressure) from trusted readings."""
    zone_sensors = sensors[(sensors["asset_type"] == "zone") & (sensors["metric"] == metric)]
    sensor_to_zone = dict(zip(zone_sensors["sensor_id"], zone_sensors["asset_id"], strict=True))

    df = validated[validated["sensor_id"].astype(str).isin(sensor_to_zone)].copy()
    df["zone"] = df["sensor_id"].astype(str).map(sensor_to_zone)
    df["hour"] = df["timestamp"].dt.floor("h")
    df["trusted"] = df["value"].where(df["quality_flag"].astype(str) == "ok")

    g = df.groupby(["hour", "zone"])["trusted"].agg(["mean", "count"])
    hourly = g["mean"].where(g["count"] >= MIN_OK_READINGS_PER_HOUR).unstack("zone")
    # Reindex to a complete hourly grid, so shift(k) always means "k hours ago".
    full = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h", name="hour")
    return hourly.reindex(full)


def _calendar(times: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Calendar of the TARGET time, as Fourier features.

    sin/cos makes hour 23 and hour 0 neighbours (raw hour 23 vs 0 looks far
    apart to a linear model). Two harmonics per cycle let a linear model draw
    a curve with two peaks, like the morning/evening residential pattern.
    """
    hour = times.hour.to_numpy() + times.minute.to_numpy() / 60
    dow = times.dayofweek.to_numpy()
    doy = times.dayofyear.to_numpy()
    feats = {}
    for k in (1, 2):
        feats[f"hour_sin{k}"] = np.sin(2 * np.pi * k * hour / 24)
        feats[f"hour_cos{k}"] = np.cos(2 * np.pi * k * hour / 24)
    feats["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    feats["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    feats["is_weekend"] = (dow >= 5).astype(float)
    feats["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feats["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return feats


def make_supervised(hourly: pd.DataFrame, horizon_h: int) -> pd.DataFrame:
    """Long table, one row per (origin hour, zone): features + `target` + keys.

    Columns: origin, target_time, zone, <features...>, target
    """
    if horizon_h < 1:
        raise ValueError("horizon_h must be >= 1")
    frames = []
    for zone in hourly.columns:
        y = hourly[zone]
        f = pd.DataFrame(index=hourly.index)
        f["origin"] = hourly.index
        f["target_time"] = hourly.index + pd.Timedelta(hours=horizon_h)
        f["zone"] = zone

        # Recent history at the origin
        f["y_lag0"] = y
        f["y_lag1"] = y.shift(1)
        f["y_lag2"] = y.shift(2)
        for w in ROLLING_WINDOWS_H:
            # min_periods: tolerate a few missing hours inside the window
            f[f"y_roll{w}"] = y.rolling(w, min_periods=w // 2).mean()

        # Seasonal lags relative to the target. Lag L before the target is
        # (L - h) before the origin, so it is known only if L >= h.
        for lag in SEASONAL_LAGS_H:
            if lag >= horizon_h:
                f[f"y_same_hour_{lag}h_before"] = y.shift(lag - horizon_h)

        for name, values in _calendar(pd.DatetimeIndex(f["target_time"])).items():
            f[name] = values

        f["target"] = y.shift(-horizon_h)  # the ONLY column that looks forward
        frames.append(f)

    out = pd.concat(frames, ignore_index=True)
    # One-hot zone: a global model across zones, with a per-zone offset.
    for zone in hourly.columns:
        out[f"zone_{zone}"] = (out["zone"] == zone).astype(float)
    return out


KEY_COLUMNS = ["origin", "target_time", "zone", "target"]

# ALLOWLIST of feature name patterns. Choosing features by exclusion
# ("everything except the keys") is dangerous: any column added later, even a
# label or a split marker, would silently become a model input.
FEATURE_PREFIXES = ("y_", "hour_", "dow_", "doy_", "is_weekend", "zone_")


def feature_columns(supervised: pd.DataFrame) -> list[str]:
    return [c for c in supervised.columns if c.startswith(FEATURE_PREFIXES)]
