"""Row-level quality flags and dataset-level quality report.

Each telemetry row gets exactly one flag, by priority:

    missing  >  out_of_range  >  stuck  >  ok

- missing      value is null.
- out_of_range value outside the physical limits of its sensor/metric.
- stuck        part of a run of >= N identical consecutive readings.
               Real sensors always show some noise, so a perfectly flat
               signal means the instrument (or its data link) has frozen.
               Values that can legitimately repeat (0 flow from a stopped
               pump) are excluded. A sensor stuck AT zero is therefore not
               detectable by this rule: a documented blind spot.

Flags describe trust in a READING. They do not say anything about the
network itself; that is the anomaly detector's job.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
import pandas as pd

from veltrix.data.config import ValidationConfig


class QualityFlag(StrEnum):
    OK = "ok"
    MISSING = "missing"
    OUT_OF_RANGE = "out_of_range"
    STUCK = "stuck"


def _codes(col: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """Integer code per row + the unique labels. Categorical columns already
    store this, so it is free. Comparing ints is far faster than strings."""
    if isinstance(col.dtype, pd.CategoricalDtype):
        return col.cat.codes.to_numpy(), col.cat.categories
    codes, uniques = pd.factorize(col)
    return codes, pd.Index(uniques)


def _out_of_range(telemetry: pd.DataFrame, cfg: ValidationConfig) -> np.ndarray:
    # Limits are computed once per sensor (a few dozen), then broadcast to all
    # rows with .map(). Looping over 2M rows in Python would take seconds.
    pairs = telemetry[["sensor_id", "metric"]].drop_duplicates().astype(str)
    lo_map, hi_map = {}, {}
    for s, m in pairs.itertuples(index=False):
        lo_s, hi_s = cfg.range_for(s, m)
        lo_map[s] = -np.inf if lo_s is None else lo_s
        hi_map[s] = np.inf if hi_s is None else hi_s
    codes, uniques = _codes(telemetry["sensor_id"])
    lo = np.array([lo_map[str(u)] for u in uniques])[codes]
    hi = np.array([hi_map[str(u)] for u in uniques])[codes]
    v = telemetry["value"].to_numpy()
    with np.errstate(invalid="ignore"):  # NaN comparisons are handled by 'missing'
        return (v < lo) | (v > hi)


def _stuck(telemetry: pd.DataFrame, cfg: ValidationConfig) -> np.ndarray:
    """Flag every reading inside a run of identical values per sensor.

    Run-length encoding, vectorised:
      1. sort by sensor and time
      2. a new run starts when the sensor changes, the value changes, or the value is NaN
      3. run_id = cumulative count of run starts; run length = size of each run_id
    """
    sid_all, _ = _codes(telemetry["sensor_id"])
    met_all, metrics = _codes(telemetry["metric"])
    order = np.lexsort((telemetry["timestamp"].to_numpy(), sid_all))

    v = telemetry["value"].to_numpy()[order]
    sid = sid_all[order]
    met = met_all[order]
    same_as_prev = np.zeros(len(v), dtype=bool)
    same_as_prev[1:] = (v[1:] == v[:-1]) & (sid[1:] == sid[:-1])  # NaN == NaN is False
    run_id = np.cumsum(~same_as_prev)
    run_len = np.bincount(run_id)[run_id]

    rules = [cfg.metrics[str(m)] for m in metrics]
    min_run = np.array([r.stuck_min_run for r in rules])[met]
    ignored = np.zeros(len(v), dtype=bool)
    for code, r in enumerate(rules):
        if r.stuck_ignore:
            ignored |= (met == code) & np.isin(v, r.stuck_ignore)

    flag_sorted = (run_len >= min_run) & ~np.isnan(v) & ~ignored
    flag = np.empty(len(v), dtype=bool)
    flag[order] = flag_sorted  # back to the original row order
    return flag


def assign_quality_flags(telemetry: pd.DataFrame, cfg: ValidationConfig) -> pd.DataFrame:
    """Return a copy of telemetry with a `quality_flag` column. Values are never changed."""
    missing = telemetry["value"].isna().to_numpy()
    out_of_range = _out_of_range(telemetry, cfg)
    stuck = _stuck(telemetry, cfg)

    flag = np.select(
        [missing, out_of_range, stuck],
        [QualityFlag.MISSING.value, QualityFlag.OUT_OF_RANGE.value, QualityFlag.STUCK.value],
        default=QualityFlag.OK.value,
    )
    out = telemetry.copy()
    out["quality_flag"] = pd.Categorical(flag, categories=[f.value for f in QualityFlag])
    return out


def completeness(telemetry: pd.DataFrame, freq_minutes: int) -> pd.DataFrame:
    """Rows that should exist but don't (implicit missingness).

    A null value is EXPLICIT missingness: the row is there, the value is not.
    In real systems, readings are often simply absent: no row at all. Flags
    cannot catch that, so we count expected vs. present timestamps per sensor.
    """
    t = telemetry["timestamp"]
    expected = int((t.max() - t.min()) / pd.Timedelta(minutes=freq_minutes)) + 1
    present = telemetry.groupby("sensor_id", observed=True)["timestamp"].nunique()
    return pd.DataFrame(
        {"expected_rows": expected, "present_rows": present, "absent_rows": expected - present}
    )


def quality_report(flagged: pd.DataFrame, freq_minutes: int) -> dict:
    flags = flagged["quality_flag"].value_counts().reindex([f.value for f in QualityFlag])
    per_sensor = (
        pd.crosstab(flagged["sensor_id"], flagged["quality_flag"], normalize="index")
        .mul(100)
        .round(3)
    )
    comp = completeness(flagged, freq_minutes)
    return {
        "rows": len(flagged),
        "sensors": int(flagged["sensor_id"].nunique()),
        "time_range": [str(flagged["timestamp"].min()), str(flagged["timestamp"].max())],
        "flag_counts": {k: int(v) for k, v in flags.fillna(0).items()},
        "flag_pct": {
            k: round(100 * float(v) / len(flagged), 4) for k, v in flags.fillna(0).items()
        },
        "per_sensor_pct": per_sensor.to_dict(orient="index"),
        "absent_rows_total": int(comp["absent_rows"].sum()),
    }
