"""How good are our validation rules? Measured against simulator ground truth.

Usage (PowerShell):
    python -m veltrix.evaluation.quality_rules --validated data/validated/sim_v1 \
        --truth data/raw/sim_v1/truth --out reports/quality_rules_sim_v1.json

Two levels of evaluation:

- Reading level: every non-missing reading is a "positive" if it lies inside
  a true `sensor_stuck` window of its sensor. Precision answers "when we flag
  stuck, how often is it really stuck?". Recall answers "what share of stuck
  readings did we flag?".
- Event level: an event counts as detected if at least one of its readings
  is flagged. Operators care about events ("sensor X froze"), not single rows.

Caveat on detection delay: the batch rule flags a whole run retroactively,
including its first reading. A live system only knows a run is long enough
after `stuck_min_run` readings, so the ONLINE delay is (stuck_min_run - 1)
steps, regardless of what the batch flags show.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _window_mask(df: pd.DataFrame, events: pd.DataFrame) -> np.ndarray:
    """True for rows of a sensor that fall inside one of that sensor's events."""
    mask = np.zeros(len(df), dtype=bool)
    sid = df["sensor_id"].astype(str).to_numpy()
    ts = df["timestamp"].to_numpy()
    for e in events.itertuples():
        mask |= (sid == e.asset_id) & (ts >= e.start.to_datetime64()) & (ts < e.end.to_datetime64())
    return mask


def _safe_div(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def evaluate_stuck_rule(
    flagged: pd.DataFrame, events: pd.DataFrame, min_run_steps: int = 8
) -> dict:
    stuck_events = events[events["type"] == "sensor_stuck"]
    present = flagged["quality_flag"].astype(str) != "missing"
    df = flagged[present].reset_index(drop=True)

    truth = _window_mask(df, stuck_events)
    pred = (df["quality_flag"].astype(str) == "stuck").to_numpy()
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())

    detected, detectable = [], []
    min_run = int(min_run_steps)
    for e in stuck_events.itertuples():
        m = _window_mask(df, stuck_events[stuck_events["event_id"] == e.event_id])
        detected.append(bool((m & pred).any()))
        # An event with fewer observed readings than the rule's run length can
        # never be flagged (e.g. it starts just before the data ends).
        detectable.append(int(m.sum()) >= min_run)
    n_detectable = sum(detectable)
    detected_of_detectable = sum(d for d, ok in zip(detected, detectable, strict=True) if ok)

    fp_by_metric = df.loc[~truth & pred, "metric"].astype(str).value_counts().to_dict()

    return {
        "reading_level": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": _safe_div(tp, tp + fp),
            "recall": _safe_div(tp, tp + fn),
        },
        "event_level": {
            "events": len(stuck_events),
            "detected": int(sum(detected)),
            "recall": _safe_div(sum(detected), len(stuck_events)),
            "detectable_events": n_detectable,
            "recall_on_detectable": _safe_div(detected_of_detectable, n_detectable),
            "missed_event_ids": [
                e for e, d in zip(stuck_events["event_id"], detected, strict=True) if not d
            ],
        },
        "false_positives_by_metric": {k: int(v) for k, v in fp_by_metric.items()},
    }


def drift_visibility(flagged: pd.DataFrame, events: pd.DataFrame) -> dict:
    """Share of drift events that ANY validation rule notices. Expected: ~0.

    This documents a blind spot rather than a success: drift needs
    cross-sensor or physics-based checks (Phase 2, anomaly detection).
    """
    drift = events[events["type"] == "sensor_drift"]
    noticed = 0
    for e in drift.itertuples():
        m = _window_mask(flagged, drift[drift["event_id"] == e.event_id])
        flags = flagged.loc[m, "quality_flag"].astype(str)
        noticed += int(flags.isin(["out_of_range", "stuck"]).any())
    return {"events": len(drift), "noticed_by_rules": noticed}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate validation rules against ground truth.")
    p.add_argument("--validated", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    flagged = pd.read_parquet(Path(a.validated) / "telemetry_validated.parquet")
    events = pd.read_parquet(Path(a.truth) / "scenario_events.parquet")
    result = {
        "data": "SIMULATED (VELTRIX simulator); not evidence of real-world performance",
        "stuck_rule": evaluate_stuck_rule(flagged, events),
        "drift": drift_visibility(flagged, events),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
