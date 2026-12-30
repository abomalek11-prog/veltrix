"""Evaluation of leak detectors against simulated ground truth.

Metrics, from the operator's point of view:

- Event recall:          share of leak events with at least one alarm DURING the leak.
- Detection delay:       hours from leak start to the END of the first alarm hour
                         (median, per type). The alarm of hour 10:00 needs the
                         readings up to 11:00, so it cannot be raised earlier.
- Chance recall:         event recall of the SAME alarms moved to random times.
                         A leak that lasts weeks is "detected" by almost any
                         alarm stream; recall means something only above this.
- Alarm hour share:      share of zone-hours in alarm. The episode metrics do not
                         see how long an alarm lasts: a detector that alarms all
                         the time has one episode, and that episode is "true".
- False alarm rate:      alarm episodes not explained by any leak, per zone per month.
                         This is what makes operators trust or ignore a system.
                         Also given per LEAK-FREE zone-month: during a leak no
                         alarm can be false, so that time flatters the rate.
- Episode precision:     share of alarm episodes that correspond to a real leak.
- Hour-level PR-AUC:     ranking quality of the raw score over all leak hours. It is
                         PESSIMISTIC for change detectors: our references
                         (last week, nights 7-35 days ago) eventually absorb a
                         long leak, so its late hours look normal even though
                         the leak was caught at the start.

An episode counts as "true" if it overlaps a leak of the same zone, or starts
within `grace_h` hours after the repair: the 6-hour smoothing and last-week
reference keep scores high briefly after a leak ends.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from veltrix.models.anomaly.alarms import alarm_episodes

LEAK_TYPES = ("leak_gradual", "leak_burst")
HOURS_PER_MONTH = 730.5


def leak_events(events: pd.DataFrame) -> pd.DataFrame:
    return events[events["type"].isin(LEAK_TYPES)]


def leak_active(hours: pd.Series, zones: pd.Series, events: pd.DataFrame) -> np.ndarray:
    """True where hour [h, h+1) overlaps a leak of that zone."""
    h = hours.to_numpy()
    z = zones.to_numpy()
    active = np.zeros(len(h), dtype=bool)
    one_h = np.timedelta64(1, "h")
    for e in leak_events(events).itertuples():
        active |= (
            (z == e.asset_id) & (h < e.end.to_datetime64()) & (h + one_h > e.start.to_datetime64())
        )
    return active


def chance_recall(
    frame: pd.DataFrame, alarm: np.ndarray, leaks: pd.DataFrame, n: int = 500, seed: int = 0
) -> dict[str, np.ndarray]:
    """Per leak type: events found per trial when each zone's alarms move to a random time.

    The shift is circular, so the number and the length of the alarms stay the
    same and only their timing is lost. `p` is the share of shifts that detect
    at least as many events as `detected` does; near 0 means the timing matters.
    """
    rng = np.random.default_rng(seed)
    one_h = np.timedelta64(1, "h")
    hits: dict[str, np.ndarray] = {k: np.zeros(n) for k in LEAK_TYPES}
    for zone, idx in frame.groupby("zone").indices.items():
        order = idx[np.argsort(frame["hour"].to_numpy()[idx])]
        hours = frame["hour"].to_numpy()[order]
        a = np.asarray(alarm)[order].astype(int)
        ev = leaks[leaks["asset_id"] == zone]
        if not len(ev) or len(a) < 2:
            continue
        lo = np.searchsorted(hours, ev["start"].to_numpy() - one_h, side="right")
        hi = np.searchsorted(hours, ev["end"].to_numpy(), side="left")
        kinds = ev["type"].to_numpy()
        for i, shift in enumerate(rng.integers(1, len(a), size=n)):
            cum = np.concatenate([[0], np.cumsum(np.roll(a, shift))])
            found = cum[hi] > cum[lo]
            for k in LEAK_TYPES:
                hits[k][i] += found[kinds == k].sum()
    return hits


def _overlaps(start, end, ev: pd.DataFrame) -> pd.DataFrame:
    return ev[(ev["start"] < end) & (ev["end"] > start)]


def evaluate_alarms(
    frame: pd.DataFrame,
    alarm: np.ndarray,
    events: pd.DataFrame,
    zone_related_assets: dict[str, list[str]],
    merge_gap_h: int = 3,
    grace_h: int = 24,
    chance_shifts: int = 0,
) -> dict:
    """frame: columns hour, zone (one row per zone-hour of the evaluated period)."""
    # An empty events table has object columns; force datetimes so the
    # comparisons below work for periods with no events at all.
    events = events.astype({"start": "datetime64[ns]", "end": "datetime64[ns]"})
    period_start = frame["hour"].min()
    period_end = frame["hour"].max() + pd.Timedelta(hours=1)
    zone_months = (
        frame["zone"].nunique() * (period_end - period_start) / pd.Timedelta(hours=HOURS_PER_MONTH)
    )

    leaks = _overlaps(period_start, period_end, leak_events(events))
    episodes = alarm_episodes(frame["hour"], frame["zone"], pd.Series(alarm), merge_gap_h)

    # --- Episodes: true or false, and what explains the false ones ---------
    grace = pd.Timedelta(hours=grace_h)
    causes = []
    for ep in episodes.itertuples():
        zone_leaks = leaks[leaks["asset_id"] == ep.zone]
        if len(zone_leaks[(zone_leaks["start"] < ep.end) & (zone_leaks["end"] + grace > ep.start)]):
            causes.append("leak")
            continue
        related = _overlaps(
            ep.start, ep.end, events[events["asset_id"].isin(zone_related_assets[ep.zone])]
        )
        types = set(related["type"])
        if types & {"sensor_stuck", "sensor_drift"}:
            causes.append("sensor_fault")
        elif "comm_loss" in types:
            causes.append("comm_loss")
        elif types & {"pump_failure", "pump_degradation"}:
            causes.append("pump_event")
        else:
            causes.append("unexplained")
    episodes["cause"] = causes
    n_false = int((episodes["cause"] != "leak").sum())
    # Hours in which an alarm could be false: no leak of the zone, no grace period.
    h, z = frame["hour"].to_numpy(), frame["zone"].to_numpy()
    covered = np.zeros(len(frame), dtype=bool)
    for e in leaks.itertuples():
        covered |= (
            (z == e.asset_id)
            & (h < (e.end + grace).to_datetime64())
            & (h + np.timedelta64(1, "h") > e.start.to_datetime64())
        )
    free_zone_months = max((~covered).sum() / HOURS_PER_MONTH, 1e-9)

    # --- Events: detected? how fast? ---------------------------------------
    alarm_hours = frame.loc[alarm, ["hour", "zone"]]
    one_h = pd.Timedelta(hours=1)
    by_chance = chance_recall(frame, alarm, leaks, chance_shifts) if chance_shifts else None
    per_type: dict[str, dict] = {}
    for kind in LEAK_TYPES:
        ev = leaks[leaks["type"] == kind]
        delays = []
        for e in ev.itertuples():
            hit = alarm_hours[
                (alarm_hours["zone"] == e.asset_id)
                & (alarm_hours["hour"] + pd.Timedelta(hours=1) > e.start)
                & (alarm_hours["hour"] < e.end)
            ]
            if len(hit):
                delays.append((hit["hour"].min() + one_h - e.start) / one_h)
        per_type[kind] = {
            "events": len(ev),
            "detected": len(delays),
            "recall": round(len(delays) / len(ev), 3) if len(ev) else None,
            "median_delay_h": round(float(np.median(delays)), 1) if delays else None,
        }
        if by_chance is not None and len(ev):
            per_type[kind]["chance_recall"] = round(float(by_chance[kind].mean()) / len(ev), 3)
            per_type[kind]["chance_p"] = round(float((by_chance[kind] >= len(delays)).mean()), 3)

    all_events = sum(v["events"] for v in per_type.values())
    all_detected = sum(v["detected"] for v in per_type.values())
    return {
        "episodes": len(episodes),
        "false_episodes": n_false,
        "episode_precision": round(1 - n_false / len(episodes), 3) if len(episodes) else None,
        "false_alarms_per_zone_month": round(n_false / zone_months, 3),
        "false_alarms_per_leak_free_zone_month": round(n_false / free_zone_months, 3),
        "alarm_hours_share": round(float(np.mean(alarm)), 4) if len(frame) else None,
        "event_recall": round(all_detected / all_events, 3) if all_events else None,
        "burst_recall": per_type["leak_burst"]["recall"],
        "gradual_recall": per_type["leak_gradual"]["recall"],
        "by_type": per_type,
        "false_alarm_causes": episodes.loc[episodes["cause"] != "leak", "cause"]
        .value_counts()
        .to_dict(),
    }


def hour_level_pr_auc(scores: np.ndarray, active: np.ndarray) -> float | None:
    return float(average_precision_score(active, scores)) if active.any() else None


def choose_threshold(
    frame: pd.DataFrame,
    scores: np.ndarray,
    events: pd.DataFrame,
    zone_related_assets: dict[str, list[str]],
    max_false_alarms_per_zone_month: float,
    merge_gap_h: int = 3,
) -> float:
    """Lowest threshold (= highest recall) whose false-alarm rate fits the budget.

    Uses VALIDATION labels: this is supervised calibration of an unsupervised
    score, and must never be done on the test period.

    Binary search over candidate thresholds (~8 evaluations instead of 120).
    It assumes false alarms fall as the threshold rises. That is nearly but
    not strictly true: raising a threshold can split one episode into two.
    """
    candidates = np.unique(np.quantile(scores, np.linspace(0.80, 0.9999, 200)))

    def fits(i: int) -> bool:
        r = evaluate_alarms(frame, scores > candidates[i], events, zone_related_assets, merge_gap_h)
        return r["false_alarms_per_zone_month"] <= max_false_alarms_per_zone_month

    lo, hi = 0, len(candidates) - 1
    if not fits(hi):
        return float(candidates[hi])
    while lo < hi:
        mid = (lo + hi) // 2
        if fits(mid):
            hi = mid
        else:
            lo = mid + 1
    return float(candidates[lo])
