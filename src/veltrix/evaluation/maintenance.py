"""Evaluation of pump failure-risk models.

Two views, because they answer different questions:

1. Row level (each pump-day is a prediction):
   - ROC-AUC: ranking quality. Can look excellent with rare positives,
     because it is dominated by the many easy negatives.
   - PR-AUC: ranking quality focused on the rare positive class. Compare it
     with the base rate (the PR-AUC of a random score).
   - Brier score + reliability table: are the PROBABILITIES honest? If the
     model says 30 %, do about 30 % of those pump-days really precede a
     failure? Needed for inspection prioritisation and cost decisions.

2. Event level (what maintenance planners see):
   - Alert episodes: consecutive alert days of one pump = one work order.
   - Failures caught: an alert episode starts within `warn_days` before the
     failure (and before it).
   - Lead time: days from the first such alert to the failure. Longer lead
     time = time to order parts and schedule the repair.
   - False alert episodes per pump-year: alerts with no failure following.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

DAYS_PER_YEAR = 365.25


def row_metrics(y: np.ndarray, score: np.ndarray, is_probability: bool) -> dict:
    out = {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "base_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "brier": None,
        "reliability": None,
    }
    if is_probability:
        out["brier"] = round(float(brier_score_loss(y, score)), 5)
        out["reliability"] = reliability_table(y, score)
    return out


def reliability_table(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Mean predicted probability vs observed frequency, per probability bin."""
    edges = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0001]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < hi)
        if m.sum():
            rows.append(
                {
                    "bin": f"[{lo:.2f}, {min(hi, 1):.2f})",
                    "n": int(m.sum()),
                    "mean_predicted": round(float(p[m].mean()), 4),
                    "observed_rate": round(float(y[m].mean()), 4),
                }
            )
    return rows


def alert_episodes(frame: pd.DataFrame, alert: np.ndarray, merge_gap_days: int) -> pd.DataFrame:
    df = frame.loc[alert, ["pump_id", "origin"]].sort_values(["pump_id", "origin"])
    rows = []
    gap = pd.Timedelta(days=merge_gap_days + 1)
    for pump, g in df.groupby("pump_id"):
        o = g["origin"]
        new = o.diff().isna() | (o.diff() > gap)
        for _, ep in g.groupby(new.cumsum()):
            rows.append((pump, ep["origin"].min(), ep["origin"].max()))
    return pd.DataFrame(rows, columns=["pump_id", "start", "last"])


def event_metrics(
    frame: pd.DataFrame,
    alert: np.ndarray,
    failures: pd.DataFrame,
    warn_days: int,
    merge_gap_days: int,
) -> dict:
    """frame: pump_id, origin for the evaluated rows. failures: truth pump_failure events."""
    start, end = frame["origin"].min(), frame["origin"].max()
    fails = failures[
        (failures["start"] > start) & (failures["start"] <= end + pd.Timedelta(days=1))
    ]
    episodes = alert_episodes(frame, alert, merge_gap_days)
    warn = pd.Timedelta(days=warn_days)

    true_ep = np.zeros(len(episodes), dtype=bool)
    leads = []
    for f in fails.itertuples():
        m = (
            (episodes["pump_id"] == f.asset_id)
            & (episodes["start"] < f.start)
            & (episodes["last"] >= f.start - warn)
        ).to_numpy()
        true_ep |= m
        if m.any():
            first = max(episodes.loc[m, "start"].min(), f.start - warn)
            leads.append((f.start - first) / pd.Timedelta(days=1))

    pump_years = frame.groupby("pump_id")["origin"].agg(lambda o: (o.max() - o.min()).days).sum()
    pump_years = max(pump_years / DAYS_PER_YEAR, 1e-9)
    n_false = int((~true_ep).sum())
    return {
        "failures": len(fails),
        "caught": len(leads),
        "event_recall": round(len(leads) / len(fails), 3) if len(fails) else None,
        "median_lead_days": round(float(np.median(leads)), 1) if leads else None,
        "alert_episodes": len(episodes),
        "false_episodes": n_false,
        "false_episodes_per_pump_year": round(n_false / pump_years, 2),
        # The episode counts do not see how long an alert lasts: one that never
        # ends is a single episode and "catches" every failure.
        "alert_days_share": round(float(np.mean(alert)), 4) if len(frame) else None,
    }


def choose_threshold(
    frame: pd.DataFrame,
    score: np.ndarray,
    failures: pd.DataFrame,
    budget_per_pump_year: float,
    warn_days: int,
    merge_gap_days: int,
) -> float:
    """Most sensitive threshold whose false-alert rate on VALIDATION fits the budget."""
    for thr in np.unique(np.quantile(score, np.linspace(0.80, 0.999, 150))):
        r = event_metrics(frame, score > thr, failures, warn_days, merge_gap_days)
        if r["false_episodes_per_pump_year"] <= budget_per_pump_year:
            return float(thr)
    return float(np.max(score))
