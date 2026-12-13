"""Leak detectors. Each one turns features into a SCORE: higher = more suspicious.

A score alone is not a decision. The alarm threshold is chosen separately
(see alarms.py), from an operational false-alarm budget.

- flow_rule:      6-hour mean of "flow vs same hour last week". Reacts fast to bursts.
- mnf_rule:       Minimum Night Flow vs reference nights. Built for slow leaks.
- combined_rule:  max of the two, each divided by its robust spread on the
                  training data, so "3" means "3 typical deviations" for both.
- isolation_forest: unsupervised ML on all five features. It isolates points
                  that are easy to separate from the rest with random splits.

Note: the rules are ONE-SIDED (only flow increases count), because a leak can
only add flow. Isolation Forest is TWO-SIDED: it also flags drops (outages,
supply failures). Those are real anomalies but not leaks, so against leak
labels they count as false alarms. This is the "anomaly != leak" problem in
numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from veltrix.features.anomaly import ANOMALY_FEATURES


def _robust_scale(x: pd.Series) -> float:
    """MAD * 1.4826 = the std of a normal distribution, but not inflated by outliers."""
    x = x.dropna()
    mad = float(np.median(np.abs(x - np.median(x))))
    return mad * 1.4826 or 1e-9


class FlowRule:
    name = "flow_rule"

    def fit(self, df: pd.DataFrame) -> FlowRule:
        return self  # nothing to learn

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return df["flow_resid168_6h"].fillna(0.0).to_numpy()


class MNFRule:
    name = "mnf_rule"

    def fit(self, df: pd.DataFrame) -> MNFRule:
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return (df["mnf_ratio"] - 1.0).fillna(0.0).to_numpy()


class CombinedRule:
    name = "combined_rule"

    def fit(self, df: pd.DataFrame) -> CombinedRule:
        self.flow_scale_ = _robust_scale(df["flow_resid168_6h"])
        self.mnf_scale_ = _robust_scale(df["mnf_ratio"] - 1.0)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        a = df["flow_resid168_6h"].fillna(0.0).to_numpy() / self.flow_scale_
        b = (df["mnf_ratio"] - 1.0).fillna(0.0).to_numpy() / self.mnf_scale_
        return np.maximum(a, b)


class IsolationForestDetector:
    name = "isolation_forest"

    def __init__(self, seed: int, **params):
        self.model = IsolationForest(random_state=seed, n_jobs=-1, **params)

    @staticmethod
    def _x(df: pd.DataFrame) -> np.ndarray:
        # 0 = "no change vs reference" for residuals; 1 for the ratio. A
        # missing feature then contributes no evidence either way.
        x = df[ANOMALY_FEATURES].copy()
        x["mnf_ratio"] = x["mnf_ratio"].fillna(1.0)
        return x.fillna(0.0).to_numpy()

    def fit(self, df: pd.DataFrame) -> IsolationForestDetector:
        # UNSUPERVISED: labels are never shown to the model. It assumes
        # anomalies are rare in the training data.
        self.model.fit(self._x(df))
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return -self.model.score_samples(self._x(df))  # higher = more anomalous


def build_detectors(seed: int, if_params: dict) -> list:
    return [FlowRule(), MNFRule(), CombinedRule(), IsolationForestDetector(seed, **if_params)]
