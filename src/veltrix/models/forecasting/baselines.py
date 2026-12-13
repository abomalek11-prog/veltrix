"""Naive forecasting baselines.

A model that cannot beat these has learned nothing useful, however advanced
it looks. They need no training, and they read the same features the ML
models get, so they obey the same no-future rule.

- persistence:          y[t+h] = y[t]                    "nothing changes"
- seasonal_naive_24h:   y[t+h] = y[t+h-24]               "same hour yesterday"
- seasonal_naive_168h:  y[t+h] = y[t+h-168]              "same hour last week"
"""

from __future__ import annotations

import pandas as pd

BASELINES = {
    "persistence": "y_lag0",
    "seasonal_naive_24h": "y_same_hour_24h_before",
    "seasonal_naive_168h": "y_same_hour_168h_before",
}


def predict_baseline(name: str, supervised: pd.DataFrame) -> pd.Series:
    column = BASELINES[name]
    if column not in supervised.columns:
        raise ValueError(f"Baseline '{name}' is not available at this horizon")
    return supervised[column]


def available_baselines(supervised: pd.DataFrame) -> list[str]:
    return [n for n, c in BASELINES.items() if c in supervised.columns]
