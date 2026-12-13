"""Forecast error metrics.

- MAE:  mean |error|, in m3/h. Easy to explain: "on average we are off by X".
- RMSE: sqrt(mean error^2). Punishes large misses more; operators care about
        big misses at peak hours, when tanks can run low.
- MAPE: mean |error| / |actual|. Undefined at actual = 0 and explodes near
        it, so we only compute it where |actual| >= mape_floor and report
        how many rows were excluded.
- WAPE: sum |error| / sum |actual|. A percentage that stays stable near zero.
        Our main "percent" metric.
- Skill vs baseline: 1 - MAE_model / MAE_baseline. 0 means no better than
        the naive baseline, 0.3 means 30 % lower error, and below 0 means worse.
"""

from __future__ import annotations

import numpy as np


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray, mape_floor: float = 1.0) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt, yp = y_true[ok], y_pred[ok]
    err = yp - yt
    mape_mask = np.abs(yt) >= mape_floor
    return {
        "n": int(ok.sum()),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape_pct": float(100 * np.mean(np.abs(err[mape_mask]) / np.abs(yt[mape_mask])))
        if mape_mask.any()
        else None,
        "mape_excluded_rows": int((~mape_mask).sum()),
        "wape_pct": float(100 * np.sum(np.abs(err)) / np.sum(np.abs(yt))),
        "bias": float(np.mean(err)),  # > 0: we over-forecast on average
    }


def skill(model_mae: float, baseline_mae: float) -> float:
    return 1.0 - model_mae / baseline_mae
