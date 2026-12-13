"""Chronological train / validation / test splits for time series.

Rows are assigned by TARGET time, never shuffled:

    |---- train ----| embargo |---- validation ----| embargo |---- test ----|
                    ^ val_start                             ^ test_start

- Train always lies in the past of validation, and validation in the past of
  test. This mirrors deployment: we always predict the future from the past.
- Assigning by target time guarantees that no training target falls inside
  the validation or test period.
- The embargo drops rows whose target is just before the next split.
  Neighbouring hours are strongly correlated, and the embargo keeps the
  evaluation from being flattered by near-duplicates of training rows.

Roles: train fits models, validation chooses between models and settings,
and test is used ONCE, at the end, to report the final number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def chronological_split(
    target_time: pd.Series,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    embargo: pd.Timedelta,
) -> pd.Series:
    """Return 'train' / 'val' / 'test' / 'embargo' for each row."""
    if not val_start < test_start:
        raise ValueError("val_start must be before test_start")
    t = pd.to_datetime(target_time)
    split = np.select(
        [
            t < val_start - embargo,
            t < val_start,
            t < test_start - embargo,
            t < test_start,
        ],
        ["train", "embargo", "val", "embargo"],
        default="test",
    )
    return pd.Series(split, index=target_time.index, name="split")
