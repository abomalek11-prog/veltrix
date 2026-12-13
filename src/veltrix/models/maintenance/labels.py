"""Labels for "will this pump fail within the next H days?".

Labels come ONLY from simulator ground truth (truth/scenario_events) and
are joined to features AFTER feature engineering. No feature code reads them.

For a row (pump, origin):
  y = 1   if a pump_failure of that pump STARTS in (origin, origin + H]
  y = 0   otherwise

Rows that are excluded, because a label would be wrong or meaningless:
  - the pump is failed / under repair at the origin: it is not "at risk"
    of failing, it already has.
  - origin + H is after the end of the data (RIGHT-CENSORED): we cannot know
    whether it failed in the unseen part of the window. Calling it 0 would
    teach the model that the final days before the end look "healthy",
    even if the pump was clearly degrading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def failure_labels(
    features: pd.DataFrame, events: pd.DataFrame, horizon_days: int, data_end: pd.Timestamp
) -> pd.DataFrame:
    """Return features plus `y`, with excluded rows removed."""
    fail = events[events["type"] == "pump_failure"]
    h = pd.Timedelta(days=horizon_days)
    df = features.copy()
    df["y"] = 0
    down = np.zeros(len(df), dtype=bool)
    for e in fail.itertuples():
        same = (df["pump_id"] == e.asset_id).to_numpy()
        o = df["origin"]
        df.loc[same & (o < e.start).to_numpy() & (o + h >= e.start).to_numpy(), "y"] = 1
        down |= same & (o >= e.start).to_numpy() & (o < e.end).to_numpy()
    censored = (df["origin"] + h > data_end).to_numpy()
    return df[~down & ~censored].reset_index(drop=True)
