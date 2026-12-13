"""Ground-truth event records (the `scenario_events` table).

Events describe WHAT HAPPENED in the simulation (a leak, an outage, ...).
They are the source of labels for evaluation and are never joined into
model input features. See docs/03_data_model.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

EVENT_COLUMNS = ["event_id", "type", "asset_id", "start", "end", "magnitude"]


@dataclass(frozen=True)
class Event:
    event_id: str
    type: str
    asset_id: str
    start: pd.Timestamp  # inclusive
    end: pd.Timestamp  # exclusive
    magnitude: float = float("nan")


def events_to_frame(events: list[Event]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(e) for e in events], columns=EVENT_COLUMNS)
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    df["magnitude"] = df["magnitude"].astype(float)
    return df.sort_values(["start", "event_id"], ignore_index=True)
