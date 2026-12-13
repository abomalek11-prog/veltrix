"""From scores to alarms, and from alarms to EPISODES.

Operators do not see hourly scores. They see alarms. Ten consecutive alarm
hours are ONE incident to investigate, not ten. So alarm hours are merged
into episodes per zone (gaps up to `merge_gap_h` are bridged, so one leak
that flickers around the threshold does not produce many tickets).
"""

from __future__ import annotations

import pandas as pd


def alarm_episodes(
    hours: pd.Series, zones: pd.Series, alarm: pd.Series, merge_gap_h: int = 3
) -> pd.DataFrame:
    """Return episodes: zone, start (first alarm hour), end (last alarm hour + 1h)."""
    df = pd.DataFrame(
        {"hour": hours.to_numpy(), "zone": zones.to_numpy(), "alarm": alarm.to_numpy()}
    )
    df = df[df["alarm"]].sort_values(["zone", "hour"])
    rows = []
    gap = pd.Timedelta(hours=merge_gap_h + 1)
    for zone, g in df.groupby("zone"):
        h = g["hour"]
        new_episode = h.diff().isna() | (h.diff() > gap)
        for _, ep in g.groupby(new_episode.cumsum()):
            rows.append((zone, ep["hour"].min(), ep["hour"].max() + pd.Timedelta(hours=1)))
    return pd.DataFrame(rows, columns=["zone", "start", "end"])
