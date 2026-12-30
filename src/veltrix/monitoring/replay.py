"""Replay simulated history against a running API, to exercise the monitoring.

Usage (PowerShell, from the project root; the API must be running):
    python -m veltrix.monitoring.replay --start 2025-10-06 --days 14
    python -m veltrix.monitoring.replay --start 2025-10-06 --days 14 --flow-scale 1.3

--flow-scale multiplies the flow SENT to the API, like a flow meter that lost
its calibration. The stored measurements stay unchanged, so the report can
show both the drift and the loss of accuracy it causes.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from veltrix.features.demand import hourly_zone_flow
from veltrix.monitoring.report import load_config
from veltrix.serving.features import HISTORY_HOURS, LEAK_HISTORY_HOURS

LEAK_EVERY_H = 6


def _values(s: pd.Series, scale: float) -> list[float | None]:
    return [None if np.isnan(v) else round(float(v) * scale, 3) for v in s]


def requests_for(hourly: pd.DataFrame, start: pd.Timestamp, days: int, scale: float):
    """Yield (path, body) for every zone and hour of the window."""
    for origin in pd.date_range(start, periods=24 * days, freq="h"):
        i = hourly.index.get_loc(origin)
        for zone in hourly.columns:
            y = hourly[zone]
            base = {"zone": zone, "origin": origin.isoformat()}
            hist = _values(y.iloc[i + 1 - HISTORY_HOURS : i + 1], scale)
            yield "/v1/forecast/demand", {**base, "history": hist}
            if origin.hour % LEAK_EVERY_H == 5 and i + 1 >= LEAK_HISTORY_HOURS:
                flow = _values(y.iloc[i + 1 - LEAK_HISTORY_HOURS : i + 1], scale)
                yield "/v1/leak/check", {**base, "flow": flow}


def post(url: str, body: dict) -> int:
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
            return r.status
    except urllib.error.HTTPError as e:
        return e.code  # 422 is normal: some hours have no trusted reading


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay simulated history against the API.")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--start", default="2025-10-06")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--flow-scale", type=float, default=1.0)
    ap.add_argument("--config", default="configs/monitoring.yaml")
    a = ap.parse_args(argv)
    data = Path(load_config(a.config).actuals)
    hourly = hourly_zone_flow(
        pd.read_parquet(data / "telemetry_validated.parquet"),
        pd.read_parquet(data / "sensors.parquet"),
    )
    counts: Counter = Counter()
    for path, body in requests_for(hourly, pd.Timestamp(a.start), a.days, a.flow_scale):
        counts[path, post(a.url + path, body)] += 1
    for (path, status), n in sorted(counts.items()):
        print(f"{path:<22} {status}  {n}")
    # Some refusals are expected (hours without readings). None accepted is not.
    return 0 if any(status == 200 for _, status in counts) else 1


if __name__ == "__main__":
    sys.exit(main())
