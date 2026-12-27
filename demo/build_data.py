"""Refresh the data embedded in demo/index.html.

Run from the project root (needs the DVC data and an exported model bundle):
    python demo/build_data.py

Everything the page shows as measured, forecast or alarm comes from the
validated telemetry and the production models, on a window of the TEST year
that no model or threshold was fitted on. The real leaks (truth/) are only
used for the "What really happened" switch, never for the alarms.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from veltrix.features.anomaly import build_anomaly_features
from veltrix.features.demand import hourly_zone_flow, hourly_zone_metric, make_supervised
from veltrix.models.anomaly.alarms import alarm_episodes
from veltrix.serving.model_store import ModelStore, load_serving_config

START, END = pd.Timestamp("2029-04-04"), pd.Timestamp("2029-04-13 23:00")
WARM_UP = pd.Timedelta(days=45)  # longest feature memory is 37 days
VALIDATED, TRUTH = Path("data/validated/sim_long"), Path("data/raw/sim_long/truth")
PAGE = Path(__file__).parent / "index.html"
BLOCK = re.compile(r'(<script id="data" type="application/json">)(.*?)(</script>)', re.S)


def _round(values, digits: int) -> list:
    return [None if pd.isna(v) else round(float(v), digits) for v in values]


def build() -> dict:
    hours = pd.date_range(START, END, freq="h")
    telemetry = pd.read_parquet(
        VALIDATED / "telemetry_validated.parquet",
        filters=[
            ("timestamp", ">=", START - WARM_UP),
            ("timestamp", "<", END + pd.Timedelta(hours=1)),
        ],
    )
    sensors = pd.read_parquet(VALIDATED / "sensors.parquet")
    flow = hourly_zone_flow(telemetry, sensors)
    pressure = hourly_zone_metric(telemetry, sensors, "pressure")
    store = ModelStore.from_bundle(load_serving_config("configs/serving.yaml"), "dist/model-bundle")

    leak = store.get("leak-detector")
    feats = build_anomaly_features(flow, pressure)
    out = leak.model.predict(feats[leak.feature_names])
    feats["score"] = np.asarray(out["score"], dtype=float)
    feats["alarm"] = np.asarray(out["alarm"], dtype=bool)
    feats = feats[feats["hour"].isin(hours)]

    forecasts = {}
    for h in (1, 24):
        m = store.get(f"demand-h{h}")
        sup = make_supervised(flow, h)
        sup = sup[sup["target_time"].isin(hours)]
        known = sup["y_lag0"].notna()  # the API also refuses an origin without a reading
        sup["pred"] = np.nan
        sup.loc[known, "pred"] = m.model.predict(sup.loc[known, m.feature_names])
        forecasts[h] = sup.pivot(index="target_time", columns="zone", values="pred").reindex(hours)

    trusted = telemetry[telemetry["quality_flag"].astype(str) == "ok"]
    trusted = trusted[trusted["timestamp"] >= START]
    hourly = (
        trusted.assign(hour=trusted["timestamp"].dt.floor("h"))
        .groupby(["sensor_id", "hour"], observed=True)["value"]
        .mean()
        .unstack("sensor_id")
        .reindex(hours)
    )
    zones = {}
    for z in flow.columns:
        f = feats[feats["zone"] == z].set_index("hour").reindex(hours)
        zones[z] = {
            "flow": _round(flow[z].reindex(hours), 1),
            "last_week": _round(flow[z].shift(168).reindex(hours), 1),
            "pressure": _round(pressure[z].reindex(hours), 1),
            "f1": _round(forecasts[1][z], 1),
            "f24": _round(forecasts[24][z], 1),
            "score": _round(f["score"], 2),
            "night": _round(f["mnf_ratio"], 3),
        }
    episodes = alarm_episodes(feats["hour"], feats["zone"], feats["alarm"])

    def index_of(t: pd.Timestamp) -> int:
        return int((t - START) / pd.Timedelta(hours=1))

    events = pd.read_parquet(TRUTH / "scenario_events.parquet")
    events = events[events["type"].str.startswith("leak")]
    events = events[(events["start"] <= END) & (events["end"] >= START)]
    anomaly = json.loads(Path("reports/anomaly_sim_long.json").read_text(encoding="utf-8"))
    test = anomaly["detectors"]["combined_rule"]["test"]
    return {
        "start": START.isoformat(),
        "hours": len(hours),
        "threshold": round(float(leak.tags["alarm_threshold"]), 3),
        "zones": zones,
        "tanks": {t: _round(hourly[f"LT-{t}"], 2) for t in ("T1", "T2")},
        "pumps": {p: _round(hourly[f"FT-{p}"], 0) for p in ("P1", "P2", "P3", "P4")},
        "alarms": [
            {"zone": e.zone, "from": index_of(e.start), "to": index_of(e.end)}
            for e in episodes.itertuples()
        ],
        "truth": [
            {
                "zone": e.asset_id,
                "type": e.type,
                "from": round((e.start - START) / pd.Timedelta(hours=1), 2),
                "to": round((e.end - START) / pd.Timedelta(hours=1), 2),
                "m3h": round(e.magnitude, 1),
            }
            for e in events.itertuples()
        ],
        "test_year": {
            "events": sum(v["events"] for v in test["by_type"].values()),
            "detected": sum(v["detected"] for v in test["by_type"].values()),
            "false_per_zone_month": test["false_alarms_per_zone_month"],
            "by_type": test["by_type"],
        },
    }


def main() -> None:
    page = PAGE.read_text(encoding="utf-8")
    data = json.dumps(build(), separators=(",", ":"))
    page, n = BLOCK.subn(lambda m: m[1] + data + m[3], page)
    if n != 1:
        raise SystemExit("data block not found in demo/index.html")
    PAGE.write_text(page, encoding="utf-8", newline="\n")
    print(f"{PAGE}: {len(data) / 1024:.0f} KB of data")


if __name__ == "__main__":
    main()
