"""Refresh the data embedded in dashboard/index.html.

Run from the project root (needs the DVC data and an exported model bundle):
    python dashboard/build_data.py

Forecasts, leak scores and alarms are the same numbers as on the demo page:
they come from demo/build_data.py. This file adds what an operations view
needs: the network layout, pump condition sensors, tank outflow, the data
quality flags of the validation step, and the history a live API call needs.
The simulator's truth is only used for the "what really happened" switch.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import yaml

from veltrix.features.demand import hourly_zone_flow, hourly_zone_metric
from veltrix.serving.features import LEAK_HISTORY_HOURS

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).parent / "index.html"
BLOCK = re.compile(r'(<script id="data" type="application/json">)(.*?)(</script>)', re.S)
PUMP_SENSORS = {"flow": "FT", "power": "JT", "vibration": "VT", "temperature": "TT"}


def _demo():
    spec = importlib.util.spec_from_file_location("demo_build", ROOT / "demo" / "build_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _round(values, digits: int) -> list:
    return [None if pd.isna(v) else round(float(v), digits) for v in values]


def _episodes(flags: pd.DataFrame, hours: pd.DatetimeIndex) -> list[dict]:
    """Runs of hours in which most readings of a sensor were not trusted."""
    out = []
    for sensor, g in flags.groupby("sensor_id", observed=True):
        bad = g.set_index("hour")["flag"].reindex(hours)
        run = (bad != bad.shift()).cumsum()
        for _, part in bad.groupby(run):
            if pd.notna(part.iloc[0]):
                out.append(
                    {
                        "sensor": sensor,
                        "flag": part.iloc[0],
                        "from": int(hours.get_loc(part.index[0])),
                        "to": int(hours.get_loc(part.index[-1])),
                    }
                )
    return sorted(out, key=lambda e: (e["from"], e["sensor"]))


def build() -> dict:
    demo = _demo()
    data = demo.build()
    start, end = demo.START, demo.END
    hours = pd.date_range(start, end, freq="h")
    warm = pd.Timedelta(hours=LEAK_HISTORY_HOURS - 1)

    telemetry = pd.read_parquet(
        demo.VALIDATED / "telemetry_validated.parquet",
        filters=[
            ("timestamp", ">=", start - warm),
            ("timestamp", "<", end + pd.Timedelta(hours=1)),
        ],
    )
    sensors = pd.read_parquet(demo.VALIDATED / "sensors.parquet")
    telemetry["hour"] = telemetry["timestamp"].dt.floor("h")
    telemetry["flag"] = telemetry["quality_flag"].astype(str)

    # History before the window: with it, the page can send the API the same
    # 37 days a real client would have.
    before = pd.date_range(start - warm, start - pd.Timedelta(hours=1), freq="h")
    flow = hourly_zone_flow(telemetry, sensors).reindex(before)
    pressure = hourly_zone_metric(telemetry, sensors, "pressure").reindex(before)
    data["history"] = {
        z: {"flow": _round(flow[z], 1), "pressure": _round(pressure[z], 1)} for z in flow.columns
    }

    in_window = telemetry[telemetry["timestamp"] >= start]
    trusted = in_window[in_window["flag"] == "ok"]
    hourly = (
        trusted.groupby(["sensor_id", "hour"], observed=True)["value"]
        .mean()
        .unstack("sensor_id")
        .reindex(hours)
    )
    data["pumps"] = {
        p: {
            m: _round(hourly[f"{tag}-{p}"], 2 if m == "vibration" else 1)
            for m, tag in PUMP_SENSORS.items()
        }
        for p in data["pumps"]
    }
    data["tank_out"] = {t: _round(hourly[f"FT-{t}-OUT"], 1) for t in data["tanks"]}

    # A sensor-hour is "not trusted" when more than half of its readings were flagged.
    share = in_window.assign(bad=in_window["flag"] != "ok").groupby(
        ["sensor_id", "hour"], observed=True
    )
    worst = share["flag"].agg(lambda s: s[s != "ok"].mode().iloc[0] if (s != "ok").any() else None)
    flagged = share["bad"].mean().to_frame("share").assign(flag=worst).reset_index()
    data["quality"] = _episodes(flagged[flagged["share"] > 0.5], hours)
    data["sensors"] = [
        {"id": s.sensor_id, "asset": s.asset_id, "metric": s.metric, "unit": s.unit}
        for s in sensors.itertuples()
    ]

    cfg = yaml.safe_load((ROOT / "configs" / "simulator.yaml").read_text(encoding="utf-8"))
    data["network"] = {
        "tanks": [
            {"id": t["tank_id"], "capacity_m3": t["capacity_m3"], "max_level_m": t["max_level_m"]}
            for t in cfg["tanks"]
        ],
        "pumps": [
            {"id": p["pump_id"], "tank": p["tank_id"], "rated_m3h": p["rated_flow_m3h"]}
            for p in cfg["pumps"]
        ],
        "zones": [
            {"id": z["zone_id"], "tank": z["tank_id"], "type": z["type"]} for z in cfg["zones"]
        ],
    }

    events = pd.read_parquet(demo.TRUTH / "scenario_events.parquet")
    events = events[(events["start"] <= end) & (events["end"] >= start)]
    hour = pd.Timedelta(hours=1)
    data["truth"] = [
        {
            "asset": e.asset_id,
            "type": e.type,
            "from": round((e.start - start) / hour, 2),
            "to": round((e.end - start) / hour, 2),
            "m3h": None
            if pd.isna(e.magnitude) or not e.type.startswith("leak")
            else round(e.magnitude, 1),
        }
        for e in events.sort_values("start").itertuples()
    ]

    bundle = json.loads((ROOT / "dist" / "model-bundle" / "bundle.json").read_text("utf-8"))
    data["models"] = {
        key: {
            "name": m.get("registered_name"),
            "version": m.get("version"),
            "reason": m.get("reason"),
        }
        for key, m in bundle["models"].items()
    }
    forecasting = json.loads((ROOT / "reports" / "forecasting_sim_v1.json").read_text("utf-8"))
    maintenance = json.loads((ROOT / "reports" / "maintenance_sim_pm.json").read_text("utf-8"))
    gates = yaml.safe_load((ROOT / "configs" / "quality_gates.yaml").read_text(encoding="utf-8"))
    pump = maintenance["candidates"][maintenance["selected_on_val"]]["test"]["events"]
    limit = next(
        r["value"]
        for r in gates["veltrix-pump-failure"]["absolute"]
        if r["metric"] == "test_false_episodes_per_pump_year"
    )
    data["reports"] = {
        "forecast": {
            str(h["horizon_h"]): {
                k: round(h["candidates"][h["best_model_on_val"]]["test"][k], 3)
                for k in ("wape_pct", "skill_vs_best_baseline")
            }
            for h in forecasting["horizons"]
        },
        "pump": {
            "failures": pump["failures"],
            "caught": pump["caught"],
            "false_per_pump_year": pump["false_episodes_per_pump_year"],
            "limit": limit,
        },
    }
    return data


def main() -> None:
    page = PAGE.read_text(encoding="utf-8")
    # "</" must not appear inside a <script> block, whatever the data holds.
    data = json.dumps(build(), separators=(",", ":")).replace("</", "<\\/")
    page, n = BLOCK.subn(lambda m: m[1] + data + m[3], page)
    if n != 1:
        raise SystemExit("data block not found in dashboard/index.html")
    PAGE.write_text(page, encoding="utf-8", newline="\n")
    print(f"{PAGE}: {len(data) / 1024:.0f} KB of data")


if __name__ == "__main__":
    main()
