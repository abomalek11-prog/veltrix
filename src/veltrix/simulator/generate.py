"""End-to-end dataset generation: config -> demand -> hydraulics -> sensors -> files.

Output layout (one folder per generated dataset):

    <out_dir>/
        telemetry.parquet        model INPUTS  (what SCADA recorded)
        sensors.parquet          sensor metadata
        maintenance_log.parquet  operational records (usable with point-in-time joins)
        manifest.json            lineage: config hash, seed, code version, row counts
        truth/
            scenario_events.parquet   ground-truth events -> LABELS only
            state.parquet             true physical state -> evaluation / QA only

Everything under truth/ must never be used to build model features. Keeping it
in its own folder makes that rule visible and easy to enforce.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

import veltrix
from veltrix.simulator.config import SimulationConfig
from veltrix.simulator.demand import generate_true_demand
from veltrix.simulator.events import events_to_frame
from veltrix.simulator.hydraulics import HydraulicState, simulate_hydraulics
from veltrix.simulator.scenarios import plan_scenarios
from veltrix.simulator.sensors import build_sensor_registry, generate_telemetry


@dataclass(frozen=True)
class SimulatedDataset:
    telemetry: pd.DataFrame
    sensors: pd.DataFrame
    events: pd.DataFrame
    maintenance_log: pd.DataFrame
    state: HydraulicState


def generate_dataset(cfg: SimulationConfig) -> SimulatedDataset:
    consumption = generate_true_demand(cfg)
    sensor_ids = [s.sensor_id for s in build_sensor_registry(cfg)]
    plan = plan_scenarios(cfg, consumption.index, sensor_ids)

    state = simulate_hydraulics(
        cfg,
        consumption,
        leak=plan.leak_m3h,
        pump_health=plan.pump_health,
        pump_available=plan.pump_available,
    )
    telemetry, sensors, outages = generate_telemetry(cfg, state, plan.sensor_faults)
    events = events_to_frame(plan.events + outages)
    return SimulatedDataset(telemetry, sensors, events, plan.maintenance_log, state)


def state_to_frame(state: HydraulicState) -> pd.DataFrame:
    """Flatten HydraulicState into one wide table: columns like 'tank_level_m__T1'."""
    parts = []
    for f in fields(state):
        df = getattr(state, f.name)
        parts.append(df.add_prefix(f"{f.name}__"))
    return pd.concat(parts, axis=1)


def config_hash(cfg: SimulationConfig) -> str:
    """Hash of the *validated* config, so formatting/comment changes don't alter it."""
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def save_dataset(ds: SimulatedDataset, cfg: SimulationConfig, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    (out / "truth").mkdir(parents=True, exist_ok=True)

    ds.telemetry.to_parquet(out / "telemetry.parquet", index=False)
    ds.sensors.to_parquet(out / "sensors.parquet", index=False)
    ds.maintenance_log.to_parquet(out / "maintenance_log.parquet", index=False)
    ds.events.to_parquet(out / "truth" / "scenario_events.parquet", index=False)
    state_to_frame(ds.state).to_parquet(out / "truth" / "state.parquet")

    manifest = {
        "veltrix_version": veltrix.__version__,
        "git_commit": _git_commit(),
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_sha256": config_hash(cfg),
        "config": cfg.model_dump(mode="json"),
        "rows": {
            "telemetry": len(ds.telemetry),
            "sensors": len(ds.sensors),
            "scenario_events": len(ds.events),
            "maintenance_log": len(ds.maintenance_log),
        },
        "events_by_type": ds.events["type"].value_counts().sort_index().to_dict(),
        "time_range": {
            "start": str(ds.telemetry["timestamp"].min()),
            "end": str(ds.telemetry["timestamp"].max()),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
