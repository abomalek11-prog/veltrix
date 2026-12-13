"""Sensor layer: turns the TRUE network state into what SCADA would record.

    true state (hydraulics.py)
        -> measurement noise (relative + absolute)
        -> sensor DRIFT faults (slowly growing bias)
        -> low cutoff and quantisation to the instrument's resolution
        -> sensor STUCK faults (output frozen at one value)
        -> isolated dropouts (single lost readings)
        -> communication outages (a whole site goes silent for hours)
        -> long-format telemetry: timestamp, sensor_id, metric, value

Notes
- Values are NOT clipped. A flow meter on a stopped pump can read -0.3 m3/h
  because of noise; real sensors do this too. Deciding what is plausible is
  the job of the validation layer, not the sensor.
- No quality flag is produced here. Flags come from our own validation rules
  later, so the same rules can run on real data in production.
- Outages are ground-truth events and are returned separately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from veltrix.simulator.config import Metric, MetricNoise, SimulationConfig
from veltrix.simulator.events import Event
from veltrix.simulator.hydraulics import HydraulicState
from veltrix.simulator.rng import stream

UNITS = {
    Metric.FLOW: "m3/h",
    Metric.PRESSURE: "m",
    Metric.TANK_LEVEL: "m",
    Metric.POWER: "kW",
    Metric.VIBRATION: "mm/s",
    Metric.TEMPERATURE: "degC",
}


@dataclass(frozen=True)
class SensorSpec:
    sensor_id: str
    asset_id: str  # the site this sensor sits on; an outage silences the whole site
    asset_type: str
    metric: Metric
    state_field: str  # HydraulicState attribute holding the true value
    state_column: str


def build_sensor_registry(cfg: SimulationConfig) -> list[SensorSpec]:
    """Instrument every asset. IDs follow ISA-5.1 style tags:
    FT = flow, PT = pressure, LT = level, JT = power, VT = vibration, TT = temperature.
    """
    specs: list[SensorSpec] = []
    for t in cfg.tanks:
        specs += [
            SensorSpec(
                f"LT-{t.tank_id}", t.tank_id, "tank", Metric.TANK_LEVEL, "tank_level_m", t.tank_id
            ),
            SensorSpec(
                f"FT-{t.tank_id}-OUT", t.tank_id, "tank", Metric.FLOW, "tank_outflow_m3h", t.tank_id
            ),
        ]
    for p in cfg.pumps:
        specs += [
            SensorSpec(
                f"FT-{p.pump_id}", p.pump_id, "pump", Metric.FLOW, "pump_flow_m3h", p.pump_id
            ),
            SensorSpec(
                f"JT-{p.pump_id}", p.pump_id, "pump", Metric.POWER, "pump_power_kw", p.pump_id
            ),
            SensorSpec(
                f"VT-{p.pump_id}",
                p.pump_id,
                "pump",
                Metric.VIBRATION,
                "pump_vibration_mm_s",
                p.pump_id,
            ),
            SensorSpec(
                f"TT-{p.pump_id}",
                p.pump_id,
                "pump",
                Metric.TEMPERATURE,
                "pump_temperature_c",
                p.pump_id,
            ),
        ]
    for z in cfg.zones:
        specs += [
            SensorSpec(
                f"FT-{z.zone_id}", z.zone_id, "zone", Metric.FLOW, "zone_supplied_m3h", z.zone_id
            ),
            SensorSpec(
                f"PT-{z.zone_id}", z.zone_id, "zone", Metric.PRESSURE, "zone_pressure_m", z.zone_id
            ),
        ]
    return specs


def registry_to_frame(specs: list[SensorSpec]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sensor_id": [s.sensor_id for s in specs],
            "asset_id": [s.asset_id for s in specs],
            "asset_type": [s.asset_type for s in specs],
            "metric": [s.metric.value for s in specs],
            "unit": [UNITS[s.metric] for s in specs],
        }
    )


def add_noise(true: np.ndarray, noise: MetricNoise, rng: np.random.Generator) -> np.ndarray:
    n = len(true)
    value = true * (1.0 + noise.relative_std * rng.standard_normal(n))
    return value + noise.absolute_std * rng.standard_normal(n)


def finish(value: np.ndarray, noise: MetricNoise) -> np.ndarray:
    """Low cutoff and quantisation: what the instrument/SCADA finally records."""
    value = value.copy()
    value[np.abs(value) < noise.low_cutoff] = 0.0
    value = np.round(value / noise.resolution) * noise.resolution
    # x * 0.1 in binary floating point gives e.g. -0.6000000000000001.
    # A final decimal round removes that artefact.
    decimals = max(0, -math.floor(math.log10(noise.resolution)) + 1)
    return np.round(value, decimals) + 0.0  # "+ 0.0" turns -0.0 into 0.0


def measure(true: np.ndarray, noise: MetricNoise, rng: np.random.Generator) -> np.ndarray:
    """Healthy sensor: instrument error, low cutoff and quantisation."""
    return finish(add_noise(true, noise, rng), noise)


def _span(index: pd.DatetimeIndex, event: Event) -> slice:
    return slice(index.searchsorted(event.start), index.searchsorted(event.end))


def apply_drift(value: np.ndarray, true: np.ndarray, index: pd.DatetimeIndex, event: Event) -> None:
    """Bias that grows linearly from 0 to magnitude * mean|true| (in place).

    Drift is the most dangerous fault: the reading stays smooth and plausible,
    so simple range checks never catch it. Only comparison with physics or
    with other sensors does.
    """
    span = _span(index, event)
    length = span.stop - span.start
    if length > 0:
        scale = float(np.mean(np.abs(true))) or 1.0
        value[span] += event.magnitude * scale * np.linspace(0.0, 1.0, length)


def apply_stuck(value: np.ndarray, index: pd.DatetimeIndex, event: Event) -> None:
    """The sensor keeps reporting its last good value (in place).

    A real stuck reading is EXACTLY constant, with no noise at all, which is
    precisely the signature a validation rule can look for.
    """
    span = _span(index, event)
    if span.stop > span.start:
        value[span] = value[span.start]


def simulate_outages(
    cfg: SimulationConfig, index: pd.DatetimeIndex, site_id: str
) -> tuple[np.ndarray, list[Event]]:
    """Random communication outages of one site.

    Outage starts follow a Poisson process (independent, constant rate), and
    durations are exponential, the standard textbook model for random failures
    and repairs. Returns a boolean mask (True = site silent) and the events.
    """
    rng = stream(cfg.seed, "outage", site_id)
    s = cfg.sensors
    n = len(index)
    mask = np.zeros(n, dtype=bool)
    events: list[Event] = []

    expected = s.outage_rate_per_30d * cfg.days / 30.0
    for k in range(rng.poisson(expected)):
        start = int(rng.integers(0, n))
        hours = rng.exponential(s.outage_mean_hours)
        steps = max(1, math.ceil(hours * 60 / cfg.freq_minutes))
        stop = min(n, start + steps)
        mask[start:stop] = True
        end_ts = index[stop] if stop < n else index[-1] + index.freq
        events.append(Event(f"COMM-{site_id}-{k:03d}", "comm_loss", site_id, index[start], end_ts))
    return mask, events


def generate_telemetry(
    cfg: SimulationConfig, state: HydraulicState, sensor_faults: list[Event] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, list[Event]]:
    """Return (telemetry_long, sensor_registry, outage_events)."""
    faults_by_sensor: dict[str, list[Event]] = {}
    for e in sensor_faults or []:
        faults_by_sensor.setdefault(e.asset_id, []).append(e)
    specs = build_sensor_registry(cfg)
    index = state.zone_demand_m3h.index

    outage_mask: dict[str, np.ndarray] = {}
    events: list[Event] = []
    for site in dict.fromkeys(s.asset_id for s in specs):  # unique, order kept
        outage_mask[site], site_events = simulate_outages(cfg, index, site)
        events += site_events

    frames = []
    for spec in specs:
        rng = stream(cfg.seed, "sensor", spec.sensor_id)
        true = getattr(state, spec.state_field)[spec.state_column].to_numpy(dtype=float)
        noise = cfg.sensors.noise[spec.metric]
        faults = faults_by_sensor.get(spec.sensor_id, [])
        value = add_noise(true, noise, rng)
        for e in faults:
            if e.type == "sensor_drift":
                apply_drift(value, true, index, e)
        value = finish(value, noise)
        for e in faults:
            if e.type == "sensor_stuck":
                apply_stuck(value, index, e)
        value[rng.random(len(value)) < cfg.sensors.dropout_prob] = np.nan
        value[outage_mask[spec.asset_id]] = np.nan
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": index,
                    "sensor_id": spec.sensor_id,
                    "metric": spec.metric.value,
                    "value": value,
                }
            )
        )

    telemetry = pd.concat(frames, ignore_index=True)
    telemetry = telemetry.sort_values(["timestamp", "sensor_id"], ignore_index=True)
    # Categoricals store each repeated string once: ~1.3M rows use far less memory.
    telemetry["sensor_id"] = telemetry["sensor_id"].astype("category")
    telemetry["metric"] = telemetry["metric"].astype("category")
    return telemetry, registry_to_frame(specs), events
