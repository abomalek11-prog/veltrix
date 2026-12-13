"""Scenario planner: decides WHAT goes wrong, WHEN and HOW BADLY.

The plan is made before the physics runs, and depends only on the config and
the seed, not on the simulated state. It produces:

- ground-truth events (labels),
- per-zone leak flow series (fed into hydraulics),
- per-pump health and availability series (fed into hydraulics),
- sensor-fault events (applied by the sensor layer),
- the maintenance log an operator would actually have.

Every parameter is drawn from a configured [min, max] range, so scenarios vary
in size and duration. A model that only learned one fixed leak "shape" would
fail on held-out parameter ranges, which is exactly what we want to test later.

Random processes:
- Leaks and sensor faults: Poisson arrivals (independent, constant rate).
- Pump failures: a renewal process. After each repair the pump is "as new",
  and the time to the next degradation onset is exponential.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from veltrix.simulator.config import LeakConfig, SimulationConfig
from veltrix.simulator.events import Event
from veltrix.simulator.pumps import degradation_health
from veltrix.simulator.rng import stream

DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class ScenarioPlan:
    events: list[Event]  # leaks, pump degradation/failure, sensor faults
    sensor_faults: list[Event]  # subset of events, applied by the sensor layer
    leak_m3h: pd.DataFrame  # index=timestamp, columns=zone_id
    pump_health: pd.DataFrame  # 1 = healthy ... 0 = failing
    pump_available: pd.DataFrame  # False while failed / under repair
    maintenance_log: pd.DataFrame


class _Clock:
    """Converts between step numbers and timestamps (including beyond the index)."""

    def __init__(self, cfg: SimulationConfig, index: pd.DatetimeIndex):
        self.n = len(index)
        self.t0 = index[0]
        self.step = pd.Timedelta(minutes=cfg.freq_minutes)
        self.steps_per_day = 24 * 60 / cfg.freq_minutes

    def steps(self, days: float) -> int:
        return max(1, math.ceil(days * self.steps_per_day))

    def ts(self, step: int) -> pd.Timestamp:
        return self.t0 + step * self.step


def _uniform(rng: np.random.Generator, interval: tuple[float, float]) -> float:
    return float(rng.uniform(*interval))


def _plan_leaks(
    cfg: SimulationConfig, clock: _Clock, kind: str, leak_cfg: LeakConfig
) -> tuple[list[Event], dict[str, np.ndarray]]:
    events: list[Event] = []
    flows = {z.zone_id: np.zeros(clock.n) for z in cfg.zones}
    years = cfg.days / DAYS_PER_YEAR

    for zone in cfg.zones:
        rng = stream(cfg.seed, kind, zone.zone_id)
        for k in range(rng.poisson(leak_cfg.rate_per_zone_per_year * years)):
            start = int(rng.integers(0, clock.n))
            magnitude = _uniform(rng, leak_cfg.magnitude_frac) * zone.base_demand_m3h
            ramp_days = _uniform(rng, leak_cfg.ramp_days)
            # A leak cannot be repaired before it has finished growing.
            duration = max(_uniform(rng, leak_cfg.duration_days), ramp_days)
            stop = start + clock.steps(duration)

            ramp = clock.steps(ramp_days) if ramp_days > 0 else 0
            span = np.arange(start, min(stop, clock.n))
            growth = np.minimum(1.0, (span - start + 1) / ramp) if ramp else np.ones(len(span))
            flows[zone.zone_id][span] += magnitude * growth

            events.append(
                Event(
                    f"{kind.upper()}-{zone.zone_id}-{k:03d}",
                    kind,
                    zone.zone_id,
                    clock.ts(start),
                    clock.ts(stop),
                    magnitude,
                )
            )
    return events, flows


def _plan_pump_failures(
    cfg: SimulationConfig, clock: _Clock
) -> tuple[list[Event], dict[str, np.ndarray], dict[str, np.ndarray]]:
    fc = cfg.scenarios.pump_failure
    events: list[Event] = []
    health = {p.pump_id: np.ones(clock.n) for p in cfg.pumps}
    available = {p.pump_id: np.ones(clock.n, dtype=bool) for p in cfg.pumps}
    if fc.rate_per_pump_per_year == 0:
        return events, health, available

    mean_gap_days = DAYS_PER_YEAR / fc.rate_per_pump_per_year
    for pump in cfg.pumps:
        rng = stream(cfg.seed, "pump_failure", pump.pump_id)
        cursor, k = 0, 0
        while True:
            onset = cursor + clock.steps(rng.exponential(mean_gap_days))
            if onset >= clock.n:
                break
            failure = onset + clock.steps(_uniform(rng, fc.degradation_days))
            repaired = failure + clock.steps(_uniform(rng, fc.repair_days))

            span = np.arange(onset, min(failure, clock.n))
            progress = (span - onset + 1) / (failure - onset)
            health[pump.pump_id][span] = degradation_health(progress)
            available[pump.pump_id][failure:repaired] = False  # slicing clips at n

            # If the failure falls after the simulation ends, the degradation
            # event is cut at the horizon. We never see the failure: in
            # survival analysis this is called RIGHT-CENSORING.
            events.append(
                Event(
                    f"DEGR-{pump.pump_id}-{k:03d}",
                    "pump_degradation",
                    pump.pump_id,
                    clock.ts(onset),
                    clock.ts(min(failure, clock.n)),
                )
            )
            if failure < clock.n:
                events.append(
                    Event(
                        f"FAIL-{pump.pump_id}-{k:03d}",
                        "pump_failure",
                        pump.pump_id,
                        clock.ts(failure),
                        clock.ts(repaired),
                    )
                )
            cursor, k = repaired, k + 1
    return events, health, available


def _plan_sensor_faults(cfg: SimulationConfig, clock: _Clock, sensor_ids: list[str]) -> list[Event]:
    sc = cfg.scenarios.sensor_fault
    events: list[Event] = []
    years = cfg.days / DAYS_PER_YEAR
    for sensor_id in sensor_ids:
        rng = stream(cfg.seed, "sensor_fault", sensor_id)
        for k in range(rng.poisson(sc.rate_per_sensor_per_year * years)):
            start = int(rng.integers(0, clock.n))
            stop = start + clock.steps(_uniform(rng, sc.duration_days))
            if rng.random() < sc.stuck_share:
                kind, magnitude = "sensor_stuck", float("nan")
            else:
                # Signed: negative = the sensor drifts downwards.
                sign = 1.0 if rng.random() < 0.5 else -1.0
                kind, magnitude = "sensor_drift", sign * _uniform(rng, sc.drift_total_frac)
            events.append(
                Event(
                    f"SENS-{sensor_id}-{k:03d}",
                    kind,
                    sensor_id,
                    clock.ts(start),
                    clock.ts(stop),
                    magnitude,
                )
            )
    return events


def _maintenance_log(
    cfg: SimulationConfig, clock: _Clock, failure_events: list[Event]
) -> pd.DataFrame:
    """What an operator's maintenance system would contain.

    Unlike scenario_events this IS operational data that exists in reality,
    so it may be used for features, but only with a point-in-time join:
    rows dated before the prediction time.
    """
    rows = []
    interval = cfg.maintenance.inspection_interval_days
    if interval:
        for pump in cfg.pumps:
            for day in range(interval, cfg.days, interval):
                rows.append(
                    (pump.pump_id, clock.ts(int(day * clock.steps_per_day)), "inspection", False)
                )
    for e in failure_events:
        rows.append((e.asset_id, e.start, "repair", True))
    log = pd.DataFrame(rows, columns=["pump_id", "date", "action", "failure"])
    log["date"] = pd.to_datetime(log["date"])
    return log.sort_values(["date", "pump_id"], ignore_index=True)


def plan_scenarios(
    cfg: SimulationConfig, index: pd.DatetimeIndex, sensor_ids: list[str]
) -> ScenarioPlan:
    clock = _Clock(cfg, index)

    gradual_events, gradual = _plan_leaks(cfg, clock, "leak_gradual", cfg.scenarios.leak_gradual)
    burst_events, burst = _plan_leaks(cfg, clock, "leak_burst", cfg.scenarios.leak_burst)
    pump_events, health, available = _plan_pump_failures(cfg, clock)
    sensor_events = _plan_sensor_faults(cfg, clock, sensor_ids)

    zone_ids = [z.zone_id for z in cfg.zones]
    pump_ids = [p.pump_id for p in cfg.pumps]
    failures = [e for e in pump_events if e.type == "pump_failure"]

    return ScenarioPlan(
        events=gradual_events + burst_events + pump_events + sensor_events,
        sensor_faults=sensor_events,
        leak_m3h=pd.DataFrame({z: gradual[z] + burst[z] for z in zone_ids}, index=index),
        pump_health=pd.DataFrame({p: health[p] for p in pump_ids}, index=index),
        pump_available=pd.DataFrame({p: available[p] for p in pump_ids}, index=index),
        maintenance_log=_maintenance_log(cfg, clock, failures),
    )
