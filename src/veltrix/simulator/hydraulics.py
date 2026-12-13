"""Simplified hydraulics: pumps fill tanks, tanks feed zones by gravity.

Inputs: true customer consumption per zone (demand.py) and, optionally, the
        scenario plan: leak flows, pump health and pump availability.
Output: the true physical state of tanks, pumps and zones over time.

Model, per time step of length dt (hours):

1. Pump control (hysteresis). A pump switches ON when its tank level falls
   to `start_level_frac`, and OFF when it rises to `stop_level_frac`. Between
   the two thresholds it keeps its previous state. This "dead band" is how
   real level controllers avoid switching a pump every few minutes, which
   would wear it out.
   - Duty rotation: every `pump_rotation_days`, the threshold sets rotate
     among the tank's pumps, so lead and standby roles take turns.
   - A pump that is failed/under repair is forced OFF; the others take over
     when the level falls to their own start threshold.

1b. Leaks: leak flow leaves the network inside the zone, downstream of the
    zone's inlet flow meter. The tank and the meter "see" it; customers'
    bills do not. So zone flow = consumption + leak.

2. Tank mass balance (exact, conserved):
       V[t+1] = V[t] + (inflow - outflow) * dt - overflow
   - If the tank would run dry, outflow is limited to the water available
     and the zones receive less than they demand (unmet demand).
   - If the tank would exceed capacity, the excess is recorded as overflow.

3. Zone pressure (approximate, NOT a network solver):
       p = elevation_head + tank_level - headloss_at_mean * (Q / Q_mean) ** 1.852
   1.852 is the flow exponent of the Hazen-Williams friction formula: friction
   loss grows faster than linearly with flow, so pressure sags at peak demand.
   If the tank is empty and supply is cut, pressure collapses to 0.

4. Pump electrical power:
       P [kW] = rho * g * Q * H / efficiency  (Q in m3/s, H in m)
   with efficiency reduced by wear (pumps.py), plus vibration and bearing
   temperature from the pump condition model.

See docs/04_assumptions_limitations.md for what this model ignores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from veltrix.simulator import pumps as pump_model
from veltrix.simulator.config import SimulationConfig

HAZEN_WILLIAMS_EXPONENT = 1.852
RHO_G = 1000.0 * 9.81  # water density (kg/m3) * gravity (m/s2)


@dataclass(frozen=True)
class HydraulicState:
    """True network state. Each DataFrame: index=timestamp, columns=asset ids.

    Tank volumes/levels are the state at the START of each time step; flows
    are the average over the step that starts at that timestamp.
    """

    tank_volume_m3: pd.DataFrame
    tank_level_m: pd.DataFrame
    tank_inflow_m3h: pd.DataFrame
    tank_outflow_m3h: pd.DataFrame
    tank_overflow_m3: pd.DataFrame
    pump_on: pd.DataFrame
    pump_flow_m3h: pd.DataFrame
    pump_power_kw: pd.DataFrame
    pump_available: pd.DataFrame
    pump_health: pd.DataFrame
    pump_vibration_mm_s: pd.DataFrame
    pump_temperature_c: pd.DataFrame
    zone_consumption_m3h: pd.DataFrame
    zone_leak_m3h: pd.DataFrame
    zone_demand_m3h: pd.DataFrame  # consumption + leak = what the zone draws
    zone_supplied_m3h: pd.DataFrame
    zone_pressure_m: pd.DataFrame


def simulate_hydraulics(
    cfg: SimulationConfig,
    consumption: pd.DataFrame,
    leak: pd.DataFrame | None = None,
    pump_health: pd.DataFrame | None = None,
    pump_available: pd.DataFrame | None = None,
) -> HydraulicState:
    """Run the network. Without scenario inputs: no leaks, all pumps healthy."""
    index = consumption.index
    n = len(index)
    dt_h = cfg.freq_minutes / 60.0

    tank_ids = [t.tank_id for t in cfg.tanks]
    pump_ids = [p.pump_id for p in cfg.pumps]
    zone_ids = [z.zone_id for z in cfg.zones]

    # Work on plain NumPy arrays inside the time loop: indexing a DataFrame
    # 70,000 times would be ~100x slower.
    consumption_arr = consumption[zone_ids].to_numpy(dtype=float)
    leak_arr = np.zeros_like(consumption_arr) if leak is None else leak[zone_ids].to_numpy(float)
    demand_arr = consumption_arr + leak_arr
    health = (
        np.ones((n, len(pump_ids)))
        if pump_health is None
        else pump_health[pump_ids].to_numpy(float)
    )
    avail = (
        np.ones((n, len(pump_ids)), dtype=bool)
        if pump_available is None
        else pump_available[pump_ids].to_numpy(bool)
    )
    zones_of_tank = {t: [i for i, z in enumerate(cfg.zones) if z.tank_id == t] for t in tank_ids}
    pumps_of_tank = {t: [i for i, p in enumerate(cfg.pumps) if p.tank_id == t] for t in tank_ids}

    volume = np.zeros((n, len(tank_ids)))
    inflow = np.zeros((n, len(tank_ids)))
    outflow = np.zeros((n, len(tank_ids)))
    overflow = np.zeros((n, len(tank_ids)))
    pump_on = np.zeros((n, len(pump_ids)), dtype=bool)
    supply_ratio = np.ones((n, len(zone_ids)))

    # Sequential simulation: each step depends on the previous tank volume,
    # so this loop cannot be vectorised.
    for k, tank in enumerate(cfg.tanks):
        v = tank.initial_level_frac * tank.capacity_m3
        members = pumps_of_tank[tank.tank_id]
        # Threshold sets in config order; rotation shifts which pump uses which.
        settings = [(cfg.pumps[i].start_level_frac, cfg.pumps[i].stop_level_frac) for i in members]
        rotation_steps = tank.pump_rotation_days * 24 * 60 // cfg.freq_minutes
        # Initial pump state: ON if the tank starts at or below its start level.
        state = {i: tank.initial_level_frac <= cfg.pumps[i].start_level_frac for i in members}
        zone_idx = zones_of_tank[tank.tank_id]

        for t in range(n):
            volume[t, k] = v
            frac = v / tank.capacity_m3
            shift = t // rotation_steps if rotation_steps else 0

            # 1. Hysteresis control (with rotation and availability)
            q_in = 0.0
            for pos, i in enumerate(members):
                start_lvl, stop_lvl = settings[(pos + shift) % len(members)]
                if not avail[t, i]:
                    state[i] = False
                elif frac <= start_lvl:
                    state[i] = True
                elif frac >= stop_lvl:
                    state[i] = False
                pump_on[t, i] = state[i]
                if state[i]:
                    q_in += cfg.pumps[i].rated_flow_m3h

            # 2. Mass balance
            q_req = demand_arr[t, zone_idx].sum()
            available = v + q_in * dt_h
            delivered = min(q_req * dt_h, available)
            v = available - delivered
            spill = max(0.0, v - tank.capacity_m3)
            v -= spill

            inflow[t, k] = q_in
            outflow[t, k] = delivered / dt_h
            overflow[t, k] = spill
            if q_req > 0:
                supply_ratio[t, zone_idx] = delivered / (q_req * dt_h)

    # --- Derived quantities (vectorised, after the loop) -----------------
    supplied = demand_arr * supply_ratio

    capacity = np.array([t.capacity_m3 for t in cfg.tanks])
    max_level = np.array([t.max_level_m for t in cfg.tanks])
    level_m = volume / capacity * max_level

    tank_pos = {t: k for k, t in enumerate(tank_ids)}
    pressure = np.zeros_like(supplied)
    for j, zone in enumerate(cfg.zones):
        friction = (
            zone.headloss_at_mean_m
            * (supplied[:, j] / zone.base_demand_m3h) ** HAZEN_WILLIAMS_EXPONENT
        )
        p = zone.elevation_head_m + level_m[:, tank_pos[zone.tank_id]] - friction
        # No water delivered => no pressure; and gauge pressure can't go below 0 here.
        p[supply_ratio[:, j] < 1.0] = 0.0
        pressure[:, j] = np.clip(p, 0.0, None)

    rated_flow = np.array([p.rated_flow_m3h for p in cfg.pumps])
    rated_head = np.array([p.rated_head_m for p in cfg.pumps])
    efficiency = np.array([p.efficiency for p in cfg.pumps])
    pump_flow = pump_on * rated_flow
    effective_eta = efficiency * pump_model.efficiency_factor(health)
    pump_power = RHO_G * (pump_flow / 3600.0) * rated_head / effective_eta / 1000.0

    vib = pump_model.vibration(pump_on, health)
    ambient = pump_model.ambient_temperature(index)
    temp = np.column_stack(
        [
            pump_model.bearing_temperature(pump_on[:, i], health[:, i], ambient, dt_h)
            for i in range(len(pump_ids))
        ]
    )

    def frame(values: np.ndarray, columns: list[str]) -> pd.DataFrame:
        return pd.DataFrame(values, index=index, columns=columns)

    return HydraulicState(
        tank_volume_m3=frame(volume, tank_ids),
        tank_level_m=frame(level_m, tank_ids),
        tank_inflow_m3h=frame(inflow, tank_ids),
        tank_outflow_m3h=frame(outflow, tank_ids),
        tank_overflow_m3=frame(overflow, tank_ids),
        pump_on=frame(pump_on, pump_ids),
        pump_flow_m3h=frame(pump_flow, pump_ids),
        pump_power_kw=frame(pump_power, pump_ids),
        pump_available=frame(avail, pump_ids),
        pump_health=frame(health, pump_ids),
        pump_vibration_mm_s=frame(vib, pump_ids),
        pump_temperature_c=frame(temp, pump_ids),
        zone_consumption_m3h=frame(consumption_arr, zone_ids),
        zone_leak_m3h=frame(leak_arr, zone_ids),
        zone_demand_m3h=frame(demand_arr, zone_ids),
        zone_supplied_m3h=frame(supplied, zone_ids),
        zone_pressure_m=frame(pressure, zone_ids),
    )
