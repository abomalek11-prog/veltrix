from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from factories import make_config

from veltrix.simulator.config import load_config
from veltrix.simulator.demand import generate_true_demand
from veltrix.simulator.events import events_to_frame
from veltrix.simulator.generate import SimulatedDataset, generate_dataset
from veltrix.simulator.hydraulics import simulate_hydraulics
from veltrix.simulator.scenarios import plan_scenarios

ROOT = Path(__file__).resolve().parents[2]

# High rates so a 180-day run contains every scenario type several times.
BUSY = {
    "leak_gradual": {
        "rate_per_zone_per_year": 6,
        "magnitude_frac": [0.05, 0.15],
        "ramp_days": [2, 5],
        "duration_days": [5, 15],
    },
    "leak_burst": {
        "rate_per_zone_per_year": 6,
        "magnitude_frac": [0.2, 0.5],
        "ramp_days": [0, 0],
        "duration_days": [0.1, 0.5],
    },
    "pump_failure": {
        "rate_per_pump_per_year": 4,
        "degradation_days": [5, 15],
        "repair_days": [1, 2],
    },
    "sensor_fault": {"rate_per_sensor_per_year": 3, "duration_days": [2, 5]},
}
TANKS = [{"tank_id": "T1", "capacity_m3": 4000, "max_level_m": 6.0, "pump_rotation_days": 7}]


def busy_config(**overrides):
    return make_config(days=180, scenarios=BUSY, tanks=TANKS, **overrides)


@pytest.fixture(scope="module")
def ds() -> SimulatedDataset:
    return generate_dataset(busy_config())


def events_of(ds: SimulatedDataset, kind: str) -> pd.DataFrame:
    return ds.events[ds.events["type"] == kind]


def wide(ds: SimulatedDataset) -> pd.DataFrame:
    return ds.telemetry.pivot(index="timestamp", columns="sensor_id", values="value")


# --- Planner basics ---------------------------------------------------------


def test_scenarios_are_off_by_default():
    cfg = make_config(days=30)
    plan = plan_scenarios(cfg, generate_true_demand(cfg).index, ["FT-R"])
    assert plan.events == []
    assert (plan.leak_m3h == 0).all().all()
    assert (plan.pump_health == 1).all().all()
    assert plan.pump_available.all().all()


def test_every_scenario_type_occurs(ds):
    expected = {
        "leak_gradual",
        "leak_burst",
        "pump_degradation",
        "pump_failure",
        "sensor_stuck",
        "sensor_drift",
        "comm_loss",
    }
    assert expected <= set(ds.events["type"])


def test_plan_is_reproducible():
    cfg = busy_config()
    idx = generate_true_demand(cfg).index
    a = plan_scenarios(cfg, idx, ["FT-R", "PT-R"])
    b = plan_scenarios(cfg, idx, ["FT-R", "PT-R"])
    # Compare as DataFrames: NaN magnitudes make `NaN == NaN` False in plain Python.
    pd.testing.assert_frame_equal(events_to_frame(a.events), events_to_frame(b.events))
    pd.testing.assert_frame_equal(a.leak_m3h, b.leak_m3h)


def test_leak_magnitudes_respect_configured_ranges(ds):
    base = {"R": 100, "C": 50, "I": 150}
    for kind, (lo, hi) in [("leak_gradual", (0.05, 0.15)), ("leak_burst", (0.2, 0.5))]:
        ev = events_of(ds, kind)
        frac = ev["magnitude"] / ev["asset_id"].map(base)
        assert frac.between(lo - 1e-3, hi + 1e-3).all(), kind


# --- Leaks -------------------------------------------------------------------


def test_leak_adds_to_zone_flow_but_not_to_consumption(ds):
    s = ds.state
    pd.testing.assert_frame_equal(
        s.zone_consumption_m3h, generate_true_demand(busy_config()), check_freq=False
    )
    np.testing.assert_allclose(
        s.zone_demand_m3h.to_numpy(), (s.zone_consumption_m3h + s.zone_leak_m3h).to_numpy()
    )


def test_leak_flow_matches_its_event_window(ds):
    leak = ds.state.zone_leak_m3h
    for e in events_of(ds, "leak_burst").itertuples():
        window = leak.loc[(leak.index >= e.start) & (leak.index < e.end), e.asset_id]
        # A burst is at full size immediately (other leaks may overlap and add).
        assert (window >= e.magnitude - 1e-6).all()


def test_leak_lowers_pressure(ds):
    cfg = busy_config()
    s = ds.state
    no_leak = simulate_hydraulics(
        cfg, s.zone_consumption_m3h, pump_health=s.pump_health, pump_available=s.pump_available
    )
    leaking = s.zone_leak_m3h > 0
    diff = (s.zone_pressure_m - no_leak.zone_pressure_m)[leaking].stack()
    assert diff.mean() < -0.5  # metres


def test_mass_balance_still_exact_with_scenarios(ds):
    s, dt_h = ds.state, 0.25
    for tank in s.tank_volume_m3.columns:
        v = s.tank_volume_m3[tank].to_numpy()
        net = (s.tank_inflow_m3h[tank] - s.tank_outflow_m3h[tank]).to_numpy() * dt_h
        net -= s.tank_overflow_m3[tank].to_numpy()
        np.testing.assert_allclose(np.diff(v), net[:-1], atol=1e-6)


# --- Pumps -------------------------------------------------------------------


def test_failed_pump_never_runs(ds):
    s = ds.state
    assert not (s.pump_on & ~s.pump_available).any().any()


def test_standby_takes_over_during_failure(ds):
    s = ds.state
    for e in events_of(ds, "pump_failure").itertuples():
        window = (s.pump_on.index >= e.start) & (s.pump_on.index < e.end)
        others = [p for p in s.pump_on.columns if p != e.asset_id]
        assert s.pump_on.loc[window, others].any().any(), e.event_id


def test_degradation_raises_vibration_and_temperature(ds):
    s = ds.state
    healthy = s.pump_health == 1
    fail = events_of(ds, "pump_failure")
    failures = set(zip(fail["asset_id"], fail["start"], strict=True))
    for e in events_of(ds, "pump_degradation").itertuples():
        if (e.asset_id, e.end) not in failures:
            continue  # right-censored: the sim ended before this pump failed
        p = e.asset_id
        # Final 20% of the degradation period, while running.
        late_start = e.start + 0.8 * (e.end - e.start)
        late = (s.pump_on.index >= late_start) & (s.pump_on.index < e.end) & s.pump_on[p]
        base = healthy[p] & s.pump_on[p]
        if late.sum() < 4:
            continue  # pump barely ran in that window; nothing to compare
        assert (
            s.pump_vibration_mm_s.loc[late, p].mean()
            > 1.5 * s.pump_vibration_mm_s.loc[base, p].mean()
        )
        assert s.pump_temperature_c.loc[late, p].mean() > s.pump_temperature_c.loc[base, p].mean()


def test_health_resets_after_repair(ds):
    s = ds.state
    for e in events_of(ds, "pump_failure").itertuples():
        after = s.pump_health.index >= e.end
        if after.any():
            assert s.pump_health.loc[after, e.asset_id].iloc[0] == 1.0


def test_maintenance_log_records_each_failure(ds):
    log = ds.maintenance_log
    repairs = log[log["action"] == "repair"]
    failures = events_of(ds, "pump_failure")
    assert len(repairs) == len(failures)
    assert set(zip(repairs["pump_id"], repairs["date"], strict=True)) == set(
        zip(failures["asset_id"], failures["start"], strict=True)
    )
    assert (log.loc[log["action"] == "inspection", "failure"] == False).all()  # noqa: E712


# --- Sensor faults -------------------------------------------------------------


def test_stuck_sensor_is_exactly_constant(ds):
    w = wide(ds)
    for e in events_of(ds, "sensor_stuck").itertuples():
        window = w.loc[(w.index >= e.start) & (w.index < e.end), e.asset_id].dropna()
        assert window.nunique() <= 1, e.event_id


def test_drift_moves_readings_in_its_direction(ds):
    w = wide(ds)
    sensors = ds.sensors.set_index("sensor_id")
    lookup = {
        "PT": ds.state.zone_pressure_m,
        "LT": ds.state.tank_level_m,
        "TT": ds.state.pump_temperature_c,
    }
    checked = 0
    for e in events_of(ds, "sensor_drift").itertuples():
        prefix, asset = e.asset_id.split("-", 1)
        if prefix not in lookup or sensors.loc[e.asset_id, "asset_id"] != asset:
            continue  # flow/power sensors can sit at 0 (cutoff) -> skip for clarity
        true = lookup[prefix][asset]
        late_start = e.start + 0.75 * (e.end - e.start)
        late = (w.index >= late_start) & (w.index < e.end)
        err = (w.loc[late, e.asset_id] - true[late]).dropna()
        if len(err) < 4:
            continue
        assert np.sign(err.mean()) == np.sign(e.magnitude), e.event_id
        checked += 1
    assert checked > 0


# --- Leakage guard ---------------------------------------------------------------


def test_operational_files_contain_no_ground_truth(ds):
    assert set(ds.telemetry.columns) == {"timestamp", "sensor_id", "metric", "value"}
    assert set(ds.maintenance_log.columns) == {"pump_id", "date", "action", "failure"}


# --- The project's own configuration ----------------------------------------------


def test_project_customers_lose_water_only_when_a_whole_station_is_down():
    """Supply interruptions must have a physical cause.

    Independent pump failures can overlap (a "double failure"). Then the tank
    drains and customers lose water. That is realistic, so we do not forbid
    it. Instead we assert the causal rule: no unmet demand while at least one
    pump of the supplying station is available.
    """
    cfg = load_config(ROOT / "configs" / "simulator.yaml")
    s = generate_dataset(cfg).state
    for tank in cfg.tanks:
        zones = [z.zone_id for z in cfg.zones if z.tank_id == tank.tank_id]
        pumps = [p.pump_id for p in cfg.pumps if p.tank_id == tank.tank_id]
        unmet = (s.zone_supplied_m3h[zones] < s.zone_demand_m3h[zones] - 1e-6).any(axis=1)
        station_down = ~s.pump_available[pumps].any(axis=1)
        assert not (unmet & ~station_down).any(), tank.tank_id
