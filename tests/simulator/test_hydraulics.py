from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from factories import make_config, pump

from veltrix.simulator.config import load_config
from veltrix.simulator.demand import generate_true_demand
from veltrix.simulator.hydraulics import HydraulicState, simulate_hydraulics

ROOT = Path(__file__).resolve().parents[2]


def run(**overrides) -> tuple[HydraulicState, float]:
    cfg = make_config(**overrides)
    state = simulate_hydraulics(cfg, generate_true_demand(cfg))
    return state, cfg.freq_minutes / 60


@pytest.fixture(scope="module")
def normal() -> tuple[HydraulicState, float]:
    return run(days=60)


@pytest.fixture(scope="module")
def undersized() -> tuple[HydraulicState, float]:
    # One small pump cannot keep up with ~300 m3/h average demand.
    return run(days=14, pumps=[pump("P1", 150, 0.5, 0.9)])


# --- Conservation laws -----------------------------------------------------


@pytest.mark.parametrize("scenario", ["normal", "undersized"])
def test_tank_mass_balance_is_exact(scenario, request):
    state, dt_h = request.getfixturevalue(scenario)
    v = state.tank_volume_m3["T1"].to_numpy()
    net = (
        state.tank_inflow_m3h["T1"].to_numpy() - state.tank_outflow_m3h["T1"].to_numpy()
    ) * dt_h - state.tank_overflow_m3["T1"].to_numpy()
    # Volume change between steps must equal net water in, to float precision.
    np.testing.assert_allclose(np.diff(v), net[:-1], atol=1e-6)


@pytest.mark.parametrize("scenario", ["normal", "undersized"])
def test_volume_within_physical_limits(scenario, request):
    state, _ = request.getfixturevalue(scenario)
    v = state.tank_volume_m3["T1"]
    assert (v >= -1e-9).all() and (v <= 4000 + 1e-9).all()


def test_supplied_never_exceeds_demand(undersized):
    state, _ = undersized
    assert (state.zone_supplied_m3h <= state.zone_demand_m3h + 1e-9).all().all()


# --- Normal operation ------------------------------------------------------


def test_normal_operation_meets_all_demand(normal):
    state, _ = normal
    pd.testing.assert_frame_equal(state.zone_supplied_m3h, state.zone_demand_m3h)
    assert state.tank_overflow_m3.to_numpy().sum() == 0


def test_pumps_do_not_short_cycle(normal):
    state, _ = normal
    starts = (state.pump_on.astype(int).diff() == 1).sum()
    starts_per_day = starts / 60
    # Real pumps should start at most a handful of times per day.
    assert (starts_per_day < 12).all(), starts_per_day.to_dict()


def test_lag_pump_runs_less_than_lead(normal):
    state, _ = normal
    assert state.pump_on["P2"].mean() < state.pump_on["P1"].mean()


def test_pressure_drops_when_demand_rises(normal):
    state, _ = normal
    for z in state.zone_pressure_m.columns:
        corr = state.zone_demand_m3h[z].corr(state.zone_pressure_m[z])
        assert corr < -0.5, (z, corr)


def test_pressure_is_positive_in_normal_operation(normal):
    state, _ = normal
    assert (state.zone_pressure_m > 0).all().all()


def test_power_only_when_pump_runs(normal):
    state, _ = normal
    on = state.pump_on.to_numpy()
    power = state.pump_power_kw.to_numpy()
    assert (power[~on] == 0).all()
    assert (power[on] > 0).all()


# --- Failure behaviour -----------------------------------------------------


def test_undersized_pump_causes_unmet_demand_and_zero_pressure(undersized):
    state, _ = undersized
    unmet = state.zone_supplied_m3h < state.zone_demand_m3h - 1e-9
    assert unmet.any().any(), "Expected the tank to run dry at peak demand"
    # Index with a NumPy mask: df[bool_df] would return NaN for unselected cells.
    assert (state.zone_pressure_m.to_numpy()[unmet.to_numpy()] == 0).all()


# --- The project's own network --------------------------------------------

MIN_SERVICE_PRESSURE_M = 10.0  # a common regulatory minimum for distribution


@pytest.fixture(scope="module")
def project() -> HydraulicState:
    cfg = load_config(ROOT / "configs" / "simulator.yaml")
    return simulate_hydraulics(cfg, generate_true_demand(cfg))


def test_project_network_meets_demand_and_service_pressure(project):
    pd.testing.assert_frame_equal(project.zone_supplied_m3h, project.zone_demand_m3h)
    assert project.zone_pressure_m.min().min() >= MIN_SERVICE_PRESSURE_M


def test_project_pump_stations_are_sensibly_sized(project):
    # Fraction of time each station has at least one pump running.
    # ~100% means the station can't keep up; <20% means it is oversized.
    on = project.pump_on
    for pumps in (["P1", "P2"], ["P3", "P4"]):
        running = on[pumps].any(axis=1).mean()
        assert 0.2 < running < 0.85, (pumps, running)


def test_project_rotation_shares_running_hours(project):
    # With weekly rotation, standby pumps get real running hours too.
    duty = project.pump_on.mean()
    assert (duty > 0.15).all(), duty.to_dict()


def test_hydraulics_is_deterministic():
    a, _ = run(days=7)
    b, _ = run(days=7)
    pd.testing.assert_frame_equal(a.tank_volume_m3, b.tank_volume_m3)
    pd.testing.assert_frame_equal(a.zone_pressure_m, b.zone_pressure_m)
