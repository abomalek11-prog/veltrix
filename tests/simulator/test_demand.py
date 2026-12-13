import numpy as np
import pandas as pd
import pytest

from veltrix.simulator.config import SimulationConfig, ZoneType
from veltrix.simulator.demand import daily_profile, generate_true_demand

ZONES = [
    {"zone_id": "R", "type": "residential", "base_demand_m3h": 100},
    {"zone_id": "C", "type": "commercial", "base_demand_m3h": 50},
    {"zone_id": "I", "type": "industrial", "base_demand_m3h": 150},
]


def make_cfg(seed: int = 7, days: int = 364, zones=ZONES) -> SimulationConfig:
    return SimulationConfig.model_validate(
        {"seed": seed, "start": "2024-01-01T00:00:00", "days": days, "zones": zones}
    )


@pytest.fixture(scope="module")
def demand() -> pd.DataFrame:
    return generate_true_demand(make_cfg())


# --- Structure ------------------------------------------------------------

def test_shape_and_regular_index(demand):
    assert demand.shape == (364 * 96, 3)  # 96 steps of 15 min per day
    assert list(demand.columns) == ["R", "C", "I"]
    assert (demand.index.to_series().diff().dropna() == pd.Timedelta("15min")).all()


def test_no_missing_or_negative_values(demand):
    assert not demand.isna().any().any()
    assert (demand >= 0).all().all()


# --- Reproducibility ------------------------------------------------------

def test_same_seed_same_data():
    a = generate_true_demand(make_cfg(seed=1, days=14))
    b = generate_true_demand(make_cfg(seed=1, days=14))
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_different_data():
    a = generate_true_demand(make_cfg(seed=1, days=14))
    b = generate_true_demand(make_cfg(seed=2, days=14))
    assert not np.allclose(a.to_numpy(), b.to_numpy())


def test_adding_a_zone_does_not_change_existing_zones():
    small = generate_true_demand(make_cfg(days=14, zones=ZONES[:1]))
    extra = {"zone_id": "NEW", "type": "commercial", "base_demand_m3h": 10}
    large = generate_true_demand(make_cfg(days=14, zones=[extra, *ZONES]))
    pd.testing.assert_series_equal(small["R"], large["R"])


# --- Physical plausibility ------------------------------------------------

@pytest.mark.parametrize("zone_type", list(ZoneType))
def test_daily_profile_has_mean_one(zone_type):
    hours = np.arange(0, 24, 1 / 60)
    assert daily_profile(hours, zone_type).mean() == pytest.approx(1.0, abs=1e-9)


def test_long_run_mean_close_to_base_demand(demand):
    # Over a full year every factor averages ~1, so the mean is ~base demand.
    assert demand["R"].mean() == pytest.approx(100, rel=0.03)
    assert demand["I"].mean() == pytest.approx(150, rel=0.03)


def test_residential_night_lower_than_evening(demand):
    by_hour = demand["R"].groupby(demand.index.hour).mean()
    assert by_hour.loc[3] < 0.5 * by_hour.loc[20]


def test_commercial_weekend_lower_than_weekday(demand):
    weekend = demand.index.dayofweek >= 5
    assert demand.loc[weekend, "C"].mean() < 0.7 * demand.loc[~weekend, "C"].mean()


def test_summer_higher_than_winter(demand):
    summer = demand.loc[demand.index.month == 7, "R"].mean()
    winter = demand.loc[demand.index.month == 1, "R"].mean()
    assert summer > winter


def test_noise_is_autocorrelated(demand):
    # Remove the deterministic pattern, then check that consecutive residuals correlate.
    ratio = demand["R"] / demand["R"].groupby(
        [demand.index.dayofweek, demand.index.hour, demand.index.minute]
    ).transform("mean")
    assert ratio.autocorr(lag=1) > 0.6
