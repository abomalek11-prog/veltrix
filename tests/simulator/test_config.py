from pathlib import Path

import pytest
from factories import config_dict, pump, zone
from pydantic import ValidationError

from veltrix.simulator.config import SimulationConfig, load_config

ROOT = Path(__file__).resolve().parents[2]


def validate(**overrides) -> SimulationConfig:
    return SimulationConfig.model_validate(config_dict(**overrides))


def test_project_config_is_valid():
    cfg = load_config(ROOT / "configs" / "simulator.yaml")
    assert cfg.seed == 42
    assert len(cfg.zones) == 4
    assert len(cfg.tanks) == 2
    assert len(cfg.pumps) == 3


def test_duplicate_zone_ids_rejected():
    with pytest.raises(ValidationError, match="Duplicate zone_id"):
        validate(zones=[zone("Z1", "residential", 100), zone("Z1", "commercial", 50)])


def test_unknown_field_rejected():
    # A typo like "sead" must fail loudly, not be ignored.
    with pytest.raises(ValidationError):
        validate(sead=5)


@pytest.mark.parametrize("freq", [0, 7, 45, -15])
def test_invalid_frequency_rejected(freq):
    with pytest.raises(ValidationError):
        validate(freq_minutes=freq)


def test_non_positive_demand_rejected():
    with pytest.raises(ValidationError):
        validate(zones=[zone("Z1", "residential", 0)])


def test_zone_with_unknown_tank_rejected():
    with pytest.raises(ValidationError, match="unknown tank"):
        validate(zones=[zone("Z1", "residential", 100, tank="T9")])


def test_pump_with_unknown_tank_rejected():
    with pytest.raises(ValidationError, match="unknown tank"):
        validate(pumps=[pump("P1", 300, 0.5, 0.9), pump("P9", 300, 0.5, 0.9, tank="T9")])


def test_pump_start_must_be_below_stop():
    with pytest.raises(ValidationError, match="start_level_frac must be below"):
        validate(pumps=[pump("P1", 300, 0.9, 0.5)])


def test_tank_without_pump_rejected():
    tanks = [
        {"tank_id": "T1", "capacity_m3": 1000, "max_level_m": 5},
        {"tank_id": "T2", "capacity_m3": 1000, "max_level_m": 5},
    ]
    with pytest.raises(ValidationError, match="no pump"):
        validate(tanks=tanks)
