from pathlib import Path

import pytest
from pydantic import ValidationError

from veltrix.simulator.config import SimulationConfig, load_config

ROOT = Path(__file__).resolve().parents[2]


def _base(**overrides) -> dict:
    cfg = {
        "seed": 1,
        "start": "2024-01-01T00:00:00",
        "days": 7,
        "zones": [{"zone_id": "Z1", "type": "residential", "base_demand_m3h": 100}],
    }
    cfg.update(overrides)
    return cfg


def test_project_config_is_valid():
    cfg = load_config(ROOT / "configs" / "simulator.yaml")
    assert cfg.seed == 42
    assert len(cfg.zones) == 4


def test_duplicate_zone_ids_rejected():
    zones = [
        {"zone_id": "Z1", "type": "residential", "base_demand_m3h": 100},
        {"zone_id": "Z1", "type": "commercial", "base_demand_m3h": 50},
    ]
    with pytest.raises(ValidationError, match="Duplicate zone_id"):
        SimulationConfig.model_validate(_base(zones=zones))


def test_unknown_field_rejected():
    # A typo like "sead" must fail loudly, not be ignored.
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(_base(sead=5))


@pytest.mark.parametrize("freq", [0, 7, 45, -15])
def test_invalid_frequency_rejected(freq):
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(_base(freq_minutes=freq))


def test_non_positive_demand_rejected():
    zones = [{"zone_id": "Z1", "type": "residential", "base_demand_m3h": 0}]
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(_base(zones=zones))
