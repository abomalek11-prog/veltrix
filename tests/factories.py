"""Shared test helpers: build small, valid simulator configs."""

from __future__ import annotations

from veltrix.simulator.config import SimulationConfig


def zone(zone_id: str, type_: str, base: float, tank: str = "T1", **extra) -> dict:
    return {"zone_id": zone_id, "type": type_, "base_demand_m3h": base, "tank_id": tank, **extra}


def pump(pump_id: str, flow: float, start: float, stop: float, tank: str = "T1") -> dict:
    return {
        "pump_id": pump_id,
        "tank_id": tank,
        "rated_flow_m3h": flow,
        "rated_head_m": 40,
        "start_level_frac": start,
        "stop_level_frac": stop,
    }


DEFAULT_ZONES = [
    zone("R", "residential", 100),
    zone("C", "commercial", 50),
    zone("I", "industrial", 150),
]


def config_dict(**overrides) -> dict:
    """A small valid network: one tank, a lead/lag pump pair, three zones."""
    cfg = {
        "seed": 7,
        "start": "2024-01-01T00:00:00",
        "days": 14,
        "tanks": [{"tank_id": "T1", "capacity_m3": 4000, "max_level_m": 6.0}],
        "pumps": [pump("P1", 350, 0.55, 0.95), pump("P2", 350, 0.35, 0.85)],
        "zones": DEFAULT_ZONES,
    }
    cfg.update(overrides)
    return cfg


def make_config(**overrides) -> SimulationConfig:
    return SimulationConfig.model_validate(config_dict(**overrides))
