"""Typed, validated configuration for the VELTRIX simulator.

The simulator is configuration-driven: every behaviour that might change
between experiments lives in a YAML file, and is validated here before any
data is generated. Invalid configs fail fast with a clear error, instead of
silently producing a broken dataset.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ZoneType(StrEnum):
    RESIDENTIAL = "residential"
    COMMERCIAL = "commercial"
    INDUSTRIAL = "industrial"


class _StrictModel(BaseModel):
    # extra="forbid": a typo in the YAML (e.g. "sead" instead of "seed")
    # raises an error instead of being silently ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


_ID_PATTERN = r"^[A-Za-z0-9_-]+$"


class TankConfig(_StrictModel):
    tank_id: str = Field(pattern=_ID_PATTERN)
    capacity_m3: float = Field(gt=0)
    max_level_m: float = Field(gt=0, description="Water depth when the tank is full.")
    initial_level_frac: float = Field(default=0.7, ge=0, le=1)


class PumpConfig(_StrictModel):
    pump_id: str = Field(pattern=_ID_PATTERN)
    tank_id: str = Field(description="Tank this pump fills.")
    rated_flow_m3h: float = Field(gt=0)
    rated_head_m: float = Field(gt=0, description="Head the pump adds at rated flow.")
    efficiency: float = Field(default=0.75, gt=0, le=1)
    start_level_frac: float = Field(ge=0, le=1, description="Pump switches ON at/below this.")
    stop_level_frac: float = Field(ge=0, le=1, description="Pump switches OFF at/above this.")

    @model_validator(mode="after")
    def _hysteresis_band(self) -> PumpConfig:
        if self.start_level_frac >= self.stop_level_frac:
            raise ValueError(
                f"Pump {self.pump_id}: start_level_frac must be below stop_level_frac "
                "(otherwise the pump would switch on and off every step)."
            )
        return self


class ZoneConfig(_StrictModel):
    zone_id: str = Field(pattern=_ID_PATTERN)
    type: ZoneType
    base_demand_m3h: float = Field(gt=0, description="Long-run mean demand of the zone.")
    tank_id: str = Field(description="Tank that supplies this zone (by gravity).")
    elevation_head_m: float = Field(
        default=30.0, gt=0, description="Height of the tank floor above the zone."
    )
    headloss_at_mean_m: float = Field(
        default=5.0, ge=0, description="Pipe friction loss when demand equals base demand."
    )


class DemandConfig(_StrictModel):
    seasonal_amplitude: float = Field(
        default=0.15, ge=0, lt=1, description="Relative summer/winter swing (0.15 = +/-15%)."
    )
    seasonal_peak_day: int = Field(
        default=200, ge=1, le=366, description="Day of year with the highest demand."
    )
    noise_std: float = Field(
        default=0.05, ge=0, lt=1, description="Std of the multiplicative noise (fraction)."
    )
    noise_autocorr: float = Field(
        default=0.9, ge=0, lt=1, description="AR(1) coefficient of the noise per time step."
    )


class SimulationConfig(_StrictModel):
    seed: int = Field(ge=0)
    start: datetime
    days: int = Field(gt=0, le=3650)
    freq_minutes: int = Field(default=15)
    tanks: list[TankConfig] = Field(min_length=1)
    pumps: list[PumpConfig] = Field(min_length=1)
    zones: list[ZoneConfig] = Field(min_length=1)
    demand: DemandConfig = DemandConfig()

    @field_validator("freq_minutes")
    @classmethod
    def _freq_divides_hour(cls, v: int) -> int:
        if v <= 0 or 60 % v != 0:
            raise ValueError("freq_minutes must be a positive divisor of 60 (e.g. 5, 15, 30, 60).")
        return v

    @model_validator(mode="after")
    def _check_topology(self) -> SimulationConfig:
        # 1. IDs must be unique within each asset type.
        for kind, ids in (
            ("tank_id", [t.tank_id for t in self.tanks]),
            ("pump_id", [p.pump_id for p in self.pumps]),
            ("zone_id", [z.zone_id for z in self.zones]),
        ):
            duplicates = {i for i in ids if ids.count(i) > 1}
            if duplicates:
                raise ValueError(f"Duplicate {kind}(s): {sorted(duplicates)}")

        # 2. Every reference must point to a tank that exists.
        tank_ids = {t.tank_id for t in self.tanks}
        for asset in [*self.pumps, *self.zones]:
            if asset.tank_id not in tank_ids:
                name = getattr(asset, "pump_id", None) or asset.zone_id
                raise ValueError(f"{name} references unknown tank '{asset.tank_id}'")

        # 3. A tank with no pump can never be refilled.
        fed = {p.tank_id for p in self.pumps}
        unfed = tank_ids - fed
        if unfed:
            raise ValueError(f"Tank(s) with no pump: {sorted(unfed)}")
        return self


def load_config(path: str | Path) -> SimulationConfig:
    """Read a YAML file and return a validated SimulationConfig."""
    with Path(path).open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)  # safe_load never executes code embedded in YAML
    return SimulationConfig.model_validate(raw)
