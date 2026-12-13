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


class ZoneConfig(_StrictModel):
    zone_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    type: ZoneType
    base_demand_m3h: float = Field(gt=0, description="Long-run mean demand of the zone.")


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
    zones: list[ZoneConfig] = Field(min_length=1)
    demand: DemandConfig = DemandConfig()

    @field_validator("freq_minutes")
    @classmethod
    def _freq_divides_hour(cls, v: int) -> int:
        if v <= 0 or 60 % v != 0:
            raise ValueError("freq_minutes must be a positive divisor of 60 (e.g. 5, 15, 30, 60).")
        return v

    @model_validator(mode="after")
    def _unique_zone_ids(self) -> SimulationConfig:
        ids = [z.zone_id for z in self.zones]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"Duplicate zone_id(s): {sorted(duplicates)}")
        return self


def load_config(path: str | Path) -> SimulationConfig:
    """Read a YAML file and return a validated SimulationConfig."""
    with Path(path).open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)  # safe_load never executes code embedded in YAML
    return SimulationConfig.model_validate(raw)
