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
from typing import Annotated

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class ZoneType(StrEnum):
    RESIDENTIAL = "residential"
    COMMERCIAL = "commercial"
    INDUSTRIAL = "industrial"


class _StrictModel(BaseModel):
    # extra="forbid": a typo in the YAML (e.g. "sead" instead of "seed")
    # raises an error instead of being silently ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


_ID_PATTERN = r"^[A-Za-z0-9_-]+$"


def _check_interval(v: tuple[float, float]) -> tuple[float, float]:
    low, high = v
    if low < 0 or low > high:
        raise ValueError(f"Invalid range {v}: need 0 <= min <= max")
    return v


# A [min, max] range. Scenario parameters are sampled uniformly from it, so
# no two leaks look identical (models must not memorise one leak "shape").
Interval = Annotated[tuple[float, float], AfterValidator(_check_interval)]


class TankConfig(_StrictModel):
    tank_id: str = Field(pattern=_ID_PATTERN)
    capacity_m3: float = Field(gt=0)
    max_level_m: float = Field(gt=0, description="Water depth when the tank is full.")
    initial_level_frac: float = Field(default=0.7, ge=0, le=1)
    pump_rotation_days: int = Field(
        default=0,
        ge=0,
        description="Rotate lead/standby roles among this tank's pumps every N days "
        "(0 = never). Rotation spreads wear, as utilities do in practice.",
    )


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


class Metric(StrEnum):
    FLOW = "flow"  # m3/h
    PRESSURE = "pressure"  # m (metres of water column)
    TANK_LEVEL = "tank_level"  # m
    POWER = "power"  # kW
    VIBRATION = "vibration"  # mm/s RMS (ISO 10816 velocity)
    TEMPERATURE = "temperature"  # degC (pump bearing)


class MetricNoise(_StrictModel):
    """Measurement error model of one sensor type.

    measured = round_to_resolution(true * (1 + N(0, relative_std)) + N(0, absolute_std))

    Real instruments have both: a flow meter's error is mostly a % of reading
    (relative), a pressure transmitter's mostly a fixed band (absolute).
    """

    relative_std: float = Field(default=0.0, ge=0, lt=1)
    absolute_std: float = Field(default=0.0, ge=0)
    resolution: float = Field(gt=0, description="Smallest step the SCADA system records.")
    low_cutoff: float = Field(
        default=0.0,
        ge=0,
        description="Readings with |value| below this are reported as 0 (flow-meter "
        "'low-flow cutoff' that suppresses noise when nothing is flowing).",
    )


def _default_noise() -> dict[Metric, MetricNoise]:
    return {
        Metric.FLOW: MetricNoise(
            relative_std=0.01, absolute_std=0.5, resolution=0.1, low_cutoff=2.0
        ),
        Metric.PRESSURE: MetricNoise(absolute_std=0.15, resolution=0.01),
        Metric.TANK_LEVEL: MetricNoise(absolute_std=0.01, resolution=0.01),
        Metric.POWER: MetricNoise(
            relative_std=0.01, absolute_std=0.2, resolution=0.1, low_cutoff=1.0
        ),
        Metric.VIBRATION: MetricNoise(relative_std=0.05, absolute_std=0.05, resolution=0.01),
        Metric.TEMPERATURE: MetricNoise(absolute_std=0.3, resolution=0.1),
    }


class SensorsConfig(_StrictModel):
    noise: dict[Metric, MetricNoise] = Field(default_factory=_default_noise)
    dropout_prob: float = Field(
        default=0.002, ge=0, lt=1, description="Chance that any single reading is lost."
    )
    outage_rate_per_30d: float = Field(
        default=0.5, ge=0, description="Average communication outages per site per 30 days."
    )
    outage_mean_hours: float = Field(default=3.0, gt=0)

    @field_validator("noise")
    @classmethod
    def _all_metrics_covered(cls, v: dict[Metric, MetricNoise]) -> dict[Metric, MetricNoise]:
        missing = set(Metric) - set(v)
        if missing:
            raise ValueError(f"No noise model for metric(s): {sorted(missing)}")
        return v


class LeakConfig(_StrictModel):
    rate_per_zone_per_year: float = Field(default=0.0, ge=0)
    magnitude_frac: Interval = Field(description="Leak flow as a fraction of zone base demand.")
    ramp_days: Interval = Field(description="Time for the leak to grow to full size.")
    duration_days: Interval = Field(description="Time from leak start until repair.")


class PumpFailureConfig(_StrictModel):
    rate_per_pump_per_year: float = Field(default=0.0, ge=0)
    degradation_days: Interval = (14.0, 60.0)
    repair_days: Interval = (1.0, 4.0)


class SensorFaultConfig(_StrictModel):
    rate_per_sensor_per_year: float = Field(default=0.0, ge=0)
    stuck_share: float = Field(
        default=0.5, ge=0, le=1, description="Share of faults that are 'stuck'; the rest drift."
    )
    duration_days: Interval = (1.0, 14.0)
    drift_total_frac: Interval = Field(
        default=(0.05, 0.2),
        description="Drift at the end of the fault, as a fraction of the sensor's mean |value|.",
    )


class ScenariosConfig(_StrictModel):
    """All rates default to 0: scenarios are opt-in, so a bare config is 'healthy network'."""

    leak_gradual: LeakConfig = LeakConfig(
        magnitude_frac=(0.03, 0.15), ramp_days=(3.0, 20.0), duration_days=(10.0, 60.0)
    )
    leak_burst: LeakConfig = LeakConfig(
        magnitude_frac=(0.2, 0.6), ramp_days=(0.0, 0.0), duration_days=(2 / 24, 1.0)
    )
    pump_failure: PumpFailureConfig = PumpFailureConfig()
    sensor_fault: SensorFaultConfig = SensorFaultConfig()


class MaintenanceConfig(_StrictModel):
    inspection_interval_days: int = Field(default=90, ge=0, description="0 = no inspections.")


class SimulationConfig(_StrictModel):
    seed: int = Field(ge=0)
    start: datetime
    days: int = Field(gt=0, le=3650)
    freq_minutes: int = Field(default=15)
    tanks: list[TankConfig] = Field(min_length=1)
    pumps: list[PumpConfig] = Field(min_length=1)
    zones: list[ZoneConfig] = Field(min_length=1)
    demand: DemandConfig = DemandConfig()
    sensors: SensorsConfig = SensorsConfig()
    scenarios: ScenariosConfig = ScenariosConfig()
    maintenance: MaintenanceConfig = MaintenanceConfig()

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
