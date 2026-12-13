"""Configuration of validation rules (configs/validation.yaml).

Rule thresholds are configuration, not code: an operator who knows that a
given pressure transmitter has a 0-60 m range changes YAML, not Python.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RangeRule(_Strict):
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _ordered(self) -> RangeRule:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min ({self.min}) > max ({self.max})")
        return self


class MetricRules(RangeRule):
    stuck_min_run: int = Field(
        default=8, ge=2, description="Identical consecutive readings that count as 'stuck'."
    )
    stuck_ignore: list[float] = Field(
        default_factory=list,
        description="Values that may legitimately repeat (e.g. 0 flow from a stopped pump).",
    )


class ValidationConfig(_Strict):
    expected_freq_minutes: int = Field(gt=0)
    metrics: dict[str, MetricRules]
    sensor_overrides: dict[str, RangeRule] = Field(default_factory=dict)

    def range_for(self, sensor_id: str, metric: str) -> tuple[float | None, float | None]:
        base = self.metrics[metric]
        o = self.sensor_overrides.get(sensor_id)
        lo = o.min if o and o.min is not None else base.min
        hi = o.max if o and o.max is not None else base.max
        return lo, hi


def load_validation_config(path: str | Path) -> ValidationConfig:
    with Path(path).open(encoding="utf-8") as f:
        return ValidationConfig.model_validate(yaml.safe_load(f))
