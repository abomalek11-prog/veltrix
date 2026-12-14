"""Request and response contracts. Pydantic rejects bad input with 422 before
any model code runs, and the same classes generate the OpenAPI docs at /docs.

Validation is strict on purpose (`extra="forbid"`): a misspelled field must
fail loudly, not be ignored while a default is silently used.

Times are naive timestamps in network local time, like the training data.
The calendar features depend on the local hour, so a timezone-aware value is
rejected instead of being converted by a guess.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from veltrix.serving.features import HISTORY_HOURS, LEAK_HISTORY_HOURS

DATA_KIND = "SIMULATED"
MAX_MISSING_FRACTION = 0.25  # more gaps than this and the lags are mostly imputed by the trees

FlowValue = Annotated[float, Field(ge=0, le=100_000)]  # m3/h; negative flow is a sensor error


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _naive(value: datetime) -> datetime:
    if value.tzinfo is not None:
        raise ValueError("use a naive timestamp in network local time (no timezone)")
    return value


class ModelRef(BaseModel):
    name: str
    version: str


# --- Demand forecast ----------------------------------------------------------------


class ForecastRequest(_Strict):
    zone: str = Field(examples=["Z1"])
    origin: datetime = Field(
        description="The last COMPLETE hour of history (hour start), e.g. 2025-11-03T08:00:00.",
        examples=["2025-11-03T08:00:00"],
    )
    history: list[FlowValue | None] = Field(
        min_length=HISTORY_HOURS,
        max_length=HISTORY_HOURS,
        description=f"{HISTORY_HOURS} hourly mean zone inlet flows (m3/h), oldest first, "
        "ending at `origin`. Use null for an hour with no trusted readings.",
    )
    horizons_h: list[Literal[1, 24]] = Field(default=[1, 24], min_length=1)

    _origin_naive = field_validator("origin")(_naive)

    @field_validator("origin")
    @classmethod
    def _on_the_hour(cls, v: datetime) -> datetime:
        if (v.minute, v.second, v.microsecond) != (0, 0, 0):
            raise ValueError("origin must be at the start of an hour")
        return v

    @field_validator("history")
    @classmethod
    def _enough_data(cls, v: list[float | None]) -> list[float | None]:
        missing = sum(x is None for x in v)
        if missing > MAX_MISSING_FRACTION * len(v):
            raise ValueError(
                f"{missing} of {len(v)} hours are missing; at most "
                f"{MAX_MISSING_FRACTION:.0%} allowed"
            )
        if v[-1] is None:
            raise ValueError("the origin hour (last value) must not be missing")
        return v

    @field_validator("horizons_h")
    @classmethod
    def _unique(cls, v: list[int]) -> list[int]:
        return sorted(set(v))


class ForecastPoint(BaseModel):
    horizon_h: int
    target_time: datetime
    flow_m3h: float
    model: ModelRef


class ForecastResponse(BaseModel):
    zone: str
    origin: datetime
    forecasts: list[ForecastPoint]
    data_kind: str = DATA_KIND


# --- Pump failure risk ----------------------------------------------------------------


class PumpFeatures(_Strict):
    """Daily condition features, as computed by veltrix.features.maintenance.

    null means "no evidence" (for example a standby pump that did not run),
    the same as in training.
    """

    run_hours: Annotated[float, Field(ge=0, le=24)] | None
    run_hours_7d: Annotated[float, Field(ge=0, le=168)] | None
    vib_run: Annotated[float, Field(ge=0, le=100)] | None
    vib_7d: Annotated[float, Field(ge=0, le=100)] | None
    vib_delta_7d: Annotated[float, Field(ge=-100, le=100)] | None
    vib_ratio_ref: Annotated[float, Field(ge=0, le=100)] | None
    temp_7d: Annotated[float, Field(ge=-20, le=200)] | None
    temp_delta_7d: Annotated[float, Field(ge=-200, le=200)] | None
    se_ratio_ref: Annotated[float, Field(ge=0, le=100)] | None
    days_since_repair: Annotated[float, Field(ge=0)] | None


class PumpRiskRequest(_Strict):
    pump_id: str = Field(pattern=r"^P\d+$", examples=["P1"])
    origin: datetime = Field(description="Midnight at the end of the day the features describe.")
    features: PumpFeatures

    _origin_naive = field_validator("origin")(_naive)


class PumpRiskResponse(BaseModel):
    pump_id: str
    origin: datetime
    failure_probability: float = Field(description="P(failure within horizon_days)")
    alert: bool
    alert_threshold: float
    horizon_days: int
    model: ModelRef
    data_kind: str = DATA_KIND


# --- Leak check -----------------------------------------------------------------------

PressureValue = Annotated[float, Field(ge=-50, le=500)]  # metres of head


class LeakCheckRequest(_Strict):
    zone: str = Field(pattern=r"^Z\d+$", examples=["Z1"])
    origin: datetime = Field(description="The hour to check (hour start), the last value given.")
    flow: list[FlowValue | None] = Field(
        min_length=LEAK_HISTORY_HOURS,
        max_length=LEAK_HISTORY_HOURS,
        description=f"{LEAK_HISTORY_HOURS} hourly mean zone inlet flows (m3/h, 37 days), "
        "oldest first, ending at `origin`. null = no trusted readings that hour.",
    )
    pressure: list[PressureValue | None] | None = Field(
        default=None,
        min_length=LEAK_HISTORY_HOURS,
        max_length=LEAK_HISTORY_HOURS,
        description="Optional: hourly mean zone pressure (m), same hours as `flow`. "
        "The served rule does not use it; it is returned as context.",
    )

    _origin_naive = field_validator("origin")(_naive)

    @field_validator("origin")
    @classmethod
    def _on_the_hour(cls, v: datetime) -> datetime:
        if (v.minute, v.second, v.microsecond) != (0, 0, 0):
            raise ValueError("origin must be at the start of an hour")
        return v

    @field_validator("flow")
    @classmethod
    def _enough_flow(cls, v: list[float | None]) -> list[float | None]:
        missing = sum(x is None for x in v)
        if missing > MAX_MISSING_FRACTION * len(v):
            raise ValueError(
                f"{missing} of {len(v)} hours are missing; at most "
                f"{MAX_MISSING_FRACTION:.0%} allowed"
            )
        if v[-1] is None:
            raise ValueError("the origin hour (last value) must not be missing")
        return v


class LeakCheckResponse(BaseModel):
    zone: str
    origin: datetime
    score: float = Field(description="Higher = more suspicious. Unitless (robust z-scale).")
    alarm_threshold: float
    alarm: bool = Field(
        description="score > alarm_threshold. A reason to investigate, not a confirmed leak."
    )
    detector: str
    features: dict[str, float | None] = Field(
        description="The evidence behind the score. null = not computable from the history."
    )
    model: ModelRef
    data_kind: str = DATA_KIND
