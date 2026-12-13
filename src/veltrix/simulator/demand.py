"""True (latent) water demand per zone.

This module produces the *real* demand of each zone, i.e. the physical state of
the network. It is NOT what a sensor reports: a later sensor layer adds
measurement noise, missing values and faults on top of this ground truth.
Keeping "true state" and "measurement" separate is what lets us evaluate
anomaly detection honestly later on.

Demand model (multiplicative):

    demand(t) = base_demand
                * daily_profile(hour_of_day, zone_type)
                * weekly_factor(day_of_week, zone_type)
                * seasonal_factor(day_of_year)
                * noise(t)

Each factor is normalised to a mean of ~1, so `base_demand_m3h` stays the
long-run average demand of the zone.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from veltrix.simulator.config import DemandConfig, SimulationConfig, ZoneType

# ---------------------------------------------------------------------------
# Daily profile shapes: a constant floor plus Gaussian "bumps" over the 24 h
# clock. Each bump is (centre_hour, amplitude, width_hours).
# These are plausible engineering assumptions, not fitted to real data
# (see docs/04_assumptions_limitations.md).
# ---------------------------------------------------------------------------
_DAILY_SHAPES: dict[ZoneType, tuple[float, list[tuple[float, float, float]]]] = {
    # Morning shower peak, small lunch peak, larger evening peak, quiet night.
    ZoneType.RESIDENTIAL: (0.30, [(7.5, 1.00, 1.2), (13.0, 0.35, 1.5), (20.0, 0.90, 1.8)]),
    # Business hours plateau, almost nothing at night.
    ZoneType.COMMERCIAL: (0.15, [(13.5, 1.00, 3.5)]),
    # High constant base load (continuous processes) plus a day shift.
    ZoneType.INDUSTRIAL: (0.70, [(11.0, 0.50, 4.0)]),
}

# Relative demand per weekday, Monday=0 .. Sunday=6 (normalised to mean 1 below).
_WEEKLY_SHAPES: dict[ZoneType, list[float]] = {
    ZoneType.RESIDENTIAL: [1.00, 1.00, 1.00, 1.00, 1.00, 1.08, 1.10],
    ZoneType.COMMERCIAL: [1.00, 1.00, 1.00, 1.00, 1.00, 0.55, 0.35],
    ZoneType.INDUSTRIAL: [1.00, 1.00, 1.00, 1.00, 1.00, 0.70, 0.50],
}


def daily_profile(hours: np.ndarray, zone_type: ZoneType) -> np.ndarray:
    """Return the relative demand for fractional hours of day in [0, 24).

    The result is normalised so its average over a full day is exactly 1.
    """
    floor, bumps = _DAILY_SHAPES[zone_type]

    def raw(h: np.ndarray) -> np.ndarray:
        value = np.full_like(h, floor, dtype=float)
        for centre, amplitude, width in bumps:
            # Circular distance on the 24 h clock: 23:00 and 01:00 are 2 h apart.
            d = np.abs(h - centre)
            d = np.minimum(d, 24.0 - d)
            value += amplitude * np.exp(-0.5 * (d / width) ** 2)
        return value

    # Normalise using a fine 1-minute grid, so the mean is independent of freq.
    day_mean = raw(np.arange(0, 24, 1 / 60)).mean()
    return raw(hours) / day_mean


def weekly_factor(day_of_week: np.ndarray, zone_type: ZoneType) -> np.ndarray:
    shape = np.asarray(_WEEKLY_SHAPES[zone_type])
    return (shape / shape.mean())[day_of_week]


def seasonal_factor(day_of_year: np.ndarray, cfg: DemandConfig) -> np.ndarray:
    # A cosine has a mean of 0 over a year, so the factor's mean is 1.
    phase = 2 * np.pi * (day_of_year - cfg.seasonal_peak_day) / 365.25
    return 1.0 + cfg.seasonal_amplitude * np.cos(phase)


def ar1_noise(n: int, std: float, phi: float, rng: np.random.Generator) -> np.ndarray:
    """Autocorrelated (AR(1)) noise with a stationary standard deviation `std`.

    Real demand deviations persist: if a zone uses more water than usual at
    10:00, it probably still does at 10:15. White (independent) noise would
    look unrealistically jagged and would make forecasting artificially hard
    in some ways and artificially easy in others.

        e[t] = phi * e[t-1] + sqrt(1 - phi^2) * std * z[t],   z ~ N(0, 1)
    """
    innovations = rng.standard_normal(n) * std * np.sqrt(1 - phi**2)
    e = np.empty(n)
    e[0] = rng.standard_normal() * std  # start in the stationary distribution
    for t in range(1, n):
        e[t] = phi * e[t - 1] + innovations[t]
    return e


def zone_rng(seed: int, zone_id: str) -> np.random.Generator:
    """Independent, reproducible random stream per zone.

    Seeding from (global seed, stable hash of zone_id) means adding or
    reordering zones does not change the data of existing zones.
    zlib.crc32 is used because Python's built-in hash() is randomised per run.
    """
    return np.random.default_rng([seed, zlib.crc32(zone_id.encode("utf-8"))])


def make_time_index(cfg: SimulationConfig) -> pd.DatetimeIndex:
    periods = cfg.days * 24 * 60 // cfg.freq_minutes
    return pd.date_range(
        cfg.start, periods=periods, freq=f"{cfg.freq_minutes}min", name="timestamp"
    )


def generate_true_demand(cfg: SimulationConfig) -> pd.DataFrame:
    """Return a DataFrame of true demand (m3/h): index=timestamp, one column per zone."""
    index = make_time_index(cfg)
    hours = (index.hour + index.minute / 60).to_numpy(dtype=float)
    dow = index.dayofweek.to_numpy()
    doy = index.dayofyear.to_numpy()
    season = seasonal_factor(doy, cfg.demand)

    columns: dict[str, np.ndarray] = {}
    for zone in cfg.zones:
        rng = zone_rng(cfg.seed, zone.zone_id)
        noise = ar1_noise(len(index), cfg.demand.noise_std, cfg.demand.noise_autocorr, rng)
        demand = (
            zone.base_demand_m3h
            * daily_profile(hours, zone.type)
            * weekly_factor(dow, zone.type)
            * season
            * (1.0 + noise)
        )
        # Physical constraint: demand can never be negative.
        columns[zone.zone_id] = np.clip(demand, 0.0, None)

    return pd.DataFrame(columns, index=index)
