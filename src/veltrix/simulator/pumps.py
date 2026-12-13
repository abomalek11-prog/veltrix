"""Pump condition model: how a pump's health shows up in its signals.

Health h is in [0, 1]: 1 = as new, 0 = at the point of failure.
During degradation h falls as  h = 1 - progress**2. The decline is slow at
first and accelerates near the end, which is the typical shape of a
"P-F curve" in reliability engineering (potential failure -> functional failure).

How health appears in measurable signals (only while the pump runs):

- Vibration (mm/s RMS):  1.8 * (1 + 3 * (1 - h)**2)
    1.8 mm/s is a healthy medium-sized pump. At h = 0 it reaches 7.2 mm/s,
    which ISO 10816 classes as "unacceptable / damage likely".
- Bearing temperature: follows a target with a 1-hour thermal lag.
    target = ambient + 25 + 20 * (1 - h)**1.5   when running
    target = ambient                            when stopped
- Efficiency: eta_effective = eta * (1 - 0.25 * (1 - h)). A worn pump draws
  more power for the same flow.

These are engineering assumptions chosen for plausibility, not fitted to a
real pump fleet (see docs/04_assumptions_limitations.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HEALTHY_VIBRATION_MM_S = 1.8
STOPPED_VIBRATION_MM_S = 0.2  # background vibration transmitted from nearby machines
THERMAL_TIME_CONSTANT_H = 1.0
MAX_EFFICIENCY_LOSS = 0.25


def degradation_health(progress: np.ndarray) -> np.ndarray:
    """Health for degradation progress in [0, 1] (0 = onset, 1 = failure)."""
    return 1.0 - np.clip(progress, 0.0, 1.0) ** 2


def efficiency_factor(health: np.ndarray) -> np.ndarray:
    return 1.0 - MAX_EFFICIENCY_LOSS * (1.0 - health)


def vibration(running: np.ndarray, health: np.ndarray) -> np.ndarray:
    running_level = HEALTHY_VIBRATION_MM_S * (1.0 + 3.0 * (1.0 - health) ** 2)
    return np.where(running, running_level, STOPPED_VIBRATION_MM_S)


def ambient_temperature(index: pd.DatetimeIndex) -> np.ndarray:
    """Pump-room air temperature: seasonal swing plus a small daily cycle."""
    doy = index.dayofyear.to_numpy()
    hour = (index.hour + index.minute / 60).to_numpy()
    seasonal = 8.0 * np.cos(2 * np.pi * (doy - 200) / 365.25)
    daily = 3.0 * np.cos(2 * np.pi * (hour - 15) / 24)
    return 18.0 + seasonal + daily


def bearing_temperature(
    running: np.ndarray, health: np.ndarray, ambient: np.ndarray, dt_h: float
) -> np.ndarray:
    """First-order thermal lag towards a target temperature.

    T[t] = T[t-1] + (target[t] - T[t-1]) * alpha,   alpha = 1 - exp(-dt / tau)

    A pump does not jump to its running temperature the moment it starts.
    It warms up over about an hour, and cools down similarly after stopping.
    """
    target = np.where(running, ambient + 25.0 + 20.0 * (1.0 - health) ** 1.5, ambient)
    alpha = 1.0 - np.exp(-dt_h / THERMAL_TIME_CONSTANT_H)
    temp = np.empty_like(target)
    temp[0] = target[0]
    for t in range(1, len(target)):
        temp[t] = temp[t - 1] + (target[t] - temp[t - 1]) * alpha
    return temp
