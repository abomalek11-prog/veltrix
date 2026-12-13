"""Named, independent random streams.

Every random component (a zone's demand noise, a sensor's measurement error,
a site's outages, ...) gets its own stream derived from the global seed and a
stable name. Consequences:

- Same config + seed => identical dataset (reproducibility).
- Adding a sensor or zone does not shift the random numbers of the others,
  so experiments stay comparable after the network grows.

zlib.crc32 is used instead of Python's hash(), which is randomised per process.
"""

from __future__ import annotations

import zlib

import numpy as np


def stream(seed: int, namespace: str, key: str) -> np.random.Generator:
    name = f"{namespace}:{key}".encode()
    return np.random.default_rng([seed, zlib.crc32(name)])
