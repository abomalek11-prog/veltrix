"""Data CONTRACT checks for raw telemetry.

Two kinds of problems, handled differently:

1. Contract violations (this module): wrong columns or types, duplicate keys,
   unknown sensors. The data is structurally broken, and everything downstream
   would be wrong, so we STOP the pipeline (fail fast) and report every problem
   at once.
2. Quality issues (quality.py): a missing value, an implausible reading, a
   stuck sensor. These are normal in real telemetry, so we FLAG the rows and
   continue.

Why vectorised pandas checks instead of a Pydantic model per row? With ~2M
rows, per-row Pydantic validation takes minutes. Column-wise checks take
milliseconds. (Libraries such as pandera or Great Expectations do the same
thing at scale; our checks are few enough to write explicitly.)
"""

from __future__ import annotations

import pandas as pd

TELEMETRY_COLUMNS = ["timestamp", "sensor_id", "metric", "value"]


class DataContractError(ValueError):
    """The dataset violates its schema contract and must not be used."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Data contract violated:\n  - " + "\n  - ".join(problems))


def check_telemetry_contract(telemetry: pd.DataFrame, sensors: pd.DataFrame) -> None:
    """Raise DataContractError listing ALL violations; return None if valid."""
    problems: list[str] = []

    # 1. Exact column set. Extra columns could be leaked labels.
    if list(telemetry.columns) != TELEMETRY_COLUMNS:
        problems.append(f"columns are {list(telemetry.columns)}, expected {TELEMETRY_COLUMNS}")
        raise DataContractError(problems)  # nothing else can be checked reliably

    # 2. Types
    if not pd.api.types.is_datetime64_any_dtype(telemetry["timestamp"]):
        problems.append(f"timestamp has dtype {telemetry['timestamp'].dtype}, expected datetime")
    if not pd.api.types.is_float_dtype(telemetry["value"]):
        problems.append(f"value has dtype {telemetry['value'].dtype}, expected float")

    # 3. Keys must be complete and unique
    for col in ("timestamp", "sensor_id", "metric"):
        n_null = int(telemetry[col].isna().sum())
        if n_null:
            problems.append(f"{n_null} null(s) in key column '{col}'")
    n_dup = int(telemetry.duplicated(["timestamp", "sensor_id"]).sum())
    if n_dup:
        problems.append(f"{n_dup} duplicate (timestamp, sensor_id) row(s)")

    # 4. Referential integrity with the sensor registry
    registry = sensors.set_index("sensor_id")["metric"]
    # De-duplicate BEFORE converting to str: 30 unique pairs, not 2M strings.
    pairs = telemetry[["sensor_id", "metric"]].drop_duplicates().astype(str)
    unknown = sorted(set(pairs["sensor_id"]) - set(registry.index))
    if unknown:
        problems.append(f"unknown sensor_id(s): {unknown[:10]}")

    expected = pairs["sensor_id"].map(registry)
    wrong = pairs[expected.notna() & (expected != pairs["metric"])]
    if len(wrong):
        problems.append(
            f"metric does not match registry for: {wrong['sensor_id'].tolist()[:10]}"
        )

    if problems:
        raise DataContractError(problems)
