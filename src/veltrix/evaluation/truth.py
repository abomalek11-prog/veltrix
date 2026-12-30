"""The one door to the simulator's ground truth.

Training scripts need the truth for three things: labels, calibrating an alert
threshold on validation, and scoring. They get it from here, so a search for
who reads `truth/` has one answer, and a test (tests/data/test_validation.py)
keeps it that way. Feature code and the serving code never import this module.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def events_path(dataset: str | Path) -> Path:
    """File with what the simulator really did (leaks, failures, sensor faults)."""
    return Path(dataset) / "truth" / "scenario_events.parquet"


def load_events(dataset: str | Path) -> pd.DataFrame:
    return pd.read_parquet(events_path(dataset))
