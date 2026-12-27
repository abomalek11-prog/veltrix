"""Append every demand forecast to a JSON-lines file (docs/13).

Prometheus answers "is the service healthy now?". It cannot answer "were the
forecasts right?", because the actual flow arrives 1 or 24 hours later. That
needs each forecast on record, with its inputs, to be joined with the actuals.

Enabled by VELTRIX_PREDICTION_LOG=<file>. The file rotates, so it cannot fill
the disk. A write error is reported on stderr and never fails the request.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pandas as pd

LOG_ENV = "VELTRIX_PREDICTION_LOG"
MAX_BYTES = 20_000_000
BACKUPS = 4


class PredictionLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handler = RotatingFileHandler(
            self.path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8", delay=True
        )

    @classmethod
    def from_environment(cls) -> PredictionLog | None:
        path = os.environ.get(LOG_ENV)
        return cls(path) if path else None

    def write(
        self,
        *,
        request_id: str,
        model: str,
        version: str,
        zone: str,
        origin: datetime,
        horizon_h: int,
        prediction: float,
        features: pd.DataFrame,
    ) -> None:
        # Calendar and one-hot columns follow from origin and zone: not repeated.
        inputs = {
            k: None if pd.isna(v) else round(float(v), 4)
            for k, v in features.iloc[0].items()
            if k.startswith("y_")
        }
        record = {
            "logged_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "request_id": request_id,
            "model": model,
            "version": version,
            "zone": zone,
            "origin": origin.isoformat(),
            "horizon_h": horizon_h,
            "prediction": prediction,
            "features": inputs,
        }
        self._handler.handle(
            logging.LogRecord("prediction", logging.INFO, "", 0, json.dumps(record), None, None)
        )

    def close(self) -> None:
        self._handler.close()
