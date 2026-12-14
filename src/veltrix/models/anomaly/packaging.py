"""Select the leak detector to deploy and log it to the MLflow Model Registry."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import mlflow
import numpy
import pandas as pd
from mlflow.models import infer_signature

from veltrix.features.anomaly import ANOMALY_FEATURES
from veltrix.models.anomaly.serving_model import (
    SERVABLE_DETECTORS,
    LeakDetectorModel,
    fitted_params,
)

MODEL_CODE = Path(__file__).with_name("serving_model.py")


def select_detector(results: dict[str, dict]) -> str:
    """Choose on VALIDATION only.

    Every detector's threshold already meets the false-alarm budget on
    validation (that is how it was chosen). Among them: the highest event
    recall, then the highest episode precision (fewer wasted call-outs).
    """
    return max(
        results,
        key=lambda n: (results[n]["val"]["event_recall"], results[n]["val"]["episode_precision"]),
    )


def log_leak_model(
    detector, threshold: float, example: pd.DataFrame, registered_name: str | None
) -> str | None:
    """Log the detector as a pyfunc model from code. Returns the registry version."""
    if detector.name not in SERVABLE_DETECTORS:
        raise ValueError(
            f"{detector.name} cannot be packaged; servable: {list(SERVABLE_DETECTORS)}"
        )
    params = {
        "detector": detector.name,
        "threshold": float(threshold),
        "fitted": fitted_params(detector),
        "features": ANOMALY_FEATURES,
    }
    x = example[ANOMALY_FEATURES].astype(float)
    signature = infer_signature(x, LeakDetectorModel(params).predict(None, x))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "leak_params.json"
        path.write_text(json.dumps(params, indent=2), encoding="utf-8")
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=str(MODEL_CODE),
            artifacts={"params": str(path)},
            signature=signature,
            input_example=x.dropna().head(5),
            registered_model_name=registered_name,
            # The model code imports veltrix, which the serving image installs
            # from this repository. Pin the libraries it calls.
            pip_requirements=[f"numpy=={numpy.__version__}", f"pandas=={pd.__version__}"],
        )
    version = info.registered_model_version
    if registered_name and version is not None:
        client = mlflow.MlflowClient()
        client.set_model_version_tag(registered_name, str(version), "detector", detector.name)
        client.set_model_version_tag(
            registered_name, str(version), "alarm_threshold", str(threshold)
        )
        return str(version)
    return None
