"""The leak detector as an MLflow "model from code".

The rule detectors are not scikit-learn estimators, so they cannot be logged
with the sklearn flavor. MLflow's pyfunc flavor can wrap any Python object,
but by default it PICKLES that object, and loading a pickle can run
arbitrary code (the reason Phase 3 uses skops for sklearn models).

"Models from code" avoids pickle entirely. MLflow stores THIS FILE as the
model's code and a small JSON file as its parameters (rule name, fitted
scales, alarm threshold). Loading the model runs this file and reads the
JSON. Nothing is unpickled.

The score is computed by the SAME detector classes used in training
(veltrix.models.anomaly.detectors), so serving cannot drift from evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.pyfunc import PythonModel

from veltrix.models.anomaly.detectors import CombinedRule, FlowRule, MNFRule

SERVABLE_DETECTORS = {"flow_rule": FlowRule, "mnf_rule": MNFRule, "combined_rule": CombinedRule}


def fitted_params(detector) -> dict[str, float]:
    """Learned attributes, by the sklearn convention of a trailing underscore."""
    return {k: float(v) for k, v in vars(detector).items() if k.endswith("_")}


def detector_from_params(params: dict):
    detector = SERVABLE_DETECTORS[params["detector"]]()
    for name, value in params.get("fitted", {}).items():
        setattr(detector, name, value)
    return detector


class LeakDetectorModel(PythonModel):
    """Input: one row per (zone, hour) with ANOMALY_FEATURES. Output: score, alarm."""

    def __init__(self, params: dict | None = None):
        if params is not None:
            self._configure(params)

    def _configure(self, params: dict) -> None:
        self.detector = detector_from_params(params)
        self.threshold = float(params["threshold"])

    def load_context(self, context) -> None:
        params = json.loads(Path(context.artifacts["params"]).read_text(encoding="utf-8"))
        self._configure(params)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        score = self.detector.score(model_input)
        # Strictly greater, exactly as alarms were evaluated in training.
        return pd.DataFrame({"score": score, "alarm": score > self.threshold})


mlflow.models.set_model(LeakDetectorModel())
