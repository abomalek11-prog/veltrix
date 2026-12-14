"""Load the models a service needs from the MLflow Model Registry.

Rules:
- Load by ALIAS (`production`), never "the latest version": only a version
  that passed the quality gate gets that alias (docs/09).
- Resolve the alias to a version number ONCE, then load that exact version.
  If the alias moves while the service runs, the service keeps serving the
  version it reports. No response can claim v3 and be computed by v4.
- A missing model is a state, not a crash. The pump-failure model has no
  production version yet (it failed its gate), so its endpoint answers 503
  with the reason, while forecasting keeps working.
- Input columns come from the model's logged signature, so the service
  always sends exactly the columns the model was trained on, in order.

Picking up a new production version requires a restart (in Phase 8, a
rolling restart in Kubernetes). That keeps one process = one model version,
which is easy to reason about and to roll back.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, ConfigDict, Field

from veltrix.tracking import tracking_uri

logger = logging.getLogger("veltrix.serving")


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    registered_name: str
    alias: str = "production"
    required: bool = True  # readiness fails if a required model is not loaded
    required_tags: list[str] = Field(default_factory=list)  # version tags the endpoint needs
    # sklearn: native estimator (predict / predict_proba).
    # pyfunc:  generic MLflow model; the leak detector is a pyfunc "model from code".
    flavor: Literal["sklearn", "pyfunc"] = "sklearn"


class ServingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    models: dict[str, ModelEntry]


def load_serving_config(path: str | Path) -> ServingConfig:
    return ServingConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass
class LoadedModel:
    key: str
    entry: ModelEntry
    ready: bool
    version: str | None = None
    run_id: str | None = None
    feature_names: list[str] = field(default_factory=list)
    tags: dict[str, str] = field(default_factory=dict)
    reason: str | None = None
    loaded_at: str | None = None
    model: Any = None

    def describe(self) -> dict:
        return {
            "key": self.key,
            "registered_name": self.entry.registered_name,
            "alias": self.entry.alias,
            "required": self.entry.required,
            "ready": self.ready,
            "version": self.version,
            "run_id": self.run_id,
            "loaded_at": self.loaded_at,
            "reason": self.reason,
        }


class ModelStore:
    def __init__(self, models: dict[str, LoadedModel]):
        self.models = models

    def get(self, key: str) -> LoadedModel | None:
        return self.models.get(key)

    @property
    def ready(self) -> bool:
        return all(m.ready for m in self.models.values() if m.entry.required)

    @classmethod
    def from_registry(cls, config: ServingConfig) -> ModelStore:
        mlflow.set_tracking_uri(tracking_uri())
        client = MlflowClient()
        return cls({key: _load(client, key, e) for key, e in config.models.items()})


def _single_threaded(model) -> None:
    """Set every n_jobs parameter (also inside pipelines) to 1.

    Training uses n_jobs=-1 to fit 200 trees in parallel. A request predicts
    ONE row, where starting worker threads costs more than it saves: measured
    on the development laptop, 94 ms -> 31 ms per forest prediction.
    It does not change the predictions.
    """
    params = model.get_params(deep=True) if hasattr(model, "get_params") else {}
    jobs = {k: 1 for k in params if k == "n_jobs" or k.endswith("__n_jobs")}
    if jobs:
        model.set_params(**jobs)


def _load(client: MlflowClient, key: str, entry: ModelEntry) -> LoadedModel:
    name, alias = entry.registered_name, entry.alias
    try:
        mv = client.get_model_version_by_alias(name, alias)
    except MlflowException:
        reason = f"no version of {name!r} has alias {alias!r}"
        logger.warning("%s: %s", key, reason)
        return LoadedModel(key, entry, ready=False, reason=reason)

    version = str(mv.version)
    missing = [t for t in entry.required_tags if t not in mv.tags]
    if missing:
        reason = f"{name} v{version} lacks version tags {missing}"
        logger.warning("%s: %s", key, reason)
        return LoadedModel(key, entry, ready=False, version=version, reason=reason)

    uri = f"models:/{name}/{version}"  # the exact version, not the alias
    try:
        flavor = mlflow.sklearn if entry.flavor == "sklearn" else mlflow.pyfunc
        model = flavor.load_model(uri)
        signature = mlflow.models.get_model_info(uri).signature
    except Exception as exc:  # a corrupt artifact must not take the whole service down
        reason = f"failed to load {name} v{version}: {exc}"
        logger.exception("%s: %s", key, reason)
        return LoadedModel(key, entry, ready=False, version=version, reason=reason)
    if signature is None:
        reason = f"{name} v{version} has no signature: input columns unknown"
        return LoadedModel(key, entry, ready=False, version=version, reason=reason)
    _single_threaded(model)

    logger.info("%s: loaded %s v%s (run %s)", key, name, version, mv.run_id)
    return LoadedModel(
        key,
        entry,
        ready=True,
        version=version,
        run_id=mv.run_id,
        feature_names=signature.inputs.input_names(),
        tags=dict(mv.tags),
        loaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model=model,
    )
