"""Load the models a service needs from the MLflow Model Registry, or from a
model bundle exported from it (bundle.py) when VELTRIX_MODEL_BUNDLE is set.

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

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import Model
from pydantic import BaseModel, ConfigDict, Field

from veltrix.tracking import tracking_uri

logger = logging.getLogger("veltrix.serving")

BUNDLE_MANIFEST = "bundle.json"
BUNDLE_ENV = "VELTRIX_MODEL_BUNDLE"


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
        return cls({key: _from_registry(client, key, e) for key, e in config.models.items()})

    @classmethod
    def from_bundle(cls, config: ServingConfig, root: str | Path) -> ModelStore:
        root = Path(root)
        try:
            manifest = json.loads((root / BUNDLE_MANIFEST).read_text(encoding="utf-8"))["models"]
            if not isinstance(manifest, dict):
                raise ValueError("'models' is not a mapping")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Start anyway: /ready then reports 503 with the reason, which is
            # easier to diagnose than a container that restarts in a loop.
            reason = f"no readable model bundle at {root}: {exc!r}"
            logger.error(reason)
            return cls(
                {k: LoadedModel(k, e, ready=False, reason=reason) for k, e in config.models.items()}
            )
        return cls({k: _from_bundle(root, manifest.get(k), k, e) for k, e in config.models.items()})

    @classmethod
    def from_environment(cls, config: ServingConfig) -> ModelStore:
        """Bundle if VELTRIX_MODEL_BUNDLE is set (containers), else the registry."""
        bundle = os.environ.get(BUNDLE_ENV)
        return cls.from_bundle(config, bundle) if bundle else cls.from_registry(config)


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


def file_hashes(folder: Path) -> dict[str, str]:
    """SHA-256 of every file below `folder`, by relative POSIX path."""
    out = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            with p.open("rb") as f:
                out[p.relative_to(folder).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return out


def _missing_tags(entry: ModelEntry, version: str, tags: dict[str, str]) -> str | None:
    missing = [t for t in entry.required_tags if t not in tags]
    return f"{entry.registered_name} v{version} lacks version tags {missing}" if missing else None


def resolve(client: MlflowClient, entry: ModelEntry):
    """Alias -> exact model version. Returns (version or None, why it cannot be served or None)."""
    try:
        mv = client.get_model_version_by_alias(entry.registered_name, entry.alias)
    except MlflowException:
        return None, f"no version of {entry.registered_name!r} has alias {entry.alias!r}"
    return mv, _missing_tags(entry, str(mv.version), mv.tags)


def _from_registry(client: MlflowClient, key: str, entry: ModelEntry) -> LoadedModel:
    mv, reason = resolve(client, entry)
    version = str(mv.version) if mv else None
    if reason:
        logger.warning("%s: %s", key, reason)
        return LoadedModel(key, entry, ready=False, version=version, reason=reason)
    # the exact version, not the alias
    uri = f"models:/{entry.registered_name}/{version}"
    return _load(key, entry, uri, version, mv.run_id, dict(mv.tags))


def _from_bundle(root: Path, item: dict | None, key: str, entry: ModelEntry) -> LoadedModel:
    if item is None or "reason" in item:
        reason = item["reason"] if item else f"model {key!r} is not in the bundle"
        logger.warning("%s: %s", key, reason)
        return LoadedModel(key, entry, ready=False, reason=reason)
    lacking = {"version", "tags", "files", "run_id"} - set(item)
    if lacking:  # written by another version of the exporter
        reason = f"model {key!r}: bundle entry lacks {sorted(lacking)}"
        logger.error(reason)
        return LoadedModel(key, entry, ready=False, reason=reason)
    version = item["version"]
    reason = _missing_tags(entry, version, item["tags"])
    # Verify BEFORE loading: the leak model's folder contains code that runs on
    # load. This detects a damaged or partly copied bundle. It is not a
    # signature: whoever can rewrite bundle.json can also rewrite the hashes.
    if reason is None:
        try:
            # rglob skips an unreadable folder silently; listdir reports it.
            os.listdir(root / key)
            if file_hashes(root / key) != item["files"]:
                reason = f"{entry.registered_name} v{version}: files do not match their checksums"
        except OSError as exc:
            reason = f"{entry.registered_name} v{version}: cannot read bundle files: {exc}"
    if reason:
        logger.error("%s: %s", key, reason)
        return LoadedModel(key, entry, ready=False, version=version, reason=reason)
    return _load(key, entry, str(root / key), version, item["run_id"], item["tags"])


def _load(
    key: str, entry: ModelEntry, uri: str, version: str, run_id: str, tags: dict[str, str]
) -> LoadedModel:
    name = entry.registered_name
    try:
        flavor = mlflow.sklearn if entry.flavor == "sklearn" else mlflow.pyfunc
        model = flavor.load_model(uri)
        # Read from the MLmodel file. get_model_info() would also query the
        # tracking database, which does not exist next to a bundle.
        signature = Model.load(uri).signature
    except Exception as exc:  # a corrupt artifact must not take the whole service down
        reason = f"failed to load {name} v{version}: {exc}"
        logger.exception("%s: %s", key, reason)
        return LoadedModel(key, entry, ready=False, version=version, reason=reason)
    if signature is None:
        reason = f"{name} v{version} has no signature: input columns unknown"
        return LoadedModel(key, entry, ready=False, version=version, reason=reason)
    _single_threaded(model)

    logger.info("%s: loaded %s v%s (run %s)", key, name, version, run_id)
    return LoadedModel(
        key,
        entry,
        ready=True,
        version=version,
        run_id=run_id,
        feature_names=signature.inputs.input_names(),
        tags=tags,
        loaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model=model,
    )
