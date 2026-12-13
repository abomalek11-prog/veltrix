"""Experiment tracking with MLflow: one place for the conventions every
training script follows.

Where runs go:
  MLFLOW_TRACKING_URI environment variable, or by default a local SQLite file
  `mlflow.db` in the working directory (artifacts in ./mlruns). SQLite, not
  plain files, because the Model Registry needs a database backend.

What every run records (so any number can be traced back to its origin):
  - params:  the full experiment config, flattened ("models.random_forest.n_estimators")
  - tags:    code git commit (+ "dirty" flag if there were uncommitted changes),
             dataset fingerprint, simulator config hash, data kind (SIMULATED)
  - metrics: by convention "<split>_<metric>" for the selected model, and
             "<split>_<metric>__<candidate>" for every candidate
  - artifacts: the JSON report; the selected model (where one exists)

The dataset fingerprint is a SHA-256 over the bytes of the input files. Two
runs are only comparable (e.g. by the quality gate) if their fingerprints match.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
MAX_PARAM_LENGTH = 500
TRUSTED_SKOPS_TYPES = ["sklearn.tree._tree.Tree"]


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def git_state() -> dict[str, str]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    commit = run("rev-parse", "HEAD") or "unknown"
    # Ignore untracked files: only changes to tracked code make the commit inexact.
    dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    return {"git_commit": commit, "git_dirty": str(dirty).lower()}


def fingerprint(paths: list[Path]) -> str:
    """SHA-256 over file names and bytes, in a fixed order. Short form for tags."""
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(p.name.encode())
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def simulator_config_hash(dataset_dir: Path) -> str:
    """Simulator config hash from a raw dataset (manifest.json) or a validated
    one (source_manifest.json, the raw manifest copied by the validation step)."""
    for name in ("manifest.json", "source_manifest.json"):
        manifest = Path(dataset_dir) / name
        if manifest.exists():
            m = json.loads(manifest.read_text(encoding="utf-8"))
            return m.get("config_sha256", "unknown")[:16]
    return "unknown"


def dataset_tags(dataset_dir: Path, extra_files: list[Path] = ()) -> dict[str, str]:
    """Lineage tags for a validated dataset plus any extra input files (e.g. labels)."""
    d = Path(dataset_dir)
    files = [d / "telemetry_validated.parquet", *extra_files]
    return {
        "dataset": d.as_posix(),
        "dataset_fingerprint": fingerprint(files),
        "simulator_config_sha256": simulator_config_hash(d),
    }


def flatten(d: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = str(v)[:MAX_PARAM_LENGTH]
    return out


@contextmanager
def tracked_run(
    experiment: str,
    run_name: str,
    config: dict,
    tags: dict[str, str],
    enabled: bool = True,
) -> Iterator[mlflow.ActiveRun | None]:
    """Start an MLflow run with the standard params and tags, or do nothing."""
    if not enabled:
        yield None
        return
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(flatten(config))
        mlflow.set_tags({"data_kind": "SIMULATED", **git_state(), **tags})
        yield run


def log_candidate_metrics(results: dict[str, dict], splits=("val", "test")) -> None:
    """Log numeric metrics of every candidate as '<split>_<metric>__<candidate>'."""
    metrics = {}
    for cand, res in results.items():
        for s in splits:
            for k, v in res.get(s, {}).items():
                if isinstance(v, int | float) and not isinstance(v, bool) and v == v:
                    metrics[f"{s}_{k}__{cand}"] = float(v)
    mlflow.log_metrics(metrics)


def numeric_metrics(d: dict, prefix: str = "") -> dict[str, float]:
    """Keep int/float values (not bools, not NaN), with an optional key prefix."""
    return {
        f"{prefix}{k}": float(v)
        for k, v in d.items()
        if isinstance(v, int | float) and not isinstance(v, bool) and v == v
    }


def log_sklearn_model(
    model, example, registered_name: str | None, version_tags: dict[str, str] | None = None
) -> str | None:
    """Log a fitted sklearn model with its input/output signature; optionally register it.

    The signature records the exact feature columns and dtypes the model
    expects. A serving layer can then reject a request with missing or
    renamed columns instead of silently predicting garbage.
    Returns the new registry version, or None if not registered.
    """
    import numpy
    import pandas
    import sklearn
    from mlflow.models import infer_signature

    signature = infer_signature(example, model.predict(example))
    # Pin the serving environment explicitly. Faster than letting MLflow infer
    # it by import tracing, and exact: the model is loaded with the same
    # library versions it was trained with.
    requirements = [
        f"scikit-learn=={sklearn.__version__}",
        f"numpy=={numpy.__version__}",
        f"pandas=={pandas.__version__}",
    ]
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        signature=signature,
        input_example=example.head(5),
        registered_model_name=registered_name,
        pip_requirements=requirements,
        # MLflow saves sklearn models with skops instead of pickle: loading a
        # pickle can execute arbitrary code, skops only rebuilds allowed types.
        # Tree node storage must be allowed explicitly. We trust it because we
        # trained the model ourselves; never widen this list to make a file
        # from an unknown source load.
        skops_trusted_types=TRUSTED_SKOPS_TYPES,
    )
    version = info.registered_model_version
    if registered_name and version is not None:
        client = mlflow.MlflowClient()
        for k, v in (version_tags or {}).items():
            client.set_model_version_tag(registered_name, str(version), k, v)
        return str(version)
    return None
