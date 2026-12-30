"""Export the production models to a self-contained folder: the MODEL BUNDLE.

Usage (PowerShell, from the project root):
    python -m veltrix.serving.bundle --out dist/model-bundle

Why: the local MLflow registry stores ABSOLUTE artifact paths of the machine
that trained the models (file:///C:/Users/...). A Linux container cannot
resolve them, and it should not need a tracking database just to predict.

Layout:
    bundle.json          for each model: registered name, version, run id,
                         version tags, and the SHA-256 of every file
    <model key>/...      the MLflow model folder; only machine-specific paths in its
                         MLmodel file are rewritten (make_portable)

Only versions that hold the serving alias (`production`) are exported, so the
quality gate still decides what can be deployed. A model without one is
recorded with the reason. A missing REQUIRED model fails the export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

import mlflow
import yaml
from mlflow import MlflowClient

from veltrix.serving.model_store import (
    BUNDLE_MANIFEST,
    ModelEntry,
    ServingConfig,
    file_hashes,
    load_serving_config,
    resolve,
)
from veltrix.tracking import tracking_uri


def _is_replaceable(out: Path) -> bool:
    """Only an empty folder or a previous bundle may be overwritten."""
    return not out.exists() or (
        out.is_dir() and (not any(out.iterdir()) or (out / BUNDLE_MANIFEST).is_file())
    )


def make_portable(model_dir: Path) -> None:
    """Remove the training machine's paths from an MLmodel file.

    For a "model from code", MLflow 3.18 stores the ABSOLUTE source path and,
    on load, takes its base name with the rules of the CURRENT system. A path
    written on Windows has no "/" in it, so on Linux the base name is the whole
    string and loading fails, although the file is right there in the folder.
    """
    path = model_dir / "MLmodel"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    pyfunc = spec["flavors"]["python_function"]
    if pyfunc.get("model_code_path"):
        # PureWindowsPath splits on backslashes and slashes, on every system.
        pyfunc["model_code_path"] = PureWindowsPath(pyfunc["model_code_path"]).name
    for artifact in (pyfunc.get("artifacts") or {}).values():
        artifact["uri"] = artifact["path"]  # was a temporary file on that machine
    spec["artifact_path"] = "."
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")


def _make_readable(root: Path) -> None:
    """Let any user read the bundle (folders 755, files 644).

    Temporary folders are created with mode 700 and copytree keeps that mode,
    so on Linux the container's user could not open the models. No effect on
    Windows, and nothing in a bundle is secret.
    """
    for p in (root, *root.rglob("*")):
        p.chmod(0o755 if p.is_dir() else 0o644)


def _export_one(client: MlflowClient, key: str, entry: ModelEntry, root: Path) -> dict:
    mv, reason = resolve(client, entry)
    if reason:
        return {"registered_name": entry.registered_name, "reason": reason}
    with tempfile.TemporaryDirectory() as tmp:
        src = mlflow.artifacts.download_artifacts(
            f"models:/{entry.registered_name}/{mv.version}", dst_path=tmp
        )
        shutil.copytree(src, root / key)
    make_portable(root / key)
    return {
        "registered_name": entry.registered_name,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "tags": dict(mv.tags),
        "files": file_hashes(root / key),
    }


def export_bundle(config: ServingConfig, out: Path) -> dict:
    out = Path(out)
    if not _is_replaceable(out):
        raise SystemExit(f"{out} exists and is not a model bundle: refusing to overwrite it")
    mlflow.set_tracking_uri(tracking_uri())
    client = MlflowClient()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Build next to the target and swap at the end: a failed export must not
    # destroy the bundle that works now.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "bundle"
        root.mkdir()
        models = {k: _export_one(client, k, e, root) for k, e in config.models.items()}
        missing = [k for k, e in config.models.items() if e.required and "reason" in models[k]]
        if missing:
            raise SystemExit(
                "required models are not exportable: "
                + "; ".join(f"{k}: {models[k]['reason']}" for k in missing)
            )
        manifest = {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "data_kind": "SIMULATED",
            "models": models,
        }
        (root / BUNDLE_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _make_readable(root)
        # Move the old bundle aside instead of deleting it first: if a file in
        # it is open (Windows), the rename fails and nothing has changed yet.
        old = Path(tmp) / "old"
        if out.exists():
            out.rename(old)
        try:
            shutil.move(root, out)
        except BaseException:
            if old.exists() and not out.exists():
                old.rename(out)
            raise
    return manifest


def bundle_digest(out: Path) -> str:
    """Short id of a bundle's content (all model file hashes), independent of its date."""
    models = json.loads((Path(out) / BUNDLE_MANIFEST).read_text(encoding="utf-8"))["models"]
    files = {k: m.get("files") for k, m in models.items()}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export production models for deployment.")
    ap.add_argument("--config", default="configs/serving.yaml")
    ap.add_argument("--out", default="dist/model-bundle")
    a = ap.parse_args(argv)
    manifest = export_bundle(load_serving_config(a.config), Path(a.out))
    for key, m in manifest["models"].items():
        print(
            f"  {key:<14} " + (f"v{m['version']}" if "version" in m else f"SKIPPED: {m['reason']}")
        )
    print(f"bundle {bundle_digest(a.out)} written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
