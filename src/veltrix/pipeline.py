"""Run DVC pipeline stages without an activated virtual environment.

Usage:
    python -m veltrix.pipeline validate@sim_v1            # the stage and what it depends on
    python -m veltrix.pipeline --single train_anomaly     # this stage only
    python -m veltrix.pipeline --single --force train_anomaly

The stages in dvc.yaml call plain `python`. A scheduler starts this module with
a full path to the project's Python and nothing activated, so `python` would be
some other interpreter, or none. This puts the right one first on PATH.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def stage_environment() -> dict[str, str]:
    here = str(Path(sys.executable).parent)  # not resolve(): that leaves the venv on Linux
    return {**os.environ, "PATH": here + os.pathsep + os.environ.get("PATH", "")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run DVC stages with this Python.")
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--single", action="store_true", help="Do not run upstream stages.")
    ap.add_argument("--force", action="store_true", help="Run even if nothing changed.")
    a = ap.parse_args(argv)
    cmd = [sys.executable, "-m", "dvc", "repro", *a.stages]
    cmd += ["--single-item"] * a.single + ["--force"] * a.force
    return subprocess.run(cmd, env=stage_environment(), check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
