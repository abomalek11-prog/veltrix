import hashlib
import os
import shutil
import sys
from pathlib import Path

import yaml

from veltrix import pipeline


def test_stages_run_with_this_python_even_without_activation(monkeypatch):
    monkeypatch.setenv("PATH", os.pathsep.join(["/somewhere/else"]))
    found = shutil.which("python", path=pipeline.stage_environment()["PATH"])
    assert found and Path(found).parent == Path(sys.executable).parent


def test_flags_and_exit_code_reach_dvc(monkeypatch):
    seen = {}

    def run(cmd, env, check):
        seen["cmd"] = cmd
        return type("Done", (), {"returncode": 7})()

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    assert pipeline.main(["--single", "--force", "train_anomaly"]) == 7
    assert seen["cmd"][1:] == ["-m", "dvc", "repro", "train_anomaly", "--single-item", "--force"]


def test_committed_reports_match_dvc_lock():
    """Otherwise DVC calls them changed on every fresh clone and retrains everything.

    It happened: Windows wrote CRLF, DVC hashed that, and Git stored LF.
    """
    root = Path(__file__).resolve().parents[2]
    lock = yaml.safe_load((root / "dvc.lock").read_text(encoding="utf-8"))
    outs = [o for stage in lock["stages"].values() for o in stage.get("outs", [])]
    reports = [o for o in outs if o["path"].startswith("reports/")]
    assert len(reports) == 4
    for o in reports:
        assert hashlib.md5((root / o["path"]).read_bytes()).hexdigest() == o["md5"], o["path"]
