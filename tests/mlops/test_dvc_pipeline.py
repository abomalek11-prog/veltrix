"""Static checks on dvc.yaml: every path and module it names must exist.

A typo in dvc.yaml only fails when that stage is reproduced, which can be
minutes into a run. These checks catch it in under a second.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))
DATASETS = PIPELINE["vars"][0]["datasets"]


def _stages() -> list[tuple[str, dict]]:
    """Expand foreach stages the same way DVC does (${key}, ${item.days})."""
    out = []
    for name, stage in PIPELINE["stages"].items():
        if "foreach" not in stage:
            out.append((name, stage))
            continue
        for key, item in DATASETS.items():
            text = yaml.safe_dump(stage["do"])
            text = text.replace("${key}", key).replace("${item.days}", str(item["days"]))
            out.append((f"{name}@{key}", yaml.safe_load(text)))
    return out


def _paths(entries: list) -> list[str]:
    return [next(iter(e)) if isinstance(e, dict) else e for e in entries or []]


def test_code_and_param_dependencies_exist():
    for name, stage in _stages():
        for dep in _paths(stage.get("deps")):
            if dep.startswith("data/"):
                continue  # produced by an upstream stage
            assert (ROOT / dep).exists(), f"{name}: missing dependency {dep}"
        for param_file in _paths(stage.get("params")):
            assert (ROOT / param_file).exists(), f"{name}: missing params file {param_file}"


def test_commands_call_existing_modules():
    for name, stage in _stages():
        parts = stage["cmd"].split()
        assert parts[:2] == ["python", "-m"], f"{name}: expected 'python -m <module>'"
        assert importlib.util.find_spec(parts[2]) is not None, f"{name}: no module {parts[2]}"


def test_every_data_dependency_is_produced_by_a_stage():
    produced = {p for _, s in _stages() for p in _paths(s.get("outs"))}
    for name, stage in _stages():
        for dep in _paths(stage.get("deps")):
            if dep.startswith("data/"):
                assert dep in produced, f"{name}: {dep} is not an output of any stage"


def test_reports_stay_in_git():
    for name, stage in _stages():
        for entry in stage.get("metrics", []):
            path, opts = next(iter(entry.items()))
            assert path.startswith("reports/"), name
            assert opts.get("cache") is False, f"{name}: {path} must be cache: false"


def test_simulated_durations_match_the_module_docs():
    assert {k: v["days"] for k, v in DATASETS.items()} == {
        "sim_v1": 730,
        "sim_long": 2190,
        "sim_pm": 3650,
    }
