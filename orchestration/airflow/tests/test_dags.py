"""Structure of the DAGs. Runs in the AIRFLOW environment, not the project's:

pytest orchestration/airflow/tests        (needs AIRFLOW_HOME, see run.sh)
"""

import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
DAGS = ROOT / "orchestration" / "airflow" / "dags"
sys.path.insert(0, str(DAGS))

import veltrix_monitoring  # noqa: E402
import veltrix_retrain  # noqa: E402

retrain, monitoring = veltrix_retrain.dag, veltrix_monitoring.dag
GATED = set(yaml.safe_load((ROOT / "configs" / "quality_gates.yaml").read_text("utf-8")))


def test_every_gated_model_has_a_gate_task():
    models = {f"veltrix-{t.removeprefix('gate_')}" for t in retrain.task_ids if "gate_" in t}
    assert models == GATED


def test_nothing_is_exported_before_every_gate_has_answered():
    gates = {t for t in retrain.task_ids if t.startswith("gate_")}
    assert retrain.get_task("export_bundle").upstream_task_ids == gates
    assert retrain.get_task("needs_attention").upstream_task_ids == gates


def test_training_stages_exist_in_the_dvc_pipeline():
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text("utf-8"))["stages"]
    trained = {t for t in retrain.task_ids if t.startswith("train_")}
    assert trained == {s for s in stages if s.startswith("train_")}


def test_a_rejection_is_not_retried():
    for t in retrain.tasks:
        if t.task_id.startswith("gate_"):
            assert t.retries == 0


@pytest.mark.parametrize(
    ("source", "constant", "value"),
    [
        ("src/veltrix/registry.py", r"^NOTHING_NEW = (\d+)", veltrix_retrain.NOTHING_NEW),
        (
            "src/veltrix/monitoring/report.py",
            r'"insufficient_data": (\d+)',
            veltrix_monitoring.NOT_ENOUGH_DATA,
        ),
    ],
)
def test_skip_codes_match_the_project(source, constant, value):
    # Airflow cannot import veltrix, so the numbers are written twice.
    found = re.search(constant, (ROOT / source).read_text("utf-8"), re.M)
    assert int(found[1]) == value


def test_schedules_never_catch_up_or_overlap():
    for dag in (retrain, monitoring):
        assert dag.catchup is False and dag.max_active_runs == 1
