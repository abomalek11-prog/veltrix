"""Weekly: refresh data, retrain what changed, judge new versions, export the bundle.

    rebuild_data -> train_* -> gate_* -> export_bundle
                                     \-> needs_attention

- DVC decides whether a training stage has anything to do. If no input
  changed, no version appears, the gates skip, and so does the export.
- Each new version is judged once. Only the quality gate can move `production`.
- A rejected model does not hold back the others: the bundle is exported if at
  least one gate passed. `needs_attention` then makes the run red, because
  Airflow derives a run's state from its last tasks only.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param, TriggerRule
from veltrix_common import project_task

STAGES = {
    "train_forecasting": ["demand-h1", "demand-h24"],
    "train_anomaly": ["leak-detector"],
    "train_maintenance": ["pump-failure"],
}
NOTHING_NEW = 3  # veltrix.registry gate --new-only
RETRY = {"retries": 1, "retry_delay": timedelta(minutes=5)}

with DAG(
    dag_id="veltrix_retrain",
    description="Refresh data, retrain, quality gate, export the model bundle",
    doc_md=__doc__,
    schedule="0 3 * * 1",
    start_date=datetime(2026, 1, 1),
    catchup=False,  # retraining for a past week would use today's data anyway
    max_active_runs=1,
    max_active_tasks=1,  # training is memory-bound, and DVC locks the repository
    params={"force": Param(False, type="boolean", description="Retrain even if nothing changed")},
    tags=["veltrix"],
) as dag:
    data = project_task(
        "rebuild_data", "pipeline quality_rules validate@sim_long validate@sim_pm", **RETRY
    )
    export = project_task(
        "export_bundle",
        "serving.bundle --out dist/model-bundle",
        trigger_rule=TriggerRule.ALL_DONE_MIN_ONE_SUCCESS,
        **RETRY,
    )
    attention = BashOperator(
        task_id="needs_attention",
        bash_command="echo 'A step failed or a model was rejected: see the red tasks.'; exit 1",
        trigger_rule=TriggerRule.ONE_FAILED,
    )
    for stage, models in STAGES.items():
        train = project_task(
            stage,
            "pipeline --single {{ '--force ' if params.force else '' }}" + stage,
            **RETRY,
        )
        # No retries: a rejection is an answer, and asking again does not change it.
        gates = [
            project_task(
                f"gate_{m}",
                f"registry gate --model veltrix-{m} --promote --new-only",
                skip_on_exit_code=NOTHING_NEW,
            )
            for m in models
        ]
        data >> train >> gates
        gates >> export
        gates >> attention
