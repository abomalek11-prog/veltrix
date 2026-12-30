"""Daily: judge the served forecasts of the last 14 days for drift and accuracy.

Green = ok. Skipped = too few forecasts for a verdict. Red = drift or degraded
accuracy: a person decides. It does not start a retraining by itself, because
drift is only a hint (docs/13) and a broken meter must not become training data.

The window ends at the run's date, so a backfill of an old date gives that
date's verdict.
"""

from __future__ import annotations

from datetime import datetime

from airflow.sdk import DAG
from veltrix_common import project_task

NOT_ENOUGH_DATA = 3  # veltrix.monitoring.report
# A manual run has no logical date.
DAY = "{{ (dag_run.logical_date or dag_run.run_after) | ds }}"

with DAG(
    dag_id="veltrix_monitoring",
    description="Drift and accuracy of the served forecasts",
    doc_md=__doc__,
    schedule="0 6 * * *",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["veltrix"],
) as dag:
    project_task(
        "judge_forecasts",
        f"monitoring.report --end {DAY} --days 14 --out dist/monitoring/{DAY}",
        skip_on_exit_code=NOT_ENOUGH_DATA,
    )
