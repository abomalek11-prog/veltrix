"""Shared by the VELTRIX DAGs. Tasks only START project commands.

Airflow never imports veltrix: the two have separate environments, so their
dependencies cannot conflict, and every task can be repeated by hand with the
command shown in its log.
"""

from __future__ import annotations

import os
from datetime import timedelta

from airflow.providers.standard.operators.bash import BashOperator

ROOT = os.environ.get("VELTRIX_ROOT", ".")


def project_task(task_id: str, args: str, **kwargs) -> BashOperator:
    """Run `python -m veltrix.<args>` with the project's Python, in the project root."""
    kwargs.setdefault("execution_timeout", timedelta(minutes=30))
    return BashOperator(
        task_id=task_id,
        bash_command=f'"$VELTRIX_PYTHON" -m veltrix.{args}',
        cwd=ROOT,
        env={
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "MLFLOW_DISABLE_TELEMETRY": "true",
            # WSL passes only the variables named here on to a Windows program.
            "WSLENV": "MLFLOW_DISABLE_AGENT_HINT:MLFLOW_DISABLE_TELEMETRY:PYTHONPATH/l",
        },
        append_env=True,
        **kwargs,
    )
