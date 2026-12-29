#!/usr/bin/env bash
# Run any Airflow command with the project's settings, for example:
#   bash orchestration/airflow/run.sh standalone                       # web UI + scheduler
#   bash orchestration/airflow/run.sh dags test veltrix_retrain        # one run, no scheduler
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PATH="$AIRFLOW_VENV/bin:$PATH"
exec airflow "$@"
