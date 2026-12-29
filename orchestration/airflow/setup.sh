#!/usr/bin/env bash
# Install Airflow in its own environment (Linux or WSL; it does not run on Windows).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
py=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
constraints="https://raw.githubusercontent.com/apache/airflow/constraints-$AIRFLOW_VERSION/constraints-$py.txt"
python3 -m venv "$AIRFLOW_VENV"
"$AIRFLOW_VENV/bin/pip" install --quiet --no-cache-dir "apache-airflow==$AIRFLOW_VERSION" pytest \
  --constraint "$constraints"
"$AIRFLOW_VENV/bin/airflow" db migrate
"$AIRFLOW_VENV/bin/airflow" version
