# Settings shared by setup.sh and run.sh. Source it, do not run it.
AIRFLOW_VERSION=3.4.1
AIRFLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AIRFLOW_VENV="${AIRFLOW_VENV:-$HOME/airflow-venv}"

export VELTRIX_ROOT="${VELTRIX_ROOT:-$(cd "$AIRFLOW_DIR/../.." && pwd)}"
# The PROJECT's Python, not Airflow's. On this laptop that is the Windows venv,
# which WSL can start directly; elsewhere pass VELTRIX_PYTHON.
export VELTRIX_PYTHON="${VELTRIX_PYTHON:-$VELTRIX_ROOT/.venv/Scripts/python.exe}"

# The Airflow database and logs stay outside the repository.
export AIRFLOW_HOME="${AIRFLOW_HOME:-$HOME/airflow-veltrix}"
export AIRFLOW__CORE__DAGS_FOLDER="$AIRFLOW_DIR/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
# One task at a time: training needs most of the memory of a small laptop.
export AIRFLOW__CORE__PARALLELISM=1
export AIRFLOW__API__HOST=127.0.0.1
export AIRFLOW__API__WORKERS=1
export AIRFLOW__USAGE_DATA_COLLECTION__ENABLED=False
