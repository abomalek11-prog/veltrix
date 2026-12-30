# VELTRIX

[![CI](https://github.com/abomalek11-prog/veltrix/actions/workflows/ci.yml/badge.svg)](https://github.com/abomalek11-prog/veltrix/actions/workflows/ci.yml)

**Intelligence Beyond Infrastructure.**

![VELTRIX results on simulated data](docs/assets/cover.png)

VELTRIX is an end-to-end ML and MLOps platform for monitoring and predicting the operational health of a water distribution network. It covers demand forecasting, leak and anomaly detection, and pump predictive maintenance, shown together on one operations page.

> **Note:** VELTRIX currently runs on data from a configurable **synthetic simulator**. Reported metrics describe performance on simulated data only and do not demonstrate real-world accuracy.

## Status

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Product & architecture design | Done |
| 1 | Data simulator & validation | Done |
| 2 | ML modules | Modules A, B, C v0.1 done |
| 3 | DVC + MLflow | Done: MLflow tracking, registry, quality gates, DVC pipeline |
| 4 | API & testing | Done: FastAPI serving for forecasting, pump risk and leak detection |
| 5 | Docker & CI/CD | Done: container, model bundle, CI on Linux. The image is not published yet |
| 6 | Monitoring | Done: Prometheus, Grafana, tested alert rules, drift and accuracy job |
| 7 | Airflow orchestration | Done: weekly retraining with quality gates, daily drift and accuracy job |
| 8 | Kubernetes & Terraform | Done on a local cluster (kind): two replicas, rolling updates, models as an image, Terraform for cluster and namespace. No cloud |
| 9 | Product dashboard | Done: operations page ([dashboard/index.html](dashboard/index.html)) that replays stored results and, served by the API, asks the live models |
| 10 | Final engineering review | Done |

## Quick start (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
# Rebuild data, reports and MLflow runs for all modules (DVC pipeline, docs/10)
dvc repro
dvc metrics show

# Model registry: quality gate, promotion, rollback (docs/09)
# (the API needs all three of these in production; the pump model does not pass its gate)
python -m veltrix.registry gate --model veltrix-demand-h1 --promote
python -m veltrix.registry gate --model veltrix-demand-h24 --promote
python -m veltrix.registry gate --model veltrix-leak-detector --promote
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Prediction API (docs/11): interactive docs at http://127.0.0.1:8000/docs
python -m veltrix.serving

# The same API in a Linux container (docs/12)
python -m veltrix.serving.bundle
docker compose up --build

# With Prometheus and Grafana (docs/13)
docker compose --profile monitoring up --build
```

The same API on a local Kubernetes cluster that Terraform creates: [docs/15](docs/15_kubernetes_terraform.md).

Airflow does not run on Windows. The scheduled retraining and monitoring run in WSL or Linux ([docs/14](docs/14_orchestration_airflow.md)):

```bash
bash orchestration/airflow/setup.sh
bash orchestration/airflow/run.sh dags test veltrix_retrain
```

The operations dashboard needs no installation either: open `dashboard/index.html`, or start the API and open http://127.0.0.1:8000/dashboard/ to see the live models answer ([docs/16](docs/16_dashboard.md)).

The demo page is online: **https://abomalek11-prog.github.io/veltrix/**. It needs no installation either: open `demo/index.html` in a browser. It replays stored model results on simulated data; `python demo/build_data.py` rebuilds them.

## Documentation

- [Product specification](docs/01_product_spec.md)
- [Architecture](docs/02_architecture.md)
- [Data model](docs/03_data_model.md)
- [Assumptions & limitations](docs/04_assumptions_limitations.md)
- [Data validation](docs/05_data_validation.md)
- [Module A: demand forecasting](docs/06_module_a_forecasting.md)
- [Module B: leak & anomaly detection](docs/07_module_b_anomaly.md)
- [Module C: pump predictive maintenance](docs/08_module_c_maintenance.md)
- [Experiment tracking, registry, quality gates](docs/09_experiment_tracking_registry.md)
- [Data versioning & pipelines (DVC)](docs/10_data_versioning_dvc.md)
- [Prediction API (FastAPI)](docs/11_serving_api.md)
- [Container and CI](docs/12_docker_ci.md)
- [Monitoring](docs/13_monitoring.md)
- [Orchestration (Airflow)](docs/14_orchestration_airflow.md)
- [Kubernetes and Terraform](docs/15_kubernetes_terraform.md)
- [Operations dashboard](docs/16_dashboard.md)
- [Final engineering review: what was wrong and what still is](docs/17_final_review.md)
- [Architecture decisions](docs/decisions/)

## Licence

All rights reserved. The code is published to be read and evaluated; using it in a product or a service needs written permission ([LICENSE](LICENSE)).
