# VELTRIX

**Intelligence Beyond Infrastructure.**

VELTRIX is an end-to-end ML and MLOps platform for monitoring and predicting the operational health of a water distribution network. It covers demand forecasting, leak and anomaly detection, and pump predictive maintenance, combined into a single infrastructure-health layer.

> **Note:** VELTRIX currently runs on data from a configurable **synthetic simulator**. Reported metrics describe performance on simulated data only and do not demonstrate real-world accuracy.

## Status

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Product & architecture design | Done |
| 1 | Data simulator & validation | Done |
| 2 | ML modules | Modules A, B, C v0.1 done |
| 3 | DVC + MLflow | In progress: MLflow tracking, registry, quality gate done |
| 4 | API & testing | Planned |
| 5 | Docker & CI/CD | Planned |
| 6 | Monitoring | Planned |
| 7 | Airflow orchestration | Planned |
| 8 | Kubernetes & Terraform | Planned |
| 9 | Product dashboard | Planned |
| 10 | Final engineering review | Planned |

## Quick start (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
python -m veltrix.simulator --config configs/simulator.yaml --out data/raw/sim_v1
python -m veltrix.data.validate --dataset data/raw/sim_v1 --config configs/validation.yaml --out data/validated/sim_v1
python -m veltrix.evaluation.quality_rules --validated data/validated/sim_v1 --truth data/raw/sim_v1/truth --out reports/quality_rules_sim_v1.json
python -m veltrix.models.forecasting.train --config configs/forecasting.yaml --out reports/forecasting_sim_v1.json
# Modules B and C use longer datasets: see docs/07 and docs/08

# Model registry: quality gate, promotion, rollback (docs/09)
python -m veltrix.registry gate --model veltrix-demand-h1 --promote
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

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
- [Architecture decisions](docs/decisions/)
