# 02 — System Architecture

**Status:** Draft v0.1 (Phase 0)

## 1. Layers

```
DATA LAYER                         ML LAYER
  Simulator (config + seed)          Training pipelines (A, B, C)
    -> telemetry        (Parquet)      -> evaluation vs. baseline
    -> scenario_events  (separate)     -> MLflow tracking + registry
  Validation                           -> quality gate -> production alias
  Feature engineering (shared)
  DVC versioning (Phase 3)
            |                                   |
            v                                   v
SERVING LAYER                      OPS LAYER
  FastAPI: /forecast /anomaly        Prometheus: latency, errors (Phase 6)
    /maintenance /status /models     Evidently: drift, ML performance
    /health /ready                   Grafana: system + ML dashboards
  Docker -> Compose -> Kubernetes    Airflow: scheduled retraining (Phase 7)
                                     GitHub Actions: test -> gate -> build
```

## 2. Contracts between layers

Each layer depends on a **contract**, never on another layer's internals.

| From → To | Contract |
|-----------|----------|
| Simulator → Data | `telemetry` and `scenario_events` schemas (see `03_data_model.md`) |
| Data → Training | Validated feature table plus a feature-definition version |
| Training → Serving | A registered MLflow model version with the `production` alias |
| Serving → Clients | OpenAPI spec (Pydantic request/response models) |
| Serving → Ops | Prometheus metrics plus logged predictions |

## 3. Module interactions

- **A → B:** the forecast residual (actual − expected demand) is a candidate anomaly feature. If A degrades, B's false-positive rate can rise, so monitoring must track A's error alongside B's alert rate.
- **B ↔ C:** both observe pumps. Module D de-duplicates and reconciles their alerts.
- **D:** aggregates module outputs plus documented rules. It does not invent unvalidated scores.

## 4. Key design rules

1. Feature engineering code is **shared** between training and serving, to prevent training/serving skew.
2. Feature code **never reads** `scenario_events`. Labels are joined only when the training set is built.
3. API routing (`api/`) contains no ML logic. It calls functions in `src/veltrix/`.
4. A new model is promoted only after it passes a quality gate against the current production model.
