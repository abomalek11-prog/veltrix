# 02 — System Architecture

**Status:** written in Phase 0, before the build, and kept as written. The last section lists where the build differs.

## 1. Layers

```
DATA LAYER                         ML LAYER
  Simulator (config + seed)          Training pipelines (A, B, C)
    -> telemetry        (Parquet)      -> evaluation vs. baseline
    -> scenario_events  (separate)     -> MLflow tracking + registry
  Validation                           -> quality gate -> production alias
  Feature engineering (shared)
  DVC versioning
            |                                   |
            v                                   v
SERVING LAYER                      OPS LAYER
  FastAPI: /v1/forecast/demand       Prometheus: latency, errors
    /v1/leak/check /v1/models        Evidently: drift, ML performance
    /v1/maintenance/pump-risk        Grafana: system + ML dashboards
    /health /ready /metrics
  Docker -> Compose -> Kubernetes    Airflow: retraining, quality gate
                                     GitHub Actions: test -> build -> deploy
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
3. API routing (`src/veltrix/serving/app.py`) contains no ML logic. It calls the feature and model code of the package.
4. A new model is promoted only after it passes a quality gate against the current production model.

## As built (Phase 10 review)

The diagram above was corrected to the routes and tools that exist. The rest of the text is the Phase 0 design, and these parts of it were not built:

| This document says | What was built |
|--------------------|----------------|
| Data → Training contract includes a feature-definition version | No such version. A model version records the fingerprint of its data and the exact feature columns it expects (docs/09). |
| A → B: the forecast residual is a candidate anomaly feature | Module B does not use forecasts. It compares the flow with last week and with the night minimum (docs/07, ADR-002). |
| Module D de-duplicates and aggregates the modules' alerts | There is no Module D. The dashboard shows the outputs side by side. |
| A `/status` endpoint | Not built. |
| GitHub Actions runs the quality gate | CI tests, builds the image and deploys to a throwaway cluster. The gate runs in the retraining DAG (docs/14). |
