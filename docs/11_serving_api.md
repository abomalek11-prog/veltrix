# 11 — Prediction API (FastAPI)

**Status:** Phase 4, part 1: forecasting and pump-risk serving. Part 2 will add leak detection, which needs its rules and Isolation Forest packaged as one servable model.

## 1. What it does

A FastAPI service loads the `production` version of each model from the MLflow Model Registry at startup and answers prediction requests over HTTP.

```powershell
python -m veltrix.serving                      # http://127.0.0.1:8000/docs  (interactive OpenAPI docs)
python -m veltrix.serving --port 8765 --config configs/serving.yaml
```

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | Liveness: the process answers. |
| `GET /ready` | Readiness: every **required** model is loaded. Otherwise 503. |
| `GET /v1/models` | Which version of each model is served, its run id, and why a model is missing. |
| `POST /v1/forecast/demand` | Zone inflow forecast 1 h and/or 24 h ahead. |
| `POST /v1/maintenance/pump-risk` | Probability that a pump fails within 7 days, and whether that is an alert. |

Every response carries `x-request-id` (the caller's id is kept if sent) and `x-process-time-ms`. Every prediction names the exact model name and version that produced it, and `data_kind: SIMULATED`.

## 2. Design decisions

| Decision | Why |
|----------|-----|
| Load by alias `production`, then pin the version number | Only gate-approved versions get the alias. Resolving once means the version a response reports is the one that computed it. |
| Missing model = state, not crash | `veltrix-pump-failure` has no production version (v1 failed its gate). Forecasting keeps working; pump risk answers **503** with the reason. |
| `required` vs optional models (`configs/serving.yaml`) | `/ready` fails only for required ones, so one unapproved model does not take the whole service out of rotation. |
| Version tags required for pump risk | The alert threshold is chosen on validation data at training time and stored on the version. A version without it is not served. |
| Columns from the model signature | The service sends exactly the trained columns in trained order. |
| Raw history in, features computed server-side | No training/serving skew: [ADR-003](decisions/ADR-003-serve-raw-history.md). |
| Strict request schemas (`extra="forbid"`) | A misspelled field fails with 422 instead of being silently ignored. |
| Naive timestamps only | Calendar features use the network's local hour. A timezone-aware value is rejected, not converted by a guess. |
| `n_jobs=1` at load | One-row predictions: worker threads cost more than they save (94 ms -> 31 ms per forest call, measured). Predictions are unchanged. |
| Restart to change version | One process = one model version: easy to reason about and to roll back. In Phase 8, a rolling restart. |
| Binds to `127.0.0.1` by default | The API has no authentication yet. It is not exposed beyond the machine unless asked. |

## 3. Input validation (422)

Forecast: unknown zone; history not exactly 168 values; negative or absurd flow; more than 25 % of hours missing; the origin hour itself missing; origin not on the hour; timezone-aware origin; horizon other than 1 or 24; unknown fields.
Pump risk: pump id not `P<number>`; a feature missing or out of its physical range; unknown fields. `null` is allowed and means "no evidence", as in training.

## 4. Example

```powershell
# 168 hourly values ending at the origin; null = no trusted readings that hour
$body = @{ zone = "Z1"; origin = "2025-11-03T08:00:00"; history = @(120.5) * 168 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/forecast/demand -Body $body -ContentType "application/json"
```

## 5. Verification

- **24 API tests** run against a real temporary MLflow registry: real logging, signatures, aliases and loading. They cover parity of serving and training features, 422 cases, 503 when a model is missing or lacks tags, readiness vs liveness, and the pump endpoint once a version with tags is promoted.
- **Live run on 2026-12-14** against the real registry and the `sim_v1` test period (origin 2025-11-03 08:00):

| Zone | Horizon | Forecast (m3/h) | Measured (m3/h) |
|------|---------|-----------------|-----------------|
| Z1 | 1 h | 122.9 | 123.6 |
| Z1 | 24 h | 200.7 | 203.1 |
| Z3 | 1 h | 87.4 | 88.7 |
| Z3 | 24 h | 65.3 | 63.7 |

  These are four single points, an illustration only; the model's accuracy is in docs/06. Pump risk returned 503 with "no version of 'veltrix-pump-failure' has alias 'production'".
- **Latency** (development laptop, both horizons in one request, 30 requests): median 72 ms, p95 122 ms. Before the `n_jobs=1` change: 240-560 ms.

## 6. Not yet

- Authentication and rate limiting (needed before the API leaves localhost).
- Leak detection endpoint (part 2).
- Metrics endpoint for Prometheus (Phase 6). The request id and timing headers are the start of that.
- A container image and CI (Phase 5).

## 7. Interview answer

> "The API loads the production alias from the MLflow registry and pins the version, so every response says which model version produced it. Liveness and readiness are separate: a pod without its required models stays alive but gets no traffic. A model that failed its quality gate is simply not served, and its endpoint returns 503 with the reason instead of serving an unapproved model. To avoid training/serving skew, the forecast endpoint takes the raw 168-hour history and reuses the exact training feature function, and a test checks the two produce identical rows. I also profiled it: a 200-tree forest with n_jobs=-1 spent most of a one-row request starting threads, so serving sets n_jobs=1, which cut latency about four times."
