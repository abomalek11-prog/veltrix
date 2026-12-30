# 11 — Prediction API (FastAPI)

**Status:** Phase 4 complete. Part 1: forecasting and pump risk. Part 2: leak detection (section 7).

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
| `POST /v1/leak/check` | Leak score and alarm for one zone-hour, with the evidence behind it. |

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
| Restart to change version | One process = one model version: easy to reason about and to roll back. On Kubernetes, a rolling restart (docs/15). |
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

## 7. Leak detection (part 2)

### Packaging: an MLflow "model from code"

The selected detector is a rule (`combined_rule`: the larger of the flow residual and the night-flow ratio, each divided by its robust spread on training data). It is not a scikit-learn estimator, so it cannot use the sklearn flavor.

- MLflow's generic **pyfunc** flavor can wrap any Python object, but by default it **pickles** it. Loading a pickle can run arbitrary code, the same reason Phase 3 uses skops.
- With **models from code**, MLflow stores the model's source file ([`serving_model.py`](../src/veltrix/models/anomaly/serving_model.py)) and a JSON file of parameters: rule name, fitted scales, alarm threshold. Loading runs that file and reads the JSON. Nothing is unpickled, and a test asserts the artifact has no pickle file.
- The score is computed by the **same detector class** as in training. A test checks that the packaged model gives identical scores and alarms to the training detector.

### Selection and promotion

| Step | Rule |
|------|------|
| Select (`packaging.select_detector`) | On **validation** only: highest event recall, then highest episode precision. Every threshold already meets the false-alarm budget on validation. Result: `combined_rule` (recall 0.824, precision 0.628; `flow_rule` ties on recall with precision 0.612). |
| Register | `veltrix-leak-detector`, tagged with `detector` and `alarm_threshold` (2.565). Training registers it as part of `dvc repro`. |
| Gate (`configs/quality_gates.yaml`) | Test event recall >= 0.80, burst recall >= 0.90, at most 10 % of hours in alarm (both added in the Phase 10 review) and false alarms <= 1.5 per zone-month: the budget of 1 plus a 50 % margin, the same rule as the pump model. Non-inferiority vs production. |
| Result (2026-12-14) | v1 **passed** (recall 0.92, 1.09 false alarms per zone-month) and was promoted to `production`. |

Isolation Forest is not servable by this packaging. If validation ever selected it, training would log a warning and register nothing, rather than ship a different detector.

### Endpoint

`POST /v1/leak/check` takes the zone, the hour, **888 hourly flow values (37 days)** and optionally pressure. The night-flow reference needs the 29 nights from 35 to 7 nights before the latest finished night; 37 days covers the worst case (a check at 03:00). Features come from `build_anomaly_features`, the training function (ADR-003). The response gives the score, the threshold, the alarm and the five features as evidence.

- **An alarm is a reason to investigate, not a confirmed leak.** About 48 % of test alarm episodes are false (episode precision 0.523, docs/07).
- **One hour at a time.** Merging alarm hours into episodes (`alarms.py`) is stateful across hours, so it belongs to an alerting layer, not to a stateless prediction call. That layer was not built: Phase 6 alerts only on the rate of alarm hours (docs/13).
- **Conservative on gaps.** More than 25 % missing flow hours, or a missing check hour, gives 422 instead of a score. Offline evaluation fills missing features with "no evidence"; the API refuses, because a caller can retry with better data and a score built on gaps looks more certain than it is.

### Verification

- **15 tests:** selection rule; parity with training features at 03:00, 04:00, 14:00 and 23:00; pressure optional; the packaged model equals the training detector; no pickle in the artifact; alarm on an injected leak and none without; 422 cases.
- **Real data, live service (`sim_long` test period, 60 random zone-hours):** 58 scored, with a maximum score difference vs the offline pipeline of 5e-6 (inputs rounded to 4 decimals) and **58/58 identical alarm decisions**. 2 rejected correctly: a Z3 communication outage left 259 of 888 hours missing, and in one case the check hour itself was missing. Median latency 12 ms.
- **One burst, as an illustration** (`LEAK_BURST-Z1-005`, 26 m3/h, starting 2029-01-30 04:30; truth used only to pick the hours):

| Hour | Score | Alarm |
|------|-------|-------|
| 02:00 | 1.13 | no |
| 04:00 | 2.50 | no |
| 05:00 | 3.50 | **yes** |
| 06:00 | 4.01 | yes |
| 08:00 | 3.77 | yes |

## 8. Interview answer

> "The API loads the production alias from the MLflow registry and pins the version, so every response says which model version produced it. Liveness and readiness are separate: a pod without its required models stays alive but gets no traffic. A model that failed its quality gate is simply not served, and its endpoint returns 503 with the reason instead of serving an unapproved model. To avoid training/serving skew, the forecast endpoint takes the raw 168-hour history and reuses the exact training feature function, and a test checks the two produce identical rows. I also profiled it: a 200-tree forest with n_jobs=-1 spent most of a one-row request starting threads, so serving sets n_jobs=1, which cut latency about four times. The leak detector is a rule, not an estimator, so I packaged it as an MLflow model from code: source plus a JSON of fitted parameters, no pickle, with its own quality gate before it gets the production alias."
