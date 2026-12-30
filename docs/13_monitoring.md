# 13 — Monitoring

**Status:** Phase 6. Prometheus and Grafana watch the running service. A separate job judges the forecasts for drift and accuracy.

## 1. Two questions, two tools

| Question | Tool | When it can answer |
|----------|------|--------------------|
| Is the service healthy now? Errors, latency, models loaded, alarm rate | Prometheus + Grafana | Seconds |
| Did the inputs change? Are the forecasts still right? | Prediction log + Evidently job | After days of data, and once the actual flow is known |

A model can answer every request in 40 ms with status 200 and be wrong each time. The first tool cannot see that.

## 2. Run it (Windows PowerShell)

```powershell
python -m veltrix.serving.bundle
docker compose --profile monitoring up --build
```

Grafana: http://127.0.0.1:3000 (view only, no login). Prometheus: http://127.0.0.1:9090. If a port is taken, set `VELTRIX_PORT`, `GRAFANA_PORT` or `PROMETHEUS_PORT` first.

Send two weeks of simulated history, copy the log out and judge it:

```powershell
python -m veltrix.monitoring.replay --start 2025-10-06 --days 14
docker compose cp api:/logs/predictions.jsonl logs/predictions.jsonl
python -m veltrix.monitoring.report --log logs/predictions.jsonl
```

`report` writes `dist/monitoring/summary.json` and one Evidently HTML page per zone. Exit code: 0 ok, 1 drift or degraded, 3 not enough data (2 is what a wrong argument returns, so it cannot mean "no data").

## 3. Metrics ([`metrics.py`](../src/veltrix/serving/metrics.py))

`GET /metrics` exposes requests and latency by route, loaded models and versions, latest forecast and leak score by zone, leak alarms, share of missing inputs, and process memory.

- **Labels are bounded.** Every label combination is a time series kept in memory. The raw path and an unknown zone come from the caller, so they are recorded as `unmatched` and `other`. A test sends such requests.
- **One process per container.** Counters live in memory, so several workers behind one port would give each scrape a different count.

## 4. Alerts ([`alerts.yml`](../monitoring/prometheus/alerts.yml))

| Alert | Condition | Severity |
|-------|-----------|----------|
| ApiDown | Not reachable for 2 min | critical |
| RequiredModelNotReady | A required model is not loaded for 2 min | critical |
| RequestsCrashing | More than 2 % answered 500, for 5 min | critical |
| ForecastSlow | p95 above 0.5 s for 10 min (about ten times the measured value) | warning |
| LeakAlarmRateHigh | More than 30 % of at least 20 leak checks in 6 h raise an alarm | warning |

The limits are engineering choices. The rules have unit tests (`promtool test rules`) that CI runs, including that the optional pump model, which failed its quality gate, raises **no** alert.

## 5. Drift ([`report.py`](../src/veltrix/monitoring/report.py))

The job compares the flow the API received with the training data, per zone. Default settings would have raised false alarms on normal weeks, so three choices were measured first, on the validation and test periods:

| Choice | Why |
|--------|-----|
| Compare with the **same season** of the training years (±30 days) | Against all training data, the median distance of a normal 14-day window was 0.30 in the validation summer. Against the same season it was 0.06. |
| Only the flow at the origin hour | The daily and weekly lags are the same series, shifted. Rolling means barely vary within a season, so dividing by their tiny spread gave distances up to 11.6 on normal data. |
| Threshold **0.35**, not the common default of 0.1 | The highest value in 14-day validation windows was 0.31. |

The distance is an effect size (normalised Wasserstein), not a p-value. Hourly flows are strongly autocorrelated, so a significance test calls almost any two weeks different.

**What this threshold misses.** On the test period, scaling the flow by 1.2 gave a median distance of 0.45, but in some zones and weeks it stayed at 0.18. A 10 % error is usually invisible (median 0.22). Unchanged test windows reached 0.48, so false alarms remain possible. Drift is a hint to investigate, not a reason to retrain on its own.

## 6. Accuracy

Each forecast is written to a rotating JSON-lines file with its inputs and model version ([`prediction_log.py`](../src/veltrix/serving/prediction_log.py)). Once the actual flow is known, the job computes WAPE and the skill against last week's value, and applies the **same limits as the quality gate** ([`quality_gates.yaml`](../configs/quality_gates.yaml)). So "good enough to deploy" and "good enough to stay" mean the same thing.

## 7. Verification

Checked on 2026-12-26 on the development laptop, with the three production models in the container and two weeks of simulated history (2025-10-06 to 2025-10-19, all four zones):

| Check | Result |
|-------|--------|
| Drift | `ok` in all four zones: distance 0.03 to 0.18, threshold 0.35 |
| Accuracy at 1 h (1,327 forecasts) | WAPE 3.18 % (limit 10 %), skill against last week 0.43 (minimum 0.10) |
| Accuracy at 24 h (1,323 forecasts) | WAPE 4.41 % (limit 12 %), skill against last week 0.18 (minimum 0.05) |
| Alert rules (`promtool test rules`) | Pass |
| Grafana | All 11 panels return data |

The second week was sent by two clients at once while the laptop had very little free memory. Forecast latency then rose to a median of about 250 ms, against 44 ms when idle (docs/12), and `ForecastSlow` went to *pending*. This run says nothing about capacity on a server.

**A fault on purpose.** On 2026-12-27 the same two weeks were sent to the API with every flow multiplied by 1.3 (`--flow-scale 1.3`), like a meter that lost its calibration. The service ran on Windows from the same model bundle:

| Check | Normal | Flow x 1.3 |
|-------|--------|------------|
| Verdict (exit code) | `ok` (0) | `attention` (1) |
| Drift distance Z1 / Z2 / Z3 / Z4, limit 0.35 | 0.03 / 0.18 / 0.05 / 0.05 | 0.67 / 0.89 / **0.34, missed** / 1.05 |
| WAPE at 1 h / 24 h | 3.18 % / 4.41 % | 28.0 % / 26.7 % |

- Drift missed Z3 by a hair, as section 5 warns. The accuracy check caught the fault at both horizons.
- Every request was answered 200 as usual, so service metrics alone would not have shown the fault.
- The leak detector did not react either (3 alarms in 223 checks). It compares a zone with its own past, and here the whole history was scaled.

## 8. Not yet

- **Nobody is notified.** Alerts show in Prometheus and Grafana; there is no Alertmanager.
- **The drift job is started by hand** here. Since Phase 7 an Airflow DAG runs it daily (docs/14).
- **Only demand forecasts are judged.** Leak alarms need confirmed repairs to be scored, and the pump model is not in production.
- `/metrics` has no authentication, like the rest of the API. Everything is published on localhost only.

## 9. Interview answer

> "I separate service health from model health. Prometheus scrapes latency, errors, loaded model versions and alarm rates, with alert rules that are unit-tested in CI. For the model, every forecast is logged with its inputs and version, and a job joins it with the actual flow later and applies the same limits as the deployment gate. For drift I did not trust the default threshold: on seasonal data it flags normal weeks. I compare with the same season of the training data and calibrated the threshold on the validation period, and I documented what it misses."
