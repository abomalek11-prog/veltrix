# 06 — Module A: Demand Forecasting

**Status:** v0.1 (baselines, Linear Regression, Random Forest)

## 1. Problem definition

- **Target:** hourly mean of the **measured** zone inlet flow `FT-<zone>` (m³/h), from `ok`-flagged readings only. An hour needs ≥ 2 of 4 trusted readings. See [ADR-002](decisions/ADR-002-forecast-measured-flow.md).
- **Horizons:** 1 h and 24 h ahead, one model per horizon (direct strategy).
- **Model scope:** one global model across the 4 zones (zone one-hot).
- **Inputs, all known at the forecast origin `t`:**
  - recent lags `y[t], y[t-1], y[t-2]`
  - 24 h and 168 h rolling means
  - same hour 24 h / 168 h before the **target** (only if that lies at or before `t`)
  - Fourier calendar features of the target time (hour, weekday, day of year)
  - zone one-hot
- **Leakage controls:**
  - features are selected by **allowlist**
  - a test perturbs all values after a cut-off and asserts that features at earlier origins do not change

## 2. Evaluation protocol

| Split | Target time | Rows (h=1) |
|-------|-------------|------------|
| train | 2024-01-01 → 2025-06-23 | 51,545 |
| embargo | 7 days before each boundary | dropped |
| validation | 2025-07-01 → 2025-09-23 | 8,147 |
| test | 2025-10-01 → 2025-12-30 | 8,711 |

- Model and baseline selection happens on **validation only**.
- Test is reported once, for all candidates.
- **Skill** = 1 − MAE / MAE(best baseline on validation).

## 3. Results (SIMULATED data, `sim_v1`, seed 42)

> Synthetic data: these numbers do **not** demonstrate real-world accuracy. Raw output: [`reports/forecasting_sim_v1.json`](../reports/forecasting_sim_v1.json).

**Horizon 1 h (test)**

| Candidate | MAE | RMSE | WAPE % | Skill |
|-----------|-----|------|--------|-------|
| persistence | 16.07 | 23.13 | 16.17 | −1.73 |
| seasonal naive 24 h | 13.66 | 24.20 | 13.75 | −1.32 |
| **seasonal naive 168 h** (best baseline) | 5.88 | 8.41 | 5.91 | 0.00 |
| linear regression | 5.39 | 7.64 | 5.42 | 0.08 |
| **random forest** (selected) | **3.20** | **4.52** | **3.22** | **0.46** |

**Horizon 24 h (test)**

| Candidate | MAE | RMSE | WAPE % | Skill |
|-----------|-----|------|--------|-------|
| seasonal naive 24 h (= persistence at h=24) | 13.66 | 24.20 | 13.75 | −1.32 |
| **seasonal naive 168 h** (best baseline) | 5.88 | 8.41 | 5.91 | 0.00 |
| linear regression | 6.31 | 8.82 | 6.35 | **−0.07** |
| **random forest** (selected) | **4.66** | **6.65** | **4.69** | **0.21** |

## 4. Interpretation

- **The weekly baseline is strong.** Demand repeats weekly (commercial and industrial zones drop at weekends), so "same hour last week" already gives ~6 % WAPE. Daily baselines are much worse because they copy Friday into Saturday.
- **Random Forest beats the baseline at both horizons:** −46 % error at 1 h and −21 % at 24 h. The gain shrinks with horizon because the most informative recent lag (`y[t]`) says less about 24 h ahead.
- **Linear Regression does not beat the baseline at 24 h.** One global linear model cannot express interactions such as "zone × hour × weekday" (each zone has a different daily shape and scale). Trees can. This is a model-capacity limitation, not a bug.
- **Top features (permutation importance on validation):** `y_same_hour_168h_before` dominates. `y_lag0` matters at 1 h and much less at 24 h.
- **Validation MAE > test MAE** because validation is summer (higher demand, larger absolute errors). WAPE is comparable across periods.

## 5. Limitations

- **Optimistic:** the simulator's demand is a clean product of daily × weekly × seasonal × AR(1) noise. Real demand has weather, holidays, events and behavioural change, none of them simulated. Real errors will be larger.
- **Leaks are in the target.** Recent lags let a model absorb a long gradual leak as "normal", which weakens forecast residuals as a leak signal. Module B therefore does not use forecast residuals: it compares the flow with the same hour last week and with the night minimum (docs/07).
- **No uncertainty yet:** point forecasts only. Prediction intervals are needed for the dashboard's forecast bands.
- **One split, one seed:** no rolling-origin backtesting yet, so the variance of these numbers is unknown.
- **Tracking and versioning** were added in Phase 3 (docs/09, docs/10).

## 6. Reproduce

```powershell
python -m veltrix.models.forecasting.train --config configs/forecasting.yaml --out reports/forecasting_sim_v1.json
```
