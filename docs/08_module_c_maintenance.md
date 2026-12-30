# 08 — Module C: Pump Predictive Maintenance

**Status:** v0.1 (failure within 7 days: vibration rule vs LR / RF / Gradient Boosting)

## 1. Problem definition

- **Question:** will this pump **start a failure within the next 7 days**?
- **Unit:** one row per (pump, origin). The origin is midnight at the end of a day.
- **Output:** a probability (for prioritisation), plus an alert threshold.
- **Not claimed:** the exact failure date, or a Remaining Useful Life. A RUL model would need its own validation.
- **Labels:** taken from simulator ground truth and joined **after** feature engineering.
- **Rows dropped:**
  - the pump is failed or under repair at the origin (it is not "at risk")
  - the 7-day window extends past the end of the data (**right-censored**: the outcome is unknown, so it is not a "0")

## 2. Features ([`features/maintenance.py`](../src/veltrix/features/maintenance.py))

All features are computed from validated telemetry, using **running readings only**: a stopped pump shows no wear, so no running data means NaN, not "healthy".

| Feature | Meaning |
|---------|---------|
| `run_hours`, `run_hours_7d` | utilisation |
| `vib_run`, `vib_7d`, `vib_delta_7d` | vibration (absolute ISO 10816 scale) and its weekly trend |
| `vib_ratio_ref` | `vib_7d` ÷ the pump's own median of days 30–90 before |
| `temp_7d`, `temp_delta_7d` | bearing temperature while running and its weekly trend |
| `se_ratio_ref` | specific energy (kWh/m³) ÷ own reference: efficiency loss |
| `days_since_repair` | from the maintenance log, repairs dated strictly before the origin |

A future-perturbation test changes all readings after a cut-off and adds a later repair, then checks that earlier features are identical.

## 3. Protocol

- **Data:** `sim_pm`, the same simulator config and seed run for 10 years (the config maximum), with 56 failures.
- **Split:**

  | Part | Period | Failures |
  |------|--------|----------|
  | train | 2024–2029 | 33 |
  | val | 2030–2031 | 14 |
  | test | 2032–2033 | 9 |

- **Embargo = horizon:** train rows whose 7-day label window reaches into validation are dropped, because their label would contain validation information.
- **Candidates:** `vibration_rule` (score = `vib_7d`), Logistic Regression (median imputation + missing indicators + scaling), Random Forest, HistGradientBoosting. None of them uses class weights, so their probabilities stay interpretable.
- **Selection:** best validation PR-AUC.
- **Alerts:**
  - alert days of a pump with at most 2 quiet days between them form one episode (one work order)
  - a failure counts as caught if an episode starts before it and is active within 14 days before it
  - each threshold is the most sensitive one that keeps validation false episodes ≤ **2 per pump-year**, then frozen for test

## 4. Results (SIMULATED data, `sim_pm`, seed 42)

> Synthetic data: these numbers do **not** demonstrate real-world performance. Raw output: [`reports/maintenance_sim_pm.json`](../reports/maintenance_sim_pm.json).

**Test (2032–2033):** 2,863 pump-days, 63 positive (base rate 0.022), 9 failures.

| Candidate | ROC-AUC | PR-AUC | Brier | Caught | Median lead (days) | False episodes / pump-year | Days in alert |
|-----------|---------|--------|-------|--------|--------------------|----------------------------|---------------|
| vibration_rule | 0.818 | 0.366 | — | 9/9 | 14.0* | 1.90 | 6.2 % |
| logistic_regression | 0.962 | 0.625 | 0.0130 | 8/9 | 4.7 | 0.38 | 2.1 % |
| **random_forest** (selected) | **0.980** | **0.755** | **0.0099** | 9/9 | 7.5 | **4.19** | 4.8 % |
| gradient_boosting | 0.972 | 0.686 | 0.0105 | 8/9 | 6.5 | 4.19 | 3.4 % |

\* 14 days is the maximum measurable lead (`warn_days`).

**Most important features** (permutation importance on validation PR-AUC, Random Forest):

| Feature | Importance |
|---------|------------|
| `vib_run` | 0.49 |
| `vib_ratio_ref` | 0.04 |
| `se_ratio_ref` | 0.04 |
| `vib_7d` | 0.04 |
| `days_since_repair` | 0.04 |

## 5. Interpretation

- **ROC-AUC is misleading here.** It is above 0.96 for every learned model because 98 % of rows are easy negatives. PR-AUC (0.62–0.75 vs a base rate of 0.022) separates the models.
- **Row-level ranking ≠ operational value.**
  - The vibration rule has the worst PR-AUC but catches every failure, with the **longest** lead time.
  - Its threshold (1.83 mm/s) sits just above healthy vibration, so it alerts at the first sign of wear. Degradation lasts 15–54 days, far more than 7.
- **The label horizon shapes the lead time.** The models were trained to answer "within 7 days", so their probabilities only rise in the last week (median lead 4.7–7.5 days). A longer lead needs a longer horizon or a different target, not a better algorithm.
- **The false-alarm budget did not transfer to test for the tree models.** RF and GB reached 4.19 false episodes per pump-year on test against a budget of 2. Their thresholds (≈0.077) sit in the dense low-probability region, where a small shift changes many alerts. LR's threshold (0.13) transferred (0.38). With 14 validation failures, threshold choice is statistically fragile.
- **Calibration:**
  - Random Forest has the lowest Brier score.
  - Both models are reasonably calibrated where most rows are (< 0.2).
  - In the sparse middle bins the observed rates are noisy: tens of rows per bin, e.g. RF predicts 0.30 vs 0.67 observed in a bin of 9 rows.
  - Calibration should be re-checked with more data before probabilities drive cost decisions.
- **Vibration dominates** because the simulator's degradation shows up most strongly in vibration. Real pumps also fail without a clear vibration signature (seal leaks, electrical faults, cavitation).

## 6. Limitations

- **Too easy and too frequent.**
  - Every simulated failure is preceded by a smooth, monotonic degradation (P-F curve). Real failures can be sudden.
  - The failure rate is ~3–7× higher than typical fleets, so the positive rate is inflated.
- **Few events:** 9 test failures. One more or one less caught changes recall by 11 points.
- **Simulated maintenance:** inspections do not detect or prevent anything, and repairs restore "as new".
- **Same pump design:** there is no cross-fleet generalisation test (e.g. train on P1–P3, test on P4).
- **The alert metrics do not see how long an alert lasts.** An alert that never ends is one episode and "catches" every failure. The share of pump-days in alert is now in the table (2 to 6 %), so this is not what happened here, but it is not part of the budget.
- **Selection ignores the rule and the alert budget.** The model is chosen among the learned candidates by row-level PR-AUC. On the test period the vibration rule is the only candidate that catches 9 of 9 inside the budget of 2 false episodes per pump-year, and it cannot be selected.
- **Tracking and versioning** were added in Phase 3 (docs/09, docs/10).

## 7. Reproduce

```powershell
python -m veltrix.simulator --config configs/simulator.yaml --days 3650 --out data/raw/sim_pm
python -m veltrix.data.validate --dataset data/raw/sim_pm --config configs/validation.yaml --out data/validated/sim_pm
python -m veltrix.models.maintenance.train --config configs/maintenance.yaml --out reports/maintenance_sim_pm.json
```
