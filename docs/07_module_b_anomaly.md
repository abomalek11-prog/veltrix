# 07 — Module B: Leak & Anomaly Detection

**Status:** v0.1 (zone-level leak detection: rules vs Isolation Forest)

## 1. Problem definition

- **Unit:** one score per (zone, hour), from validated telemetry only.
- **Positive class:** a `leak_gradual` or `leak_burst` event active in that zone.
- **Output:** a score (higher = more suspicious) → an alarm threshold → alarm **episodes**. Alarm hours with at most 3 quiet hours between them are merged into one episode, because an operator investigates incidents, not hours.
- **An alarm is not a confirmed leak.** False episodes are attributed to the simulated cause behind them (sensor fault, pump event, communication loss, or unexplained) to show what the detector confuses with leaks.

## 2. Features ([`features/anomaly.py`](../src/veltrix/features/anomaly.py))

| Feature | Meaning |
|---------|---------|
| `flow_resid168`, `_6h` | inflow vs same hour last week (ratio − 1), raw and 6 h mean |
| `pressure_resid168`, `_6h` | pressure vs same hour last week (m) |
| `mnf_ratio` | last finished night's Minimum Night Flow (02:00–04:00) ÷ median MNF of nights 7–35 days earlier |

- All features use data at or before hour `t`. A future-perturbation test checks this. A night's MNF is only available from 04:00, after the night ends.
- The references skip the most recent week on purpose. A short-memory reference absorbs a persistent leak as "normal" (see ADR-002).

## 3. Detectors ([`models/anomaly/detectors.py`](../src/veltrix/models/anomaly/detectors.py))

| Detector | Score | Learns from data |
|----------|-------|------------------|
| `flow_rule` | `flow_resid168_6h` (one-sided) | nothing |
| `mnf_rule` | `mnf_ratio − 1` (one-sided) | nothing |
| `combined_rule` | max of both, each divided by its robust spread (MAD) on train | 2 scale values |
| `isolation_forest` | −`score_samples` on all 5 features (two-sided) | unsupervised, train period |

## 4. Protocol

- **Data:** `sim_long`. Same simulator config and seed as `sim_v1`, run for 6 years with `--days 2190`. Two years held only 3 leaks in the test period, too few to compare detectors.
- **Split:**

  | Part | Period | Use |
  |------|--------|-----|
  | train | 2024–2027 | fitting the detectors |
  | validation | 2028 | choosing thresholds |
  | test | 2029 | reported once |

- **Threshold:** for each detector, the lowest threshold whose validation false-alarm rate is ≤ **1 false episode per zone per month** (the operational budget). It is then frozen for test. Ground truth is used for calibration on validation and for evaluation only.
- **Metrics:**
  - event recall, by leak type
  - event recall of the same alarms moved to random times (the chance level; added in the Phase 10 review)
  - median detection delay, from the leak start to the end of the first alarm hour
  - false alarms per zone-month, and per leak-free zone-month
  - share of hours in alarm
  - episode precision
  - hour-level PR-AUC (pessimistic for change detectors; see the evaluation module docstring)

## 5. Results (SIMULATED data, `sim_long`, seed 42)

> Synthetic data: these numbers do **not** demonstrate real-world performance. Raw output: [`reports/anomaly_sim_long.json`](../reports/anomaly_sim_long.json).

**Test period (2029)**, 25 leaks (11 gradual, 14 burst). Hour-level base rate: 0.20.

| Detector | Recall | Gradual | Burst | Delay gradual (h) | Delay burst (h) | FA / zone-month | Episode precision | PR-AUC |
|----------|--------|---------|-------|-------------------|-----------------|-----------------|-------------------|--------|
| flow_rule | 0.92 | 0.82 | 1.00 | 132.8 | 2.0 | 1.13 | 0.50 | 0.32 |
| mnf_rule | 0.72 | 0.91 | 0.57 | 98.9 | 4.8 | 1.45 | 0.42 | 0.46 |
| **combined_rule** | **0.92** | 0.82 | 1.00 | 132.8 | 2.0 | **1.09** | **0.52** | 0.41 |
| isolation_forest | 0.88 | 0.73 | 1.00 | 222.9 | 1.5 | 1.59 | 0.32 | 0.23 |

**How much of that recall is earned (test).** "Chance" is the recall of the same alarms after each zone's alarm series is shifted to a random time, 500 times: same number of alarms, same lengths, no timing. *p* is the share of shifts that find at least as many leaks as the detector did.

| Detector | Gradual: found | chance | *p* | Burst: found | chance | *p* | FA / leak-free zone-month | Hours in alarm |
|----------|----------------|--------|-----|--------------|--------|-----|---------------------------|----------------|
| flow_rule | 9/11 | 0.71 | 0.32 | 14/14 | 0.05 | 0.00 | 1.44 | 1.8 % |
| mnf_rule | 10/11 | 0.73 | 0.17 | 8/14 | 0.19 | 0.00 | 1.84 | 15.0 % |
| **combined_rule** | 9/11 | 0.72 | 0.34 | 14/14 | 0.06 | 0.00 | 1.39 | 2.9 % |
| isolation_forest | 8/11 | 0.68 | 0.52 | 14/14 | 0.06 | 0.00 | 2.03 | 2.1 % |

**Causes of false episodes (test):**

| Detector | False episodes | Unexplained | Sensor fault | Pump event | Comm loss |
|----------|----------------|-------------|--------------|------------|-----------|
| combined_rule | 52 | 37 | 9 | 6 | 0 |
| isolation_forest | 76 | 49 | 17 | 9 | 1 |

## 6. Interpretation

- **Burst detection is a result. Gradual-leak recall is not.**
  - Bursts: 14 of 14 found, in a median of 2 h, where randomly timed alarms find 6 %. That is the detector's work.
  - Gradual leaks: 9 of 11 "found", but they last 13 to 53 days, and the same alarms at random times find 72 % of them. One random arrangement in three does as well. With 11 events this recall cannot be told from luck, for any of the four detectors, and neither can the difference between them (the MNF rule's 10 of 11 included).
  - What the gradual numbers do show: the first alarm comes 4 to 9 days after the start, because the leak starts small and crosses the threshold late.
  - The MNF rule is worse at bursts: one that starts at 10:00 waits for the next night. It is also in alarm 15 % of all hours, which the episode counts hide.
  - This was found in the Phase 10 review ([docs/17](17_final_review.md)). Until then this section called the overall recall of 0.92 the headline. The quality gate now also asks for burst recall and limits the share of hours in alarm.
- **Simple rules beat Isolation Forest.** IF gets the lowest precision, the most false alarms and the slowest gradual detection. Two reasons:
  1. It is two-sided. Flow drops and pressure changes from pump events and sensor faults look just as anomalous to it as leaks do. That is the "anomaly ≠ leak" problem, measured.
  2. Its training data is contaminated: about 24 % of training zone-hours contain a leak, so part of what it learns as "normal" is leaking.
- **The false-alarm budget did not hold on test.**
  - All four detectors were at or under 1.0 on validation, but 1.09–1.59 on test.
  - Part of that rise is not the threshold. The rate divides by all zone-months, and during a leak no alarm can be false. Leaks cover 27 % of the validation hours and 20 % of the test hours. Per leak-free zone-month the selected detector is at 1.30 on validation and 1.39 on test: the rise is 7 %, not 16 %, and the budget of 1.0 was already missed on validation.
  - The threshold is still chosen with the first definition. Choosing it per leak-free month would be the honest budget and would lower recall; that was not done.
  - Calibration needs more data (multiple years or rolling calibration), and the budget should carry margin.
- **About 70 % of false episodes are unexplained.** That is ordinary demand variation (AR(1) noise and week-to-week differences) crossing the threshold. Fewer false alarms needs a better "expected flow" reference, e.g. Module A's forecast trained on leak-free periods, rather than a smarter anomaly algorithm.
- **Sensor faults cause 17 % of the selected detector's false alarms** (22 % for the Isolation Forest). A drifting flow meter looks exactly like a slow leak to a single-sensor flow feature. Telling them apart needs cross-checks, e.g. the zone's inflow against its tank's outflow (`FT-OUT`).

## 7. Limitations

- **Leak prevalence is unrealistic.** Leaks are active in 20–27 % of zone-hours. Real background is mostly small unreported leakage, so precision here is not comparable to field numbers.
- **Each leak is a constant or linearly growing extra flow** downstream of the meter. There is no pressure-dependent leakage and no leakage behind customer meters.
- **No anomaly categories yet.** The detectors only answer "leak-like or not". The cause attribution in the report uses ground truth and is an **evaluation tool, not a model output**.
- **Hourly batch evaluation.** The online delay also includes telemetry latency.
- **The episode metrics do not see how long an alarm lasts.** A detector that alarms every hour has one episode, which is "true", and finds every leak. The threshold search cannot reach that case (it starts at the 80th percentile of the score), and the share of hours in alarm is now reported and limited by the gate, but it is not part of the budget.
- **A leak that crosses from the validation year into the test year** is used for the threshold and counted again as a test event (at most one or two events).
- **If no threshold meets the budget, the search returns the highest candidate without a warning.** It did not happen in the committed run.
- **One seed and one test year.** The variance of these numbers is unknown.

## 8. Reproduce

```powershell
python -m veltrix.simulator --config configs/simulator.yaml --days 2190 --out data/raw/sim_long
python -m veltrix.data.validate --dataset data/raw/sim_long --config configs/validation.yaml --out data/validated/sim_long
python -m veltrix.models.anomaly.train --config configs/anomaly.yaml --out reports/anomaly_sim_long.json
```
