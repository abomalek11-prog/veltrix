# 07 — Module B: Leak & Anomaly Detection

**Status:** v0.1 (zone-level leak detection: rules vs Isolation Forest)

## 1. Problem definition

- **Unit:** one score per (zone, hour), from validated telemetry only.
- **Positive class:** a `leak_gradual` or `leak_burst` event active in that zone.
- **Output:** a score (higher = more suspicious) → an alarm threshold → alarm **episodes**. Alarm hours less than 3 h apart are merged into one episode, because an operator investigates incidents, not hours.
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
  - median detection delay
  - false alarms per zone-month
  - episode precision
  - hour-level PR-AUC (pessimistic for change detectors; see the evaluation module docstring)

## 5. Results (SIMULATED data, `sim_long`, seed 42)

> Synthetic data: these numbers do **not** demonstrate real-world performance. Raw output: [`reports/anomaly_sim_long.json`](../reports/anomaly_sim_long.json).

**Test period (2029)**, 25 leaks (11 gradual, 14 burst). Hour-level base rate: 0.20.

| Detector | Recall | Gradual | Burst | Delay gradual (h) | Delay burst (h) | FA / zone-month | Episode precision | PR-AUC |
|----------|--------|---------|-------|-------------------|-----------------|-----------------|-------------------|--------|
| flow_rule | 0.92 | 0.82 | 1.00 | 131.8 | 1.0 | 1.13 | 0.50 | 0.32 |
| mnf_rule | 0.72 | 0.91 | 0.57 | 97.9 | 3.8 | 1.45 | 0.42 | 0.46 |
| **combined_rule** | **0.92** | 0.82 | 1.00 | 131.8 | 1.0 | **1.09** | **0.52** | 0.41 |
| isolation_forest | 0.88 | 0.73 | 1.00 | 221.9 | 0.5 | 1.59 | 0.32 | 0.23 |

**Causes of false episodes (test):**

| Detector | False episodes | Unexplained | Sensor fault | Pump event | Comm loss |
|----------|----------------|-------------|--------------|------------|-----------|
| combined_rule | 52 | 37 | 9 | 6 | 0 |
| isolation_forest | 76 | 49 | 17 | 9 | 1 |

## 6. Interpretation

- **Bursts are easy, gradual leaks are slow.**
  - Bursts are caught within about 1 h by the flow rule.
  - Gradual leaks take 4–9 days. They start small and grow, so they cross the threshold late.
  - The MNF rule is better at gradual leaks (0.91 recall) and worse at bursts. A burst that starts at 10:00 waits for the next night.
- **Simple rules beat Isolation Forest.** IF gets the lowest precision, the most false alarms and the slowest gradual detection. Two reasons:
  1. It is two-sided. Flow drops and pressure changes from pump events and sensor faults look just as anomalous to it as leaks do. That is the "anomaly ≠ leak" problem, measured.
  2. Its training data is contaminated: about 24 % of training zone-hours contain a leak, so part of what it learns as "normal" is leaking.
- **The false-alarm budget did not hold on test.**
  - All four detectors were at or under 1.0 on validation, but 1.09–1.59 on test.
  - A threshold tuned on one year does not transfer exactly to the next.
  - Calibration needs more data (multiple years or rolling calibration), and the budget should carry margin.
- **About 70 % of false episodes are unexplained.** That is ordinary demand variation (AR(1) noise and week-to-week differences) crossing the threshold. Fewer false alarms needs a better "expected flow" reference, e.g. Module A's forecast trained on leak-free periods, rather than a smarter anomaly algorithm.
- **Sensor faults cause 17–23 % of false alarms.** A drifting flow meter looks exactly like a slow leak to a single-sensor flow feature. Telling them apart needs cross-checks, e.g. the zone's inflow against its tank's outflow (`FT-OUT`).

## 7. Limitations

- **Leak prevalence is unrealistic.** Leaks are active in 20–27 % of zone-hours. Real background is mostly small unreported leakage, so precision here is not comparable to field numbers.
- **Each leak is a constant or linearly growing extra flow** downstream of the meter. There is no pressure-dependent leakage and no leakage behind customer meters.
- **No anomaly categories yet.** The detectors only answer "leak-like or not". The cause attribution in the report uses ground truth and is an **evaluation tool, not a model output**.
- **Hourly batch evaluation.** The online delay also includes telemetry latency.
- **One seed and one test year.** The variance of these numbers is unknown.

## 8. Reproduce

```powershell
python -m veltrix.simulator --config configs/simulator.yaml --days 2190 --out data/raw/sim_long
python -m veltrix.data.validate --dataset data/raw/sim_long --config configs/validation.yaml --out data/validated/sim_long
python -m veltrix.models.anomaly.train --config configs/anomaly.yaml --out reports/anomaly_sim_long.json
```
