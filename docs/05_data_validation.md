# 05 — Data Validation

**Status:** v0.1 (end of Phase 1)

## 1. Purpose and boundary

The validation layer (`src/veltrix/data/`) decides how far each telemetry reading can be trusted. It is designed for **real** SCADA data: it reads only `telemetry.parquet` and `sensors.parquet`, never simulator ground truth. A test (`test_data_package_never_touches_ground_truth`) enforces this boundary by inspecting the package's imports.

Validation answers *"is this reading trustworthy?"*. It does **not** answer *"is the network behaving abnormally?"*. That is the job of anomaly detection (Module B).

## 2. Two classes of problems

| Class | Examples | Handling |
|-------|----------|----------|
| **Contract violation** (`schema.py`) | wrong/extra columns, wrong dtypes, null keys, duplicate `(timestamp, sensor_id)`, unknown sensor, metric ≠ registry | **Stop the pipeline** (`DataContractError`, exit code 1), listing all problems at once |
| **Quality issue** (`quality.py`) | missing value, physically implausible value, stuck sensor | **Flag the row and continue.** Values are never modified. |

An extra column is a contract violation on purpose: an unexpected column could be a leaked label.

## 3. Quality flags

One flag per row, by priority `missing > out_of_range > stuck > ok`:

| Flag | Rule | Config |
|------|------|--------|
| `missing` | value is null | — |
| `out_of_range` | value outside the physical limits of its metric, or of the sensor's override | `configs/validation.yaml` |
| `stuck` | the row is part of ≥ `stuck_min_run` (8 = 2 h) identical consecutive readings; values in `stuck_ignore` (0 flow/power) are exempt | same |

Implicit missingness (absent rows) is counted separately in the quality report, because a flag cannot be attached to a row that does not exist.

## 4. Measured rule performance (SIMULATED data)

> Measured on `sim_v1` (seed 42, 2 simulated years, 28 sensors). **Synthetic data: this does not demonstrate real-world performance.** Reproduce with the commands in section 5. Raw output: [`reports/quality_rules_sim_v1.json`](../reports/quality_rules_sim_v1.json).

| Metric | Value |
|--------|-------|
| Stuck rule: reading-level precision | 0.9999 (9,127 TP, 1 FP) |
| Stuck rule: reading-level recall | 0.952 |
| Stuck events detected | 12 / 14 (0.857); 12 / 13 detectable (0.923) |
| Drift events noticed by any rule | 3 / 11 |

**Why recall < 1:**
- `SENS-JT-P3-000`: the power meter froze at **0 while its pump was stopped**. Zero is exempt (stopped pumps legitimately read 0), so a sensor stuck at zero is a **known blind spot**.
- `SENS-LT-T2-000`: the fault began 5 readings before the dataset ends. With a run length of 8 it is **undetectable by construction** (censored at the horizon).

**Why precision is so high:** the simulator's noise is Gaussian and independent, so healthy sensors almost never repeat a value 8 times. Real sensors with coarse resolution or slow-moving signals will produce more false positives. This number is optimistic.

**Drift is a blind spot.** The 3 "noticed" drifts were caught only because a downward drift pushed a near-zero signal (power or vibration of a stopped pump) **below** its physical minimum. A drift that stays within range is invisible to per-sensor rules. Detecting it needs cross-sensor or physics-based consistency checks. Module B was built without them, and drifting sensors cause part of its false alarms (docs/07).

**Online detection delay:** the batch rule flags a stuck run retroactively from its first reading. A live system can only conclude "stuck" after `stuck_min_run` readings, i.e. **≥ 1 h 45 min** after the fault starts.

## 5. Running it

```powershell
python -m veltrix.data.validate --dataset data/raw/sim_v1 --config configs/validation.yaml --out data/validated/sim_v1
python -m veltrix.evaluation.quality_rules --validated data/validated/sim_v1 --truth data/raw/sim_v1/truth --out reports/quality_rules_sim_v1.json
```
