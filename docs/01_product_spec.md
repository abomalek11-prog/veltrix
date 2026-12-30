# 01 — Product Specification

**Status:** written in Phase 0, before the build, and kept as written. The last section lists where the build differs.

## 1. Problem

Water utilities lose a large share of produced water as **non-revenue water**: leaks, bursts, metering errors and theft. They also maintain pumps **reactively**, after a failure, and schedule operations from experience rather than forecasts. Unreliable sensors make this worse, because a faulty sensor can look like a real hydraulic event.

## 2. Target user

**Network operator / control-room engineer.** This person needs to know:

- What is abnormal right now, and where.
- How confident the system is, and what evidence supports an alert.
- What demand to expect over the coming hours.
- Which pumps should be inspected first.

## 3. Goals

| ID | Goal | Measurable outcome (on simulated data) |
|----|------|----------------------------------------|
| G1 | Forecast zone demand at 1 h and 24 h horizons | ML model beats the seasonal-naive baseline on test-set MAE |
| G2 | Detect abnormal behaviour and categorise it | Report precision, recall, PR-AUC and detection delay per scenario type |
| G3 | Estimate the risk of a pump failure within 7 days | PR-AUC above the logistic-regression baseline; calibration curve reported |
| G4 | Provide a unified, evidence-backed status per zone | Every alert links to the measurements that triggered it |
| G5 | Demonstrate a full ML lifecycle | Reproducible data → train → track → gate → serve → monitor → retrain |

## 4. Non-goals (for now)

- Real-time control of physical equipment.
- Claims of real-world accuracy (the data is synthetic; see `04_assumptions_limitations.md`).
- Exact failure-date prediction (Remaining Useful Life).
- Paid cloud deployment.

## 5. MVP scope (Phases 1–4)

- **Simulator:** 1 source, 2 tanks, 3 pumps, 4 zones, ~20 sensors, 15-minute resolution, 1–2 simulated years. Scenarios: leak, pump degradation, sensor fault.
- **Module A:** seasonal-naive vs. Linear Regression vs. Random Forest.
- **Module B:** statistical threshold vs. Isolation Forest.
- **Module C:** Logistic Regression vs. Random Forest.
- **Tracking:** MLflow, with a local backend.
- **Serving:** FastAPI with prediction endpoints, `/health` and `/ready`, and pytest coverage.

**Out of MVP:** Airflow, Kubernetes, Terraform, Grafana, deep learning and the product UI.

## As built (Phase 10 review)

| This document says | What was built |
|--------------------|----------------|
| G2: detect abnormal behaviour and categorise it | Leaks only, no categories (docs/07). Recall is reported per leak type with its chance level; only burst detection is a result (docs/17). |
| G3: PR-AUC above the logistic-regression baseline | True for the Random Forest (0.75 against 0.62), but it raises too many false alerts and the quality gate keeps it out of production (docs/08). |
| G4: a unified status per zone | Not built as a component or an endpoint. The dashboard shows the three modules' outputs side by side (docs/16). |
| 3 pumps, about 20 sensors, 1–2 simulated years | 4 pumps, 28 sensors; datasets of 2, 6 and 10 years (docs/05, docs/10). |
| Module C: Logistic Regression vs. Random Forest | A vibration rule, Logistic Regression, Random Forest and gradient boosting. |
| Out of MVP: Airflow, Kubernetes, Terraform, Grafana, the product UI | All built after the MVP, in Phases 6 to 9. Deep learning was not. |
