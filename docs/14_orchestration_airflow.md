# 14 — Orchestration (Airflow)

**Status:** Phase 7. Two Airflow DAGs start the steps that were started by hand until now: the weekly retraining with its quality gates, and the daily drift and accuracy job.

## 1. What Airflow adds, and what it does not do

| Tool | Its question |
|------|--------------|
| DVC (docs/10) | Did an input of this stage change? If not, do nothing. |
| Registry gate (docs/09) | Is this model version good enough for `production`? |
| **Airflow** | **When does each step start, in what order, what happens after a failure, and where do I see it?** |

Airflow decides nothing about data or models. Every task only starts a project command, `python -m veltrix.<module>`, and reads its exit code ([`veltrix_common.py`](../orchestration/airflow/dags/veltrix_common.py)). Two consequences:

- **Separate environments.** Airflow has its own virtual environment and never imports `veltrix`, so its many pinned dependencies cannot conflict with scikit-learn, MLflow or DVC.
- **Every task can be repeated by hand.** The command is in the task log. Without Airflow the pipeline still works.

## 2. Run it

Airflow does not run on Windows. On the development laptop it runs in WSL 2 and starts the project's **Windows** Python directly ([`env.sh`](../orchestration/airflow/env.sh)); on Linux set `VELTRIX_PYTHON`.

```bash
bash orchestration/airflow/setup.sh                            # once: Airflow 3.4.1 in ~/airflow-venv
bash orchestration/airflow/run.sh dags test veltrix_retrain    # one run now, no scheduler
bash orchestration/airflow/run.sh dags test veltrix_monitoring 2025-10-20
bash orchestration/airflow/run.sh standalone                   # scheduler + web UI on 127.0.0.1:8080
```

The Airflow database and logs are in `~/airflow-veltrix`, outside the repository.

## 3. Weekly: `veltrix_retrain` ([`veltrix_retrain.py`](../orchestration/airflow/dags/veltrix_retrain.py))

```
rebuild_data -> train_forecasting  -> gate_demand-h1, gate_demand-h24 -+-> export_bundle
             -> train_anomaly      -> gate_leak-detector              -+
             -> train_maintenance  -> gate_pump-failure               -+-> needs_attention
```

| Choice | Why |
|--------|-----|
| Training tasks call DVC ([`pipeline.py`](../src/veltrix/pipeline.py)) | If no input changed, DVC skips the stage, no model version appears, and the gates and the export skip too. A schedule alone must not produce a "new" model every Monday. |
| `gate --new-only`: each version is judged once | Without it a rejected version would fail again every week, and a version that a person rolled back would be promoted again by the next run. Exit code 3 means "nothing new" and the task is shown as skipped. |
| Gates have no retries; data and training have one | A rejection is an answer. A locked file or a full disk is not. |
| The bundle is exported if at least one gate passed | One rejected model must not hold back the others. |
| `needs_attention` | Airflow derives the state of a run from its last tasks. Without this task a run with a rejected model and a successful export would be green. |
| One task at a time, `catchup=False`, one active run | Training is memory-bound and DVC locks the repository. Retraining "for a past week" would use today's data anyway. |

Only the quality gate moves the `production` alias. The DAG does not restart the API: the bundle is a folder, and deploying it stays a separate, visible step (docs/12).

## 4. Daily: `veltrix_monitoring` ([`veltrix_monitoring.py`](../orchestration/airflow/dags/veltrix_monitoring.py))

One task runs the job of docs/13 on the forecasts made in the 14 days before the run's date and writes `dist/monitoring/<date>/`.

| Result | Exit code | Shown as |
|--------|-----------|----------|
| ok | 0 | green |
| too few forecasts for a verdict | 2 | skipped |
| drift or degraded accuracy | 1 | red |

- **The window ends at the run's date, not at "now"** (`--end`, `--days`). Running the DAG again for an old date gives that date's verdict. A task that gives another answer each time it is repeated cannot be retried or backfilled safely.
- **Red does not start a retraining.** Drift is a hint (docs/13, section 5). If a meter lost its calibration, retraining would teach the model the wrong values. A person decides.

## 5. Tests

| Where | What |
|-------|------|
| [`orchestration/airflow/tests`](../orchestration/airflow/tests/test_dags.py), in the Airflow environment | Every model in `quality_gates.yaml` has a gate task. Every training stage of `dvc.yaml` has a task. Nothing is exported before all gates answered. Gates are not retried. The skip codes (2 and 3), written once in the project and once in the DAGs, are equal. |
| `tests/mlops`, `tests/monitoring`, in the project environment | `--new-only` judges each version once, also after a rollback and after a rejection. The window includes its start and excludes its end. A missing log is "no verdict", not "model problem". |
| [`orchestration.yml`](../.github/workflows/orchestration.yml) | Runs both DAGs on Linux from an empty registry: simulate, train, gate, export, serve the bundle, replay a week, judge it. Then runs the retraining again and checks that no new version appeared. |

## 6. Verification

Checked on 2026-12-29 on the development laptop (WSL 2, Airflow 3.4.1, `airflow dags test`, simulated data):

| Run | Result |
|-----|--------|
| `veltrix_retrain`, first run (training code had changed) | 110 s. `demand-h1` v4, `demand-h24` v4 and `leak-detector` v2 passed their gates and are `production`. `pump-failure` v3 was **rejected** (4.19 false episodes per pump-year, limit 3.0), as in docs/09. The bundle was exported with the three accepted models. The run is red because of `needs_attention`. |
| `veltrix_retrain`, second run | DVC skipped all four stages, all four gates answered "no new version" and were skipped, nothing was exported, no model version was created. The run is green. |
| `veltrix_monitoring` for 2025-10-20 | `ok`: 2,674 forecasts from the log of docs/13 (made by the v1 models), drift distance 0.03 to 0.18 (limit 0.35), WAPE 3.18 % at 1 h. Same numbers as the run by hand in docs/13. |
| `veltrix_monitoring` for 2024-03-01 | No forecasts in that window: the task is skipped, not red. |
| DAG structure tests | 7 passed. |
| `orchestration.yml` on GitHub (Linux, empty registry), commit 664fc3f | All steps passed: both DAGs, the second run without a new version, and the monitoring verdict `ok`. |

## 7. A bug this phase found

DVC called all four reports "changed" on a fresh Linux clone and wanted to retrain everything. Windows had written the JSON reports with CRLF line endings and DVC had stored the hash of those bytes in `dvc.lock`, while Git, as `.gitattributes` says, stores LF. The reports are now written with `\n` on every system, and a test compares the committed reports with the hashes in `dvc.lock`.

## 8. Not yet

- **The scheduler has not run for days.** The DAGs were run with `airflow dags test`, which executes a whole run in one process. The laptop is not a server that is on every Monday at 03:00.
- **The data does not change.** The simulator is deterministic, so a scheduled run finds nothing to do unless code or configuration changed. With a real network, `rebuild_data` would be an ingestion step.
- **Nobody is notified** when a run is red. It is visible in the Airflow UI only.
- **One machine, local executor.** No workers, no remote logs, no secrets backend. None is needed for one training at a time.

## 9. Interview answer

> "I kept the three tools to one job each. DVC knows whether a stage has anything to do, the registry gate decides whether a version may go to production, and Airflow only schedules, orders and shows the steps. The tasks start the project's CLI in a separate environment, so Airflow's dependencies never touch the model code and every task can be repeated by hand. Two details mattered. Each model version is judged exactly once, otherwise a version someone rolled back would be promoted again the next Monday. And the monitoring task takes its time window from the run's date, so a retry or a backfill gives the same verdict. Drift makes the run red but never triggers retraining by itself, because a broken meter would then become training data."
