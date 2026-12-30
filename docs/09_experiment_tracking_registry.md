# 09 — Experiment Tracking, Model Registry and Quality Gates

**Status:** Phase 3, part 1 (MLflow). Part 2, DVC data versioning and pipelines, is in [10](10_data_versioning_dvc.md).

## 1. Why

Before this step, results lived in JSON files under `reports/`, and models were not saved at all. That leaves four questions unanswered:

- Which code, config and data produced this number?
- Where is the exact model that produced it?
- Which version is in production?
- How do we go back to the previous one?

| Need | Mechanism |
|------|-----------|
| Trace any metric to its origin | MLflow **run** with params, tags and metrics |
| Keep the exact trained model | MLflow **logged model** with signature and pinned requirements |
| Know what is deployed | Registry **alias** `production` |
| Never promote on "newest" | **Quality gate** (`configs/quality_gates.yaml`) |
| Undo a bad release in seconds | **Rollback**: move the alias back |

## 2. Storage (local, free)

- Default tracking URI: `sqlite:///mlflow.db` in the repo root. Artifacts go to `./mlruns/`.
- Both are git-ignored. Override with the `MLFLOW_TRACKING_URI` environment variable.
- SQLite instead of plain files, because the Model Registry needs a database backend.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db    # browse at http://127.0.0.1:5000
```

## 3. What every run records ([`tracking.py`](../src/veltrix/tracking.py))

| Kind | Content |
|------|---------|
| params | full experiment config, flattened (`models.random_forest.n_estimators`) |
| tags | `git_commit`, `git_dirty`, `dataset`, `dataset_fingerprint` (SHA-256 of input files), `simulator_config_sha256`, `data_kind=SIMULATED`, `selected_model` |
| metrics | `<split>_<metric>` for the selected model; `<split>_<metric>__<candidate>` for every candidate |
| artifacts | JSON report; selected model (signature, input example, pinned scikit-learn/numpy/pandas versions) |

- **Lineage:** the validation step now copies the simulator manifest into the validated folder (`source_manifest.json`). A run is therefore linked to the simulator config hash and the commit that generated its data.
- **`git_dirty=true`** means the run was made with uncommitted code changes, so `git_commit` does not reproduce it exactly.

| Experiment | Runs | Registered model |
|------------|------|------------------|
| `veltrix-demand-forecasting` | one per horizon | `veltrix-demand-h1`, `veltrix-demand-h24` |
| `veltrix-pump-maintenance` | one | `veltrix-pump-failure` (version tags: `alert_threshold`, `horizon_days`) |
| `veltrix-leak-detection` | one | `veltrix-leak-detector`: the detector selected on validation, packaged as a pyfunc model from code (docs/11) |

### Model serialization

- MLflow 3.18 saves scikit-learn models with **skops**, not pickle.
- Loading a pickle can execute arbitrary code. skops only rebuilds allowed types.
- Tree models need `sklearn.tree._tree.Tree` to be allowed explicitly. We allow exactly that one type (`TRUSTED_SKOPS_TYPES`), because we train these models ourselves.

## 4. Quality gate ([`registry.py`](../src/veltrix/registry.py))

```powershell
python -m veltrix.registry gate --model veltrix-demand-h1 --promote   # newest version by default
python -m veltrix.registry status --model veltrix-demand-h1
python -m veltrix.registry rollback --model veltrix-demand-h1
```

A candidate version passes only if **all** checks pass:

1. **Absolute criteria** on its own test metrics, e.g. skill vs best baseline ≥ 0.10.
2. **Same evaluation data as production:** `dataset_fingerprint` must match. Metrics on different data are not comparable, so the gate fails rather than guess.
3. **Non-inferiority vs production:** the key metric may be at most 2 % worse. Retraining noise must not block a release, but a real regression must.

Behaviour:

- A **missing metric fails** the check. It never passes silently.
- The result is written to the version's tags (`gate_passed`, `gate_result`, `gate_evaluated_at`) **whether it passes or fails**, so the registry is an audit trail.
- **Exit code 1 on failure**, so a scheduler stops automatically. The caller is the retraining DAG (docs/14); the CI of Phase 5 builds and tests but does not run the gate.
- **Promotion** moves `production` to the candidate and `previous-production` to the old version.
- **Rollback** swaps them back. It is a pointer change: no retraining, no deletion.

## 5. First results (SIMULATED data)

| Model | Gate | Reason |
|-------|------|--------|
| `veltrix-demand-h1` v1 | **passed**, promoted | skill 0.455 ≥ 0.10; WAPE 3.2 % ≤ 10 % |
| `veltrix-demand-h24` v1 | **passed**, promoted | skill 0.207 ≥ 0.05; WAPE 4.7 % ≤ 12 % |
| `veltrix-pump-failure` v1 | **failed**, no production version | 4.19 false alert episodes per pump-year > 3.0 |

- **Promotion and rollback demo:**
  1. `demand-h1` v2 was retrained on identical data and passed non-inferiority (same MAE), then was promoted.
  2. It was then rolled back: production returned to v1, and v2 became `previous-production`.
- **The pump model rejection is the gate working as designed:**
  - The Module C analysis (docs/08) had already found the false-alert budget did not transfer to test.
  - The correct response is to improve the model or the threshold calibration using train/validation data only.
  - Choosing a different candidate *because it passed on test* would turn the test set into a validation set.

## 6. Limitations

- **Gate metrics come from the training run's own test split.** A stronger setup evaluates every candidate and the production model on a frozen, separate gate dataset at gate time.
- **No re-evaluation of production on new data yet.** When the dataset changes, the gate fails on the fingerprint check instead of scoring production on the new data.
- **Local SQLite store:** single user, no access control. A shared MLflow server with a proper database was not built: the cluster of Phase 8 gets its models from a bundle (docs/12, docs/15).
- **Floating-point differences:** reruns differ around the 15th decimal place (parallel summation order). Gate tolerances are far larger.
