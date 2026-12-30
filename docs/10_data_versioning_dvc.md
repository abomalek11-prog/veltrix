# 10 — Data Versioning and Pipelines (DVC)

**Status:** Phase 3, part 2. Together with [09](09_experiment_tracking_registry.md) (MLflow), this completes Phase 3.

## 1. Why

Git versions code, but the datasets here are 20–100 MB of Parquet each and are regenerated often. Putting them in Git bloats the repository forever. Not versioning them at all leaves two gaps:

- A report in `reports/` cannot be tied to the exact bytes it was computed from.
- Nobody knows which steps must be re-run after a change. People either re-run everything (slow) or forget a step, which gives stale results.

| Need | DVC mechanism |
|------|---------------|
| Version large data without putting it in Git | Content hashes (MD5) in `dvc.lock`; the bytes go to the DVC cache and remote |
| Know how each file was made | `dvc.yaml`: each stage declares `cmd`, `deps`, `params`, `outs` |
| Re-run only what changed | `dvc repro` compares the current hashes with `dvc.lock` |
| Compare metrics across commits | `dvc metrics show` / `dvc metrics diff` on `reports/*.json` |
| Get the data on another machine | `dvc push` / `dvc pull` against a remote |

**MLflow vs DVC:** MLflow answers *"what did this run produce, and which model is in production?"*. DVC answers *"which data and code produced this file, and what has to be rebuilt?"*. Each tracking run is linked to the data by the `dataset_fingerprint` tag (docs/09). DVC makes that data recoverable.

## 2. Pipeline ([`dvc.yaml`](../dvc.yaml))

```
simulate@{sim_v1, sim_long, sim_pm} -> validate@{...} -> quality_rules      (sim_v1)
                                                      -> train_forecasting  (sim_v1)
                                                      -> train_anomaly      (sim_long)
                                                      -> train_maintenance  (sim_pm)
```

- **`foreach` stages.** The three datasets use the same commands with a different `--days` value. One templated stage expands into `simulate@sim_v1`, `simulate@sim_long` and `simulate@sim_pm`.
- **`params:` on whole config files.** Changing any key in `configs/forecasting.yaml` invalidates only `train_forecasting`. `dvc params diff` shows which keys changed.
- **Code as dependencies.** A stage depends on the source folders it imports. Editing `src/veltrix/models/anomaly/` re-runs only `train_anomaly`. `.dvcignore` excludes `__pycache__/`, which would otherwise trigger false rebuilds.
- **Reports are metrics with `cache: false`.** They are small JSON files that should be readable on GitHub, so Git keeps them and DVC only reads them.
- **Evaluation-only truth.** Training stages that score against `truth/` list `data/raw/<dataset>` as a dependency. The leakage rule is enforced in code, not by DVC: inside the package only `veltrix.evaluation` opens `truth/` (the training scripts get labels from `veltrix.evaluation.truth`), and a test fails if another module names that folder. The page builders in `demo/` and `dashboard/` read it too, to draw what really happened next to the alarms.

## 3. Commands (Windows PowerShell)

```powershell
dvc dag                      # stage graph
dvc status                   # which stages are out of date, and why
dvc repro                    # rebuild out-of-date stages (full run from scratch: about 4 minutes, see section 5)
dvc repro train_anomaly      # one stage plus whatever it depends on
dvc metrics show             # current metrics
dvc metrics diff HEAD~1      # metrics change against the previous commit
dvc params diff              # which config keys changed
```

## 4. Remote storage

- The remote is a **local folder outside the repository**. That is free and needs no account.
- It is set in `.dvc/config.local`, which Git ignores, so no machine-specific path is committed:

```powershell
dvc remote add -d --local localstore C:\dvc-store\veltrix
dvc push        # upload cache -> remote
dvc pull        # on another clone: download the data that matches dvc.lock
```

- Moving to a cloud remote (S3, GCS, Azure) later only changes this one setting. Phase 8 (Terraform) created no bucket: everything there is local (docs/15).
- Without a remote, `dvc repro` on a fresh clone regenerates everything from code and configs. This works because the simulator is deterministic (same config and seed give the same data; tests cover it).

## 5. Reproducibility check

On 2026-12-14 the full pipeline (10 stages) was run from scratch with `dvc repro`, in about 4 minutes on the development laptop. The regenerated reports were then compared with the ones committed in Phase 2 and Phase 3 part 1:

| Report | Result |
|--------|--------|
| `quality_rules_sim_v1.json` | Identical |
| `anomaly_sim_long.json`, `maintenance_sim_pm.json` | Only `generated_at_utc` differs |
| `forecasting_sim_v1.json` | Timestamp, plus float differences in the 15th–16th significant digit (summation order in floating point); no metric changes at any reported precision |

Each training stage also logs a new MLflow run and registers a new model version. The `production` aliases do not move: promotion still goes only through the quality gate (docs/09).

- **Caveat:** `manifest.json` records `generated_at_utc` and `git_commit`. A regenerated `data/raw/*` folder therefore never has a byte-identical hash, even when every Parquet file is identical. DVC handles this correctly (it simply stores a new version), but "same hash" cannot be used as the reproducibility test. We compare the metrics instead.

## 6. Common mistakes

| Mistake | Effect | Here |
|---------|--------|------|
| Missing a code dependency | Stale results after a code change | Each stage lists the packages it imports |
| Committing data to Git as well as DVC | Repository bloat | `/data/` is git-ignored |
| Treating `dvc.lock` as generated noise | Loses the link between commit and data | `dvc.lock` is committed with every result change |
| Non-deterministic stages | `repro` gives different numbers | Seeds come from configs; the simulator uses named RNG streams |
| Committing the remote path | Breaks on every other machine | Remote lives in `.dvc/config.local` |

## 7. Interview answer

> "We version code with Git and data with DVC. `dvc.yaml` declares every stage, from the simulator through validation to the three training jobs, with its command, code dependencies, config params and outputs. `dvc.lock` pins the content hash of every input and output, so any commit maps to exact data, and `dvc repro` rebuilds only what changed. Metrics live in small JSON reports that Git tracks and DVC diffs. MLflow sits beside this: it tracks runs and owns model promotion through quality gates. DVC owns data lineage and the build graph."
