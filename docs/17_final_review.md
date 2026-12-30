# 17 — Final Engineering Review (Phase 10)

**Status:** done on 2026-12-30. Data is simulated; nothing here is evidence about a real network.

The last phase adds no feature. It asks what in the first nine phases is wrong, overstated or out of date, fixes what is cheap to fix, and writes down the rest.

## 1. How the review was done

| Check | How |
|-------|-----|
| ML methodology | An independent reviewer read the feature, split, label and evaluation code of all three modules, looking for leakage and for metrics that say more than they measure. It rebuilt the Module B and C results in memory and got the committed numbers. |
| Service and operations code | A second reviewer read the API, registry, monitoring job, DAGs, Dockerfile, Kubernetes manifests, Terraform and workflows for bugs and unsafe settings. |
| Documentation | A third reviewer compared every number, command, path and link in the README and docs 01 to 16 with the reports, the configuration and the code. |
| Automated | `ruff`, the test suite with line coverage, a search of the files and the Git history for secrets, `dvc status`. |

The reviewers only read. Every finding below was checked against the code before it was acted on, and the central one (section 2) was re-implemented in the pipeline, which reproduced it.

## 2. The main finding: one headline number was not a result

Module B reported "92 % of leaks detected" (23 of 25 in the test year). An event counts as detected if any alarm falls inside it. Gradual leaks last 13 to 53 days, so almost any alarm stream hits them.

The evaluation now also scores the same alarms after moving each zone's alarm series to a random time, 500 times ([`evaluation/anomaly.py`](../src/veltrix/evaluation/anomaly.py), `chance_recall`). Selected detector, test year:

| Leak type | Found | Randomly timed alarms find | Share of random trials that do as well |
|-----------|-------|----------------------------|-----------------------------------------|
| Burst | 14 of 14 | 6 % | 0 % |
| Gradual | 9 of 11 | 72 % | 34 % |

- Burst detection is real: 14 of 14, median 2 h.
- Gradual-leak recall cannot be told from luck with 11 events. The same holds for the other three detectors, and for the earlier statement that the night-flow rule is better at gradual leaks.

What changed because of it:

- The cover image, the demo page and the dashboard no longer show "23 of 25". They show the bursts, and the demo page shows the gradual count next to its chance level.
- [docs/07](07_module_b_anomaly.md) has the chance table and a rewritten interpretation.
- The quality gate for the leak detector now also requires burst recall of at least 0.90 ([`quality_gates.yaml`](../configs/quality_gates.yaml)).

## 3. Other findings that were fixed

**Evaluation**

| Finding | Fix |
|---------|-----|
| Detection delay was measured to the start of the first alarm hour. That hour's alarm needs readings up to its end, so delays were about 1 h too short ("bursts within 1 h"; the Isolation Forest's 0.5 h was impossible). | Measured to the end of the hour. Median burst delay is 2.0 h, not 1.0 h. |
| False alarms per zone-month divide by all time, including leaks, when no alarm can be false. | The rate per leak-free zone-month is reported next to it: 1.30 on validation and 1.39 on test for the selected detector, against 0.94 and 1.09. The budget of 1.0 was already missed on validation. |
| An alarm that never ends is one "true" episode: a detector that alarms all the time gets perfect recall and zero false alarms, in Module B and in Module C. | Share of hours (B) and of pump-days (C) in alarm is reported. For B the gate limits it to 10 %; the selected detector is at 2.9 %. |
| The pump alert threshold was evaluated unrounded with `>` and served rounded to 5 decimals with `>=`. | Rounded before it is evaluated; the API uses `>`. The reported numbers did not change. |
| "Only `veltrix.evaluation` reads `truth/`" was documented as enforced, but both training scripts opened the file themselves and the test covered one package. | One loader, [`evaluation/truth.py`](../src/veltrix/evaluation/truth.py), and a test over the whole package. No feature code ever read it: there was no leakage, only a rule that was not kept. |

Rerunning the two training stages created `veltrix-leak-detector` v3 (same detector and threshold as v2; it passed the stricter gate and is `production`) and `veltrix-pump-failure` v4 (rejected again: 4.19 false episodes per pump-year against a limit of 3.0).

**Service and operations**

| Finding | Fix |
|---------|-----|
| The Kubernetes startup probe called `/ready`. A pod whose model cannot load would be killed and restarted every 3 minutes, although the code and docs/15 say such a pod must stay up and report why. | Startup probe on `/health`; a test pins it. |
| The gate wrote "judged" on a version before moving the aliases. A failure in between (for example a locked SQLite file) left a passed version that was never promoted and never tried again. | Aliases first, the mark last. |
| A version given `production` by hand made the weekly gate task red for ever. | It is no longer treated as new. |
| The bundle export deleted the old bundle, then moved the new one in. A failure in between left no bundle. | The old one is moved aside and put back if the move fails. |
| A bundle manifest of another shape crashed the API at start instead of leaving it not ready with a reason. | Handled like an unreadable bundle. |
| The monitoring job used exit code 2 for "not enough data", which is also what a wrong argument returns: a renamed flag would have looked like a quiet day, every day. | "No verdict" is 3. |
| One half-written log line (service killed during a write) stopped the monitoring job until the log rotated. | Such lines are skipped and counted on stderr. |
| The CI step "second run has nothing to do" piped into `tee`, so a failing DAG run could not fail it. | `set -o pipefail`. |
| The dashboard put the model version from the API into the page without escaping. | Escaped. Not exploitable beyond what a writer of the bundle can already do. |
| The export task of the retraining DAG had no retries. | It retries like the other working steps. |
| The replay client returned success when every request failed. | It fails if none was accepted. |

Each fix has a test that fails without it.

**Documentation**

- Stale statements corrected in docs 04 to 11, 13 to 15, three ADRs and the README: a stage count (12, really 10), two different timings for the same run, "Phase N will" sentences for phases that are done, and a README quick start that promoted one model where the API needs three.
- Two claims removed because nothing backs them: "held-out parameter ranges at test time" (docs/04, ADR-001) and a "scheduled feature job" for the pump features (ADR-003).
- The Phase 0 documents (01, 02, 03) were written before the build. Each now ends with a section listing where the build differs.
- The cover image is drawn by [`docs/assets/make_cover.py`](assets/make_cover.py) from the reports. The old one advertised the pump model that the gate rejects.

## 4. Known and not fixed

**Would change a conclusion**

- **No test on unseen conditions.** Every dataset comes from one simulator configuration, split by time. Nothing shows that a model survives a network it was not tuned on.
- **Few events and one seed.** 25 test leaks, 9 test failures, one random seed, one split. No confidence intervals.
- **The leak threshold is still chosen with the flattering false-alarm definition** and misses the budget on test under both definitions.
- **Detector selection uses validation event recall**, which for gradual leaks is mostly noise. The choice of `combined_rule` rests on its precision and on bursts.
- **Module C selects among learned models by row-level PR-AUC and cannot select the vibration rule**, although on the test period the rule is the only candidate with 9 of 9 caught inside the alert budget.
- **Quality gates use test metrics**, so the test period is no longer untouched (docs/09).

**Smaller**

- Stuck-sensor flags are set for a whole run once it is long enough, so the first readings of a run are flagged with knowledge of later ones. Offline features are slightly cleaner than a live system could make them (up to 1 h 45 min per stuck event).
- A leak that crosses from the validation year into the test year is counted in both.
- If no threshold meets the budget, the threshold search returns its highest candidate without a warning.
- Forecast baselines are scored on slightly fewer rows than the models (8,687 against 8,711 on test), where the baseline has no value.

**Operations**

- If the bundle export fails after a promotion, later runs skip it (no new version), and the bundle stays behind the registry until another model changes. A rollback does not re-export either. The fix is to compare the registry with the bundle on every run.
- A promotion is two alias writes and not one transaction.
- Base images are pinned by tag, not by digest; GitHub Actions are pinned by commit.
- Terraform configures the Kubernetes provider from a cluster it creates in the same configuration. If the cluster is deleted outside Terraform, the state has to be repaired by hand.
- Line coverage is 80 %. The `main()` of the three training scripts is not run by the unit tests; DVC and the orchestration workflow run it.
- Not built at all, though the Phase 0 design names them: a component that merges the three modules' alerts, anomaly categories, an episode-level alerting layer, a feature job for the pump model, authentication, a shared MLflow server, remote storage for data.

## 5. Checks after the changes

| Check | Result |
|-------|--------|
| `pytest` | 246 passed, 1 skipped on Windows (it checks POSIX file permissions; CI runs it) |
| Line coverage of `src/veltrix` | 80 % |
| `ruff check`, `ruff format --check` | clean |
| `dvc status` | up to date; reports and `dvc.lock` regenerated by the two rerun stages |
| Secrets in files or history | none found |
| Kubernetes manifests | rendered and tested locally; the cluster itself was not started again for this phase, the CI job does that on push |

## 6. Reproduce

```powershell
python -m veltrix.pipeline --single train_anomaly      # report with the chance level
python -m veltrix.registry gate --model veltrix-leak-detector
python docs/assets/make_cover.py                       # needs matplotlib
pytest
```
