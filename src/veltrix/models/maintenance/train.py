"""Module C experiment: will a pump fail within the next H days?

Usage (PowerShell):
    python -m veltrix.models.maintenance.train --config configs/maintenance.yaml \
        --out reports/maintenance_sim_pm.json

Protocol:
1. Daily features from validated telemetry + the maintenance log.
2. Labels from ground truth, joined afterwards; failed and censored rows dropped.
3. Chronological split; train rows whose label window crosses into
   validation are dropped (embargo = horizon).
4. Candidates: an ISO-style vibration rule, Logistic Regression, Random
   Forest, Gradient Boosting. Selection on validation PR-AUC.
5. Alert threshold per candidate from a false-alert budget on validation,
   frozen for test.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from veltrix.evaluation.maintenance import choose_threshold, event_metrics, row_metrics
from veltrix.evaluation.truth import events_path, load_events
from veltrix.features.maintenance import (
    MAINTENANCE_FEATURES,
    build_maintenance_features,
    pump_readings,
)
from veltrix.models.maintenance.labels import failure_labels
from veltrix.tracking import (
    dataset_tags,
    log_candidate_metrics,
    log_sklearn_model,
    numeric_metrics,
    tracked_run,
)

EXPERIMENT = "veltrix-pump-maintenance"
REGISTERED_MODEL = "veltrix-pump-failure"

logger = logging.getLogger("veltrix.maintenance")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitConfig(_Strict):
    val_start: datetime
    test_start: datetime


class AlertConfig(_Strict):
    max_false_episodes_per_pump_year: float = Field(gt=0)
    warn_days: int = Field(ge=1)
    merge_gap_days: int = Field(ge=0)


class MaintenanceConfig(_Strict):
    dataset: str
    raw: str
    seed: int
    horizon_days: int = Field(ge=1)
    split: SplitConfig
    alerts: AlertConfig
    models: dict[str, dict]


class VibrationRule:
    """Baseline: 7-day running vibration. ISO 10816 judges pumps on this scale."""

    name = "vibration_rule"
    is_probability = False

    def fit(self, x, y):
        return self

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return x["vib_7d"].fillna(0.0).to_numpy()


class SklearnCandidate:
    is_probability = True

    def __init__(self, name: str, estimator):
        self.name = name
        self.estimator = estimator

    def fit(self, x, y):
        self.estimator.fit(x, y)
        return self

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(x)[:, 1]


def build_candidates(models: dict[str, dict], seed: int) -> list:
    out: list = [VibrationRule()]
    if "logistic_regression" in models:
        lr = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(max_iter=2000, **models["logistic_regression"]),
        )
        out.append(SklearnCandidate("logistic_regression", lr))
    if "random_forest" in models:
        # sklearn >= 1.4 forests accept NaN directly
        rf = RandomForestClassifier(random_state=seed, n_jobs=-1, **models["random_forest"])
        out.append(SklearnCandidate("random_forest", rf))
    if "gradient_boosting" in models:
        gb = HistGradientBoostingClassifier(random_state=seed, **models["gradient_boosting"])
        out.append(SklearnCandidate("gradient_boosting", gb))
    return out


def split_rows(df: pd.DataFrame, cfg: MaintenanceConfig) -> dict[str, pd.DataFrame]:
    v, t = pd.Timestamp(cfg.split.val_start), pd.Timestamp(cfg.split.test_start)
    h = pd.Timedelta(days=cfg.horizon_days)
    o = df["origin"]
    return {
        "train": df[o + h < v].reset_index(drop=True),  # embargo: label window ends before val
        "val": df[(o >= v) & (o + h < t)].reset_index(drop=True),
        "test": df[o >= t].reset_index(drop=True),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Module C: pump failure-risk experiment.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-track", action="store_true", help="Do not log to MLflow.")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = MaintenanceConfig.model_validate(
        yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    )

    src, raw = Path(cfg.dataset), Path(cfg.raw)
    validated = pd.read_parquet(src / "telemetry_validated.parquet")
    sensors = pd.read_parquet(src / "sensors.parquet")
    mlog = pd.read_parquet(raw / "maintenance_log.parquet")
    features = build_maintenance_features(pump_readings(validated, sensors), mlog)

    events = load_events(raw)  # labels, threshold calibration and scoring only
    failures = events[events["type"] == "pump_failure"]
    data = failure_labels(features, events, cfg.horizon_days, validated["timestamp"].max())
    parts = split_rows(data, cfg)
    for s, p in parts.items():
        logger.info(
            "%s: %d rows, %d positive (%.2f%%)", s, len(p), p["y"].sum(), 100 * p["y"].mean()
        )

    al = cfg.alerts
    report: dict = {
        "data": "SIMULATED (VELTRIX simulator); not evidence of real-world performance",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": cfg.model_dump(mode="json"),
        "features": MAINTENANCE_FEATURES,
        "candidates": {},
    }
    x = {s: p[MAINTENANCE_FEATURES] for s, p in parts.items()}
    y = {s: p["y"].to_numpy() for s, p in parts.items()}
    fitted = {}
    for cand in build_candidates(cfg.models, cfg.seed):
        cand.fit(x["train"], y["train"])
        fitted[cand.name] = cand
        sc = {s: cand.score(x[s]) for s in ("val", "test")}
        # Rounded here, before it is used: the value that is evaluated below is
        # then exactly the value that is stored with the model and served.
        thr = round(
            choose_threshold(
                parts["val"],
                sc["val"],
                failures,
                al.max_false_episodes_per_pump_year,
                al.warn_days,
                al.merge_gap_days,
            ),
            5,
        )
        res: dict = {"alert_threshold_from_val": thr}
        for s in ("val", "test"):
            r = row_metrics(y[s], sc[s], cand.is_probability)
            r["events"] = event_metrics(
                parts[s], sc[s] > thr, failures, al.warn_days, al.merge_gap_days
            )
            res[s] = r
        report["candidates"][cand.name] = res
        logger.info("%s done", cand.name)

    learned = {k: v for k, v in report["candidates"].items() if k != "vibration_rule"}
    best = max(learned, key=lambda k: learned[k]["val"]["pr_auc"])
    report["selected_on_val"] = best
    pi = permutation_importance(
        fitted[best].estimator,
        x["val"],
        y["val"],
        scoring="average_precision",
        n_repeats=5,
        random_state=cfg.seed,
        n_jobs=None,  # n_jobs>1 fails to pickle on Windows
    )
    report["permutation_importance_val_pr_auc"] = dict(
        sorted(
            zip(MAINTENANCE_FEATURES, np.round(pi.importances_mean, 4), strict=True),
            key=lambda kv: -kv[1],
        )
    )

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8", newline="\n")

    # --- MLflow ---------------------------------------------------------------
    def flat(res: dict, s: str) -> dict:
        r = res[s]
        # Row-level and event-level metric names do not overlap: no prefix needed.
        return {**numeric_metrics(r), **numeric_metrics(r["events"])}

    tags = dataset_tags(src, [raw / "maintenance_log.parquet", events_path(raw)])
    with tracked_run(
        EXPERIMENT, "pump-failure-7d", report["config"], tags, enabled=not a.no_track
    ) as run:
        if run is not None:
            flat_results = {
                name: {s: flat(res, s) for s in ("val", "test")}
                for name, res in report["candidates"].items()
            }
            log_candidate_metrics(flat_results)
            sel = report["candidates"][best]
            thr = sel["alert_threshold_from_val"]
            for s in ("val", "test"):
                mlflow.log_metrics(numeric_metrics(flat_results[best][s], f"{s}_"))
            mlflow.log_param("alert_threshold", thr)
            mlflow.set_tags({"selected_model": best})
            mlflow.log_dict(report, "report.json")
            # The alert threshold is part of the deployable decision, so it
            # travels with the model version, not only with the run.
            version = log_sklearn_model(
                fitted[best].estimator,
                x["val"].head(50),
                REGISTERED_MODEL,
                {"alert_threshold": str(thr), "horizon_days": str(cfg.horizon_days)},
            )
            logger.info("logged run %s, registered version %s", run.info.run_id, version)

    for s in ("val", "test"):
        print(f"\n=== {s.upper()} (alert threshold from val) ===")
        print(
            f"{'candidate':20s} {'ROC':>6s} {'PR':>6s} {'Brier':>8s} {'caught':>7s} "
            f"{'lead_d':>6s} {'FA/py':>6s}"
        )
        for name, res in report["candidates"].items():
            r, e = res[s], res[s]["events"]
            print(
                f"{name:20s} {r['roc_auc']:>6} {r['pr_auc']:>6} {r['brier']!s:>8} "
                f"{e['caught']:>3}/{e['failures']:<3} {e['median_lead_days']!s:>6} "
                f"{e['false_episodes_per_pump_year']:>6}"
            )
        print("base rate:", r["base_rate"])
    print("\nselected on val:", best)
    print("importance:", list(report["permutation_importance_val_pr_auc"].items())[:5])


if __name__ == "__main__":
    main()
