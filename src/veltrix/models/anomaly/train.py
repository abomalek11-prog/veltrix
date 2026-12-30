"""Module B experiment: rule baselines vs. Isolation Forest for leak detection.

Usage (PowerShell):
    python -m veltrix.models.anomaly.train --config configs/anomaly.yaml \
        --out reports/anomaly_sim_v1.json

Protocol:
1. Features from validated telemetry only.
2. Fit detectors on TRAIN (rules: nothing or a scale; Isolation Forest: unsupervised).
3. On VALIDATION, choose each detector's threshold to fit the false-alarm budget.
4. Freeze the thresholds and report TEST once.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from veltrix.evaluation.anomaly import (
    choose_threshold,
    evaluate_alarms,
    hour_level_pr_auc,
    leak_active,
)
from veltrix.evaluation.truth import events_path, load_events
from veltrix.features.anomaly import ANOMALY_FEATURES, build_anomaly_features
from veltrix.features.demand import hourly_zone_metric
from veltrix.models.anomaly.detectors import build_detectors
from veltrix.models.anomaly.packaging import log_leak_model, select_detector
from veltrix.models.anomaly.serving_model import SERVABLE_DETECTORS
from veltrix.tracking import dataset_tags, log_candidate_metrics, numeric_metrics, tracked_run

EXPERIMENT = "veltrix-leak-detection"
REGISTERED_MODEL = "veltrix-leak-detector"
CHANCE_SHIFTS = 500  # random time shifts for the chance level of event recall

logger = logging.getLogger("veltrix.anomaly")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitConfig(_Strict):
    val_start: datetime
    test_start: datetime


class AlarmConfig(_Strict):
    max_false_alarms_per_zone_month: float = Field(gt=0)
    merge_gap_h: int = Field(ge=0)


class AnomalyConfig(_Strict):
    dataset: str
    truth: str
    seed: int
    split: SplitConfig
    alarm: AlarmConfig
    isolation_forest: dict = Field(default_factory=dict)


def zone_related_assets(sim_config: dict) -> dict[str, list[str]]:
    """Assets whose events could explain an alarm in a zone (for attribution)."""
    pumps_of_tank: dict[str, list[str]] = {}
    for p in sim_config["pumps"]:
        pumps_of_tank.setdefault(p["tank_id"], []).append(p["pump_id"])
    return {
        z["zone_id"]: [
            z["zone_id"],
            f"FT-{z['zone_id']}",
            f"PT-{z['zone_id']}",
            *pumps_of_tank[z["tank_id"]],
        ]
        for z in sim_config["zones"]
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Module B: leak detection experiment.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-track", action="store_true", help="Do not log to MLflow.")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = AnomalyConfig.model_validate(yaml.safe_load(Path(a.config).read_text(encoding="utf-8")))

    src = Path(cfg.dataset)
    validated = pd.read_parquet(src / "telemetry_validated.parquet")
    sensors = pd.read_parquet(src / "sensors.parquet")
    feats = build_anomaly_features(
        hourly_zone_metric(validated, sensors, "flow"),
        hourly_zone_metric(validated, sensors, "pressure"),
    )

    # Ground truth: used ONLY for threshold calibration (val) and evaluation.
    truth = Path(cfg.truth)
    events = load_events(truth)
    manifest = json.loads((truth / "manifest.json").read_text(encoding="utf-8"))
    related = zone_related_assets(manifest["config"])

    val_start, test_start = pd.Timestamp(cfg.split.val_start), pd.Timestamp(cfg.split.test_start)
    parts = {
        "train": feats[feats["hour"] < val_start].reset_index(drop=True),
        "val": feats[(feats["hour"] >= val_start) & (feats["hour"] < test_start)].reset_index(
            drop=True
        ),
        "test": feats[feats["hour"] >= test_start].reset_index(drop=True),
    }
    train_leak_share = float(
        leak_active(parts["train"]["hour"], parts["train"]["zone"], events).mean()
    )
    logger.info("Share of TRAIN zone-hours with an active leak: %.1f%%", 100 * train_leak_share)

    report: dict = {
        "data": "SIMULATED (VELTRIX simulator); not evidence of real-world performance",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": cfg.model_dump(mode="json"),
        "train_leak_hour_share": round(train_leak_share, 4),
        "detectors": {},
    }
    budget = cfg.alarm.max_false_alarms_per_zone_month
    gap = cfg.alarm.merge_gap_h

    fitted = {}
    for det in build_detectors(cfg.seed, cfg.isolation_forest):
        det.fit(parts["train"])
        fitted[det.name] = det
        scores = {s: det.score(parts[s]) for s in ("val", "test")}
        thr = choose_threshold(parts["val"], scores["val"], events, related, budget, gap)
        res = {"threshold_from_val": thr}
        for s in ("val", "test"):
            active = leak_active(parts[s]["hour"], parts[s]["zone"], events)
            r = evaluate_alarms(
                parts[s], scores[s] > thr, events, related, gap, chance_shifts=CHANCE_SHIFTS
            )
            r["hour_level_pr_auc"] = hour_level_pr_auc(scores[s], active)
            r["hour_level_base_rate"] = round(float(active.mean()), 4)
            res[s] = r
        report["detectors"][det.name] = res
        logger.info("%s done", det.name)

    selected = select_detector(report["detectors"])
    report["selected_detector_on_val"] = selected

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8", newline="\n")

    # --- MLflow: metrics of every candidate, plus the selected detector as a
    # servable model (pyfunc "model from code", see serving_model.py).
    tags = dataset_tags(src, [events_path(truth)])
    with tracked_run(
        EXPERIMENT, "leak-detection", report["config"], tags, enabled=not a.no_track
    ) as run:
        if run is not None:
            log_candidate_metrics(report["detectors"])
            mlflow.log_params(
                {f"threshold__{n}": d["threshold_from_val"] for n, d in report["detectors"].items()}
            )
            mlflow.log_dict(report, "report.json")
            sel = report["detectors"][selected]
            for s in ("val", "test"):
                mlflow.log_metrics(numeric_metrics(sel[s], f"{s}_"))
            mlflow.set_tag("selected_model", selected)
            if selected in SERVABLE_DETECTORS:
                version = log_leak_model(
                    fitted[selected],
                    sel["threshold_from_val"],
                    parts["val"][ANOMALY_FEATURES].head(50),
                    REGISTERED_MODEL,
                )
                logger.info("selected %s, registered %s v%s", selected, REGISTERED_MODEL, version)
            else:
                logger.warning("selected %s cannot be packaged yet: not registered", selected)

    for s in ("val", "test"):
        print(f"\n=== {s.upper()} (threshold chosen on val, budget {budget} FA/zone-month) ===")
        print(
            f"{'detector':17s} {'recall':>6s} {'grad':>6s} {'burst':>6s} {'delay_g':>7s} "
            f"{'delay_b':>7s} {'FA/zm':>6s} {'ep_prec':>7s} {'PR-AUC':>6s}"
        )
        for name, res in report["detectors"].items():
            r = res[s]
            g, b = r["by_type"]["leak_gradual"], r["by_type"]["leak_burst"]
            print(
                f"{name:17s} {r['event_recall']!s:>6} {g['recall']!s:>6} {b['recall']!s:>6} "
                f"{g['median_delay_h']!s:>7} {b['median_delay_h']!s:>7} "
                f"{r['false_alarms_per_zone_month']!s:>6} {r['episode_precision']!s:>7} "
                f"{r['hour_level_pr_auc']:.3f}"
            )
        print(
            "events:",
            {k: v["events"] for k, v in r["by_type"].items()},
            "| base rate:",
            r["hour_level_base_rate"],
        )


if __name__ == "__main__":
    main()
