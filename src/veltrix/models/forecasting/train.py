"""Module A experiment: baselines vs. Linear Regression vs. Random Forest.

Usage (PowerShell):
    python -m veltrix.models.forecasting.train --config configs/forecasting.yaml \
        --out reports/forecasting_sim_v1.json

Protocol, per horizon:
1. Build features/targets from validated telemetry (no ground truth used).
2. Split chronologically by target time, with an embargo.
3. Fit models on TRAIN only.
4. Compare everything on VALIDATION; choose the best baseline and best model there.
5. Report TEST once, for transparency, for all candidates. Test numbers are
   never used to make a choice.

Experiment tracking (MLflow) and model persistence arrive in Phase 3. For
now the full result is a JSON report.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from veltrix.evaluation.forecasting import forecast_metrics, skill
from veltrix.features.demand import feature_columns, hourly_zone_flow, make_supervised
from veltrix.models.forecasting.baselines import available_baselines, predict_baseline
from veltrix.models.splits import chronological_split
from veltrix.tracking import (
    dataset_tags,
    log_candidate_metrics,
    log_sklearn_model,
    numeric_metrics,
    tracked_run,
)

EXPERIMENT = "veltrix-demand-forecasting"

logger = logging.getLogger("veltrix.forecasting")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitConfig(_Strict):
    val_start: datetime
    test_start: datetime
    embargo_hours: int = Field(ge=0)


class ForecastConfig(_Strict):
    dataset: str
    horizons_h: list[int] = Field(min_length=1)
    seed: int
    split: SplitConfig
    models: dict[str, dict] = Field(default_factory=dict)


def build_models(cfg: ForecastConfig) -> dict:
    """Unfitted model objects, by name."""
    models = {}
    if "linear_regression" in cfg.models:
        # Linear regression cannot handle NaN (missing lags after outages):
        # impute the median AND add "was missing" indicator columns, so the
        # model can still tell that a value was imputed. Scaling makes the
        # coefficients comparable; it does not change the predictions.
        models["linear_regression"] = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LinearRegression(**cfg.models["linear_regression"]),
        )
    if "random_forest" in cfg.models:
        # scikit-learn >= 1.4 trees handle NaN natively: at each split they
        # learn which side missing values should go to.
        models["random_forest"] = RandomForestRegressor(
            random_state=cfg.seed, n_jobs=-1, **cfg.models["random_forest"]
        )
    return models


def run_horizon(hourly: pd.DataFrame, horizon: int, cfg: ForecastConfig):
    """Return (report dict, fitted selected model, a feature sample for its signature)."""
    sup = make_supervised(hourly, horizon)
    sup = sup[sup["target"].notna()].reset_index(drop=True)
    sup["split"] = chronological_split(
        sup["target_time"],
        pd.Timestamp(cfg.split.val_start),
        pd.Timestamp(cfg.split.test_start),
        pd.Timedelta(hours=cfg.split.embargo_hours),
    )
    feats = feature_columns(sup)
    parts = {s: sup[sup["split"] == s] for s in ("train", "val", "test")}
    result: dict = {
        "horizon_h": horizon,
        "features": feats,
        "rows": {s: len(p) for s, p in parts.items()},
        "target_time_ranges": {
            s: [str(p["target_time"].min()), str(p["target_time"].max())] for s, p in parts.items()
        },
        "candidates": {},
    }

    def evaluate(name: str, predict) -> None:
        result["candidates"][name] = {
            s: forecast_metrics(parts[s]["target"], predict(parts[s])) for s in ("val", "test")
        }

    for name in available_baselines(sup):
        evaluate(name, lambda df, n=name: predict_baseline(n, df))

    fitted = {}
    for name, model in build_models(cfg).items():
        t0 = time.perf_counter()
        model.fit(parts["train"][feats], parts["train"]["target"])
        logger.info("h=%s %s fitted in %.1fs", horizon, name, time.perf_counter() - t0)
        fitted[name] = model
        evaluate(name, lambda df, m=model: m.predict(df[feats]))

    # --- Selection on VALIDATION only -----------------------------------
    def val_mae(name: str) -> float:
        return result["candidates"][name]["val"]["mae"]

    baselines = available_baselines(sup)
    best_baseline = min(baselines, key=val_mae)
    best_model = min(fitted, key=val_mae)
    result["best_baseline_on_val"] = best_baseline
    result["best_model_on_val"] = best_model
    for name in result["candidates"]:
        for s in ("val", "test"):
            c = result["candidates"][name][s]
            c["skill_vs_best_baseline"] = skill(
                c["mae"], result["candidates"][best_baseline][s]["mae"]
            )

    # Per-zone TEST breakdown for the chosen model and the chosen baseline
    test = parts["test"].reset_index(drop=True)
    model_pred = fitted[best_model].predict(test[feats])
    base_pred = predict_baseline(best_baseline, test).to_numpy()
    y = test["target"].to_numpy()
    result["test_by_zone"] = {}
    for zone in sorted(test["zone"].unique()):
        m = (test["zone"] == zone).to_numpy()
        result["test_by_zone"][zone] = {
            best_model: forecast_metrics(y[m], model_pred[m]),
            best_baseline: forecast_metrics(y[m], base_pred[m]),
        }

    # Permutation importance on VALIDATION: how much does val error grow when
    # one feature is shuffled? More honest than impurity importance, which is
    # biased towards high-cardinality continuous features.
    # n_jobs=None: 3,000 rows are fast in-process, and joblib's process pool
    # fails to pickle this task on Windows.
    val = parts["val"].sample(min(3000, len(parts["val"])), random_state=cfg.seed)
    imp = permutation_importance(
        fitted[best_model],
        val[feats],
        val["target"],
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=cfg.seed,
        n_jobs=None,
    )
    order = np.argsort(-imp.importances_mean)
    result["permutation_importance_val_mae"] = {
        feats[i]: round(float(imp.importances_mean[i]), 3) for i in order[:10]
    }
    return result, fitted[best_model], parts["val"][feats].head(50)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Module A: demand forecasting experiment.")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-track", action="store_true", help="Do not log to MLflow.")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = ForecastConfig.model_validate(yaml.safe_load(Path(a.config).read_text(encoding="utf-8")))
    src = Path(cfg.dataset)
    validated = pd.read_parquet(src / "telemetry_validated.parquet")
    sensors = pd.read_parquet(src / "sensors.parquet")
    hourly = hourly_zone_flow(validated, sensors)

    report = {
        "data": "SIMULATED (VELTRIX simulator); not evidence of real-world performance",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": cfg.model_dump(mode="json"),
        "target": "hourly mean of measured zone inlet flow (ok-flagged readings), m3/h",
        "horizons": [],
    }
    selected = {}
    for h in cfg.horizons_h:
        res, model, example = run_horizon(hourly, h, cfg)
        report["horizons"].append(res)
        selected[h] = (model, example)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")

    # One MLflow run per horizon: each horizon is a separate deployable model.
    tags = dataset_tags(src)
    for res in report["horizons"]:
        h = res["horizon_h"]
        with tracked_run(
            EXPERIMENT,
            f"demand-h{h}",
            {**report["config"], "horizon_h": h},
            tags,
            enabled=not a.no_track,
        ) as run:
            if run is None:
                continue
            best = res["best_model_on_val"]
            log_candidate_metrics(res["candidates"])
            for s in ("val", "test"):
                mlflow.log_metrics(numeric_metrics(res["candidates"][best][s], f"{s}_"))
            mlflow.set_tags({"selected_model": best, "best_baseline": res["best_baseline_on_val"]})
            mlflow.log_dict(res, f"report_h{h}.json")
            model, example = selected[h]
            version = log_sklearn_model(model, example, f"veltrix-demand-h{h}")
            logger.info("h=%s logged run %s, registered version %s", h, run.info.run_id, version)

    for h in report["horizons"]:
        print(f"\n=== horizon {h['horizon_h']} h  (rows {h['rows']}) ===")
        print(
            f"{'candidate':22s} {'val MAE':>8s} {'test MAE':>9s} {'test RMSE':>10s} "
            f"{'test WAPE%':>10s} {'test skill':>10s}"
        )
        for name, c in h["candidates"].items():
            print(
                f"{name:22s} {c['val']['mae']:8.2f} {c['test']['mae']:9.2f} "
                f"{c['test']['rmse']:10.2f} {c['test']['wape_pct']:10.2f} "
                f"{c['test']['skill_vs_best_baseline']:10.3f}"
            )
        print(
            f"best baseline (val): {h['best_baseline_on_val']}, "
            f"best model (val): {h['best_model_on_val']}"
        )


if __name__ == "__main__":
    main()
