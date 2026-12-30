"""Judge logged forecasts: did the inputs drift, and were the forecasts right?

Usage (PowerShell, from the project root):
    python -m veltrix.monitoring.report --log logs/predictions.jsonl --out dist/monitoring

Writes summary.json, and per zone an Evidently HTML report. Exit code: 0 = ok,
1 = drift or degraded accuracy, 3 = not enough data for a verdict (not 2:
argparse returns 2 for a bad argument, which must not look like 'no data'). A scheduler
(Phase 7) can act on it.

Drift and accuracy are separate verdicts. Drift is available at once but only
says that the inputs changed; the model may still be right. Accuracy is what
matters, but it has to wait for the actual flow.

This reads only what an operator has: the log and measured flow, never truth/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("DO_NOT_TRACK", "1")  # Evidently: no usage telemetry

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from veltrix.evaluation.forecasting import forecast_metrics, skill
from veltrix.features.demand import hourly_zone_flow, make_supervised


class DriftConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature: str
    season_days: int = Field(ge=1, le=182)
    threshold: float = Field(gt=0)
    min_rows_per_zone: int = Field(ge=2)


class PerformanceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_rows: int = Field(ge=1)


class MonitoringConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actuals: str
    training_end: datetime
    drift: DriftConfig
    performance: PerformanceConfig


def load_config(path: str | Path) -> MonitoringConfig:
    return MonitoringConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


NO_VERDICT = 3  # exit code


def read_log(path: Path) -> pd.DataFrame:
    """The log and its rotated parts (<name>.1, ...), one row per forecast."""
    files = [path, *path.parent.glob(f"{path.name}.[0-9]*")]
    rows, broken = [], 0
    for f in files:
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                broken += 1  # cut off when the service was killed during a write
    if broken:
        print(f"skipped {broken} unreadable line(s) in {path}", file=sys.stderr)
    if not rows:
        return pd.DataFrame()
    df = pd.json_normalize(rows)
    df.columns = [c.removeprefix("features.") for c in df.columns]
    df["origin"] = pd.to_datetime(df["origin"])
    df["target_time"] = df["origin"] + pd.to_timedelta(df["horizon_h"], unit="h")
    # A repeated question counts once: keep the latest answer.
    return (
        df.sort_values("logged_at")
        .drop_duplicates(["zone", "origin", "horizon_h"], keep="last")
        .reset_index(drop=True)
    )


def in_window(log: pd.DataFrame, end: pd.Timestamp, days: int) -> pd.DataFrame:
    """Forecasts made in [end - days, end). A fixed window makes a rerun or a
    backfill of an old date give the same answer as on that date."""
    if log.empty:
        return log
    o = log["origin"]
    return log[(o >= end - pd.Timedelta(days=days)) & (o < end)].reset_index(drop=True)


def season_reference(
    train: pd.DataFrame, current_origins: pd.Series, season_days: int
) -> pd.DataFrame:
    """Training rows from the same time of year as the current window.

    Against the whole training period, every normal summer looks like drift.
    """
    middle = current_origins.min() + (current_origins.max() - current_origins.min()) / 2
    distance = (train["origin"].dt.dayofyear - middle.dayofyear) % 365
    return train[(distance <= season_days) | (distance >= 365 - season_days)]


def zone_drift(
    current: pd.DataFrame, reference: pd.DataFrame, feature: str, threshold: float
) -> tuple[float, object]:
    """Normalised Wasserstein distance (about: shift in reference standard deviations).

    An effect size, not a p-value. Hourly flows are strongly autocorrelated,
    so a significance test would call almost any two weeks different.
    """
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    definition = DataDefinition(numerical_columns=[feature])
    result = Report([ValueDrift(column=feature, method="wasserstein", threshold=threshold)]).run(
        Dataset.from_pandas(current[[feature]].dropna(), definition),
        Dataset.from_pandas(reference[[feature]].dropna(), definition),
    )
    return float(result.dict()["metrics"][0]["value"]), result


def performance(
    log: pd.DataFrame, hourly: pd.DataFrame, gates: dict, min_rows: int
) -> dict[str, dict]:
    """Accuracy per model against measured flow, and against last week's value."""
    actual = hourly.stack().rename("actual")
    baseline = hourly.shift(168).stack().rename("baseline")
    df = log.join(actual, on=["target_time", "zone"]).join(baseline, on=["target_time", "zone"])
    out = {}
    for model, g in df.groupby("model"):
        g = g.dropna(subset=["actual", "baseline"])
        if len(g) < min_rows:
            out[model] = {"status": "insufficient_data", "n": len(g)}
            continue
        m = forecast_metrics(g["actual"].to_numpy(), g["prediction"].to_numpy())
        base = forecast_metrics(g["actual"].to_numpy(), g["baseline"].to_numpy())
        limits = {r["metric"]: r["value"] for r in gates[model]["absolute"]}
        s = skill(m["mae"], base["mae"])
        ok = m["wape_pct"] <= limits["test_wape_pct"] and s >= limits["test_skill_vs_best_baseline"]
        out[model] = {
            "status": "ok" if ok else "degraded",
            "n": m["n"],
            "versions": sorted(g["version"].unique()),
            "wape_pct": round(m["wape_pct"], 2),
            "wape_limit_pct": limits["test_wape_pct"],
            "mae_m3h": round(m["mae"], 2),
            "bias_m3h": round(m["bias"], 2),
            "skill_vs_last_week": round(s, 3),
            "skill_min": limits["test_skill_vs_best_baseline"],
        }
    return out


def build_report(
    log: pd.DataFrame,
    hourly: pd.DataFrame,
    cfg: MonitoringConfig,
    gates: dict,
    out: Path | None = None,
) -> dict:
    # Horizon does not matter for y_lag0, the value at the origin: use each origin once.
    origins = log.drop_duplicates(["zone", "origin"])
    sup = make_supervised(hourly, 1)
    train = sup[sup["target_time"] < pd.Timestamp(cfg.training_end)]
    d = cfg.drift
    drift = {}
    for zone, cur in origins.groupby("zone"):
        ref = season_reference(train[train["zone"] == zone], cur["origin"], d.season_days)
        if min(len(cur), len(ref)) < d.min_rows_per_zone:
            drift[zone] = {"status": "insufficient_data", "n": len(cur)}
            continue
        value, result = zone_drift(cur, ref, d.feature, d.threshold)
        if out is not None:
            result.save_html(str(out / f"drift_{zone}.html"))
        drift[zone] = {
            "status": "drift" if value >= d.threshold else "ok",
            "n": len(cur),
            "distance": round(value, 3),
            "threshold": d.threshold,
            "mean_current": round(float(cur[d.feature].mean()), 2),
            "mean_reference": round(float(ref[d.feature].mean()), 2),
        }
    perf = performance(log, hourly, gates, cfg.performance.min_rows)
    states = {v["status"] for v in (*drift.values(), *perf.values())}
    if states & {"drift", "degraded"}:
        status = "attention"
    else:
        status = "insufficient_data" if "insufficient_data" in states else "ok"
    return {
        "data_kind": "SIMULATED",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": status,
        "window": [str(log["origin"].min()), str(log["origin"].max())],
        "forecasts": len(log),
        "input_drift": {"feature": d.feature, "zones": drift},
        "performance": perf,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Drift and accuracy of served forecasts.")
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--config", default="configs/monitoring.yaml")
    ap.add_argument("--gates", default="configs/quality_gates.yaml")
    ap.add_argument("--out", default="dist/monitoring")
    ap.add_argument("--end", type=pd.Timestamp, help="Judge only forecasts made before this time.")
    ap.add_argument("--days", type=int, default=14, help="Window length, used with --end.")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    data = Path(cfg.actuals)
    hourly = hourly_zone_flow(
        pd.read_parquet(data / "telemetry_validated.parquet"),
        pd.read_parquet(data / "sensors.parquet"),
    )
    gates = yaml.safe_load(Path(a.gates).read_text(encoding="utf-8"))
    log = read_log(Path(a.log))
    if a.end is not None:
        log = in_window(log, a.end, a.days)
    if log.empty:
        # Not a verdict about the model, so not exit code 1.
        print(f"no forecasts to judge in {a.log}")
        return NO_VERDICT
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = build_report(log, hourly, cfg, gates, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return {"ok": 0, "attention": 1, "insufficient_data": NO_VERDICT}[summary["status"]]


if __name__ == "__main__":
    sys.exit(main())
