"""Validation pipeline: raw dataset folder -> validated telemetry + quality report.

Usage (PowerShell, from the project root):
    python -m veltrix.data.validate --dataset data/raw/sim_v1 \
        --config configs/validation.yaml --out data/validated/sim_v1

Reads ONLY operational files (telemetry, sensors). It never opens truth/,
so the same code runs unchanged on real SCADA exports.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from veltrix.data.config import ValidationConfig, load_validation_config
from veltrix.data.quality import assign_quality_flags, quality_report
from veltrix.data.schema import DataContractError, check_telemetry_contract

logger = logging.getLogger("veltrix.data.validate")


def validate_telemetry(
    telemetry: pd.DataFrame, sensors: pd.DataFrame, cfg: ValidationConfig
) -> tuple[pd.DataFrame, dict]:
    check_telemetry_contract(telemetry, sensors)  # raises -> pipeline stops
    flagged = assign_quality_flags(telemetry, cfg)
    return flagged, quality_report(flagged, cfg.expected_freq_minutes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a VELTRIX telemetry dataset.")
    parser.add_argument("--dataset", required=True, help="Folder with telemetry/sensors parquet.")
    parser.add_argument("--config", required=True, help="Validation rules YAML.")
    parser.add_argument("--out", required=True, help="Output folder.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    src = Path(args.dataset)
    cfg = load_validation_config(args.config)
    telemetry = pd.read_parquet(src / "telemetry.parquet")
    sensors = pd.read_parquet(src / "sensors.parquet")

    t0 = time.perf_counter()
    try:
        flagged, report = validate_telemetry(telemetry, sensors, cfg)
    except DataContractError as err:
        logger.error("%s", err)
        return 1  # non-zero exit code: CI and orchestrators treat this as failure

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    flagged.to_parquet(out / "telemetry_validated.parquet", index=False)
    sensors.to_parquet(out / "sensors.parquet", index=False)  # keep the folder self-contained
    # Lineage: carry the simulator manifest (config hash, git commit) forward.
    src_manifest = Path(args.dataset) / "manifest.json"
    if src_manifest.exists():
        (out / "source_manifest.json").write_text(
            src_manifest.read_text(encoding="utf-8"), encoding="utf-8"
        )
    report["source"] = str(src)
    (out / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Validated %s rows in %.1fs. Flags: %s",
        report["rows"],
        time.perf_counter() - t0,
        report["flag_counts"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
