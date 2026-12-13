"""Command-line entry point.

Usage (PowerShell, from the project root):
    python -m veltrix.simulator --config configs/simulator.yaml --out data/raw/sim_v1
"""

from __future__ import annotations

import argparse
import logging
import time

from veltrix.simulator.config import load_config
from veltrix.simulator.generate import generate_dataset, save_dataset

logger = logging.getLogger("veltrix.simulator")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic VELTRIX dataset.")
    parser.add_argument("--config", required=True, help="Path to simulator YAML config.")
    parser.add_argument("--out", required=True, help="Output folder for the dataset.")
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Override the simulated duration. The effective config, including this "
        "override, is stored in manifest.json, so the dataset stays reproducible.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    if args.days is not None:
        cfg = cfg.model_copy(update={"days": args.days})
        cfg = type(cfg).model_validate(cfg.model_dump())  # re-run validation on the override
    logger.info("Config OK: seed=%s, days=%s, zones=%s", cfg.seed, cfg.days, len(cfg.zones))

    t0 = time.perf_counter()
    ds = generate_dataset(cfg)
    out = save_dataset(ds, cfg, args.out)
    logger.info(
        "Wrote %s telemetry rows, %s sensors, %s events to %s in %.1fs",
        len(ds.telemetry),
        len(ds.sensors),
        len(ds.events),
        out,
        time.perf_counter() - t0,
    )


if __name__ == "__main__":
    main()
