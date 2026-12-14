"""Start the API with uvicorn.

Usage (PowerShell, from the project root):
    python -m veltrix.serving [--host 127.0.0.1] [--port 8000] [--config configs/serving.yaml]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from veltrix.serving.app import DEFAULT_CONFIG, create_app


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="VELTRIX prediction API.")
    ap.add_argument("--host", default="127.0.0.1")  # localhost only unless asked otherwise
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(create_app(config_path=Path(a.config)), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
