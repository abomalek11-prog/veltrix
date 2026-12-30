"""Draw docs/assets/cover.png from the committed reports.

    python docs/assets/make_cover.py

Every number on the image is read from a file in the repository, so the image
cannot say something the reports do not. Results are on SIMULATED data.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BG, CARD, EDGE, INK, DIM, ACCENT = "#0f1720", "#17212b", "#263341", "#e8eef5", "#8b9bab", "#3aa0d8"


def numbers() -> list[tuple[str, str, str, str]]:
    forecasting = json.loads((ROOT / "reports" / "forecasting_sim_v1.json").read_text("utf-8"))
    h1 = next(h for h in forecasting["horizons"] if h["horizon_h"] == 1)
    f = h1["candidates"][h1["best_model_on_val"]]["test"]
    anomaly = json.loads((ROOT / "reports" / "anomaly_sim_long.json").read_text("utf-8"))
    leak = anomaly["detectors"]["combined_rule"]["test"]
    # Bursts only. Slow leaks last weeks, and alarms at random times find most
    # of them, so their count is not a result worth a headline (docs/17).
    burst = leak["by_type"]["leak_burst"]
    page = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'id="data" type="application/json">(.*?)</script>', page, re.S)[1])
    live = sum(m["version"] is not None for m in data["models"].values())
    return [
        (
            "Demand forecast error",
            f"{f['wape_pct']:.1f}%",
            "WAPE, 1 h ahead",
            f"skill {f['skill_vs_best_baseline']:.2f} vs weekly naive baseline",
        ),
        (
            "Pipe bursts detected",
            f"{burst['detected']} / {burst['events']}",
            f"within {burst['median_delay_h']:.0f} h (median)",
            f"{leak['false_alarms_per_zone_month']} false alarms per zone-month",
        ),
        (
            "Models in production",
            f"{live} / {len(data['models'])}",
            "each passed a quality gate",
            "the pump model was rejected",
        ),
    ]


def main() -> None:
    fig = plt.figure(figsize=(18, 10.12), dpi=100, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1800), ylim=(1012, 0))
    ax.axis("off")
    ax.text(104, 115, "VELTRIX", color=INK, fontsize=62, fontweight="bold", va="center")
    ax.text(
        108,
        198,
        "ML & MLOps platform for a water distribution network",
        color=DIM,
        fontsize=26,
        va="center",
    )
    ax.plot([104, 256], [246, 246], color=ACCENT, linewidth=5)
    for i, (label, value, line1, line2) in enumerate(numbers()):
        x = 104 + i * 540
        ax.add_patch(
            FancyBboxPatch((x, 338), 496, 374, boxstyle="round,pad=0,rounding_size=18",
                           facecolor=CARD, edgecolor=EDGE, linewidth=2)
        )  # fmt: skip
        ax.text(x + 46, 424, label, color=DIM, fontsize=23, va="center")
        ax.text(x + 46, 540, value, color=INK, fontsize=72, fontweight="bold", va="center")
        ax.text(x + 46, 632, line1, color=DIM, fontsize=18, va="center")
        ax.text(x + 46, 668, line2, color=DIM, fontsize=18, va="center")
    stack = "  ·  ".join(
        [
            "scikit-learn",
            "MLflow",
            "DVC",
            "FastAPI",
            "Docker",
            "Kubernetes",
            "Terraform",
            "Airflow",
            "Prometheus",
        ]
    )
    ax.text(104, 822, stack, color=INK, fontsize=20, va="center")
    ax.text(104, 890, "Results on simulated data, not a real network.", color=DIM, fontsize=20,
            style="italic", va="center")  # fmt: skip
    fig.savefig(Path(__file__).with_name("cover.png"), facecolor=BG)


if __name__ == "__main__":
    main()
