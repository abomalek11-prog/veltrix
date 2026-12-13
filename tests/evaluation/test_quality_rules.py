import pandas as pd
import pytest
from factories import make_config

from veltrix.data.config import ValidationConfig
from veltrix.data.quality import assign_quality_flags
from veltrix.evaluation.quality_rules import drift_visibility, evaluate_stuck_rule
from veltrix.simulator.generate import generate_dataset


def make_events(rows):
    return pd.DataFrame(rows, columns=["event_id", "type", "asset_id", "start", "end", "magnitude"])


def test_metrics_on_handcrafted_case():
    ts = pd.date_range("2024-01-01", periods=6, freq="15min")
    flagged = pd.DataFrame(
        {
            "timestamp": ts,
            "sensor_id": "PT-Z1",
            "metric": "pressure",
            "value": [1, 2, 2, 2, 2, 3.0],
            "quality_flag": ["ok", "stuck", "stuck", "stuck", "ok", "stuck"],
        }
    )
    # Truth: readings 1..4 are stuck. Predicted: 1,2,3 and 5 -> TP=3, FP=1, FN=1
    events = make_events([("S1", "sensor_stuck", "PT-Z1", ts[1], ts[5], float("nan"))])
    r = evaluate_stuck_rule(flagged, events)["reading_level"]
    assert (r["true_positives"], r["false_positives"], r["false_negatives"]) == (3, 1, 1)
    assert r["precision"] == 0.75 and r["recall"] == 0.75


@pytest.fixture(scope="module")
def simulated():
    scen = {"sensor_fault": {"rate_per_sensor_per_year": 6, "duration_days": [1, 3]}}
    ds = generate_dataset(make_config(days=90, scenarios=scen))
    cfg = ValidationConfig.model_validate(
        {
            "expected_freq_minutes": 15,
            "metrics": {
                m: {
                    "stuck_min_run": 8,
                    **({"stuck_ignore": [0.0]} if m in ("flow", "power") else {}),
                }
                for m in ("flow", "pressure", "tank_level", "power", "vibration", "temperature")
            },
        }
    )
    return assign_quality_flags(ds.telemetry, cfg), ds.events


def test_stuck_rule_recovers_simulated_stuck_faults(simulated):
    flagged, events = simulated
    result = evaluate_stuck_rule(flagged, events)
    assert result["event_level"]["events"] > 0
    assert result["event_level"]["recall"] >= 0.7
    assert result["reading_level"]["precision"] >= 0.9


def test_drift_is_a_documented_blind_spot(simulated):
    flagged, events = simulated
    r = drift_visibility(flagged, events)
    assert r["events"] > 0
    assert r["noticed_by_rules"] <= r["events"] * 0.3
