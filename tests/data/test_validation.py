import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from veltrix.data.config import ValidationConfig, load_validation_config
from veltrix.data.quality import assign_quality_flags, completeness
from veltrix.data.schema import DataContractError, check_telemetry_contract

ROOT = Path(__file__).resolve().parents[2]

SENSORS = pd.DataFrame(
    {"sensor_id": ["PT-Z1", "FT-Z1", "LT-T1"], "metric": ["pressure", "flow", "tank_level"]}
)

CFG = ValidationConfig.model_validate(
    {
        "expected_freq_minutes": 15,
        "metrics": {
            "pressure": {"min": -1, "max": 100, "stuck_min_run": 4},
            "flow": {"min": -1, "max": 2000, "stuck_min_run": 4, "stuck_ignore": [0.0]},
            "tank_level": {"min": -0.1, "max": 20, "stuck_min_run": 4},
        },
        "sensor_overrides": {"LT-T1": {"max": 6.2}},
    }
)


def telemetry(sensor: str, metric: str, values: list[float]) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=len(values), freq="15min")
    return pd.DataFrame(
        {"timestamp": ts, "sensor_id": sensor, "metric": metric, "value": np.array(values, float)}
    )


def flags(df: pd.DataFrame) -> list[str]:
    return assign_quality_flags(df, CFG)["quality_flag"].astype(str).tolist()


# --- Contract -------------------------------------------------------------------


def test_valid_telemetry_passes_contract():
    check_telemetry_contract(telemetry("PT-Z1", "pressure", [30, 31]), SENSORS)


def test_extra_column_is_a_contract_violation():
    df = telemetry("PT-Z1", "pressure", [30]).assign(is_leak=0)
    with pytest.raises(DataContractError, match="columns"):
        check_telemetry_contract(df, SENSORS)


def test_contract_reports_all_problems_at_once():
    df = pd.concat([telemetry("PT-Z1", "pressure", [30, 31])] * 2)  # duplicates
    df = pd.concat([df, telemetry("XX-99", "pressure", [1])])  # unknown sensor
    df.loc[df.index[0], "metric"] = "flow"  # metric mismatch
    with pytest.raises(DataContractError) as err:
        check_telemetry_contract(df.reset_index(drop=True), SENSORS)
    text = str(err.value)
    assert "duplicate" in text and "unknown sensor" in text and "does not match" in text


def test_wrong_value_dtype_is_a_contract_violation():
    df = telemetry("PT-Z1", "pressure", [30]).astype({"value": str})
    with pytest.raises(DataContractError, match="dtype"):
        check_telemetry_contract(df, SENSORS)


# --- Flags ------------------------------------------------------------------------


def test_missing_flag():
    assert flags(telemetry("PT-Z1", "pressure", [30, np.nan, 31])) == ["ok", "missing", "ok"]


def test_out_of_range_uses_sensor_override():
    # 6.5 m is fine for tank_level in general (max 20) but not for LT-T1 (max 6.2)
    assert flags(telemetry("LT-T1", "tank_level", [5.0, 6.5])) == ["ok", "out_of_range"]


def test_stuck_needs_minimum_run_length():
    assert flags(telemetry("PT-Z1", "pressure", [1, 2, 2, 2, 3])) == ["ok"] * 5  # run of 3
    assert flags(telemetry("PT-Z1", "pressure", [1, 2, 2, 2, 2, 3])) == (
        ["ok"] + ["stuck"] * 4 + ["ok"]
    )


def test_legitimate_repeated_zero_is_not_stuck():
    assert flags(telemetry("FT-Z1", "flow", [0, 0, 0, 0, 0, 0])) == ["ok"] * 6


def test_missing_value_breaks_a_stuck_run():
    assert flags(telemetry("PT-Z1", "pressure", [5, 5, np.nan, 5, 5])) == (
        ["ok", "ok", "missing", "ok", "ok"]
    )


def test_runs_do_not_cross_sensors():
    df = pd.concat(
        [telemetry("PT-Z1", "pressure", [7, 7]), telemetry("LT-T1", "tank_level", [7, 7])]
    )
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    # LT-T1 = 7 m is out of range; the point is that no 'stuck' flag appears.
    assert "stuck" not in flags(df)


def test_flag_priority_out_of_range_over_stuck():
    assert flags(telemetry("PT-Z1", "pressure", [500] * 4)) == ["out_of_range"] * 4


def test_flags_never_change_values():
    df = telemetry("PT-Z1", "pressure", [1, 2, np.nan, 500])
    out = assign_quality_flags(df, CFG)
    pd.testing.assert_series_equal(out["value"], df["value"])


def test_completeness_detects_absent_rows():
    df = telemetry("PT-Z1", "pressure", [1, 2, 3, 4]).drop(index=[1, 2])
    assert completeness(df, 15).loc["PT-Z1", "absent_rows"] == 2


def test_project_validation_config_loads():
    cfg = load_validation_config(ROOT / "configs" / "validation.yaml")
    assert cfg.range_for("LT-T1", "tank_level") == (-0.1, 6.2)


# --- Architecture boundary ----------------------------------------------------------


def test_data_package_never_touches_ground_truth():
    """The validation layer must run on real data: no simulator or truth access."""
    for path in (ROOT / "src" / "veltrix" / "data").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("veltrix.simulator", "veltrix.evaluation")), path
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "scenario_events" not in node.value, path


def test_only_the_evaluation_package_opens_the_truth_folder():
    """Training gets labels through veltrix.evaluation.truth; nothing else may know the path."""
    src = ROOT / "src" / "veltrix"
    for path in src.rglob("*.py"):
        if path.relative_to(src).parts[0] in ("evaluation", "simulator"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # A path part or a file name, not a sentence in a docstring.
                assert node.value not in ("truth", "scenario_events.parquet"), path
    for package in ("features", "serving", "monitoring", "data"):
        for path in (src / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("veltrix.evaluation.truth"), path
