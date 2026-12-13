import numpy as np
import pandas as pd
import pytest

from veltrix.evaluation.forecasting import forecast_metrics, skill
from veltrix.features.demand import (
    feature_columns,
    hourly_zone_flow,
    make_supervised,
)
from veltrix.models.forecasting.baselines import available_baselines, predict_baseline
from veltrix.models.splits import chronological_split


def synthetic_hourly(days: int = 30, seed: int = 0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h", name="hour")
    rng = np.random.default_rng(seed)
    daily = 100 + 40 * np.sin(2 * np.pi * idx.hour / 24)
    return pd.DataFrame(
        {"A": daily + rng.normal(0, 2, len(idx)), "B": 0.5 * daily + rng.normal(0, 1, len(idx))},
        index=idx,
    )


# --- Leakage ---------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [1, 6, 24])
def test_features_never_use_the_future(horizon):
    """Change every value AFTER a cut-off: features at origins <= cut-off must not move."""
    hourly = synthetic_hourly()
    cut = hourly.index[400]
    tampered = hourly.copy()
    tampered.loc[tampered.index > cut] *= 1000

    a = make_supervised(hourly, horizon)
    b = make_supervised(tampered, horizon)
    feats = feature_columns(a)
    past = a["origin"] <= cut
    pd.testing.assert_frame_equal(a.loc[past, feats], b.loc[past, feats])
    # ...while the targets of those rows DO see the future (that is their job).
    assert not np.allclose(a.loc[past, "target"].dropna(), b.loc[past, "target"].dropna())


def test_target_is_exactly_h_hours_ahead():
    hourly = synthetic_hourly()
    sup = make_supervised(hourly, 24)
    row = sup[(sup["zone"] == "A") & (sup["origin"] == hourly.index[100])].iloc[0]
    assert row["target_time"] == hourly.index[124]
    assert row["target"] == pytest.approx(hourly["A"].iloc[124])


def test_seasonal_lag_only_when_known_at_origin():
    assert "y_same_hour_24h_before" in feature_columns(make_supervised(synthetic_hourly(), 24))
    # 24h-before-target is in the future of the origin when h > 24
    assert "y_same_hour_24h_before" not in feature_columns(make_supervised(synthetic_hourly(), 25))


def test_no_key_or_target_column_among_features():
    feats = feature_columns(make_supervised(synthetic_hourly(), 1))
    assert not {"target", "target_time", "origin", "zone"} & set(feats)


# --- Hourly target ----------------------------------------------------------------


def test_hourly_flow_uses_only_trusted_readings():
    ts = pd.date_range("2024-01-01", periods=8, freq="15min")
    validated = pd.DataFrame(
        {
            "timestamp": ts,
            "sensor_id": "FT-Z1",
            "metric": "flow",
            "value": [10, 10, 999, 10, 20, np.nan, 999, 999.0],
            "quality_flag": ["ok", "ok", "stuck", "ok", "ok", "missing", "stuck", "stuck"],
        }
    )
    sensors = pd.DataFrame(
        {"sensor_id": ["FT-Z1"], "asset_id": ["Z1"], "asset_type": ["zone"], "metric": ["flow"]}
    )
    hourly = hourly_zone_flow(validated, sensors)
    assert hourly["Z1"].iloc[0] == 10.0  # 999 (stuck) ignored
    assert np.isnan(hourly["Z1"].iloc[1])  # only 1 trusted reading -> not enough


# --- Splits -------------------------------------------------------------------------


def test_split_is_chronological_with_embargo():
    t = pd.Series(pd.date_range("2024-01-01", periods=100, freq="D"))
    s = chronological_split(
        t, pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-01"), pd.Timedelta(days=7)
    )
    assert t[s == "train"].max() < t[s == "val"].min() < t[s == "val"].max() < t[s == "test"].min()
    gap = t[s == "val"].min() - t[s == "train"].max()
    assert gap > pd.Timedelta(days=7)
    assert set(s) == {"train", "embargo", "val", "test"}


# --- Metrics & baselines ---------------------------------------------------------------


def test_metrics_on_known_values():
    m = forecast_metrics(np.array([10.0, 20.0, 0.0]), np.array([12.0, 18.0, 1.0]))
    assert m["mae"] == pytest.approx(5 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(9 / 3))
    assert m["mape_excluded_rows"] == 1  # actual 0 is below the floor
    assert m["mape_pct"] == pytest.approx(15.0)  # (20% + 10%) / 2
    assert m["wape_pct"] == pytest.approx(100 * 5 / 30)
    assert skill(5.0, 10.0) == pytest.approx(0.5)


def test_seasonal_naive_24h_equals_yesterday():
    hourly = synthetic_hourly()
    sup = make_supervised(hourly, 1)
    assert "seasonal_naive_24h" in available_baselines(sup)
    row = sup[(sup["zone"] == "A") & (sup["origin"] == hourly.index[200])].index[0]
    # target at 201 -> same hour yesterday = 177
    assert predict_baseline("seasonal_naive_24h", sup).loc[row] == pytest.approx(
        hourly["A"].iloc[177]
    )


def test_unexpected_columns_never_become_features():
    sup = make_supervised(synthetic_hourly(), 1)
    before = feature_columns(sup)
    sup["split"] = "train"
    sup["is_leak"] = 1
    assert feature_columns(sup) == before
