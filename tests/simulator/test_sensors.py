import json

import numpy as np
import pandas as pd
import pytest
from factories import make_config

from veltrix.simulator.config import Metric
from veltrix.simulator.generate import (
    SimulatedDataset,
    config_hash,
    generate_dataset,
    save_dataset,
    state_to_frame,
)

# Frequent outages so a short simulation still contains several of them.
SENSORS = {"outage_rate_per_30d": 20, "outage_mean_hours": 2, "dropout_prob": 0.01}


@pytest.fixture(scope="module")
def ds() -> SimulatedDataset:
    return generate_dataset(make_config(days=30, sensors=SENSORS))


def wide(ds: SimulatedDataset) -> pd.DataFrame:
    return ds.telemetry.pivot(index="timestamp", columns="sensor_id", values="value")


def outage_mask(ds: SimulatedDataset, asset: str) -> pd.Series:
    idx = wide(ds).index
    mask = pd.Series(False, index=idx)
    for e in ds.events[ds.events["asset_id"] == asset].itertuples():
        mask |= (idx >= e.start) & (idx < e.end)
    return mask


# --- Registry & schema ------------------------------------------------------


def test_every_asset_is_instrumented(ds):
    # 1 tank x 2 + 2 pumps x 4 (flow, power, vibration, temperature) + 3 zones x 2
    assert len(ds.sensors) == 16
    assert ds.sensors["sensor_id"].is_unique
    assert set(ds.sensors["asset_id"]) == {"T1", "P1", "P2", "R", "C", "I"}


def test_telemetry_schema(ds):
    assert list(ds.telemetry.columns) == ["timestamp", "sensor_id", "metric", "value"]
    assert not ds.telemetry.duplicated(["timestamp", "sensor_id"]).any()
    assert len(ds.telemetry) == 30 * 96 * 16


def test_telemetry_contains_no_ground_truth(ds):
    # Leakage guard: nothing describing events or true state may sit in the inputs.
    forbidden = {"event_id", "type", "magnitude", "is_leak", "label", "quality_flag"}
    assert forbidden.isdisjoint(ds.telemetry.columns)
    assert not any(c.startswith(("true", "zone_", "tank_", "pump_")) for c in ds.telemetry.columns)


# --- Measurement model ------------------------------------------------------


def test_pressure_noise_matches_config(ds):
    measured = wide(ds)["PT-R"]
    true = ds.state.zone_pressure_m["R"]
    err = (measured - true).dropna()
    # absolute_std=0.15 plus a little quantisation noise (resolution 0.01)
    assert err.std() == pytest.approx(0.15, rel=0.1)
    assert abs(err.mean()) < 0.02  # unbiased


def test_values_are_quantised_to_resolution(ds):
    v = wide(ds)["LT-T1"].dropna().to_numpy()
    np.testing.assert_allclose(v, np.round(v / 0.01) * 0.01, atol=1e-9)


def test_zero_noise_gives_true_value_rounded():
    noise = {m.value: {"resolution": 0.001} for m in Metric}
    cfg = make_config(days=3, sensors={"noise": noise, "dropout_prob": 0, "outage_rate_per_30d": 0})
    d = generate_dataset(cfg)
    np.testing.assert_allclose(
        wide(d)["PT-C"].to_numpy(), d.state.zone_pressure_m["C"].to_numpy(), atol=0.0005
    )


# --- Missing data -----------------------------------------------------------


def test_outages_are_recorded_as_events(ds):
    assert len(ds.events) > 0
    assert (ds.events["type"] == "comm_loss").all()
    assert (ds.events["end"] > ds.events["start"]).all()


def test_outage_silences_every_sensor_of_that_site(ds):
    w = wide(ds)
    for asset, sensors in ds.sensors.groupby("asset_id")["sensor_id"]:
        mask = outage_mask(ds, asset)
        if mask.any():
            assert w.loc[mask, list(sensors)].isna().all().all(), asset


def test_isolated_dropout_rate_matches_config(ds):
    w = wide(ds)
    rates = []
    for asset, sensors in ds.sensors.groupby("asset_id")["sensor_id"]:
        outside = ~outage_mask(ds, asset)
        rates.append(w.loc[outside, list(sensors)].isna().to_numpy().mean())
    assert np.mean(rates) == pytest.approx(0.01, abs=0.004)


# --- Reproducibility & persistence -----------------------------------------


def test_same_config_same_telemetry():
    cfg = make_config(days=5, sensors=SENSORS)
    pd.testing.assert_frame_equal(generate_dataset(cfg).telemetry, generate_dataset(cfg).telemetry)


def test_config_hash_changes_with_seed():
    assert config_hash(make_config(seed=1)) != config_hash(make_config(seed=2))


def test_save_and_reload_roundtrip(ds, tmp_path):
    cfg = make_config(days=30, sensors=SENSORS)
    out = save_dataset(ds, cfg, tmp_path / "sim")

    tel = pd.read_parquet(out / "telemetry.parquet")
    pd.testing.assert_frame_equal(tel, ds.telemetry)
    ev = pd.read_parquet(out / "truth" / "scenario_events.parquet")
    pd.testing.assert_frame_equal(ev, ds.events)
    st = pd.read_parquet(out / "truth" / "state.parquet")
    pd.testing.assert_frame_equal(st, state_to_frame(ds.state), check_freq=False)

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config_sha256"] == config_hash(cfg)
    assert manifest["rows"]["telemetry"] == len(ds.telemetry)


def test_low_flow_cutoff_suppresses_noise_on_stopped_pump(ds):
    w = wide(ds)
    off = ~ds.state.pump_on["P2"]
    readings = w.loc[off, "FT-P2"].dropna()
    assert (readings == 0).all()


def test_no_floating_point_artefacts(ds):
    v = ds.telemetry["value"].dropna()
    assert (v.map(lambda x: len(repr(x).split(".")[-1]) <= 3)).all()
