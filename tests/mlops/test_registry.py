import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LinearRegression

from veltrix import registry
from veltrix.registry import evaluate_gate
from veltrix.tracking import fingerprint, flatten, log_sklearn_model, tracked_run

RULES = {
    "absolute": [{"metric": "test_skill", "op": ">=", "value": 0.1}],
    "relative": [{"metric": "test_mae", "better": "lower", "max_regression": 0.02}],
}
FP = {"dataset_fingerprint": "abc"}


# --- Pure gate logic ------------------------------------------------------------------


def test_gate_first_model_needs_only_absolute_checks():
    r = evaluate_gate(RULES, {"test_skill": 0.3, "test_mae": 5.0}, FP, None, None)
    assert r.passed


def test_gate_fails_absolute_floor():
    r = evaluate_gate(RULES, {"test_skill": 0.05, "test_mae": 5.0}, FP, None, None)
    assert not r.passed


def test_gate_missing_metric_fails_instead_of_passing_silently():
    r = evaluate_gate(RULES, {"test_mae": 5.0}, FP, None, None)
    assert not r.passed


@pytest.mark.parametrize(("cand_mae", "expected"), [(5.0, True), (5.09, True), (5.2, False)])
def test_gate_non_inferiority_tolerance(cand_mae, expected):
    r = evaluate_gate(RULES, {"test_skill": 0.3, "test_mae": cand_mae}, FP, {"test_mae": 5.0}, FP)
    assert r.passed is expected


def test_gate_refuses_comparison_on_different_data():
    # Better numbers on a DIFFERENT dataset prove nothing: the gate must fail.
    r = evaluate_gate(
        RULES,
        {"test_skill": 0.9, "test_mae": 1.0},
        {"dataset_fingerprint": "new"},
        {"test_mae": 5.0},
        {"dataset_fingerprint": "old"},
    )
    assert not r.passed


# --- Tracking helpers -------------------------------------------------------------------


def test_fingerprint_changes_with_content(tmp_path):
    f = tmp_path / "a.parquet"
    f.write_bytes(b"one")
    a = fingerprint([f])
    f.write_bytes(b"two")
    assert fingerprint([f]) != a


def test_flatten_nested_config():
    assert flatten({"a": {"b": 1}, "c": "x"}) == {"a.b": "1", "c": "x"}


# --- Registry end to end (temporary SQLite store) --------------------------------------------


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # artifacts go to tmp_path/mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    rules = tmp_path / "gates.yaml"
    rules.write_text(yaml.safe_dump({"m": RULES}), encoding="utf-8")
    return rules


def _train_version(skill: float, mae: float, fp: str = "abc") -> str:
    x = pd.DataFrame({"f": np.arange(10.0)})
    model = LinearRegression().fit(x, 2 * x["f"])
    with tracked_run("test-exp", "r", {"p": 1}, {"dataset_fingerprint": fp}):
        mlflow.log_metrics({"test_skill": skill, "test_mae": mae})
        return log_sklearn_model(model, x, "m")


def test_promote_gate_failure_and_rollback(store):
    v1 = _train_version(skill=0.3, mae=5.0)
    assert registry.gate("m", v1, promote=True, rules_path=store).passed

    v2 = _train_version(skill=0.3, mae=6.0)  # newer but worse
    assert not registry.gate("m", v2, promote=True, rules_path=store).passed
    rows = {r["version"]: r for r in registry.status("m")}
    assert "production" in rows[v1]["aliases"]  # newest did NOT replace production
    assert rows[v2]["gate_passed"] == "false"  # but the failure is recorded

    v3 = _train_version(skill=0.4, mae=4.8)
    assert registry.gate("m", v3, promote=True, rules_path=store).passed
    rows = {r["version"]: r for r in registry.status("m")}
    assert "production" in rows[v3]["aliases"] and "previous-production" in rows[v1]["aliases"]

    new, old = registry.rollback("m")
    assert (new, old) == (v1, v3)
    loaded = mlflow.sklearn.load_model("models:/m@production")
    assert loaded.predict(pd.DataFrame({"f": [1.0]}))[0] == pytest.approx(2.0)


def test_new_only_judges_each_version_once(store):
    args = ["gate", "--model", "m", "--promote", "--new-only", "--rules", str(store)]
    _train_version(skill=0.3, mae=5.0)
    assert registry.main(args) == 0
    assert registry.main(args) == registry.NOTHING_NEW

    v2 = _train_version(skill=0.3, mae=5.0)
    assert registry.main(args) == 0
    registry.rollback("m")
    assert registry.main(args) == registry.NOTHING_NEW  # v2 does not come back by itself
    rows = {r["version"]: r for r in registry.status("m")}
    assert "previous-production" in rows[v2]["aliases"]

    _train_version(skill=0.0, mae=5.0)
    assert registry.main(args) == 1
    assert registry.main(args) == registry.NOTHING_NEW  # rejected once, not every week


def test_version_promoted_by_hand_is_not_new(store):
    v1 = _train_version(skill=0.3, mae=5.0)
    mlflow.MlflowClient().set_registered_model_alias("m", "production", v1)
    assert not registry.has_new_version("m")
    args = ["gate", "--model", "m", "--promote", "--new-only", "--rules", str(store)]
    assert registry.main(args) == registry.NOTHING_NEW  # not a red task every week


def test_interrupted_promotion_is_tried_again(store, monkeypatch):
    v1 = _train_version(skill=0.3, mae=5.0)
    real = mlflow.MlflowClient.set_registered_model_alias

    def locked(*args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(mlflow.MlflowClient, "set_registered_model_alias", locked)
    with pytest.raises(RuntimeError):
        registry.gate("m", v1, promote=True, rules_path=store)
    # Not production and not marked as judged: the next scheduled run decides again.
    assert registry.has_new_version("m")

    monkeypatch.setattr(mlflow.MlflowClient, "set_registered_model_alias", real)
    assert registry.gate("m", None, promote=True, rules_path=store).passed
    assert "production" in registry.status("m")[0]["aliases"]
