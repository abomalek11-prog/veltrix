"""Model Registry operations: quality gate, promotion, rollback, status.

Usage (PowerShell):
    python -m veltrix.registry status   --model veltrix-pump-failure
    python -m veltrix.registry gate     --model veltrix-demand-h1 [--version 3] [--promote]
    python -m veltrix.registry rollback --model veltrix-demand-h1

Concepts:
- A registered model has numbered VERSIONS. Training creates a new version;
  it does NOT make it production. "Newest" is not "best".
- ALIASES are movable names pointing to one version:
    production           the version a serving layer loads
    previous-production  the version that was production before it (rollback target)
- The GATE compares a candidate version with documented criteria
  (configs/quality_gates.yaml): absolute floors, and non-inferiority vs the
  current production version. The result is written to the version's tags
  every time, pass or fail, so the registry is an audit trail.
- ROLLBACK moves "production" back to "previous-production". Nothing is
  deleted or retrained; it is a pointer change, so it takes seconds.
"""

from __future__ import annotations

import argparse
import json
import operator
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from veltrix.tracking import tracking_uri

PRODUCTION = "production"
PREVIOUS = "previous-production"
NOTHING_NEW = 3  # exit code of `gate --new-only`; 1 = rejected, 2 = bad arguments
OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}


@dataclass
class GateResult:
    passed: bool
    checks: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        return json.dumps({"passed": self.passed, "checks": self.checks}, default=str)


def evaluate_gate(
    rules: dict,
    candidate_metrics: dict[str, float],
    candidate_tags: dict[str, str],
    production_metrics: dict[str, float] | None,
    production_tags: dict[str, str] | None,
) -> GateResult:
    """Pure function: no MLflow calls, so it is easy to test exhaustively."""
    checks: list[dict] = []

    for r in rules.get("absolute", []):
        value = candidate_metrics.get(r["metric"])
        ok = value is not None and OPS[r["op"]](value, r["value"])
        checks.append(
            {"check": f"{r['metric']} {r['op']} {r['value']}", "value": value, "passed": ok}
        )

    if production_metrics is None:
        checks.append({"check": "no production version: relative checks skipped", "passed": True})
    else:
        same_data = candidate_tags.get("dataset_fingerprint") == (production_tags or {}).get(
            "dataset_fingerprint"
        )
        checks.append(
            {
                "check": "same evaluation data as production (dataset_fingerprint)",
                "value": [
                    candidate_tags.get("dataset_fingerprint"),
                    (production_tags or {}).get("dataset_fingerprint"),
                ],
                "passed": same_data,
            }
        )
        if same_data:
            for r in rules.get("relative", []):
                cand = candidate_metrics.get(r["metric"])
                prod = production_metrics.get(r["metric"])
                if cand is None or prod is None:
                    ok = False
                elif r["better"] == "lower":
                    ok = cand <= prod * (1 + r["max_regression"])
                else:
                    ok = cand >= prod * (1 - r["max_regression"])
                checks.append(
                    {
                        "check": f"{r['metric']} not worse than production by more than "
                        f"{r['max_regression']:.0%} ({r['better']} is better)",
                        "value": [cand, prod],
                        "passed": ok,
                    }
                )

    return GateResult(passed=all(c["passed"] for c in checks), checks=checks)


# --- MLflow side --------------------------------------------------------------------


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(tracking_uri())
    return MlflowClient()


def _alias_version(client: MlflowClient, model: str, alias: str):
    try:
        return client.get_model_version_by_alias(model, alias)
    except MlflowException:
        return None


def _run_data(client: MlflowClient, version) -> tuple[dict, dict]:
    run = client.get_run(version.run_id)
    return dict(run.data.metrics), dict(run.data.tags)


def has_new_version(model: str) -> bool:
    """True if the newest version was never judged by the gate.

    For the scheduler. A judged version stays judged: a rejected one would fail
    again every week, and one that was rolled back must not return by itself.
    """
    client = _client()
    versions = client.search_model_versions(f"name='{model}'")
    if not versions:
        return False
    newest = max(int(v.version) for v in versions)
    prod = _alias_version(client, model, PRODUCTION)
    if prod is not None and int(prod.version) == newest:
        return False  # already production, by the gate or by hand: nothing to decide
    return "gate_passed" not in client.get_model_version(model, str(newest)).tags


def gate(model: str, version: str | None, promote: bool, rules_path: Path) -> GateResult:
    client = _client()
    all_rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    if model not in all_rules:
        raise SystemExit(f"No quality gate defined for {model!r} in {rules_path}")
    if version is None:
        versions = client.search_model_versions(f"name='{model}'")
        version = str(max(int(v.version) for v in versions))
    cand = client.get_model_version(model, version)
    prod = _alias_version(client, model, PRODUCTION)
    if prod is not None and str(prod.version) == str(cand.version):
        raise SystemExit(f"{model} v{version} is already production")

    c_metrics, c_tags = _run_data(client, cand)
    p_metrics, p_tags = _run_data(client, prod) if prod else (None, None)
    result = evaluate_gate(all_rules[model], c_metrics, c_tags, p_metrics, p_tags)

    # Aliases first, the "judged" mark last. If a call fails in between, the
    # version is still unjudged and `--new-only` tries again next time. The other
    # order could leave a version marked as passed that never became production.
    if promote and result.passed:
        if prod is not None:
            client.set_registered_model_alias(model, PREVIOUS, prod.version)
        client.set_registered_model_alias(model, PRODUCTION, version)

    # Audit trail on the version, pass or fail.
    client.set_model_version_tag(model, version, "gate_result", result.summary()[:4900])
    client.set_model_version_tag(
        model, version, "gate_evaluated_at", datetime.now(UTC).isoformat(timespec="seconds")
    )
    client.set_model_version_tag(model, version, "gate_passed", str(result.passed).lower())
    return result


def rollback(model: str) -> tuple[str, str]:
    """Swap production and previous-production. Returns (new production, demoted)."""
    client = _client()
    prod = _alias_version(client, model, PRODUCTION)
    prev = _alias_version(client, model, PREVIOUS)
    if prev is None:
        raise SystemExit(f"{model}: no {PREVIOUS!r} version to roll back to")
    client.set_registered_model_alias(model, PRODUCTION, prev.version)
    if prod is not None:
        client.set_registered_model_alias(model, PREVIOUS, prod.version)
        client.set_model_version_tag(
            model, prod.version, "rolled_back_at", datetime.now(UTC).isoformat(timespec="seconds")
        )
    return str(prev.version), str(prod.version) if prod else "-"


def status(model: str) -> list[dict]:
    client = _client()
    rows = []
    for v in sorted(client.search_model_versions(f"name='{model}'"), key=lambda v: int(v.version)):
        mv = client.get_model_version(model, v.version)
        rows.append(
            {
                "version": str(mv.version),  # MLflow returns int or str by call
                "aliases": ",".join(mv.aliases) or "-",
                "gate_passed": mv.tags.get("gate_passed", "not evaluated"),
                "run_id": mv.run_id[:8],
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VELTRIX model registry operations.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "gate", "rollback"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        if name == "gate":
            p.add_argument("--version", default=None, help="Default: newest version.")
            p.add_argument(
                "--promote",
                action="store_true",
                help="Set the production alias if the gate passes.",
            )
            p.add_argument("--rules", default="configs/quality_gates.yaml")
            p.add_argument(
                "--new-only",
                action="store_true",
                help=f"Exit with {NOTHING_NEW} if the newest version was already judged.",
            )
    a = ap.parse_args(argv)

    if a.cmd == "status":
        for r in status(a.model):
            print(
                f"v{r['version']:>3}  aliases={r['aliases']:<32} gate={r['gate_passed']:<14} "
                f"run={r['run_id']}"
            )
        return 0
    if a.cmd == "rollback":
        new, old = rollback(a.model)
        print(f"{a.model}: production is now v{new} (was v{old})")
        return 0

    if a.new_only and not has_new_version(a.model):
        print(f"{a.model}: no new version to judge")
        return NOTHING_NEW
    result = gate(a.model, a.version, a.promote, Path(a.rules))
    for c in result.checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}   value={c.get('value')}")
    verdict = "PASSED" if result.passed else "FAILED"
    action = " -> promoted to production" if (a.promote and result.passed) else ""
    print(f"{a.model}: gate {verdict}{action}")
    return 0 if result.passed else 1  # non-zero exit: a CI pipeline will stop here


if __name__ == "__main__":
    sys.exit(main())
