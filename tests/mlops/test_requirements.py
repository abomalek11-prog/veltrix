"""The two lock files must agree, or CI would test other versions than the image runs."""

import re
from pathlib import Path

REQ = Path(__file__).resolve().parents[2] / "requirements"


def _pins(name: str) -> dict[str, str]:
    text = (REQ / name).read_text(encoding="utf-8")
    return dict(re.findall(r"^([A-Za-z0-9._-]+)==([^\s\\]+)", text, flags=re.MULTILINE))


def test_serving_lock_matches_ci_lock():
    serving, ci = _pins("serving.txt"), _pins("ci.txt")
    assert "scikit-learn" in serving
    different = {n: (v, ci.get(n)) for n, v in serving.items() if ci.get(n) != v}
    assert not different, different
