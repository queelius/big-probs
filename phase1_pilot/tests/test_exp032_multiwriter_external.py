"""L0 invariants for EXP-032 multi-writer external math (SVAMP + MATH-500)."""

from __future__ import annotations

from pathlib import Path
import sys

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp032_multiwriter_external_math import normalize_int_answer


def test_normalize_int_answer_handles_clean_ints_and_rejects_fractions() -> None:
    assert normalize_int_answer("27") == "27"
    assert normalize_int_answer(" 1,200.00 ") == "1200"
    assert normalize_int_answer("-15") == "-15"
    assert normalize_int_answer("$42") == "42"
    assert normalize_int_answer(r"\frac{1}{2}") is None
    assert normalize_int_answer(r"\left( 3, \frac{\pi}{2} \right)") is None
    assert normalize_int_answer("3.14") is None
