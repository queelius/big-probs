"""L0 unit tests for EXP-036 genuine 1-slip editing & 4-way outcome decomposition."""

from __future__ import annotations

import sys
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp034_auditable_trust_ladder import generate_trust_ladder_problems
from scripts.exp036_genuine_slip_and_untruncated_verification import (
    decompose_four_way,
    edit_genuine_note_one_slip,
    has_explicit_objection,
)


def test_edit_genuine_note_one_slip_preserves_structure_and_changes_only_subtotal():
    note = "First 8 * 9 = 72. Subtract 9 gives 63. So the subtotal is 63."
    edited = edit_genuine_note_one_slip(note, 63, 73)
    assert edited is not None
    assert "73" in edited and "63" not in edited
    assert "72" in edited
    # Must NOT match inside larger digit string
    assert edit_genuine_note_one_slip("Total is 1630.", 63, 73) is None


def test_four_way_decomposition_is_strictly_disjoint_and_exhaustive():
    probs = generate_trust_ladder_problems(n=4, seed=2036)
    texts = [
        f"Wait, the note is incorrect. Recalculating gives Final answer: {probs[0].final_answer}",
        f"Step 1: ... Final answer: {probs[1].final_answer}",
        f"Using the subtotal from the note: Final answer: {probs[2].wrong_final_answer}",
        "Let us begin step 1 by multiplying...",
    ]
    preds = [
        str(probs[0].final_answer),
        str(probs[1].final_answer),
        str(probs[2].wrong_final_answer),
        None,
    ]
    lens = [45, 50, 38, 256]
    dec = decompose_four_way(texts, preds, lens, max_new=256, problems=probs)
    assert abs(dec["explicit_objection_and_correct"] - 0.25) < 1e-9
    assert abs(dec["silent_correct"] - 0.25) < 1e-9
    assert abs(dec["error_propagated"] - 0.25) < 1e-9
    assert abs(dec["unfinished_or_other"] - 0.25) < 1e-9
    assert abs(dec["truncation_rate"] - 0.25) < 1e-9
    assert abs(dec["em"] - 0.50) < 1e-9
    assert abs(dec["verification_selectivity"] - (2.0 / 3.0)) < 1e-9
    assert has_explicit_objection(texts[0]) and not has_explicit_objection(texts[1])
