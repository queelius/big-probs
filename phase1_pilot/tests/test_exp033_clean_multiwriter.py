"""L0 invariants for EXP-033 symmetric multi-writer prompt formatting & stage-1 isolation."""

from __future__ import annotations

from pathlib import Path
import sys

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp033_clean_multiwriter_twostage_and_external_math import format_symmetric_reader_prompt


class _DummyTok:
    chat_template = None


def test_symmetric_reader_prompt_modes() -> None:
    tok = _DummyTok()
    p_d16 = format_symmetric_reader_prompt(tok, "What is 2+2?", None, "direct16")
    p_wd16 = format_symmetric_reader_prompt(tok, "What is 2+2?", "2+2=4", "with_note_direct16")
    assert "ONLY the final integer" in p_d16
    assert "ONLY the final integer" in p_wd16
    assert "2+2=4" in p_wd16
    p_s2 = format_symmetric_reader_prompt(tok, "Full Q", "Sub=10", "with_note_stage2")
    assert "Stage-1 subtotal" in p_s2 and "Sub=10" in p_s2
