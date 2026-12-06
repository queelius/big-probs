"""L0 invariants for EXP-030: markup-stripped SFT, subtotal detection, and exact token/digit-matched twins."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp030_untruncated_twostage_and_exact_twins import (
    build_exact_token_digit_matched_twins,
    compute_binary_auc,
    count_digits,
    note_contains_subtotal,
    strip_gsm8k_calculator_markup,
)


@dataclass
class _MockGSM:
    question: str
    prompt: str
    answer_str: str = "42"


class _WhitespaceTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


def test_strip_gsm8k_calculator_markup() -> None:
    raw = "Maya has 9*8=<<9*8=72>>72 notebooks.\nShe gives 27 away: 72-27=<<72-27=45>>45.\n#### 45"
    clean = strip_gsm8k_calculator_markup(raw)
    assert "<<" not in clean and ">>" not in clean and "####" not in clean
    assert "9*8=72 notebooks." in clean
    assert "72-27=45." in clean


def test_note_contains_subtotal_word_boundaries() -> None:
    assert note_contains_subtotal("The subtotal is 63 notebooks.", 63)
    assert note_contains_subtotal("Total = 1,200 units.", 1200)
    assert not note_contains_subtotal("Total = 163 notebooks.", 63)
    assert not note_contains_subtotal("Total = 11,200 units.", 1200)


def test_exact_token_digit_matched_twins_zero_digit_delta_and_blind_surface() -> None:
    q1 = (
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
        "How many clips did Natalia sell altogether in April and May?"
    )
    q2 = (
        "Weng earns 12 dollars an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. "
        "How much did she earn after adding a 15 dollar bonus and paying 3 dollars for bus fare?"
    )
    items = [
        _MockGSM(q1, f"Question: {q1}\nAnswer: The final numeric answer is"),
        _MockGSM(q2, f"Question: {q2}\nAnswer: The final numeric answer is"),
    ]
    tok = _WhitespaceTok()
    twins, stats = build_exact_token_digit_matched_twins(items, tok, seed=42)
    assert len(twins) == len(items)
    assert stats["max_abs_digit_delta"] == 0.0
    assert stats["max_abs_tok_delta"] <= 1.0
    for it, (tp, _) in zip(items, twins):
        assert count_digits(tp) == count_digits(it.prompt)
        assert "1, 2, 3, 4" not in tp
    assert compute_binary_auc(np.array([1.0, 2.0, 1.0, 2.0]), np.array([1, 1, 0, 0])) == 0.5
