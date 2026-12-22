"""When a round lands in a step. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from tests.sim import test_rounds_after_the_move as level0
from tests.sim import test_trigger_and_hits as levels


def round_after_the_move(level: str) -> np.ndarray[Any, Any]:
    """The share of the rounds that hit a bot which steps out of cover and back into it: of those that leave in a step
    with an open line at the places after the move, and of those that leave in one with a shut line."""
    hit, shot, free = [], [], []
    for out in (True, False):
        if level == "level0":
            step = tuple(part[1:].ravel() for part in level0.peek(out))
        else:
            with pytest.MonkeyPatch.context() as patch:
                step = levels.peek(level, out, patch)
        for kept, part in zip((hit, shot, free), step, strict=True):
            kept.append(part)
    hits, shots, open_line = (np.concatenate(part) for part in (hit, shot, free))
    return np.array([hits[shots & open_line].mean(), hits[shots & ~open_line].mean()])


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "round_after_the_move": (round_after_the_move, 0.0),
}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = {}
