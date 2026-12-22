"""The rules of grenades, dropped items and the end of a round of the parity guard (see `test_parity_guard.py`)."""

from __future__ import annotations

import pytest

from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(guard.SQUAD_RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)
