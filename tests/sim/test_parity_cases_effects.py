"""The cases of the parity guard for a grenade in water and one that hits a player (see `test_parity_guard.py`)."""

from __future__ import annotations

import pytest

from tests.sim import parity_cases_effects
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_effects.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)
