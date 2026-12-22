"""The kit of a new life in the parity guard (see `test_parity_guard.py` and `parity_cases_life.py`)."""

from __future__ import annotations

import pytest

from tests.sim import parity_cases_life
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_life.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_the_case_sees_a_level_that_does_not_give_the_kit_again(level: str) -> None:
    again = parity_cases_life.new_life(level)
    missed = parity_cases_life.next_life(parity_cases_life._batch(level), noticed=False)
    # Rounds and explosives: what the bot used up stays used up.
    assert (again[:5] > missed[:5]).all()
