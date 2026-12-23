"""The parity guard's rules of gaits (sprint, slide, crawl, lie down, reload on the way, walk after a leg hit) and of
the rounds of one shot (`test_parity_guard.py`)."""

from __future__ import annotations

import pytest

from tests.sim import test_parity_guard as guard

RULES = (*guard.GAIT_RULES, *guard.WALK_RULES, *guard.ROUND_RULES)


@pytest.mark.parametrize(("rule", "level"), guard.cases(RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)
