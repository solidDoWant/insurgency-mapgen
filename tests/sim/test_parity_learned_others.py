"""The other half of `test_parity_learned.py`: the rules that the guard's other files play, over a learned level 1. Two
files, because each compiles a world for almost every rule and a push run plays them side by side."""

from __future__ import annotations

import pytest

from tests.sim import test_parity_guard as guard
from tests.sim import test_parity_learned as learned

RULES = tuple(rule for rule in learned.ALL_RULES if rule not in learned.RULES)
_learned_level_1 = learned._learned_level_1


def test_every_rule_is_played_over_a_learned_level_1_by_one_file() -> None:
    assert RULES
    assert learned.RULES
    assert sorted([*learned.RULES, *RULES]) == sorted(learned.ALL_RULES)


@pytest.mark.parametrize("rule", RULES)
def test_level_2_over_a_learned_level_1_plays_the_rule_as_level_0_does(rule: str) -> None:
    guard.check(rule, "level2")
