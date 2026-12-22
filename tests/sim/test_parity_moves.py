"""The movement rules of the parity guard: walks, stairs, drops and ladders (see `test_parity_guard.py`)."""

from __future__ import annotations

import pytest

from tests.sim import test_parity_guard as guard

# The rules of how a bot moves, which level 1's scripted team and level 2's scripted defenders obey too. A bot of
# theirs has no view of its own to hold at a right angle to its walk.
BOT_RULES = tuple(rule for rule in guard.MOVE_RULES if rule != "side_walk_distance")


@pytest.mark.parametrize(("rule", "level"), guard.cases(guard.MOVE_RULES))
def test_a_level_plays_the_rule_as_level_0_does(rule: str, level: str) -> None:
    guard.check(rule, level)


@pytest.mark.parametrize("rule", BOT_RULES)
def test_level_1s_scripted_team_moves_as_level_0_does(rule: str) -> None:
    guard.check(rule, "level1_opponent")


@pytest.mark.parametrize("rule", BOT_RULES)
def test_level_2s_defender_moves_as_level_0_does(rule: str) -> None:
    guard.check(rule, "level2_defender")
