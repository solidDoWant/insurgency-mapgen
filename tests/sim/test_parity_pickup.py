"""The pickup rules of the parity guard (see `test_parity_guard.py`)."""

from __future__ import annotations

import pytest

from tests.sim import parity_world as world
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(guard.PICKUP_RULES))
def test_a_level_plays_the_rule_as_level_0_does(rule: str, level: str) -> None:
    guard.check(rule, level)


@pytest.mark.parametrize("level", ["level0", "level1", "level2"])
def test_an_ordered_item_in_the_open_is_taken_and_one_behind_a_wall_is_not(level: str) -> None:
    """The open item is bit 0 and the one behind the wall bit 1."""
    assert world.ordered_pickups(level) == 1.0
