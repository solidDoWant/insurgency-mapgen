"""The parity guard for level 2 over a learned level 1: every situation the guard plays in level 2's world, played again
with a level 1 that decides through its own observation and action. The decisions are scripted (the bot carries out its
order), so only the rules of the world can differ (see `test_parity_guard.py`). This file plays the rules of that file,
and `test_parity_learned_others.py` those of the guard's other files."""

from __future__ import annotations

import sys
from collections.abc import Iterator

import pytest

from tests.sim import parity_world as world
from tests.sim import test_parity_guard as guard

ALL_RULES = tuple(rule for rule in guard.RULES if rule not in guard.NO_LEVEL_2 and rule != "side_walk_distance")
RULES = tuple(rule for rule in ALL_RULES if rule in guard.RULES_HERE)


def _forget_worlds() -> None:
    """Empty every cache of the parity modules: their keys do not say which level 1 a world of level 2 plays over."""
    for name, module in list(sys.modules.items()):
        if name.startswith("tests.sim.") and "parity" in name:
            for value in vars(module).values():
                if hasattr(value, "cache_clear"):
                    value.cache_clear()


@pytest.fixture(autouse=True, scope="module")
def _learned_level_1() -> Iterator[None]:
    """The rules of this file share their worlds, and share none with the guard's own over a scripted level 1."""
    _forget_worlds()
    with world.learned_level_1():
        yield
    _forget_worlds()


@pytest.mark.parametrize("rule", RULES)
def test_level_2_over_a_learned_level_1_plays_the_rule_as_level_0_does(rule: str) -> None:
    guard.check(rule, "level2")
