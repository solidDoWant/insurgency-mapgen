"""The parity guard for level 2 over a learned level 1: every situation the guard plays in level 2's world, played again
with a level 1 that decides through its own observation and action. The decisions are scripted (the bot carries out its
order), so only the rules of the world can differ (see `test_parity_guard.py`). This file plays the rules of that file,
`test_parity_learned_moves.py` and `test_parity_learned_others.py` those of its other tables, and
`test_parity_learned_cases.py` and `test_parity_learned_cases2.py` those of the `parity_cases_*` modules. Almost every
rule compiles a world of its own, so one file would not fit in a stage."""

from __future__ import annotations

import sys
from collections.abc import Iterator

import pytest

from tests.sim import parity_world as world
from tests.sim import test_parity_guard as guard

ALL_RULES = tuple(rule for rule in guard.RULES if rule not in guard.NO_LEVEL_2 and rule != "side_walk_distance")
RULES = tuple(rule for rule in ALL_RULES if rule in guard.RULES_HERE)
_HALF = len(guard.CASE_MODULES) // 2
CASES, CASES2 = (
    tuple(rule for rule in ALL_RULES if any(rule in module.RULES for module in modules))
    for modules in (guard.CASE_MODULES[:_HALF], guard.CASE_MODULES[_HALF:])
)
_MOVES = {*guard.MOVE_RULES, *guard.MAP_RULES, *guard.PICKUP_RULES}
MOVES = tuple(rule for rule in ALL_RULES if rule in _MOVES)
OTHERS = tuple(rule for rule in ALL_RULES if rule not in {*RULES, *MOVES, *CASES, *CASES2})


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


def test_every_rule_is_played_over_a_learned_level_1_by_one_file() -> None:
    parts = (RULES, MOVES, OTHERS, CASES, CASES2)
    assert all(parts)
    assert sorted(rule for part in parts for rule in part) == sorted(ALL_RULES)


@pytest.mark.parametrize("rule", RULES)
def test_level_2_over_a_learned_level_1_plays_the_rule_as_level_0_does(rule: str) -> None:
    guard.check(rule, "level2")
