"""The kit of a new life in the parity guard (see `test_parity_guard.py` and `parity_cases_life.py`)."""

from __future__ import annotations

import pytest

from mapgen.sim.launchers import load_table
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


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_the_case_sees_the_round_of_another_launcher(level: str) -> None:
    held, left, speed, damage, radius = parity_cases_life.launcher_round(level)
    assert (held, left, damage, radius) == (6, 5, 170, 600)
    assert speed == pytest.approx(3000.0, abs=30.0)
    other = parity_cases_life.launcher_round(level, name="weapon_law")
    assert tuple(other[[0, 1, 3, 4]]) == (1, 0, 230, 1000)
    under = parity_cases_life.launcher_round(level, name="weapon_m203_he+underbarrel_m203_he")
    row = load_table()["weapon_m203_he+underbarrel_m203_he"]
    assert tuple(under[3:]) == tuple(row["blast"][k]["value"] for k in ("detonatedamage", "detonatedamageradius"))
