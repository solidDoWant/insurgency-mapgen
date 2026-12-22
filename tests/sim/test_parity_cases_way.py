"""The view of a walking bot in the parity guard (see `test_parity_guard.py` and `parity_cases_way.py`)."""

from __future__ import annotations

import pytest

from tests.sim import parity_cases_way
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_way.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


@pytest.mark.parametrize("level", ["level0", "level1", "level1_opponent", "level2", "level2_defender"])
def test_a_walking_bot_looks_along_its_way_after_a_second(level: str) -> None:
    assert abs(parity_cases_way.walkers_view(level)) < 5.0
