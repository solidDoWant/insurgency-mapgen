"""The plant rules of the parity guard (see `test_parity_guard.py` and `parity_cases_foliage.py`)."""

from __future__ import annotations

import pytest

from tests.sim import parity_cases_foliage
from tests.sim import parity_world as world
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_foliage.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


@pytest.mark.parametrize("kind", ["plant", "stock_plant", "stock_view_brush"])
def test_the_line_beside_it_is_open_and_the_line_across_it_is_not(kind: str) -> None:
    assert parity_cases_foliage.LEVELS["level1"](world.yard(), kind) == world._sight_code([True, False])
