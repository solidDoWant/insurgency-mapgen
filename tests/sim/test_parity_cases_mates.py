"""The fire-control rules of the parity guard (see `test_parity_guard.py` and `parity_cases_mates.py`)."""

from __future__ import annotations

import pytest

from tests.sim import parity_cases_mates
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_mates.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)
