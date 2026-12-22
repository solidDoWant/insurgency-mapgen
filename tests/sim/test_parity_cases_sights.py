"""The walk with the sights up in the parity guard (see `test_parity_guard.py` and `parity_cases_sights.py`)."""

from __future__ import annotations

import pytest

from tests.sim import parity_cases_sights
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_sights.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)
