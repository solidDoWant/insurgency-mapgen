"""The cases of `parity_cases_world.py`, played at each level (see `test_parity_guard.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.sim import parity_cases_world
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_world.RULES))
def test_a_level_plays_the_rule_as_level_0_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_the_rules_have_the_outcome_of_the_ledger() -> None:
    """Equal levels could be wrong together: a kill has one owner, and a teammate loses a quarter."""
    assert parity_cases_world.kill_credit("level1")[0] == 1.0
    enemy, mate = parity_cases_world.rounds_at("level1")
    # The game takes whole points of health.
    assert np.abs(mate - 0.25 * enemy).max() <= 1.0
