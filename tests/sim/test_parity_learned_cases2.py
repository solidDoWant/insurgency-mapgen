"""The rules of the second half of the `parity_cases_*` modules, played over a learned level 1
(see `test_parity_learned.py`)."""

from __future__ import annotations

import pytest

from tests.sim import test_parity_guard as guard
from tests.sim import test_parity_learned as learned

_learned_level_1 = learned._learned_level_1


@pytest.mark.parametrize("rule", learned.CASES2)
def test_level_2_over_a_learned_level_1_plays_the_rule_as_level_0_does(rule: str) -> None:
    guard.check(rule, "level2")
