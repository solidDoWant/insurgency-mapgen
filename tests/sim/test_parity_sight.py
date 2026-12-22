"""The sight and health reading rules of the parity guard (see `test_parity_guard.py`)."""

from __future__ import annotations

import pytest

from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(guard.SIGHT_RULES))
def test_a_level_plays_the_rule_as_level_0_does(rule: str, level: str) -> None:
    guard.check(rule, level)


@pytest.mark.parametrize("kind", ["smoke", "fire", "fog", "darkness"])
@pytest.mark.parametrize("level", ["level0", "level1", "level2"])
def test_smoke_fire_fog_and_darkness_hide_the_far_pair_and_let_the_open_pair_through(kind: str, level: str) -> None:
    """The open pair is seen (bit 0) and the pair past the obscurant is not (bit 1), at every level."""
    assert guard.obscured(kind, level) == 1.0
