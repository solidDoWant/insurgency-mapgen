"""The rules of the parity guard that one bot plays while it stands still: fire, magazines, reloads, recoil, lean and
look (see `parity_puppets.py` for the bots and `test_parity_guard.py` for the rules)."""

from __future__ import annotations

import pytest

from tests.sim import parity_puppets as puppets
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(guard.PUPPET_RULES))
def test_a_level_plays_the_rule_as_level_0_does(rule: str, level: str) -> None:
    guard.check(rule, level)


PITCH_LIMIT = 89.0


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_a_long_look_up_stops_at_the_pitch_limit(level: str) -> None:
    """Level 2 has no view of its own to ask for, so no case."""
    played = puppets.level0() if level == "level0" else puppets.level1()
    assert played.of("looking_up").pitch[-1] == pytest.approx(PITCH_LIMIT, abs=0.01)


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_the_aim_punch_of_a_held_trigger_turns_no_round_of_a_learner(level: str) -> None:
    played = puppets.level0() if level == "level0" else puppets.level1()
    for name in puppets.SPRAYS:
        bot = played.of(name)
        assert bot.recoil.max() > 0.0  # the rounds did kick
        assert not bot.punch.any()
