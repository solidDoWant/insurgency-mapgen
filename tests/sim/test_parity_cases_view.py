"""The view rules of the parity guard (see `test_parity_guard.py` and `parity_cases_view.py`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim import explosive_use, jaxbatch, level2env
from mapgen.sim.explosive_use import DUST_ROWS
from mapgen.sim.jaxmotor import CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.settings import DEFAULT_KNOBS
from tests.sim import parity_cases_view
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(parity_cases_view.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_both_levels_see_a_crouched_enemy_as_soon_and_a_high_one_later() -> None:
    """A bot that turns to a place on its own floor looks level, so it sees a crouched enemy there as soon as a standing
    one. The cone counts height: an enemy whose eye is far above the bot is seen later."""

    def turns(enemy_eye: float) -> list[np.ndarray[Any, Any]]:
        return [parity_cases_view.scripted_turn(level, enemy_eye=enemy_eye) for level in ("level1", "level2")]

    crouched = turns(CROUCH_EYE_HEIGHT)
    np.testing.assert_array_equal(crouched[0], crouched[1])
    # The same ticks as for a standing enemy.
    np.testing.assert_array_equal(crouched[0], [7.0, -1.0, 6.0, -1.0, 5.0])
    # How much later is each level's own: its aim error, which it draws by itself, tilts the view. An enemy that the bot
    # lost, and one that fires.
    for high, low in zip(turns(STAND_EYE_HEIGHT + 2 * parity_cases_view.NEAR), crouched, strict=True):
        assert high[0] > low[0]
        assert high[2] > low[2]


def test_the_turning_case_catches_a_level_whose_bots_do_not_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = parity_cases_view.scripted_turn("level2")
    # Every reason to turn plays in the scene, and a silent enemy and a shot in a fight turn nobody.
    assert (np.asarray(whole) > 0).tolist() == [True, False, True, False, True]
    monkeypatch.setattr(jaxbatch.JaxBatch, "_turns", lambda *_: {})
    # The compiled steps of the batches before play the rule.
    monkeypatch.setattr(jaxbatch, "_steps", type(jaxbatch._steps)())
    assert not np.array_equal(parity_cases_view.scripted_turn("level2"), whole)


def test_the_dust_case_catches_a_level_that_plays_no_dust(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = parity_cases_view.through_dust("level2")
    monkeypatch.setattr(explosive_use, "DUST_ROWS", tuple(row._replace(radius=0.0, end=0.0) for row in DUST_ROWS))
    assert parity_cases_view.through_dust("level2") != whole


def test_the_cone_case_catches_a_level_with_another_cone(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = parity_cases_view.view_cone("level2")
    monkeypatch.setattr(jaxbatch, "ATTACK_CONE", jaxbatch.ATTACK_CONE + 10.0)
    assert parity_cases_view.view_cone("level2") != whole


def test_the_skill_case_catches_a_level_whose_bots_all_turn_alike(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = parity_cases_view.bot_skill("level2")
    # The best bot sees the enemy it lost sooner than the worst one.
    assert 0.0 < whole[1, 0] < whole[0, 0]
    monkeypatch.setattr(level2env, "knobs_at", lambda _skill: DEFAULT_KNOBS)
    assert not np.array_equal(parity_cases_view.bot_skill("level2"), whole)
