"""The spawn and sprinkler rules of the parity guard (see `test_parity_guard.py` and `parity_cases_rounds.py`)."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from mapgen.sim.jaxbatch import JaxCheckpointRules
from mapgen.sim.spawnplaces import PLAYER_WIDTH
from tests.sim import parity_cases_rounds as rounds
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(rounds.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_the_cases_measure_what_the_game_plays() -> None:
    assert guard._reference("respawn_gap") == pytest.approx(PLAYER_WIDTH)
    # The first burn starts the sprinkler, which looks a second later and puts the fire out two seconds after that.
    assert 30 <= guard._reference("sprinkler") < 40


def test_the_spawn_case_fails_when_a_level_puts_a_side_on_one_point(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without the fault the case is green.
    guard.check("respawn_gap", "level2")
    rules = next(h for h in rounds.env_of("level2").batch.hooks if isinstance(h, JaxCheckpointRules))
    monkeypatch.setattr(rules, "_spawn_points", jnp.zeros_like(rules._spawn_points))
    with pytest.raises(AssertionError, match="respawn_gap"):
        guard.check("respawn_gap", "level2")


def test_the_sprinkler_case_fails_when_a_level_has_no_working_sprinkler(monkeypatch: pytest.MonkeyPatch) -> None:
    guard.check("sprinkler", "level2")
    monkeypatch.setitem(rounds.HITS, "level2", (2, 2))
    with pytest.raises(AssertionError, match="sprinkler: level1"):
        guard.check("sprinkler", "level2")
