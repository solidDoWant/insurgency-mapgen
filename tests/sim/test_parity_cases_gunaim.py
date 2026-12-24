"""A learner's gun points beside its view (`mapgen.sim.gunaim`) at level 0 and at level 1 alike, and the game's own bots
fire along theirs (see `test_parity_guard.py` and `parity_cases_gunaim.py`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import gunaim, level0reference
from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import idle_intents, motor_state, teacher_view_change
from tests.sim import parity_cases_gunaim as cases
from tests.sim import test_parity_guard as guard


@pytest.mark.parametrize(("rule", "level"), guard.cases(cases.RULES))
def test_a_level_plays_the_rule_as_the_lowest_level_does(rule: str, level: str) -> None:
    guard.check(rule, level)


def test_the_gun_runs_ahead_of_the_view_and_the_round_leaves_along_the_gun() -> None:
    low = cases.level0()
    assert low["read"][8, 0] > 2.0
    assert low["line"][8, 0] - low["view"][8, 0] > 2.0


def test_without_the_switch_the_rounds_leave_along_the_view() -> None:
    low = cases.level0(gun_aim=False)
    assert not low["read"].any()
    # A step's turn is all the view's, where a gun that runs ahead takes a part of it.
    assert low["view"][8, 0] > cases.level0()["view"][8, 0] + 2.0


def test_the_gun_of_a_learner_that_does_nothing_wanders() -> None:
    assert np.abs(cases.level0(moves=False)["read"][-1]).max() > 0.01


def test_the_games_own_bots_play_as_without_the_rule() -> None:
    on, off = cases.level1()[1], cases.level1(gun_aim=False)[1]
    for what, played in on.items():
        assert played.tobytes() == off[what].tobytes(), what


def test_the_kicks_of_a_step_turn_its_later_rounds_by_the_free_aim_too() -> None:
    """A gun of which more rounds than one leave in a step: each leaves by the kicks before it."""
    table = gunaim.table_of("weapon_m4a1")
    kicks = jnp.asarray([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    up = np.asarray(gunaim.rounds(table, gunaim.initial(), kicks, 0.0))[:, 1]
    assert up[0] == 0.0
    assert up[2] == pytest.approx(2.0 * up[1], rel=1e-3)


def test_a_scripted_reference_and_the_teacher_turn_the_gun_to_the_target_and_not_the_view() -> None:
    off, enemy = jnp.asarray([2.0, -1.0]), jnp.asarray([500.0, 0.0, 0.0])
    own: Any = SimpleNamespace(position=jnp.zeros(3), view=jnp.zeros(2), gun_off=off)
    yaw, pitch, _ = level0reference._off_view(own, enemy)
    assert [float(yaw), float(pitch)] == pytest.approx([-2.0, 1.0], abs=1e-4)

    motor = motor_state(np.zeros(3))
    motor = motor._replace(gun=gunaim.initial()._replace(off=off), reaction_time=jnp.float32(0.0))
    intent = jax.tree.map(lambda leaf: leaf[0], idle_intents(1))
    intent = intent._replace(has_aim_point=jnp.bool_(True), aim_point=enemy)
    nowhere = jnp.zeros(3, jnp.float32)
    agents, present = enemy[None], jnp.ones(1, jnp.bool_)
    turn = teacher_view_change(motor, intent, 0.0, TICK, agents, present, nowhere, jnp.bool_(False), jax.random.key(0))
    assert turn[0] < -0.5
    assert turn[1] > 0.2


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_a_learner_that_holds_its_breath_sways_half_as_fast(level: str) -> None:
    played = cases.level0(moves=False, holds=True) if level == "level0" else cases.level1(moves=False, holds=True)[0]
    # The m4a1 with the sights up sways at up to 0.4 degrees a second, held at 0.2.
    step = np.linalg.norm(np.diff(played["view"], axis=0), axis=1) / TICK
    assert step[2 : cases.PRESS] == pytest.approx(np.full(cases.PRESS - 2, 0.4), abs=0.02)
    assert step[cases.PRESS + 2 :] == pytest.approx(np.full(len(step) - cases.PRESS - 2, 0.2), abs=0.02)
