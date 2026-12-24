"""An enemy that a bot loses from view for a moment is no new target when it comes back: its reaction time goes on."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxmotor
from mapgen.sim.intent import Intent
from mapgen.sim.jaxmotor import motor_state, motor_step
from mapgen.sim.kinematics import Motor, Pose
from mapgen.sim.limits import KNOWN_SECONDS
from mapgen.sim.settings import Level0Knobs

DT = 0.1
KNOBS = Level0Knobs(reaction_time=0.3, aim_spread=0.0, tracking_lag=0.0, turn_rate=1e5)
ENEMY, OTHER = 1, 2
# The first view is along x. Both are within the turn of one tick (58 degrees for a standing player) from there and from
# each other.
ENEMY_YAW, OTHER_YAW = 40.0, -10.0
PLACES = np.asarray(
    [[0.0, 0.0, 0.0], *([300 * np.cos(yaw), 300 * np.sin(yaw), 0.0] for yaw in np.radians([ENEMY_YAW, OTHER_YAW]))],
    np.float32,
)
# For each tick: at whom the bot aims (-1 nobody), and whether the enemy lives.
Script = list[tuple[int, bool]]

_step = jax.jit(motor_step, static_argnames="dt")


def _host(script: Script, start: float) -> list[float]:
    motor, yaws = Motor(Pose((0.0, 0.0, 0.0), 0.0, 0.0), np.random.default_rng(3), KNOBS), []
    for k, (aim, lives) in enumerate(script):
        agents = {a: tuple(PLACES[a].tolist()) for a in (ENEMY, OTHER) if lives or a != ENEMY}
        intent = Intent(aim_at=None if aim < 0 else aim)
        yaws.append(float(motor.step(intent, start + k * DT, DT, agents, {}).yaw))  # type: ignore[arg-type]
    return yaws


def _device(script: Script, start: float) -> list[float]:
    state, yaws = motor_state(PLACES[0], knobs=KNOBS), []
    idle: Any = jax.tree_util.tree_map(lambda x: x[0], jaxmotor.idle_intents(1))
    for k, (aim, lives) in enumerate(script):
        present, now = np.asarray([True, lives, True]), jnp.float32(start + k * DT)
        intent = idle._replace(aim_at=jnp.int32(aim))
        state = _step(state, intent, now, DT, PLACES, present, jnp.zeros(3), False, jax.random.key(k))
        yaws.append(float(state.yaw))
    return yaws


MOTORS = pytest.mark.parametrize("play", [_host, _device])
Play = Callable[[Script, float], list[float]]


@MOTORS
def test_a_bot_turns_to_an_enemy_that_it_sees_every_other_tick(play: Play) -> None:
    yaws = play([(ENEMY if k % 2 == 0 else -1, True) for k in range(8)], 5.0)
    # Its reaction time runs from the first sight on.
    assert yaws[:3] == [0.0] * 3
    assert yaws[4] == pytest.approx(ENEMY_YAW, abs=0.5)


@MOTORS
def test_another_enemy_is_a_new_target(play: Play) -> None:
    yaws = play([(ENEMY, True)] * 5 + [(-1, True)] + [(OTHER, True)] * 4, 5.0)
    assert yaws[4:8] == pytest.approx([ENEMY_YAW] * 4, abs=0.5)
    assert yaws[9] == pytest.approx(OTHER_YAW, abs=0.5)


@MOTORS
def test_an_enemy_that_died_is_a_new_target_in_its_next_life(play: Play) -> None:
    yaws = play([(ENEMY, True), (-1, False), (ENEMY, True), (ENEMY, True), (ENEMY, True), (ENEMY, True)], 5.0)
    assert yaws[4] == 0.0
    assert yaws[5] == pytest.approx(ENEMY_YAW, abs=0.5)


@MOTORS
def test_a_bot_forgets_an_enemy_after_the_time_of_the_game(play: Play) -> None:
    def turns_at_once(seconds: float) -> bool:
        gap = round(seconds / DT)
        script = [(ENEMY, True)] + [(-1, True)] * (gap - 1) + [(ENEMY, True)]
        return abs(play(script, 0.0)[-1] - ENEMY_YAW) < 0.5

    assert turns_at_once(KNOWN_SECONDS - 1.0)
    assert not turns_at_once(KNOWN_SECONDS + 1.0)
