"""A bot sees an enemy only inside its view cone: 90 degrees while its gun fires, and 150 degrees at rest."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.sight import ATTACK_CONE, IDLE_CONE, in_cone
from tests.sim.test_level1env import _goto
from tests.sim.test_perception_reads import VALUE
from tests.sim.test_real_view import AREA, ENEMY, LEARNER, _env


@pytest.mark.parametrize(
    ("yaw", "attacks", "seen"),
    [
        (0.0, True, True),
        (180.0, True, False),
        (180.0, False, False),
        # Between the half of the narrow cone and the half of the wide one.
        (60.0, True, False),
        (60.0, False, True),
        (-60.0, False, True),
    ],
)
def test_a_bot_sees_the_enemy_that_its_level_0_turned_it_to(yaw: float, attacks: bool, seen: bool) -> None:
    """The line to the enemy (along x) is clear in each case."""
    env = _env(yaw)
    env.batch.state["fired_at"] = np.full_like(np.asarray(env.batch.state["fired_at"]), ENEMY if attacks else -1)
    # The first tick of the step looks with the cone of the last tick's shots.
    _, sight, _ = env.batch._jit_sense(env.batch.state, env.batch.tick + 1)
    assert bool(np.asarray(sight)[0, LEARNER, ENEMY]) is seen


@pytest.mark.parametrize("name", ["aim_punch", "screen_punch"])
@pytest.mark.parametrize(("punch", "seen"), [(40.0, True), (50.0, False)])
def test_the_aim_punch_moves_the_cone_of_a_bot_that_fires(name: str, punch: float, seen: bool) -> None:
    """The enemy is level with the view, and the narrow cone reaches 45 degrees to each side."""
    env = _env(0.0)
    state = env.batch.state
    state["fired_at"] = np.full_like(np.asarray(state["fired_at"]), ENEMY)
    lifted = np.zeros_like(np.asarray(state[name]))
    lifted[:, LEARNER] = punch
    state[name] = lifted
    _, sight, _ = env.batch._jit_sense(state, env.batch.tick + 1)
    assert bool(np.asarray(sight)[0, LEARNER, ENEMY]) is seen


def test_a_bot_that_sees_an_enemy_remembers_the_tick() -> None:
    env = _env(0.0)
    env.step(_goto(env, int(env.batch.sim_map.areas[AREA].id)))
    assert int(np.asarray(env.batch.state["enemy_tick"])[0, LEARNER]) == int(env.batch.tick)
    # Its gun has not fired, so it still looks with the wide cone.
    assert float(np.asarray(env.batch.state["view_cone"])[0, LEARNER]) == IDLE_CONE


def test_the_cone_ends_at_half_its_angle_off_the_view_in_every_direction() -> None:
    def seen(pitch: float) -> list[bool]:
        """The bot looks along x with this pitch at eyes to its sides, then at eyes above and below it."""
        side = np.radians([44.0, -44.0, 46.0, -46.0])
        level = np.stack([np.cos(side), np.sin(side), np.zeros(4)], axis=-1)
        upright = np.stack([np.cos(side), np.zeros(4), np.sin(side)], axis=-1)
        eyes = jnp.asarray(np.concatenate([np.zeros((1, 3)), 100 * level, 100 * upright]), jnp.float32)
        look = jnp.tile(jnp.asarray([[0.0, pitch]]), (len(eyes), 1))
        return np.asarray(in_cone(look, jnp.full(len(eyes), ATTACK_CONE), eyes))[0, 1:].tolist()

    inside, outside = [True, True], [False, False]
    assert seen(0.0) == inside + outside + inside + outside
    # A bot that looks 10 degrees down sees the eye 46 degrees below it and not the one 44 degrees above it.
    assert seen(-10.0)[4:] == [False, True, False, True]
    # A bot without a view looks to all sides.
    eyes = jnp.asarray([[0.0, 0.0, 0.0], [-100.0, 0.0, 500.0]], jnp.float32)
    assert bool(in_cone(jnp.full((2, 2), jnp.nan), jnp.full(2, ATTACK_CONE), eyes).all())


def test_the_cones_are_the_ones_read_from_the_game() -> None:
    assert (VALUE["bot_vis_fov_attack_base"], VALUE["bot_vis_fov_idle_base"]) == (ATTACK_CONE, IDLE_CONE)
