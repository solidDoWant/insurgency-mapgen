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


def test_a_bot_that_sees_an_enemy_remembers_the_tick() -> None:
    env = _env(0.0)
    env.step(_goto(env, int(env.batch.sim_map.areas[AREA].id)))
    assert int(np.asarray(env.batch.state["enemy_tick"])[0, LEARNER]) == int(env.batch.tick)
    # Its gun has not fired, so it still looks with the wide cone.
    assert float(np.asarray(env.batch.state["view_cone"])[0, LEARNER]) == IDLE_CONE


def test_the_cone_ends_at_half_its_angle_on_each_side_and_height_does_not_count() -> None:
    angles = np.radians([44.0, -44.0, 46.0, -46.0])
    around = np.stack([100 * np.cos(angles), 100 * np.sin(angles), [0.0, 500.0, 0.0, 0.0]], axis=-1)
    eyes = jnp.asarray(np.concatenate([np.zeros((1, 3)), around]), jnp.float32)
    count = len(eyes)
    look, cone = jnp.zeros(count), jnp.full(count, ATTACK_CONE)
    assert np.asarray(in_cone(look, cone, eyes))[0, 1:].tolist() == [True, True, False, False]
    # A bot without a view looks to all sides.
    assert bool(in_cone(jnp.full(count, jnp.nan), cone, eyes).all())


def test_the_cones_are_the_ones_read_from_the_game() -> None:
    assert (VALUE["bot_vis_fov_attack_base"], VALUE["bot_vis_fov_idle_base"]) == (ATTACK_CONE, IDLE_CONE)
