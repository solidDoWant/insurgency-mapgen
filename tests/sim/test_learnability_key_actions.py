"""The key action of each skill's learnability probe points where the order of the episode says."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import learnability, level0env, level0io, level0skills
from mapgen.sim.level0env import LEARNER, TARGET, Level0Config
from mapgen.sim.trainer import features


@pytest.mark.parametrize("name", sorted(learnability.KEY_ACTIONS))
def test_the_key_action_is_the_way_to_the_ordered_point(name: str) -> None:
    skill = level0skills.SKILLS[name]
    env = skill.environment(Level0Config(batch=16, map_seeds=2, falling=True))
    state, obs = level0skills.draw(skill, jax.random.key(0), env, level0env.map_tables(env))
    order, at = state.order, np.asarray(state.motors.position)
    ordered = np.asarray(order.move_point if name in learnability.BY_EPISODE else order.aim_point)
    point = at[:, TARGET] if name in {"static-fire", "track"} else ordered
    way = (point - at[:, LEARNER])[:, :2]
    action = np.zeros((len(way), level0io.GAUSSIAN), np.float32)
    if name in learnability.BY_EPISODE:
        action[:, :2] = way
        counts = np.linalg.norm(way, axis=1) > 1.0
    else:
        turn = np.degrees(np.arctan2(way[:, 1], way[:, 0])) - np.asarray(obs.yaw)
        action[:, level0io.MOVE] = (turn + 180.0) % 360.0 - 180.0
        # A turn that is mostly up or down says little about the yaw.
        counts = np.abs(action[:, level0io.MOVE]) > 20.0
    toward = learnability.KEY_ACTIONS[name](features(obs, senses=True), jnp.asarray(action), jnp.zeros_like(action))
    away = learnability.KEY_ACTIONS[name](features(obs, senses=True), -jnp.asarray(action), jnp.zeros_like(action))
    assert counts.sum() >= 4
    assert (
        np.asarray(toward)[counts].min() > 0.9
        if name in learnability.BY_EPISODE
        else np.asarray(toward)[counts].min() > 0
    )
    assert np.asarray(away)[counts].max() < 0.0


def test_a_new_network_that_walks_the_right_way_is_seen_to() -> None:
    # The recorded input is longer than the actor's, which once moved the columns that this measurement reads.
    skill = level0skills.SKILLS["walk"]
    result = learnability.probe(skill, iterations=0, seeds=1, blind_seeds=1, exam_episodes=8)
    assert result.correlation > learnability.SIGMAS / np.sqrt(result.samples), learnability.report(result)
