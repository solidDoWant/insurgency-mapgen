"""The movement reward ranks an episode that reaches the goal above one that does not."""

from __future__ import annotations

import functools

import jax
import numpy as np
import pytest

from mapgen.sim import level0env, movementexam
from mapgen.sim.curriculum import MOVEMENT_REWARD
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, Policy, scripted_policy
from tests.sim.test_movementexam import _maps, _never_climbs, _stands_still

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

KINDS = ("flat", "slope", "stairs", "ladder", "drop")


def _tracks_the_route_until(seconds: float) -> Policy:
    """Follows the route's point of the moment exactly (no lag), then stands still: it stops short of the goal."""

    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        action = scripted_policy(obs, key)
        return action._replace(move_point=obs.route_point, has_move_point=obs.time < seconds)

    return policy


STOPS_SHORT = tuple(_tracks_the_route_until(s) for s in (3.0, 5.0, 6.0))
HESITATING = (_stands_still, _never_climbs, *STOPS_SHORT)


@functools.cache
def _episodes(policy: object, kind: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per episode on one test map: the return, whether the bot reached the goal and whether it fell."""
    config = Level0Config(
        batch=32, episode_seconds=9.0, falling=True, reward_weights={"path_error": 0.0, **MOVEMENT_REWARD}
    )
    config = movementexam.exam_config(config, (_maps()[kind],), config.batch, holdout=False)
    k_reset, k_policy = jax.random.split(jax.random.key(3))
    state, obs = level0env.reset(k_reset, config)
    total = np.zeros(config.batch)
    reached = np.zeros(config.batch, bool)
    fell = np.zeros(config.batch, bool)
    for key in jax.random.split(k_policy, config.steps):
        result = level0env.step(state, policy(obs, key))  # ty: ignore[not-callable]
        state, obs = result.state, result.observation
        total += np.asarray(result.reward)
        reached |= np.asarray(result.info.reached)
        fell |= np.asarray(result.info.fell)
    return total, reached, fell


@pytest.mark.parametrize("kind", range(len(KINDS)), ids=KINDS)
def test_the_scripted_mover_out_earns_a_bot_that_hesitates(kind: int) -> None:
    scripted = _episodes(scripted_policy, kind)[0].mean()
    assert scripted > _episodes(_stands_still, kind)[0].mean()
    if KINDS[kind] in ("stairs", "ladder", "drop"):  # on the others this bot walks as the scripted mover does
        assert scripted > _episodes(_never_climbs, kind)[0].mean()


@pytest.mark.parametrize("kind", range(len(KINDS)), ids=KINDS)
def test_every_episode_that_reaches_the_goal_without_a_fall_beats_every_one_that_does_not(kind: int) -> None:
    rows = [_episodes(p, kind) for p in (scripted_policy, *HESITATING)]
    total, reached, fell = (np.concatenate([r[i] for r in rows]) for i in range(3))
    assert (reached & ~fell).any()
    assert (~reached).any()
    assert total[reached & ~fell].min() > total[~reached].max()
