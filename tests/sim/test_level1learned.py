"""The learned level-1 policy: the flat input of an observation and the goal picked from the network's scores."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxskills import MOVE_TO, NO_GOAL
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import Observation
from mapgen.sim.level1learned import LearnedLevel1Policy, flat_input
from tests.sim.test_level1_combat import MANY, _env


def _obs() -> Observation:
    env = _env(MANY, area_rows=6)
    env.play(None, seconds=1.0)
    return env.observation()


def test_the_flat_input_has_one_finite_vector_per_learner_and_never_the_area_ids() -> None:
    obs = _obs()
    flat = np.asarray(flat_input(obs))
    assert flat.shape[:2] == (3, 4)
    assert np.isfinite(flat).all()
    again = np.asarray(flat_input(obs._replace(area_ids=obs.area_ids + 1000)))
    assert np.array_equal(flat, again)


def test_a_learner_goes_to_the_area_of_the_row_the_network_scores_highest() -> None:
    obs = _obs()
    flat = flat_input(obs)
    params = AreaNet().init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat)
    policy = LearnedLevel1Policy(params)
    action = policy(obs)
    scores, _ = AreaNet().apply(params, obs.area_features, obs.area_mask, flat)
    best = np.argmax(np.asarray(scores), axis=-1)
    ids, mask, alive = np.asarray(obs.area_ids), np.asarray(obs.area_mask), np.asarray(obs.alive)
    expect = np.take_along_axis(ids, best[..., None], axis=-1)[..., 0]
    live = alive & np.take_along_axis(mask, best[..., None], axis=-1)[..., 0]
    assert live.any()
    assert (np.asarray(action.area)[live] == expect[live]).all()
    assert (np.asarray(action.kind)[live] == MOVE_TO).all()
    assert (np.asarray(action.kind)[~live] == NO_GOAL).all()
    assert (np.asarray(action.area)[~live] == -1).all()


def test_the_goal_follows_the_scores_when_the_rows_are_reordered() -> None:
    obs = _obs()
    flat = flat_input(obs)
    params = AreaNet().init(jax.random.PRNGKey(1), obs.area_features, obs.area_mask, flat)
    order = jnp.asarray([3, 1, 0, 5, 2, 4])
    swapped = obs._replace(
        area_ids=obs.area_ids[..., order],
        area_features=obs.area_features[..., order, :],
        area_mask=obs.area_mask[..., order],
    )
    policy = LearnedLevel1Policy(params)
    assert np.array_equal(np.asarray(policy(obs).area), np.asarray(policy(swapped).area))
