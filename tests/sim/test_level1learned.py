"""The learned level-1 policy: the flat input of an observation and the goal picked from the network's scores."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level1guns
from mapgen.sim.constants import TICK
from mapgen.sim.jaxskills import MOVE_TO, NO_GOAL
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import LEARNER_TEAM, Observation
from mapgen.sim.level1learned import LearnedLevel1Policy, flat_input, network_input
from mapgen.sim.settings import PositionNoise
from tests.sim.test_level1_combat import MANY, _env, _forget, _look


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


def _noisy_obs(noise: PositionNoise | None, seconds_ago: float) -> Observation:
    env = _env(MANY, area_rows=6, position_noise=noise)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    env.play(None, seconds=2.0)
    _forget(env)
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick - round(seconds_ago / TICK))
    return env.observation()


def test_the_enemy_uncertainty_is_in_the_observation_only_with_the_switch_and_widens_the_flat_input() -> None:
    off = _noisy_obs(None, 3.0)
    assert off.enemy_uncertainty is None
    noise = PositionNoise(near=2.0, per_range=0.0, per_second_unseen=5.0)
    on = _noisy_obs(noise, 3.0)
    known = np.asarray(on.enemy_known)
    sd = np.asarray(on.enemy_uncertainty)
    assert sd.shape == known.shape
    assert np.allclose(sd[known], 2.0 + 5.0 * 3.0)  # near + per_second_unseen * 3 s, exactly
    assert (sd[~known] == 0.0).all()
    slots = known.shape[-1]
    assert np.asarray(flat_input(on)).shape[-1] == np.asarray(flat_input(off)).shape[-1] + slots


def test_the_guns_widen_the_input_only_with_the_kit_switch() -> None:
    off = _env(MANY).observation()
    on = _env(MANY, kit_stats=True).observation()
    slots = np.asarray(on.enemy_known).shape[-1]
    flat_on, flat_off = np.asarray(flat_input(on)), np.asarray(flat_input(off))
    assert flat_on.shape[-1] == flat_off.shape[-1] + len(level1guns.ENEMY_FIELDS) * slots
    enemy = np.asarray(on.enemy_gun).reshape(*flat_on.shape[:2], -1)
    assert np.array_equal(flat_on[..., flat_off.shape[-1] :], enemy)
    # The rows of the bot's own guns are the end of the whole input.
    whole = np.asarray(network_input(on))
    assert np.array_equal(whole[..., : flat_on.shape[-1]], flat_on)
    assert np.array_equal(whole[..., flat_on.shape[-1] :], np.asarray(level1guns.tail(on.gun_rows, on.gun_mask)))
    assert np.array_equal(np.asarray(network_input(off)), flat_off)
