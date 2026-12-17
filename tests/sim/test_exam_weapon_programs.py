"""The held-out weapons of an exam share one compiled reset and one compiled rollout."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import aimexam, level0draw, level0env, level0weapons
from mapgen.sim.level0env import Level0Config, scripted_policy
from mapgen.sim.regions import SIGHT_GRID, Region

G = SIGHT_GRID

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
CONFIG = Level0Config(
    batch=4,
    episode_seconds=0.7,
    knob_ranges=NO_ERROR,
    guns="full",
    map_seeds=1,
    target_health=True,
    episode_loadout=True,
    weapon_draw=True,
)


def cache_size(program: Any) -> int:
    size: int = program._cache_size()
    return size


def test_every_held_out_weapon_shares_one_reset_and_one_rollout_program() -> None:
    lengths = {replace(CONFIG, exam_weapon=w).steps for w in level0weapons.held_out()}
    assert len(lengths) > 2  # the weapons really differ in episode length
    resets = len(aimexam._RESETS)
    rollouts = cache_size(aimexam._scan_views)
    for weapon in level0weapons.held_out():
        config = replace(CONFIG, exam_weapon=weapon)
        played, views = aimexam.rollout_with_views(
            jax.random.key(1), config, scripted_policy, jnp.zeros(config.batch, jnp.int32)
        )
        assert played.rewards.shape[0] == config.steps
        assert views.yaw.shape[0] == config.steps
    assert len(aimexam._RESETS) == resets + 1
    assert cache_size(aimexam._scan_views) == rollouts + 1


def _p90() -> Level0Config:
    config = replace(CONFIG, exam_weapon="weapon_p90", min_sight_share=0.5)
    assert config.steps < config.step_bound
    return config


def _same(a: Any, b: Any) -> None:
    for left, right in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = (jax.random.key_data(v) if jnp.issubdtype(v.dtype, jax.dtypes.prng_key) else v for v in (left, right))
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def test_a_reset_from_the_shared_program_equals_a_direct_reset_of_the_weapon() -> None:
    config = _p90()
    key = jax.random.key(5)
    shared = level0env.reset_counted(key, config)
    # Ranges without the exam rows make the reset read the weapon and its length from the config.
    direct = level0env.reset_counted(
        key, config, knob_ranges=level0env.knob_range_array(config)[: len(level0env.KNOBS) + 1]
    )
    assert int(np.asarray(shared[0].steps)[0]) == config.steps
    _same(shared, direct)


def _near_sight_region() -> Region:
    """A corridor of four areas where each area sees only its neighbours, so the share of steps in sight is
    fractional."""
    near = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]) <= 1
    centers = np.array([[0, 0, 0], [300, 0, 0], [600, 0, 0], [900, 0, 0]], np.float32)
    bounds = np.array([[-20, -20, 20, 20], [280, -20, 320, 20], [580, -20, 620, 20], [880, -20, 920, 20]], np.float32)
    sight = np.broadcast_to(near[:, :, None, None], (4, 4, G, G)).copy()
    return Region("near", 0, (0, 1, 2, 3), centers, ((1,), (0, 2), (1, 3), (2,)), near, bounds=bounds, sight=sight)


def test_the_sight_share_over_a_longer_bound_equals_that_of_the_shorter_episode() -> None:
    config = Level0Config(batch=16, episode_seconds=3.0, fixed_maps=(_near_sight_region(),))
    state, _ = level0env.reset(jax.random.key(2), config)
    short = config.steps // 2
    exact = level0env.sight_share(state, short)
    bounded = level0env.sight_share(state, config.steps, jnp.int32(short))
    assert float(exact.max()) > float(exact.min())  # fractional shares, so the window length matters
    assert not np.array_equal(np.asarray(exact), np.asarray(level0env.sight_share(state, config.steps)))
    np.testing.assert_array_equal(np.asarray(exact), np.asarray(bounded))


def test_the_rollout_of_a_short_weapon_equals_a_scan_of_exactly_its_steps() -> None:
    config = _p90()
    key = jax.random.key(7)
    kinds = jnp.zeros(config.batch, jnp.int32)
    played, views = aimexam.rollout_with_views(key, config, scripted_policy, kinds)
    k_reset, k_policy = jax.random.split(key)
    state, obs = aimexam.reset_kinds(k_reset, config, kinds)
    exact = aimexam._scan_views(scripted_policy, None, state, obs, jax.random.split(k_policy, config.steps))
    _same((played, views), exact)


def test_the_reset_reads_its_steps_from_the_ranges_or_else_the_config() -> None:
    config = _p90()
    ranges = level0env.knob_range_array(config)
    assert int(level0env._own_steps(config, ranges)) == config.steps
    assert int(level0env._own_steps(config, ranges[: len(level0env.KNOBS) + 1])) == config.steps
    assert int(level0env._own_steps(config, None)) == config.steps
    assert int(level0env._own_steps(config, ranges.at[len(level0env.KNOBS) + 1, 1].set(9.0))) == 9


def test_every_weapon_class_shares_one_reset_and_one_rollout_program() -> None:
    lengths = {replace(CONFIG, exam_class=g).steps for g in level0draw.GROUPS}
    assert len(lengths) > 2  # the classes really differ in episode length
    resets = len(aimexam._RESETS)
    rollouts = cache_size(aimexam._scan_views)
    for group in level0draw.GROUPS:
        config = replace(CONFIG, exam_class=group)
        played, _ = aimexam.rollout_with_views(
            jax.random.key(1), config, scripted_policy, jnp.zeros(config.batch, jnp.int32)
        )
        assert played.rewards.shape[0] == config.steps
    # A program an earlier test compiled for the classes is reused, so at most one is new.
    assert len(aimexam._RESETS) <= resets + 1
    assert cache_size(aimexam._scan_views) <= rollouts + 1


def test_a_class_reset_from_the_shared_program_equals_a_direct_reset_of_the_class() -> None:
    key = jax.random.key(5)
    for group in level0draw.GROUPS:
        config = replace(CONFIG, exam_class=group)
        shared = level0env.reset_counted(key, config)
        # Ranges without the exam rows make the reset read the class and its length from the config.
        direct = level0env.reset_counted(
            key, config, knob_ranges=level0env.knob_range_array(config)[: len(level0env.KNOBS) + 1]
        )
        assert int(np.asarray(shared[0].steps)[0]) == config.steps
        _same(shared, direct)


def test_every_weapon_class_shares_one_level0_rollout_program() -> None:
    sizes = []
    for group in level0draw.GROUPS:
        config = replace(CONFIG, exam_class=group)
        played = level0env.rollout(jax.random.key(1), config, level0env.walking_policy)
        assert played.rewards.shape[0] == config.steps
        sizes.append(cache_size(level0env._scan_steps))
    assert len(set(sizes)) == 1
