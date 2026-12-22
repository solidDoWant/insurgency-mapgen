"""Level-0 targets start in the range bucket drawn for the episode."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.aimexam import aim_config
from mapgen.sim.level0env import (
    LEARNER,
    MIN_START_SEPARATION,
    SETUP_ATTEMPTS,
    TARGET,
    Level0Config,
    reset,
    reset_counted,
    rollout,
    scripted_policy,
    setup_totals,
    unmet_range_shares,
)
from mapgen.sim.level0exam import ExamError
from mapgen.sim.ranges import bucket_of
from mapgen.sim.regions import Region

TOLERANCE = 0.08


def _line(count: int, spacing: float) -> Region:
    centers = np.array([[spacing * i, 0.0, 0.0] for i in range(count)], np.float32)
    neighbors = tuple(tuple(j for j in (i - 1, i + 1) if 0 <= j < count) for i in range(count))
    return Region("line", 0, tuple(range(count)), centers, neighbors, np.ones((count, count), np.bool_), {})


def _config(shares: dict[str, float], region: Region, batch: int = 600) -> Level0Config:
    return Level0Config(batch=batch, episode_seconds=1.0, range_shares=shares, terrain_shares={}, fixed_maps=(region,))


def _bytes(tree: object) -> bytes:
    leaves = [
        jax.random.key_data(x) if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else x for x in jax.tree.leaves(tree)
    ]
    return b"".join(np.asarray(x).tobytes() for x in leaves)


def _buckets(state: object) -> list[str | None]:
    position = np.asarray(state.motors.position)  # ty: ignore[missing-attribute]
    return [bucket_of(float(d)) for d in np.linalg.norm(position[:, TARGET] - position[:, LEARNER], axis=-1)]


def test_each_bucket_gets_its_share_of_the_targets() -> None:
    shares = {"close": 0.5, "mid": 0.3, "long": 0.2}
    state, _ = reset(jax.random.key(1), _config(shares, _line(40, 100.0)))
    found = _buckets(state)
    for name, share in shares.items():
        assert abs(found.count(name) / len(found) - share) < TOLERANCE, (name, found.count(name))


def test_a_share_of_zero_leaves_a_bucket_empty() -> None:
    state, _ = reset(jax.random.key(2), _config({"close": 0.0, "mid": 0.0, "long": 1.0}, _line(40, 100.0), 200))
    assert set(_buckets(state)) == {"long"}


def test_a_map_without_the_bucket_falls_back_and_counts_it() -> None:
    config = _config({"close": 0.0, "mid": 0.0, "long": 1.0}, _line(3, 100.0), 64)
    state, _, setups = reset_counted(jax.random.key(3), config)
    assert int(np.sum(setups.range_fallbacks)) == 64
    assert set(_buckets(state)) == {"close"}


def test_a_map_with_every_bucket_has_no_fallbacks() -> None:
    config = _config({"close": 0.3, "mid": 0.3, "long": 0.4}, _line(40, 100.0), 64)
    assert int(np.sum(reset_counted(jax.random.key(3), config)[2].range_fallbacks)) == 0


def test_the_sight_rule_keeps_the_bucket_of_each_episode() -> None:
    config = Level0Config(
        batch=300,
        episode_seconds=1.0,
        range_shares={"close": 0.0, "mid": 0.0, "long": 1.0},
        terrain_shares={},
        min_sight_share=0.5,
        fixed_maps=(_line(40, 100.0),),
    )
    state, _, _ = reset_counted(jax.random.key(4), config)
    assert set(_buckets(state)) == {"long"}


def test_the_scripted_policy_plays_the_same_buckets_as_the_reset() -> None:
    config = _config({"close": 0.5, "mid": 0.3, "long": 0.2}, _line(40, 100.0), 100)
    played = rollout(jax.random.key(5), config, scripted_policy)
    _, obs = reset(jax.random.split(jax.random.key(5))[0], config)
    first = played.observations
    assert np.array_equal(np.asarray(first.position)[0], np.asarray(obs.position))
    assert np.array_equal(np.asarray(first.target_position)[0], np.asarray(obs.target_position))
    found = [
        bucket_of(float(d))
        for d in np.linalg.norm(np.asarray(first.target_position)[0] - np.asarray(first.position)[0], axis=-1)
    ]
    assert abs(found.count("long") / len(found) - 0.2) < 0.15


def test_the_same_seed_gives_the_same_bytes() -> None:
    config = _config({"close": 0.5, "mid": 0.3, "long": 0.2}, _line(40, 100.0), 64)
    a = reset(jax.random.key(6), config)[0]
    b = reset(jax.random.key(6), config)[0]
    assert _bytes(a) == _bytes(b)


def _start_gaps(state: object) -> np.ndarray:
    position = np.asarray(state.motors.position)  # ty: ignore[missing-attribute]
    gaps: np.ndarray = np.linalg.norm(position[:, TARGET] - position[:, LEARNER], axis=-1)
    return gaps


def test_no_target_starts_within_the_minimum_separation_in_any_branch() -> None:
    # Areas 20 units apart: the close bucket (from 0) and the no-bucket draw both reach the bot's own area.
    for shares in ({"close": 1.0, "mid": 0.0, "long": 0.0}, {"close": 0.0, "mid": 0.0, "long": 0.0}):
        state, _ = reset(jax.random.key(4), _config(shares, _line(60, 20.0), 512))
        assert _start_gaps(state).min() >= MIN_START_SEPARATION, shares
    # The vertical rule and a bucket the map lacks (the fallback) hold the same rule.
    state, _ = reset(jax.random.key(5), _config({"close": 0.0, "mid": 0.0, "long": 1.0}, _line(60, 20.0), 512))
    assert _start_gaps(state).min() >= MIN_START_SEPARATION


def test_a_map_with_no_area_far_enough_redraws_and_counts_it() -> None:
    config = _config({"close": 1.0, "mid": 0.0, "long": 0.0}, _line(3, 20.0), 32)
    _, _, setups = reset_counted(jax.random.key(6), config)
    assert int(np.sum(setups.separation_redraws)) == 32 * SETUP_ATTEMPTS
    assert int(np.sum(setups.unmet)) == 32


def test_fallbacks_are_counted_for_each_bucket() -> None:
    config = _config({"close": 0.0, "mid": 0.0, "long": 1.0}, _line(3, 100.0), 64)
    totals = setup_totals(reset_counted(jax.random.key(3), config)[2])
    assert totals["range_episodes_drawn_long"] == 64
    assert totals["range_fallbacks_long"] == 64
    assert totals["range_fallbacks_close"] == 0


def test_a_share_no_area_pair_can_serve_is_reported_as_unmet() -> None:
    config = _config({"close": 0.5, "mid": 0.0, "long": 0.5}, _line(3, 100.0))
    assert unmet_range_shares(config) == ["long"]
    assert unmet_range_shares(_config({"close": 0.5, "mid": 0.0, "long": 0.5}, _line(40, 100.0))) == []


def test_the_aim_exam_refuses_a_share_the_maps_cannot_serve() -> None:
    short = replace(_config({"close": 0.5, "mid": 0.0, "long": 0.5}, _line(3, 100.0)), require_ranges=True)
    with pytest.raises(ExamError, match="long"):
        aim_config(short)
    wide = replace(_config({"close": 0.5, "mid": 0.0, "long": 0.5}, _line(40, 100.0)), require_ranges=True)
    assert aim_config(wide).min_sight_share > 0.0
