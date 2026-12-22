"""The scripted reference holds the trigger through its recoil, and range fallbacks are not counted as their bucket."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, level0recoil, ranges, shootexam
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, Rollout, reset_setups, rollout, scripted_policy
from mapgen.sim.level0env import fallbacks_by_map as by_map
from mapgen.sim.regions import Region


def _wait_for_the_punch(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(fire=obs.recoil_settled)


def _line(count: int, spacing: float) -> Region:
    centers = np.array([[spacing * i, 0.0, 0.0] for i in range(count)], np.float32)
    neighbors = tuple(tuple(j for j in (i - 1, i + 1) if 0 <= j < count) for i in range(count))
    return Region("line", 0, tuple(range(count)), centers, neighbors, np.ones((count, count), np.bool_), {})


def _all_long_on_a_short_map(batch: int = 16) -> Level0Config:
    return Level0Config(
        batch=batch,
        episode_seconds=1.0,
        range_shares={"close": 0.0, "mid": 0.0, "long": 1.0},
        terrain_shares={},
        fixed_maps=(_line(3, 100.0),),
    )


GUN_CONFIG = Level0Config(batch=48, episode_seconds=10.0, guns="full")


@functools.cache
def _scripted_play() -> Rollout:
    """The scripted bot's episodes of `GUN_CONFIG`, played once for the tests that only read them."""
    return rollout(jax.random.key(1), GUN_CONFIG, scripted_policy)


def test_the_scripted_bot_gains_no_hits_by_waiting_for_its_aim_punch() -> None:
    waits = rollout(jax.random.key(1), GUN_CONFIG, _wait_for_the_punch)
    hits = {}
    for name, played in (("holds", _scripted_play()), ("waits", waits)):
        hits[name] = int((np.asarray(played.info.hit) & np.asarray(played.info.counted)).sum())
    assert hits["holds"] > hits["waits"] > 0


def test_the_scripted_bot_fires_with_an_unsettled_punch() -> None:
    played = _scripted_play()
    assert (~np.asarray(played.observations.recoil_settled)).any()
    assert np.asarray(played.actions.fire).all()


def test_settled_means_the_punch_is_within_the_base_spread() -> None:
    table = level0recoil.table_of("weapon_m4a1")
    spread = float(table.spread)
    for pitch, expected in ((spread * 0.99, True), (spread * 1.01, False), (-spread * 1.01, False)):
        state = level0recoil.initial(1)._replace(pitch=jnp.asarray([pitch]))
        assert bool(np.asarray(level0recoil.settled(table, state))[0]) is expected


def test_a_fallback_episode_is_not_counted_in_any_range_bucket() -> None:
    # Areas 150 apart: only the far pairs hold a long start, so some episodes fall back and some do not.
    config = Level0Config(
        batch=64,
        episode_seconds=1.0,
        range_shares={"close": 0.0, "mid": 0.0, "long": 1.0},
        terrain_shares={},
        fixed_maps=(_line(8, 150.0),),
    )
    key = jax.random.key(3)
    played = rollout(key, config, scripted_policy)
    fell = np.asarray(reset_setups(jax.random.split(key)[0], config).fell)
    assert 0 < fell.sum() < config.batch
    # The key that decides which episodes fall back must be the rollout's: a wrong one marks other episodes.
    assert not np.array_equal(fell, np.asarray(reset_setups(key, config).fell))
    start = np.linalg.norm(
        np.asarray(played.observations.target_position)[0] - np.asarray(played.observations.position)[0], axis=-1
    )
    kept = ranges.from_rollout(played, config.dt, fell)
    assert [e.distance for e in kept] == pytest.approx(start[~fell].tolist())
    assert min(e.distance for e in kept) >= ranges.MID_MAX
    assert len(ranges.from_rollout(played, config.dt)) == config.batch


def test_the_exam_reports_fallbacks_by_map_and_no_long_episode() -> None:
    config = _all_long_on_a_short_map()
    scores = shootexam.play_scores(scripted_policy, config, 3)
    assert {k: v for k, v in scores.items() if k.startswith("map_fallbacks_")} == {
        "map_fallbacks_line_close": 0.0,
        "map_fallbacks_line_mid": 0.0,
        "map_fallbacks_line_long": 16.0,
    }
    assert scores["episodes_long"] == scores["episodes_mid"] == scores["episodes_close"] == 0.0
    assert by_map(reset_setups(jax.random.key(3), config), config)["map_fallbacks_line_long"] == 16.0


def test_the_fallbacks_by_map_are_a_mean_over_the_kinds_like_the_range_fallbacks() -> None:
    config = _all_long_on_a_short_map(batch=8)
    every = aimexam.kind_scores(scripted_policy, config, 3)
    one = aimexam.kind_scores(scripted_policy, config, 3, "static")
    assert every["map_fallbacks_line_long"] == one["map_fallbacks_line_long"] == 8.0
    assert every["range_fallbacks_long"] == one["range_fallbacks_long"]
