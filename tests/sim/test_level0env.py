"""The level-0 training environment: determinism, the hold-out split, the knobs and the stage's features."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.jaxmotor import NO_PRIMITIVE, PEEK, STRAFE_SHOOT
from mapgen.sim.level0env import (
    KNOBS,
    MIN_SIGHT_SHARE,
    TARGET,
    Level0Config,
    reset,
    rollout,
    scores,
    scripted_policy,
    step,
    within_reach,
)
from mapgen.sim.limits import MAX_SPEED
from mapgen.sim.micromaps import is_holdout, micro_map, micro_maps, split

# Each test compiles its own loops; kept until the module ends they pile up.
pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

SMALL = Level0Config(batch=8, episode_seconds=1.0, map_seeds=2)


def _bytes(tree: object) -> bytes:
    return b"".join(np.asarray(leaf).tobytes() for leaf in jax.tree.leaves(tree))


def test_the_same_seed_and_configuration_give_the_same_episode_bytes() -> None:
    first = rollout(jax.random.key(7), SMALL, scripted_policy)
    second = rollout(jax.random.key(7), SMALL, scripted_policy)
    assert _bytes(first.observations) == _bytes(second.observations)
    assert _bytes(first.actions) == _bytes(second.actions)
    assert _bytes(first.rewards) == _bytes(second.rewards)
    other = rollout(jax.random.key(8), SMALL, scripted_policy)
    assert _bytes(first.observations) != _bytes(other.observations)


def test_micro_maps_are_the_same_for_the_same_name() -> None:
    a, b = micro_map("rooms", 3, 5), micro_map("rooms", 3, 5)
    assert a.name == "rooms-3-5"
    assert a.centers.tobytes() == b.centers.tobytes()
    assert a.neighbors == b.neighbors
    assert micro_map("rooms", 3, 6).centers.tobytes() != a.centers.tobytes()


def test_no_holdout_map_is_in_a_training_batch() -> None:
    config = Level0Config(batch=256, episode_seconds=1.0, map_seeds=2)
    training = config.maps()
    holdout = replace(config, holdout=True).maps()
    assert training
    assert holdout
    assert not {m.name for m in training} & {m.name for m in holdout}
    assert not any(is_holdout(m.name) for m in training)
    state, _ = reset(jax.random.key(0), config)
    played = {training[i].name for i in np.asarray(state.map_id)}
    assert not any(is_holdout(name) for name in played)
    # A batch covers more than a few maps, so the check above sees many of them.
    assert len(played) > len(training) // 2


def test_the_split_puts_a_map_on_the_same_side_in_any_set() -> None:
    every = micro_maps({"corridor": (4, 8), "corner": (4,), "rooms": (2,)}, 6)
    training, holdout = split(every)
    fewer_training, fewer_holdout = split(every[::2])
    assert {m.name for m in fewer_training} <= {m.name for m in training}
    assert {m.name for m in fewer_holdout} <= {m.name for m in holdout}


def _at(config: Level0Config, end: int) -> Level0Config:
    return replace(config, knob_ranges={name: (r[end], r[end]) for name, r in config.knob_ranges.items()})


def test_the_scripted_controller_does_better_with_its_knobs_at_their_best() -> None:
    config = Level0Config(batch=32, episode_seconds=2.0, map_seeds=2)
    best = scores(rollout(jax.random.key(3), _at(config, 0), scripted_policy))
    worst = scores(rollout(jax.random.key(3), _at(config, 1), scripted_policy))
    assert best["path_error"] < worst["path_error"]
    assert best["hit_rate"] > worst["hit_rate"]
    # The aim knobs alone, with the decisions on time in both, still separate the hit rates.
    on_time = replace(_at(config, 1), knob_ranges={**_at(config, 1).knob_ranges, "decision_noise": (0.0, 0.0)})
    assert best["hit_rate"] > scores(rollout(jax.random.key(3), on_time, scripted_policy))["hit_rate"]


def test_the_knobs_are_sampled_per_episode_within_their_ranges_and_observed() -> None:
    state, obs = reset(jax.random.key(1), SMALL)
    knobs = np.asarray(obs.knobs)
    for i, name in enumerate(KNOBS):
        low, high = SMALL.knob_ranges[name]
        assert np.all((knobs[:, i] >= low - 1e-6) & (knobs[:, i] <= high + 1e-6))
        assert len(set(knobs[:, i].tolist())) > 1
    assert np.allclose(np.asarray(state.motors.reaction_time[:, 0]), knobs[:, 0])


def test_features_the_stage_does_not_teach_are_absent() -> None:
    features = SMALL.stage.features
    assert not features.respawns
    assert not features.counterattacks
    assert features.objectives == "none"
    assert not features.teammates
    state, obs = reset(jax.random.key(2), SMALL)
    # One learner and one target, nothing else.
    assert state.motors.position.shape[1] == 2
    plain = scripted_policy(obs, jax.random.key(0))
    batch = plain.fire.shape[0]
    for primitive in (PEEK, STRAFE_SHOOT):
        asked = plain._replace(
            primitive=jnp.full(batch, primitive, jnp.int32),
            primitive_point=obs.target_position,
            move_to=jnp.zeros(batch, jnp.int32),
        )
        with_primitive = step(state, asked).state
        without = step(state, plain).state
        assert _bytes(with_primitive.motors) != b""
        assert _bytes(with_primitive.motors.position) == _bytes(without.motors.position)
        assert _bytes(with_primitive.motors.yaw) == _bytes(without.motors.yaw)
        assert np.all(np.asarray(with_primitive.motors.primitive) == NO_PRIMITIVE)
    played = rollout(jax.random.key(2), SMALL, scripted_policy)
    assert int(played.actions.aim_at[0, 0]) == TARGET


def test_the_target_never_fires() -> None:
    state, obs = reset(jax.random.key(4), SMALL)
    for _ in range(5):
        result = step(state, scripted_policy(obs, jax.random.key(0)))
        state, obs = result.state, result.observation
        assert not np.any(np.asarray(state.motors.fired[:, TARGET]))


def _seconds(call: Callable[[Any], Any], repeats: int = 5) -> float:
    """The best of `repeats` timed calls of a compiled function, after one warm-up call."""
    run = jax.jit(call)
    jax.tree.map(lambda a: a.block_until_ready(), run(jax.random.key(0)))
    best = float("inf")
    for i in range(repeats):
        start = time.perf_counter()
        jax.tree.map(lambda a: a.block_until_ready(), run(jax.random.key(i + 1)))
        best = min(best, time.perf_counter() - start)
    return best


def test_a_reset_over_many_maps_costs_no_more_than_a_reset_over_few() -> None:
    """Drawing an episode's terrain must not scan every edge of every map: the cost of a reset stays flat as the
    number of maps grows, so a reset that scales with the edge count (a 100x slower one here) fails."""
    few = Level0Config(batch=1024, episode_seconds=1.0, map_sizes={"corridor": (4,)}, map_seeds=4)
    many = replace(few, map_sizes={"corridor": (4,), "corner": (4,)}, map_seeds=1500)
    assert len(many.maps()) > 100 * len(few.maps())
    assert _seconds(lambda k: reset(k, many)) < 8 * _seconds(lambda k: reset(k, few))


def test_a_reset_with_the_sight_rule_grows_with_map_size_no_faster_than_the_maps() -> None:
    """The sight tables are per map and shared by the episodes: maps eight times larger (sixty-four times the
    table size) make a reset that redraws setups for the sight rule at most about eight times slower, not one that
    copies each episode's table into every redraw."""
    small = Level0Config(
        batch=256, episode_seconds=1.0, map_sizes={"corridor": (40,)}, map_seeds=2, min_sight_share=MIN_SIGHT_SHARE
    )
    large = replace(small, map_sizes={"corridor": (320,)})
    assert _seconds(lambda k: reset(k, large)) < 20 * _seconds(lambda k: reset(k, small))


GOAL_CONFIG = replace(SMALL, episode_seconds=4.0, reward_weights={"path_error": 0.01, "hit": 1.0, "goal": 1.0})


def test_standing_at_a_goal_near_the_route_start_does_not_end_the_episode() -> None:
    state, obs = reset(jax.random.key(5), GOAL_CONFIG)
    # A route that comes back to its start: the goal lies on the learner's start point.
    looped = state._replace(goal=state.route[:, 0])
    idle = scripted_policy(obs, jax.random.key(0))._replace(has_move_point=jnp.zeros(8, jnp.bool_))
    assert not np.asarray(step(looped, idle).state.reached).any()
    # Once the learner has walked to the last waypoint, the same position counts.
    walked = looped._replace(followed=jnp.full(8, looped.route.shape[1] - 1, jnp.int32))
    assert np.asarray(step(walked, idle).state.reached).all()


def test_no_drawn_episode_has_its_goal_within_reach_of_its_start() -> None:
    state, _ = reset(jax.random.key(6), replace(GOAL_CONFIG, batch=64))
    assert not np.asarray(within_reach(state.route[:, 0], state.goal)).any()


def test_without_a_target_it_stays_parked_unseen_and_unhittable() -> None:
    config = replace(SMALL, episode_seconds=3.0, with_target=False)
    played = rollout(jax.random.key(3), config, scripted_policy)
    obs, info = played.observations, played.info
    target = np.asarray(obs.target_position)
    assert np.all(target == target[0])  # never moves
    assert np.all(np.asarray(obs.target_never_seen))
    assert not np.asarray(obs.target_visible).any()
    assert not np.asarray(info.in_sight).any()
    assert not np.asarray(info.hit).any()
    assert not np.asarray(info.exposed).any()
    assert np.all(np.asarray(obs.target_velocity) == 0.0)
    assert np.all(np.asarray(obs.target_age) == 0.0)


def test_with_a_target_the_default_episode_is_unchanged_and_the_target_is_seen() -> None:
    played = rollout(jax.random.key(3), replace(SMALL, episode_seconds=3.0), scripted_policy)
    assert np.asarray(played.info.in_sight).any()
    assert not np.all(
        np.asarray(played.observations.target_position) == np.asarray(played.observations.target_position)[0]
    )


def test_the_learners_route_is_the_same_with_or_without_a_target() -> None:
    with_target = reset(jax.random.key(5), SMALL)[0]
    without = reset(jax.random.key(5), replace(SMALL, with_target=False))[0]
    assert _bytes(with_target.route) == _bytes(without.route)
    assert _bytes(with_target.goal) == _bytes(without.goal)


def test_the_observation_reports_speed_ground_exposure_and_the_last_choices() -> None:
    played = rollout(jax.random.key(3), replace(SMALL, episode_seconds=3.0), scripted_policy)
    obs = played.observations
    speed = np.asarray(obs.speed)
    assert speed.max() > 0.0
    assert speed.min() >= 0.0
    assert speed.max() <= 1.05 * MAX_SPEED
    assert np.asarray(obs.on_ground).all()  # micro-maps are flat
    exposure = np.asarray(obs.exposure)
    assert exposure.min() >= 0.0
    assert exposure.max() <= 1.0
    # With no line of sight there is no exposure; a target in sight shows part of its body.
    assert (exposure[np.asarray(played.info.in_sight)] > 0.0).any()
    choices = np.asarray(obs.last_choices)
    assert choices.shape[-1] == 4
    # The first observation has no fire, peek or pie bit; later ones repeat the step before.
    assert (choices[0, ..., :3] == 0.0).all()
    assert (choices[1:, ..., 0] == np.asarray(played.actions.fire)[:-1].astype(np.float32)).all()


def _route_tracker(obs: Any, key: jax.Array) -> Any:
    """A learner that walks to the point the route has reached by now and never aims for a waypoint, so it does
    not land within a waypoint's exact radius."""
    return scripted_policy(obs, key)._replace(move_point=obs.route_point)


def test_a_learner_that_follows_the_route_by_its_pace_point_has_reached_the_goal() -> None:
    config = replace(GOAL_CONFIG, batch=32, episode_seconds=4.0, map_seeds=2)
    played = rollout(jax.random.key(3), config, _route_tracker)
    reached = np.asarray(played.info.reached).any(axis=0)
    scripted = np.asarray(rollout(jax.random.key(3), config, scripted_policy).info.reached).any(axis=0)
    assert scripted.mean() > 0.3
    assert reached.mean() >= 0.5 * scripted.mean()


def test_the_two_splits_share_one_compiled_draw_that_draws_each_splits_own_maps() -> None:
    from mapgen.sim import level0env  # noqa: PLC0415 - only this test reads the draw's cache

    base = Level0Config(batch=6, episode_seconds=1.0)
    train = replace(base, fixed_maps=tuple(micro_map("corridor", 8, seed) for seed in (1, 2, 3)))
    exam = replace(base, holdout=True, fixed_maps=tuple(micro_map("corridor", 8, seed) for seed in (7, 8, 9)))
    key = jax.random.key(3)

    def drawn(config: Level0Config) -> list[np.ndarray]:
        run = level0env._compiled_reset(config)(key, level0env.map_tables(config), level0env.knob_range_array(config))
        return [
            np.asarray(jax.random.key_data(leaf) if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key) else leaf)
            for leaf in jax.tree.leaves(run)
        ]

    level0env._RESETS.clear()
    drawn(train)
    shared = drawn(exam)
    assert len(level0env._RESETS) == 1
    (program,) = level0env._RESETS.values()
    assert program._cache_size() == 1  # type: ignore[attr-defined]
    # The program built for the exam split alone, as a key that holds the flag gave it.
    level0env._RESETS.clear()
    alone = drawn(exam)
    assert len(shared) == len(alone)
    for got, want in zip(shared, alone, strict=True):
        np.testing.assert_array_equal(got, want)
    # The two splits' maps differ, so the draw is not the training split's.
    level0env._RESETS.clear()
    assert any(not np.array_equal(a, b) for a, b in zip(drawn(train), alone, strict=True))
    # A split with another number of maps, or another value the program computes with, gets its own program.
    level0env._RESETS.clear()
    drawn(train)
    drawn(replace(exam, fixed_maps=exam.fixed_maps[:2]))  # type: ignore[index]
    drawn(replace(train, turn_rate=1.0))
    assert len(level0env._RESETS) == 3
