"""The movement exam: terrain kinds of routes, per-kind scores and the pass rule."""

from __future__ import annotations

import functools
import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, movementexam
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import REACH_RADIUS, Level0Config, Observation, scripted_policy
from mapgen.sim.regions import Region
from mapgen.sim.trainer import TrainConfig

# Each test compiles its own loops; kept until the module ends they pile up.
pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

TRAINING = Level0Config(episode_seconds=5.0)
SEED = 3


def _line(name: str, rises: list[float], kind: str = "walk") -> Region:
    """Six areas 100 units apart in a line; area i+1 is `rises[i]` higher than area i."""
    z = np.concatenate([[0.0], np.cumsum(rises)])
    centers = np.array([[100.0 * i, 0.0, z[i]] for i in range(len(z))], np.float32)
    n = len(z)
    neighbors = tuple(tuple(j for j in (i - 1, i + 1) if 0 <= j < n) for i in range(n))
    kinds = {(i, i + 1): kind for i in range(n - 1)} | {(i + 1, i): kind for i in range(n - 1)}
    return Region(name, 0, tuple(range(n)), centers, neighbors, np.ones((n, n), np.bool_), kinds)


def _maps() -> tuple[Region, ...]:
    return (
        _line("flat", [0.0] * 5),
        _line("slope", [10.0] * 5),
        _line("stairs", [60.0] * 5),
        _line("ladder", [120.0] * 5, "ladder"),
        _line("drop", [-120.0] * 5, "drop"),
    )


def _stands_still(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(has_move_point=jnp.zeros_like(obs.time, dtype=jnp.bool_))


def _never_climbs(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted mover, but it stops when the next waypoint is more than a slope step above it."""
    action = scripted_policy(obs, key)
    flat = (obs.waypoint[:, 2] - obs.position[:, 2]) < 30.0
    return action._replace(has_move_point=action.has_move_point & flat)


@functools.cache
def _sit(policy: object) -> dict[str, float]:
    """The scores of `policy` on the test maps, played once per policy: each test frees its compiled loops, so a
    second play of the same policy would compile them again."""
    return movementexam.sit(policy, TRAINING, SEED, _maps())  # type: ignore[arg-type]


def test_each_edge_kind_gives_its_terrain_kind() -> None:
    assert movementexam.edge_terrain("walk", 0.0, 100.0) == "flat"
    assert movementexam.edge_terrain("walk", 20.0, 100.0) == "slope"
    assert movementexam.edge_terrain("walk", 60.0, 100.0) == "stairs"
    assert movementexam.edge_terrain("walk", -60.0, 100.0) == "stairs"
    assert movementexam.edge_terrain("jump", 0.0, 100.0) == "stairs"
    assert movementexam.edge_terrain("ladder", 0.0, 10.0) == "ladder"
    assert movementexam.edge_terrain("drop", -90.0, 10.0) == "drop"


def test_a_route_takes_the_hardest_kind_on_it() -> None:
    region = _line("mixed", [0.0, 60.0, 10.0])
    assert movementexam.route_terrain(region, [0, 1]) == "flat"
    assert movementexam.route_terrain(region, [0, 1, 2, 3]) == "stairs"
    assert movementexam.route_terrain(region, [2, 3]) == "slope"


@pytest.mark.xdist_group("movementexam_sit")
def test_the_exam_has_episodes_of_every_terrain_kind() -> None:
    scores = _sit(scripted_policy)
    for kind in movementexam.TERRAIN_KINDS:
        assert scores[f"episodes_{kind}"] >= movementexam.MIN_EPISODES


def test_the_exam_is_the_same_bytes_for_a_seed() -> None:
    first = movementexam.sit(scripted_policy, TRAINING, SEED, _maps())
    assert movementexam.sit(scripted_policy, TRAINING, SEED, _maps()) == first


@pytest.mark.xdist_group("movementexam_sit")
def test_a_mover_that_follows_the_route_passes_against_the_scripted_mover() -> None:
    def follows(obs: Observation, key: jax.Array) -> IntentArrays:
        return scripted_policy(obs, key)._replace(move_point=obs.waypoint)

    assert movementexam.verdict_all(_sit(follows), _sit(scripted_policy))


@pytest.mark.xdist_group("movementexam_sit")
def test_a_mover_that_never_climbs_fails_on_the_climbing_kinds() -> None:
    verdict = movementexam.passes(_sit(_never_climbs), _sit(scripted_policy))
    assert verdict["flat"]
    assert not all(verdict[k] for k in ("stairs", "drop"))
    assert not movementexam.verdict_all(_sit(_never_climbs), _sit(scripted_policy))


@pytest.mark.xdist_group("movementexam_sit")
def test_a_mover_that_stands_still_fails_every_kind() -> None:
    scripted = _sit(scripted_policy)
    assert scripted["reach_rate_flat"] > 0.5
    verdict = movementexam.passes(_sit(_stands_still), scripted)
    assert not any(verdict.values())


def test_a_kind_with_too_few_episodes_is_not_passed() -> None:
    scores = {f"episodes_{k}": 0.0 for k in movementexam.TERRAIN_KINDS}
    assert not any(movementexam.passes(scores, scores).values())


def _scores(reach: float, time: float, fall: float) -> dict[str, float]:
    return {
        key: value
        for k in movementexam.TERRAIN_KINDS
        for key, value in (
            (f"episodes_{k}", 10.0),
            (f"reach_rate_{k}", reach),
            (f"time_{k}", time),
            (f"fall_rate_{k}", fall),
        )
    }


def test_the_pass_rule_needs_parity_and_fails_just_past_it() -> None:
    base = _scores(0.8, 3.0, 0.1)
    assert movementexam.verdict_all(_scores(0.8, 3.0, 0.1), base)
    assert movementexam.verdict_all(_scores(0.85, 2.9, 0.05), base)
    assert not movementexam.verdict_all(_scores(0.79, 3.0, 0.1), base)
    assert not movementexam.verdict_all(_scores(0.8, 3.01, 0.1), base)
    assert not movementexam.verdict_all(_scores(0.8, 3.0, 0.11), base)


def _rewards(policy: object, name: str, **weights: float) -> np.ndarray:
    config = Level0Config(
        episode_seconds=5.0,
        batch=32,
        knob_ranges={
            "reaction_time": (0.3, 0.3),
            "aim_spread": (1.0, 1.0),
            "tracking_lag": (0.1, 0.1),
            "decision_noise": (0, 0),
        },
        reward_weights={"path_error": 0.0, "hit": 0.0, **weights},
        fixed_maps=tuple(m for m in _maps() if m.map_name == name),
    )
    played = level0env.rollout(jax.random.key(SEED), config, policy)  # type: ignore[arg-type]
    return np.asarray(played.rewards).sum(axis=0)


def test_reaching_the_goal_pays_the_goal_term_once() -> None:
    assert np.allclose(_rewards(scripted_policy, "flat", goal=1.0), 1.0)
    assert np.allclose(_rewards(_stands_still, "flat", goal=1.0), 0.0)


def test_every_second_before_the_goal_costs_the_time_term() -> None:
    assert np.allclose(_rewards(_stands_still, "flat", time=1.0), -5.0, atol=1e-4)
    assert np.all(_rewards(scripted_policy, "flat", time=1.0) > -4.0)


def test_a_bot_far_below_the_route_pays_the_fall_term() -> None:
    assert np.allclose(_rewards(_stands_still, "flat", fall=1.0), 0.0)
    assert np.any(_rewards(_stands_still, "ladder", fall=1.0) < -1.0)


def _long_flat_region() -> Region:
    """Two hundred flat areas with one drop, one ladder and one staircase far apart."""
    n = 200
    z = np.zeros(n)
    z[61:] -= 120.0
    z[121:] += 120.0
    z[171:] += 60.0
    centers = np.array([[100.0 * i, 0.0, z[i]] for i in range(n)], np.float32)
    neighbors = tuple(tuple(j for j in (i - 1, i + 1) if 0 <= j < n) for i in range(n))
    special = {60: "drop", 120: "ladder"}
    kinds = {}
    for i, kind in special.items():
        kinds[(i, i + 1)] = kinds[(i + 1, i)] = kind
    return Region("long", 0, tuple(range(n)), centers, neighbors, np.ones((n, n), np.bool_), kinds)


def test_every_terrain_kind_gets_a_share_of_the_episodes() -> None:
    config = movementexam.exam_config(TRAINING, (_long_flat_region(),), 400)
    counts = dict.fromkeys(movementexam.TERRAIN_KINDS, 0)
    for episode in movementexam.play(scripted_policy, config, SEED):
        counts[episode["kind"]] += 1
    for kind in ("drop", "stairs"):
        assert counts[kind] >= 40, counts


def test_ladder_training_samples_enough_ladder_episodes_for_the_exam() -> None:
    config = movementexam.exam_config(replace(TRAINING, ladder_training=True), (_long_flat_region(),), 256)
    kinds = [e["kind"] for e in movementexam.play(scripted_policy, config, SEED)]
    assert kinds.count("ladder") >= movementexam.LADDER_MIN_EPISODES


def test_the_exam_without_ladder_training_has_no_ladder_share() -> None:
    config = movementexam.exam_config(TRAINING, (_long_flat_region(),), 256)
    assert config.terrain_shares == TRAINING.terrain_shares


def test_a_map_without_a_kind_leaves_that_share_to_the_walk() -> None:
    config = movementexam.exam_config(TRAINING, (_line("flat", [0.0] * 5),), 64)
    kinds = {e["kind"] for e in movementexam.play(scripted_policy, config, SEED)}
    assert kinds == {"flat"}


def test_a_bot_that_reaches_the_goal_ends_the_episode_there() -> None:
    config = Level0Config(
        episode_seconds=5.0,
        batch=16,
        reward_weights={"path_error": 0.0, "hit": 0.0, "goal": 1.0},
        fixed_maps=tuple(m for m in _maps() if m.map_name == "flat"),
    )
    state, obs = level0env.reset(jax.random.key(SEED), config)
    goal = np.asarray(state.goal)
    ended = np.zeros(config.batch, bool)
    for k in jax.random.split(jax.random.key(SEED + 1), config.steps):
        result = level0env.step(state, scripted_policy(obs, k))
        state, obs = result.state, result.observation
        position = np.asarray(state.motors.position)[:, 0]
        distance = np.linalg.norm(position - goal, axis=-1)
        done = np.asarray(result.done)
        first = done & ~ended
        if first.any():
            assert np.all(distance[first] <= REACH_RADIUS)
        ended |= done
        before = position
    assert ended.all()
    assert np.all(np.linalg.norm(before - goal, axis=-1) <= REACH_RADIUS)


def test_the_exam_final_distance_is_the_distance_at_arrival() -> None:
    config = Level0Config(
        episode_seconds=5.0,
        batch=16,
        reward_weights={"path_error": 0.0, "hit": 0.0, "goal": 1.0},
        fixed_maps=tuple(m for m in _maps() if m.map_name == "flat"),
    )
    episodes = movementexam.play(scripted_policy, config, SEED)
    assert all(e["reached"] and e["final_distance"] <= REACH_RADIUS for e in episodes)


def test_the_scripted_mover_reaches_the_goal_when_the_floor_is_below_the_area_centres() -> None:
    n = 6
    centers = np.array([[100.0 * i, 0.0, 10.0] for i in range(n)], np.float32)
    neighbors = tuple(tuple(j for j in (i - 1, i + 1) if 0 <= j < n) for i in range(n))
    kinds = {(i, i + 1): "walk" for i in range(n - 1)} | {(i + 1, i): "walk" for i in range(n - 1)}
    bounds = np.array([[c[0] - 50, -50, c[0] + 50, 50] for c in centers], np.float32)
    region = Region(
        "raised",
        0,
        tuple(range(n)),
        centers,
        neighbors,
        np.ones((n, n), np.bool_),
        kinds,
        bounds,
        np.ones((n, n, 5, 5), np.bool_),
        np.zeros((n, 5, 5), np.float32),  # the mesh floor is 10 units under every centre
    )
    scores = movementexam.sit(scripted_policy, TRAINING, SEED, (region,))
    assert scores["reach_rate_flat"] == 1.0


def test_movement_start_distances_differ_between_episodes_and_repeat_byte_for_byte_for_a_seed() -> None:
    training = Level0Config(episode_seconds=TrainConfig(stage="movement").seconds)
    config = movementexam.exam_config(training, None, 32)
    episodes = movementexam.play(scripted_policy, config, SEED)
    scored = movementexam.scores(episodes)
    assert scored["start_distance_p90"] > 0.0
    assert len({round(e["start_distance"]) for e in episodes}) > 1
    assert json.dumps(movementexam.play(scripted_policy, config, SEED), sort_keys=True) == json.dumps(
        episodes, sort_keys=True
    )


def test_only_the_movement_stage_gets_a_longer_episode_by_default() -> None:
    assert TrainConfig(stage="movement").seconds == 9.0
    assert TrainConfig(stage="aim").seconds == 5.0
    assert TrainConfig(stage="movement", episode_seconds=2.0).seconds == 2.0


def _long_exam() -> level0env.Level0Config:
    training = Level0Config(episode_seconds=9.0, with_target=False)
    return movementexam.exam_config(training, (_line("long", [0.0] * 59),), 64)


def test_goals_are_drawn_in_every_range_bucket_with_enough_episodes() -> None:
    episodes = movementexam.play(scripted_policy, _long_exam(), SEED)
    scored = movementexam.scores(episodes)
    for bucket in ("close", "mid", "long"):
        assert scored[f"episodes_{bucket}"] >= 8, bucket
    distances = np.array([e["start_distance"] for e in episodes])
    assert (distances[distances < 300.0] >= 2 * REACH_RADIUS).all()


def test_episode_time_follows_the_drawn_route_to_the_goal() -> None:
    config = _long_exam()
    state, _ = level0env.reset(jax.random.key(SEED), config)
    steps = np.asarray(state.steps)
    start = np.asarray(state.route)[:, 0]
    straight = np.linalg.norm(np.asarray(state.goal) - start, axis=-1)
    assert steps.max() <= config.steps
    assert steps.min() < steps.max()
    longest = steps[straight >= 1000.0]
    shortest = steps[straight < 300.0]
    assert longest.size
    assert shortest.size
    assert longest.min() > shortest.max()  # a farther goal gets more time


def test_a_bucket_the_maps_cannot_hold_is_counted_as_a_fallback() -> None:
    config = movementexam.exam_config(Level0Config(episode_seconds=9.0, with_target=False), (_maps()[0],), 32)
    _, _, setups = level0env.reset_counted(jax.random.key(SEED), config)
    totals = level0env.setup_totals(setups)
    assert totals["range_fallbacks_long"] == totals["range_episodes_drawn_long"] > 0
