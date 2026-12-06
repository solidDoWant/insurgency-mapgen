"""The level-0 training environment: determinism, the hold-out split, the knobs and the stage's features."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxmotor import NO_PRIMITIVE, PEEK, STRAFE_SHOOT
from mapgen.sim.level0env import (
    KNOBS,
    TARGET,
    Level0Config,
    reset,
    rollout,
    scores,
    scripted_policy,
    step,
)
from mapgen.sim.micromaps import is_holdout, micro_map, micro_maps, split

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
