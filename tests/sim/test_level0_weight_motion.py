"""The learner's carried weight sets how it speeds up and stops, and the bot reads its weight."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_values, trainer, weightmotion
from mapgen.sim.jaxmotor import idle_intents, motor_state, motor_step
from mapgen.sim.level0env import LEARNER, Level0Config, reset, step
from mapgen.sim.trainer import TrainConfig

BATCH = 8
CONFIG = Level0Config(batch=BATCH, episode_seconds=8.0, map_seeds=2, weight_motion=True)
RUN = 170.0


def _run_then_stop(weight: float, run_steps: int, stop_steps: int) -> tuple[float, float]:
    """The largest distance any episode's learner covers while it runs for `run_steps` steps along its heading, and
    then, with no order, in `stop_steps` more. Episodes that a wall stops short cover less, so the largest shows the
    unblocked ones."""
    state, _ = reset(jax.random.key(3), CONFIG)
    motion = jnp.broadcast_to(jnp.asarray(weightmotion.curves_at(weight), jnp.float32), (BATCH, 3))
    state = state._replace(weight_motion=motion)
    start = np.asarray(state.motors.position[:, LEARNER])
    heading = np.asarray(state.motors.heading[:, LEARNER])
    ahead = jnp.asarray(start + np.concatenate([heading, np.zeros((BATCH, 1))], axis=1) * 5000.0, jnp.float32)
    run = idle_intents(BATCH)._replace(
        has_move_point=jnp.ones(BATCH, jnp.bool_), move_point=ahead, speed=jnp.full(BATCH, RUN, jnp.float32)
    )
    for _ in range(run_steps):
        state = step(state, run).state
    mid = np.asarray(state.motors.position[:, LEARNER])
    for _ in range(stop_steps):
        state = step(state, idle_intents(BATCH)).state
    end = np.asarray(state.motors.position[:, LEARNER])
    return float(np.linalg.norm((mid - start)[:, :2], axis=1).max()), float(
        np.linalg.norm((end - mid)[:, :2], axis=1).max()
    )


def test_a_heavy_learner_covers_less_ground_in_the_same_run_from_a_stop() -> None:
    assert _run_then_stop(640.0, 6, 0)[0] < _run_then_stop(60.0, 6, 0)[0]


def test_a_learner_keeps_moving_after_its_order_ends_and_a_heavy_one_stops_sooner() -> None:
    light, heavy = _run_then_stop(60.0, 30, 12)[1], _run_then_stop(640.0, 30, 12)[1]
    assert 0.0 < heavy < light


def _walk(weight: float, steps: int, goal: bool, speed: float = 0.0, dt: float = 0.1) -> list[float]:
    """The distance a bot covers in each of `steps` steps in an open field: it walks at `RUN` toward a far point
    (`goal`), or has no order, starting at `speed` along +x."""
    state = motor_state([0.0, 0.0, 0.0], 0.0)._replace(
        ground_speed=jnp.float32(speed), motion=jnp.asarray(weightmotion.curves_at(weight), jnp.float32)
    )
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))
    if goal:
        intent = intent._replace(has_move_point=jnp.bool_(True), move_point=jnp.asarray([1e5, 0.0, 0.0], jnp.float32))
        intent = intent._replace(speed=jnp.float32(RUN))
    agents, present = jnp.zeros((2, 3), jnp.float32), jnp.zeros(2, jnp.bool_)
    covered = []
    for k in range(steps):
        before = float(state.position[0])
        state = motor_step(
            state, intent, k * dt, dt, agents, present, jnp.zeros(3, jnp.float32), jnp.bool_(False), jax.random.key(0)
        )
        covered.append(float(state.position[0]) - before)
    return covered


@pytest.mark.parametrize("weight", [60.0, 350.0, 640.0])
def test_the_motor_speeds_up_by_the_curves_of_the_weight(weight: float) -> None:
    a, _, f = weightmotion.curves_at(weight)
    top = a * RUN / f
    got = _walk(weight, 5, goal=True)
    for k, d in enumerate(got):
        t0, t1 = k * 0.1, (k + 1) * 0.1
        expected = top * 0.1 + top * (math.exp(-f * t1) - math.exp(-f * t0)) / f
        assert d == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("weight", [60.0, 350.0, 640.0])
def test_the_motor_stops_by_the_deceleration_of_the_weight(weight: float) -> None:
    decel = weightmotion.curves_at(weight)[1]
    got = _walk(weight, 20, goal=False, speed=RUN)
    assert sum(got) == pytest.approx(RUN**2 / (2 * decel), rel=1e-3)
    assert got[0] == pytest.approx(RUN * 0.1 - decel * 0.1**2 / 2, rel=1e-3)


def test_the_input_is_the_kit_weight_over_the_heaviest_kit() -> None:
    state, obs = reset(jax.random.key(3), CONFIG)
    weight = kit_values.weapon_kit_weight(kit_values.load(), CONFIG.weapon)
    shown = np.asarray(obs.own_weight)
    assert shown.shape == (BATCH, 1)
    assert shown[:, 0].tolist() == pytest.approx([weight / 640.0] * BATCH)
    assert np.asarray(state.weight_motion)[0].tolist() == pytest.approx(list(weightmotion.curves_at(weight)))


def test_with_the_switch_off_the_learner_has_no_weight_and_stops_at_once() -> None:
    off = replace(CONFIG, weight_motion=False)
    state, obs = reset(jax.random.key(3), off)
    assert state.weight_motion is None
    assert obs.own_weight is None
    start = np.asarray(state.motors.position[:, LEARNER])
    for _ in range(3):
        state = step(state, idle_intents(BATCH)).state
    assert np.asarray(state.motors.position[:, LEARNER]).tolist() == start.tolist()


def test_the_trainer_input_grows_by_the_weight() -> None:
    assert trainer.feature_count(own_weight=True) == trainer.feature_count() + 1
    _, obs = reset(jax.random.key(3), CONFIG)
    assert trainer.features(obs).shape[-1] == trainer.feature_count(own_weight=True)
    assert not TrainConfig().own_weight
    with pytest.raises(ValueError, match="own_weight"):
        TrainConfig(orders=True, own_weight=True)


def test_a_trainer_environment_and_network_follow_the_switch(tmp_path: Any) -> None:
    config = TrainConfig(own_weight=True)
    assert trainer.Trainer(tmp_path, config)._env(4).weight_motion
    off = config.model_copy(update={"own_weight": False})
    assert not trainer.Trainer(tmp_path / "off", off)._env(4).weight_motion
    width = {}
    for c in (config, off):
        params = trainer.initial_params(trainer.level0_net(c), c)
        width[c.own_weight] = min(leaf.shape[0] for leaf in jax.tree.leaves(params) if leaf.ndim == 2)
    assert width[True] - width[False] == 1
