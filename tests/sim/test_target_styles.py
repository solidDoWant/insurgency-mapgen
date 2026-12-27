"""The level-0 target's movement styles: what each asks of the motor, the draw, and the play in the environment."""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import aimexam, level0env, target_styles
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.level0env import Level0Config, Observation, Rollout
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.target_styles import (
    CROUCH,
    DIRECTION_CHANGE,
    SPRINT_BURST,
    STEADY,
    STOP_AND_GO,
    STRAFE,
    STYLES,
)

ORIGIN = jnp.zeros(3, jnp.float32)
AHEAD = jnp.asarray([500.0, 0.0, 0.0], jnp.float32)
BEHIND = jnp.asarray([-500.0, 0.0, 0.0], jnp.float32)


def _command(style: int, time: float, timing: float = 0.0) -> tuple[np.ndarray, bool, bool, float]:
    point, moving, crouch, speed = target_styles.target_command(
        jnp.int32(style), jnp.float32(timing), jnp.float32(time), ORIGIN, AHEAD, BEHIND
    )
    return np.asarray(point), bool(moving), bool(crouch), float(speed)


def test_steady_runs_to_the_next_route_point_at_full_speed() -> None:
    point, moving, crouch, speed = _command(STEADY, 0.3)
    assert np.allclose(point, AHEAD)
    assert moving
    assert not crouch
    assert np.isnan(speed)


def test_strafe_jiggle_switches_sides_every_period() -> None:
    # timing 0 gives the shortest period, 0.2 s; timing 1 the longest, 1.0 s.
    first = _command(STRAFE, 0.1)[0][1]
    second = _command(STRAFE, 0.3)[0][1]
    assert first * second < 0
    assert abs(first) > 1.0
    long_first, long_second = _command(STRAFE, 0.9, 1.0)[0][1], _command(STRAFE, 1.1, 1.0)[0][1]
    assert long_first * long_second < 0
    assert _command(STRAFE, 0.1, 1.0)[0][1] == _command(STRAFE, 0.9, 1.0)[0][1]


def test_stop_and_go_halts_in_the_second_half_of_each_cycle() -> None:
    assert _command(STOP_AND_GO, 0.4)[1]
    assert not _command(STOP_AND_GO, 0.6)[1]
    assert _command(STOP_AND_GO, 1.2)[1]


def test_crouch_style_crouches_every_other_interval() -> None:
    assert not _command(CROUCH, 0.2)[2]
    assert _command(CROUCH, 0.7)[2]
    assert not _command(CROUCH, 1.2)[2]
    assert not _command(STEADY, 0.7)[2]


def test_direction_change_heads_back_along_the_route_in_the_reversed_half() -> None:
    assert np.allclose(_command(DIRECTION_CHANGE, 0.3)[0], AHEAD)
    assert np.allclose(_command(DIRECTION_CHANGE, 0.9)[0], BEHIND)


def test_sprint_burst_alternates_the_run_speed_with_a_walk() -> None:
    assert np.isnan(_command(SPRINT_BURST, 0.4)[3])
    walk = _command(SPRINT_BURST, 1.2)[3]
    assert 0.0 < walk < RUN_SPEED


def test_draw_covers_every_style_and_repeats_for_the_same_key() -> None:
    styles, timing = target_styles.draw(jax.random.key(3), 64)
    again = target_styles.draw(jax.random.key(3), 64)
    assert styles.shape == (64, target_styles.SEGMENTS)
    assert set(np.unique(np.asarray(styles))) == set(range(len(STYLES)))
    assert bool(jnp.all(styles == again[0]))
    assert bool(jnp.all(timing == again[1]))
    assert float(timing.min()) >= 0.0
    assert float(timing.max()) < 1.0
    # Some episodes keep one style and some switch.
    switches = np.asarray((styles[:, 1:] != styles[:, :-1]).sum(axis=1))
    assert (switches > 0).any()


def _play(kind: str, seconds: float = 6.0) -> tuple[np.ndarray, Rollout]:
    config = replace(Level0Config(batch=24, episode_seconds=seconds), holdout=True)
    kinds = jnp.full(config.batch, aimexam.KINDS.index(kind), jnp.int32)
    state, _ = aimexam.reset_kinds(jax.random.key(5), config, kinds)
    positions, infos = [np.asarray(state.motors.position[:, 1])], []
    for _ in range(config.steps):
        result = level0env.step(state, jax.tree.map(lambda a: jnp.repeat(a, config.batch, 0), idle_intents(1)))
        state = result.state
        positions.append(np.asarray(state.motors.position[:, 1]))
        infos.append(result.info)
    info = jax.tree.map(lambda *xs: jnp.stack(xs), *infos)
    observations, actions = mock.Mock(spec=Observation), mock.Mock(spec=IntentArrays)
    return np.stack(positions), Rollout(observations, actions, None, info)


def test_no_style_moves_the_target_faster_than_a_player() -> None:
    positions, _ = _play("moving")
    moved = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    assert moved.max() <= RUN_SPEED * 0.1 * 1.001


def test_the_moving_target_shows_several_styles_and_a_static_one_stays_put() -> None:
    positions, played = _play("moving")
    assert len(np.unique(np.asarray(played.info.style))) >= 4
    assert np.linalg.norm(positions[-1] - positions[0], axis=-1).max() > 1.0
    still, static = _play("static")
    assert np.allclose(still, still[0])
    assert (np.asarray(static.info.style) == STEADY).all()


def test_exam_reports_the_hit_rate_of_each_style() -> None:
    _, played = _play("moving")
    rates = aimexam.style_hit_rates(played)
    assert list(rates) == list(STYLES)
    played_styles = set(np.unique(np.asarray(played.info.style)).tolist())
    for index, name in enumerate(STYLES):
        assert (rates[name] is not None) == (index in played_styles)
