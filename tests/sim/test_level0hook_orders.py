"""How orders play out in level 1: when one reaches level 0, how far it moves a learner, and what stops it."""

from __future__ import annotations

import functools
import math
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.hullfield import build_field
from mapgen.sim.jaxbatch import step_traces
from mapgen.sim.jaxmotor import (
    IntentArrays,
)
from mapgen.sim.level0hook import (
    Level0Input,
    latency_steps,
    waits_less,
)
from mapgen.sim.level0order import (
    Order,
)
from mapgen.sim.level1env import (
    KNOB_RANGES,
    OPPONENT_TEAM,
    Level0Plug,
    Level1Env,
)
from mapgen.sim.movement import RUN_SPEED, WALK_SPEED
from tests.sim.test_hullfield import _boxes
from tests.sim.test_level0hook import _east_when_ordered, _env_of, _learner_xy, _motor, _play, _plug, _to_another_area
from tests.sim.test_level1env import _config, _region_map, _tables, no_action_batch


def _east_at_its_params(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    out, carry = _east_when_ordered()(None, carry, own, order)
    return out._replace(speed=params["speed"]), carry


def test_envs_share_the_steps_of_equal_params_and_play_other_params_as_they_are() -> None:
    def moved(speed: float) -> tuple[float, int]:
        before = step_traces()
        plug = Level0Plug(_east_at_its_params, {"speed": jnp.float32(speed)})
        start = _learner_xy(_play(plug, ticks=0))
        return float(np.abs(_learner_xy(_play(plug, ticks=6, goes=True)) - start).max()), step_traces() - before

    run, _ = moved(RUN_SPEED)
    again, traces = moved(RUN_SPEED)
    walk, others = moved(WALK_SPEED)
    assert again == run
    assert traces == 0
    assert others > 0
    assert 0.0 < walk < run


def test_a_run_order_covers_more_ground_than_a_walk_order() -> None:
    covered = []
    for name in ("walk east when ordered", "east when ordered"):
        env = _play(_plug(name), ticks=6, goes=True)
        before = _play(_plug(name), ticks=0)
        covered.append(np.linalg.norm(_learner_xy(env) - _learner_xy(before), axis=-1))
    walk, run = covered
    assert (walk > 10.0).all(), walk
    assert (run > walk * 1.5).all(), (walk, run)


def test_an_area_order_reaches_a_learned_level0_with_a_move_point() -> None:
    env = _env_of(_plug("east when it has a move point"))
    start = _learner_xy(env)
    action = _to_another_area(env)
    for _ in range(8):
        env.step(action)
    assert (np.abs(_learner_xy(env) - start) > 1.0).any()


def _opponent_rows(env: Level1Env) -> np.ndarray[Any, Any]:
    return np.flatnonzero(np.asarray(env.batch.team) == OPPONENT_TEAM)


def _stand_and_look(opponents: str, ticks: int = 6) -> Level1Env:
    env = _env_of(_plug("scripted"), opponents=opponents)
    for _ in range(ticks):
        env.step(no_action_batch(env))
    return env


def test_a_passive_opponent_holds_its_fire_and_a_shooting_one_does_not() -> None:
    # Long enough for the slowest reaction time that a bot is drawn (`KNOB_RANGES`): until then it holds its fire.
    ticks = math.ceil(KNOB_RANGES["reaction_time"][1] / TICK) + 3
    opened, lives = {}, {}
    for opponents in ("passive", "shooting"):
        env = _env_of(_plug("scripted"), opponents=opponents)
        rows, held = _opponent_rows(env), []
        for _ in range(ticks):
            env.step(no_action_batch(env))
            held.append(np.asarray(env.batch.state["fire_hold"])[:, rows])
        opened[opponents] = ~np.asarray(held).all(axis=0)
        lives[opponents] = np.asarray(env.batch.state["alive"])[:, rows]
    assert not opened["passive"].any()
    # A bot may die before it has reacted.
    assert (opened["shooting"] | ~lives["shooting"]).all()
    assert opened["shooting"].sum() > 1


def test_a_passive_opponent_with_no_walk_stays_where_it_stands() -> None:
    env = _stand_and_look("passive", ticks=0)
    # Off the centre of its area, where a bot that walked to its area's centre would show.
    env.batch.positions[:, _opponent_rows(env), 1] += 30.0
    start = np.asarray(env.batch.positions)[:, _opponent_rows(env)].copy()
    for _ in range(10):
        env.step(no_action_batch(env))
    end = np.asarray(env.batch.positions)[:, _opponent_rows(env)]
    assert np.allclose(end[..., :2], start[..., :2], atol=1e-3)


def _first_moves(latency: float) -> tuple[np.ndarray[Any, Any], Level1Env]:
    """R x L: the step at which each learner first moves (-1: never), and the env."""
    env = _env_of(_plug("east when ordered"), order_latency=latency)
    start = _learner_xy(env)
    action = _to_another_area(env)
    first = np.full(start.shape[:-1], -1)
    for step in range(6):
        env.step(action)
        moved = (np.abs(_learner_xy(env) - start) > 1.0).any(axis=-1)
        first = np.where((first < 0) & moved, step, first)
    return first, env


@pytest.mark.parametrize("latency", [0.0, 0.0625, 0.1, 0.25])
def test_an_order_first_moves_the_learner_after_the_order_latency(latency: float) -> None:
    moved, env = _first_moves(latency)
    steps = latency_steps(latency, 0.1)
    early = waits_less(env.batch.keys, len(env.batch.team), steps)[:, : moved.shape[1]]
    assert np.array_equal(moved, math.ceil(steps) - early)
    if latency == 0.0625:
        assert set(moved.ravel().tolist()) == {0, 1}


@functools.cache
def _run_east_at_a_wall() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The learners' places (steps + 1 x R x L x 2) while they run east for six steps, and their velocities before
    and after the last one. A wall stands 30 units east of the first learner's spawn in the first round (512.5, 0);
    every other way is clear."""
    ground = (-800.0, -300.0, -20.0, 800.0, 300.0, 0.0)
    wall = (545.0, -300.0, 0.0, 565.0, 300.0, 200.0)
    field = build_field(_boxes(ground, wall), np.array([-780.0, -280.0, 780.0, 280.0]), (-100.0, 300.0))
    config = _config(1)
    plug = _plug("east when ordered")
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables(), level0=plug, hull_field=field)
    places, velocities = [_learner_xy(env).copy()], []
    action = _to_another_area(env)
    for _ in range(6):
        env.step(action)
        places.append(_learner_xy(env).copy())
        velocities.append(np.array(_motor(env).walk.velocity)[:, : env.learners])
    return np.stack(places), np.stack(velocities[-2:])


def test_an_order_through_a_wall_stops_the_learner_at_the_wall() -> None:
    places, _ = _run_east_at_a_wall()
    start, moved = places[0], places[-1][..., 0] - places[0][..., 0]
    # Five steps from a stand: about 66 units east in the open, stopped by the wall's west face.
    assert (moved[:, 1] > 45.0).all(), moved
    assert (start[:, 0, 0] + moved[:, 0] < 545.0 - 10.0).all(), moved


def test_a_learner_that_a_wall_stops_in_level_1_keeps_only_the_speed_it_made() -> None:
    places, (before, velocity) = _run_east_at_a_wall()
    made = (places[-1] - places[-2]) / TICK
    np.testing.assert_allclose(velocity[0, 0], made[0, 0], atol=0.5)
    # The others keep the speed at the end of the tick. The way they made is the mean over it, so it lies between the
    # speeds at its start and its end.
    low, high = np.minimum(before, velocity), np.maximum(before, velocity)
    open_way = np.ones(made.shape[:2], bool)
    open_way[0, 0] = False
    assert (made[open_way] >= low[open_way] - 0.05).all(), (before, made, velocity)
    assert (made[open_way] <= high[open_way] + 0.05).all(), (before, made, velocity)
    # Only the first learner of the first round meets the wall, head-on: no speed is left toward it.
    toward_wall = velocity[..., 0].ravel()
    assert abs(toward_wall[0]) < 1.0, velocity
    assert toward_wall[1:].tolist() == pytest.approx([RUN_SPEED] * (toward_wall.size - 1), rel=0.01)
