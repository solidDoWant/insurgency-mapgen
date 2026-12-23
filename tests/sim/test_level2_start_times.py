"""A level-2 order of any kind waits until its start time, set by a delay or by a sync with another group."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim.level2env import KNOB_RANGES, LEVEL2_STAGES, Level2Config, Level2Env, Orders, no_orders
from mapgen.sim.level2policy import SLOTS
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.map import SimObjective, SimStage, SimZone
from mapgen.sim.ordercontract import (
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_STATUS_BLOCKED,
    GOAL_STATUS_IN_PROGRESS,
    GOAL_TAKE,
)
from tests.sim import parity_world as world
from tests.sim.test_hull_clip import SIDE

NEAR, FAR, GOAL, ENEMY = 2 * SIDE, 4 * SIDE, 2 * SIDE + 2, SIDE * SIDE - 1
DELAY = 2.0
KNOBS = {**KNOB_RANGES, **dict.fromkeys(("latency", "report_delay", "report_drop", "sync_jitter"), (0.0, 0.0))}


@functools.cache
def _start(sees: bool) -> tuple[Level2Env, Any]:
    """Two attackers in the yard, at two walks and at four walks from the goal area, and the state before any order."""
    source = world.yard(sees=sees)
    # The walk times of a real map are running times.
    edges = tuple(replace(e, seconds=e.distance / RUN_SPEED) for e in source.sim.edges)
    nav = replace(source.sim, edges=edges)
    centre = {a.id: tuple(float(x) for x in a.center) for a in nav.areas}
    stage = SimStage(
        0,
        SimObjective("capture_zone", centre[GOAL], (GOAL, GOAL + 1)),  # ty: ignore[invalid-argument-type]
        SimZone("attack", 2, (centre[NEAR], centre[FAR]), (NEAR, FAR)),  # ty: ignore[invalid-argument-type]
        SimZone("defend", 3, (centre[ENEMY],), (ENEMY,)),  # ty: ignore[invalid-argument-type]
    )
    env = Level2Env(
        replace(nav, attacking_team=2, stages=(stage,)),
        Level2Config(stage=LEVEL2_STAGES[1], attackers=2, defenders=1, rounds=1, knob_ranges=KNOBS),
        3,
        hull_field=world.field_of(source),
    )
    return env, env.save()


def _fresh(sees: bool = False) -> Level2Env:
    env, saved = _start(sees)
    env.load(saved)
    return env


def _order(**fields: Any) -> Orders:
    """One round's orders for the two attackers: each in a group of its own, and `fields` (a value for each)."""
    base = jax.tree.map(lambda v: np.asarray(v)[None].copy(), no_orders(2))
    given = {name: np.asarray([value], getattr(base, name).dtype) for name, value in fields.items()}
    orders: Orders = base._replace(group=np.asarray([[0, 1]], np.int32), **given)
    return orders


def _path(env: Level2Env, ticks: int) -> np.ndarray[Any, Any]:
    out = [np.asarray(env.batch.positions)[0, :2].copy()]
    for _ in range(ticks):
        env.tick()
        out.append(np.asarray(env.batch.positions)[0, :2].copy())
    return np.asarray(out)


def _leaves(path: np.ndarray[Any, Any], bot: int = 0) -> float:
    """The seconds until the bot first moved."""
    moved = np.linalg.norm(path[:, bot] - path[0, bot], axis=-1) > 1.0
    assert moved.any(), "the bot never moved"
    return float(np.argmax(moved)) * world.TICK


ORDERS = {
    "take-route": {"goal_kind": GOAL_TAKE, "area": GOAL, "route": 0},
    "take": {"goal_kind": GOAL_TAKE, "area": GOAL, "route": -1},
    "move": {"goal_kind": GOAL_MOVE, "area": GOAL, "route": -1},
    "hold": {"goal_kind": GOAL_HOLD, "area": GOAL, "route": -1},
    "leave": {"goal_kind": GOAL_LEAVE, "area": NEAR, "route": -1},
}


@pytest.mark.parametrize("name", list(ORDERS))
def test_an_order_of_each_kind_waits_for_its_delay_and_for_its_sync(name: str) -> None:
    both = {field: (value, value) for field, value in ORDERS[name].items()}
    left = {}
    for way, extra in {
        "now": {},
        "delay": {"start_delay": (DELAY, DELAY)},
        # The second attacker moves to an area as far from it as the first one's goal is, and starts late.
        "sync": {"start_delay": (0.0, DELAY), "sync_with": (1, -1)},
    }.items():
        env = _fresh()
        env.set_orders(_order(**{**both, **extra}))
        left[way] = _leaves(_path(env, 60))
    assert left["now"] <= 0.5
    assert left["delay"] == pytest.approx(left["now"] + DELAY, abs=0.11)
    assert left["sync"] >= DELAY


def test_two_groups_at_different_distances_with_a_sync_arrive_together() -> None:
    env = _fresh()
    env.set_orders(_order(goal_kind=(GOAL_MOVE,) * 2, area=(GOAL,) * 2, sync_with=(1, -1)))
    path = _path(env, 60)
    # Inside the area of the goal.
    there = np.abs(path[..., :2] - np.asarray(env.batch.positions)[0, :2, :2]).max(axis=-1) < 48.0
    arrived = np.argmax(there, axis=0) * world.TICK
    assert arrived.min() > 0.5
    assert abs(arrived[0] - arrived[1]) <= world.TICK + 1e-6


def test_a_waiting_bot_goes_on_with_its_last_order() -> None:
    env = _fresh()
    env.set_orders(_order(goal_kind=(GOAL_MOVE,) * 2, area=(GOAL,) * 2))
    _path(env, 3)
    env.set_orders(_order(goal_kind=(GOAL_MOVE,) * 2, area=(NEAR,) * 2, start_delay=(DELAY,) * 2))
    path = _path(env, 40)[:, 0, 1]
    # It finishes the walk to the goal in the wait, then turns back.
    assert path[int(DELAY / world.TICK) - 1] == pytest.approx(192.0, abs=2.0)
    assert path[-1] < 96.0


def test_a_waiting_bot_shoots_an_enemy_that_shows_up() -> None:
    env = _fresh(sees=True)
    env.set_orders(_order(goal_kind=(GOAL_TAKE,) * 2, area=(GOAL,) * 2, start_delay=(30.0,) * 2))
    for _ in range(40):
        env.tick()
        if float(np.asarray(env.batch.state["health"])[0, 2]) < 100.0:
            return
    raise AssertionError("no attacker hit the enemy in sight while it waited")


def test_every_area_the_commander_can_name_is_one_a_bot_walks_to() -> None:
    env = _fresh()
    zone = [int(a) for a in np.asarray(env.tables.zone)[0][:SLOTS] if a >= 0]
    assert len(zone) == 2
    env.set_orders(_order(goal_kind=(GOAL_MOVE,) * 2, area=(zone[1],) * 2))
    _path(env, 60)
    assert int(env.batch.area_ids[0, 0]) == zone[1]


def test_an_order_to_an_area_that_no_walk_goes_to_reports_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    env, lost = _fresh(), ENEMY - 1
    # The routes and hold places of the small yard name every area, so one is taken out.
    monkeypatch.setattr(env, "_walkable", env._walkable - {lost})
    env.memory.put_tables(env._order_tables())
    env.set_orders(_order(goal_kind=(GOAL_MOVE,) * 2, area=(GOAL, lost)))
    env.tick()
    status = np.asarray(env.observation().goal_status)[0]
    assert status.tolist() == [GOAL_STATUS_IN_PROGRESS, GOAL_STATUS_BLOCKED]
