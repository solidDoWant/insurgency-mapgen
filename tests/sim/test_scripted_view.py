"""A scripted bot of level 1 turns to its enemy, whatever the learners do with their own views."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.level0order import to_intents
from mapgen.sim.level1env import LEARNER_TEAM
from mapgen.sim.settings import PositionNoise
from tests.sim import parity_world as world
from tests.sim.test_level1_combat import MANY, _env


def _turn(yaw: float, wanted: float) -> float:
    """The degrees from `wanted` to `yaw`, the short way."""
    return float((yaw - wanted + 180.0) % 360.0 - 180.0)


def test_a_scripted_opponent_turns_to_a_learner_that_turns_its_own_view() -> None:
    def hold_view(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
        del params, own
        return to_intents(order)._replace(view_change=jnp.zeros(2, jnp.float32)), carry

    source = world.yard(sees=True)
    env = world.level1_env(source, world.FLOOR_START, hold_view)
    stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    for _ in range(30):
        env.batch.state["health"] = np.full((1, 2), 1e6, np.float32)
        env.step(stay)
    learner, enemy = np.asarray(env.batch.state["positions"])[0]
    wanted = np.degrees(np.arctan2(learner[1] - enemy[1], learner[0] - enemy[0]))
    off = (float(np.asarray(env.batch.state["view"])[0, 1, 0]) - wanted + 180.0) % 360.0 - 180.0
    assert abs(off) < 5.0


def test_a_scripted_bot_starts_with_its_view_to_the_side_of_its_enemies() -> None:
    env = _env(MANY, position_noise=PositionNoise())
    env.step(None)
    state, team = env.batch.state, np.asarray(env.batch.team)
    places, yaw = np.asarray(state["positions"])[0], np.asarray(state["view"])[0, :, 0]
    for bot in np.flatnonzero(team != LEARNER_TEAM):
        gap = places[team == LEARNER_TEAM].mean(axis=0) - places[bot]
        assert abs(_turn(yaw[bot], np.degrees(np.arctan2(gap[1], gap[0])))) < 15.0


def test_a_scripted_bot_with_nobody_in_sight_turns_to_the_fire_it_heard() -> None:
    env = _env(MANY, position_noise=PositionNoise())
    env.step(None)
    batch = env.batch
    bot = int(np.flatnonzero(np.asarray(batch.team) != LEARNER_TEAM)[0])
    alive = np.asarray(batch.state["alive"]).copy()
    alive[:, np.asarray(batch.team) == LEARNER_TEAM] = False
    for _ in range(20):
        # Nobody is left to see. The bot heard a shot from behind its back.
        place = np.asarray(batch.state["positions"])[:, bot]
        batch.state["alive"] = alive.copy()
        tick = np.asarray(batch.state["view_heard_tick"]).copy()
        point = np.asarray(batch.state["view_heard_point"]).copy()
        tick[:, bot], point[:, bot] = batch.tick, place + np.asarray([0.0, 500.0, 0.0], np.float32)
        batch.state["view_heard_tick"], batch.state["view_heard_point"] = tick, point
        batch.step()
    assert abs(_turn(float(np.asarray(batch.state["view"])[0, bot, 0]), 90.0)) < 10.0
