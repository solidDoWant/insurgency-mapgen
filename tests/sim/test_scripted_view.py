"""A scripted bot of level 1 turns to its enemy, whatever the learners do with their own views."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level0order import to_intents
from mapgen.sim.level1env import LEARNER_TEAM
from mapgen.sim.settings import PositionNoise
from tests.sim import parity_world as world
from tests.sim.test_level1_combat import MANY, _env, _forget, _look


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
    # A bot aims beside its target by the aim error it drew for it.
    hook = next(h for h in env.batch.hooks if isinstance(h, Level0Hook))
    own = env.batch.hook_state[env.batch.hooks.index(hook)]
    motor = jax.tree_util.tree_unflatten(hook._tree, [own[name] for name in hook._names])["motor"]
    assert abs(off - float(np.asarray(motor.error)[0, 1, 0])) < 5.0


def test_a_scripted_bot_starts_with_its_view_to_the_side_of_its_enemies() -> None:
    env = _env(MANY, position_noise=PositionNoise())
    env.step(None)
    state, team = env.batch.state, np.asarray(env.batch.team)
    places, yaw = np.asarray(state["positions"])[0], np.asarray(state["view"])[0, :, 0]
    for bot in np.flatnonzero(team != LEARNER_TEAM):
        gap = places[team == LEARNER_TEAM].mean(axis=0) - places[bot]
        assert abs(_turn(yaw[bot], np.degrees(np.arctan2(gap[1], gap[0])))) < 15.0


def test_a_scripted_bot_with_nobody_in_sight_turns_to_where_it_last_saw_an_enemy() -> None:
    env = _env(MANY, position_noise=PositionNoise())
    env.step(None)
    batch, team = env.batch, np.asarray(env.batch.team)
    bot, enemy = int(np.flatnonzero(team != LEARNER_TEAM)[0]), int(np.flatnonzero(team == LEARNER_TEAM)[0])
    alive = np.asarray(batch.state["alive"]).copy()
    alive[:, team == LEARNER_TEAM] = False
    x, y, z = (float(v) for v in np.asarray(batch.state["positions"])[0, bot])
    for _ in range(20):
        # Nobody is left to see. The bot saw an enemy behind its back, and has no enemy of the first step to turn to.
        batch.state["alive"] = alive.copy()
        for name in ("turn_until", "turn_enemy"):
            batch.state[name] = np.full_like(np.asarray(batch.state[name]), -1)
        _forget(env)
        # Nor does it turn to an enemy that it did see in the first step.
        batch.state["turn_until"] = np.full(alive.shape, -1, np.int32)
        _look(env, bot, enemy, (x, y + 500.0, z), tick=batch.tick)
        batch.step()
    assert abs(_turn(float(np.asarray(batch.state["view"])[0, bot, 0]), 90.0)) < 10.0


@pytest.mark.parametrize("told", ["remembered", "turned"])
def test_a_scripted_bot_looks_level_at_a_place_near_by_on_its_own_floor(told: str) -> None:
    env = _env(MANY, position_noise=PositionNoise())
    env.step(None)
    batch, team = env.batch, np.asarray(env.batch.team)
    bot, enemy = int(np.flatnonzero(team != LEARNER_TEAM)[0]), int(np.flatnonzero(team == LEARNER_TEAM)[0])
    alive = np.asarray(batch.state["alive"]).copy()
    alive[:, team == LEARNER_TEAM] = False
    hook = next(h for h in batch.hooks if isinstance(h, Level0Hook))
    for _ in range(20):
        batch.state["alive"] = alive.copy()
        x, y, z = (float(v) for v in np.asarray(batch.state["positions"])[0, bot])
        place = (x, y + 60.0, z)
        _forget(env)
        until, points = np.full(alive.shape, -1, np.int32), np.asarray(batch.state["turn_point"]).copy()
        batch.state["turn_enemy"] = np.full_like(np.asarray(batch.state["turn_enemy"]), -1)
        if told == "turned":
            until[0, bot], points[0, bot] = batch.tick + 5, place
        else:
            _look(env, bot, enemy, place, tick=batch.tick)
        batch.state["turn_until"], batch.state["turn_point"] = until, points
        batch.step()
    own = batch.hook_state[batch.hooks.index(hook)]
    motor = jax.tree_util.tree_unflatten(hook._tree, [own[name] for name in hook._names])["motor"]
    row = int(np.flatnonzero(np.asarray(hook._players) == bot)[0])
    assert abs(_turn(float(np.asarray(motor.yaw)[0, row]), 90.0)) <= 31.0
    # What is left is the aim error that it drew for this place.
    assert float(np.asarray(motor.pitch - motor.error[..., 1])[0, row]) == pytest.approx(0.0, abs=3.0)


def _looks_until(apart: float, **changed: Any) -> int | None:
    """The ticks for which a bot that sees nobody looks to an enemy `apart` units away; None when it does not.
    `changed`: what differs from two quiet players with an open line between them."""
    tick, nobody = 1000, np.zeros((2, 2), bool)
    line = changed.pop("line", True)
    state = {
        "positions": np.asarray([[0.0, 0.0, 0.0], [apart, 0.0, 0.0]], np.float32),
        "turn_point": np.full((2, 3), -1.0, np.float32),
        "turn_until": np.full(2, -1),
        "turn_enemy": np.asarray([1, -1]),
        "turn_steps": np.zeros(2, bool),
        "shot_db": np.full(2, 160.0, np.float32),
        "fired_at": np.full(2, -1),
        "own_shot_tick": np.full(2, -1),
        "enemy_tick": np.full(2, -1),
        "reached": nobody,
        "alive": np.ones(2, bool),
        "respawned": np.zeros(2, bool),
        **{name: np.asarray(value) for name, value in changed.items()},
    }
    # Both stand, so neither hears a step.
    state.setdefault("turn_from", state["positions"])
    batch: Any = SimpleNamespace(_enemies=jnp.asarray(~np.eye(2, dtype=bool)))
    out = JaxBatch._turns(batch, jax.tree.map(jnp.asarray, state), jnp.full((2, 2), line), jnp.asarray(nobody), tick)
    until = int(out["turn_until"][0])
    if until < tick:
        return None
    assert np.asarray(out["turn_point"])[0].tolist() == [apart, 0.0, 0.0]
    return until - tick


def test_a_scripted_bot_turns_its_head_for_the_times_and_the_distance_of_the_server_library() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    (read,) = (r["expected"] for r in golden["static_reads"] if r["name"] == "bot.head_turns")
    ticks = {name: value / TICK for name, value in read.items()}
    # Times end on a tick, so they are right to within one.
    assert _looks_until(500.0, reached=[[False, False], [True, False]]) == pytest.approx(ticks["hit_seconds"], abs=1)
    assert _looks_until(500.0, fired_at=[-1, 0]) == pytest.approx(ticks["shot_seconds"], abs=1)
    assert _looks_until(500.0, fired_at=[-1, 0], line=False) is None
    # A bot that fired itself a moment ago does not turn to a shot.
    fight = round(ticks["combat_seconds"])
    assert _looks_until(500.0, fired_at=[-1, 0], own_shot_tick=[1000 - fight, -1]) is None
    assert _looks_until(500.0, fired_at=[-1, 0], own_shot_tick=[999 - fight, -1]) is not None
    lost, far = round(ticks["lost_seconds"]), read["lost_range"]
    assert _looks_until(far, enemy_tick=[1001 - lost, -1]) is not None
    assert _looks_until(far, enemy_tick=[1000 - lost, -1]) is None
    assert _looks_until(far + 1.0, enemy_tick=[1001 - lost, -1]) is None
    assert _looks_until(far, enemy_tick=[1001 - lost, -1], line=False) is None


def test_a_quiet_scripted_bot_does_not_turn_its_head() -> None:
    assert _looks_until(100.0) is None
