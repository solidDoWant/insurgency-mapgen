"""The scripted bots of levels 1 and 2 shoot at the enemies they see under every order that makes them walk, and a
learner's own orders still decide what the learner does.

The maps have their hull field, as in training and the exams: without one no motor plays and nothing holds a bot's
fire."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.jaxbatch import _COUNTER, JaxCheckpointRules, JaxEngagement
from mapgen.sim.jaxskills import FALL_BACK, MOVE_TO
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Action, Level1Config, Level1Env, no_action, no_orders
from mapgen.sim.level2env import Level2Config, Level2Env, Orders
from mapgen.sim.level2env import no_orders as no_level2_orders
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import GOAL_HOLD, GOAL_LEAVE, GOAL_MOVE
from tests.sim.support import load_world
from tests.sim.test_level1env import _region_world, _tables

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
HUGE = 1e6


def _level1(**changes: Any) -> Level1Env:
    config = Level1Config(
        stage=LEVEL1[1].stage,
        learners=2,
        opponents_count=2,
        rounds=2,
        episode_seconds=8.0,
        opponents="goals",
        contract=False,
        **changes,
    )
    return Level1Env(_region_world(), config, 3, explosive_tables=_tables())


def _walk(env: Level1Env, kind: int, orders: Any = None) -> Action:
    """Every bot of a team goes to the first area under a goal of `kind`."""
    base = no_action(env.learners, heads=env.config.heads)
    area = min(a.id for a in env.sim_map.areas)
    one = base._replace(kind=jnp.full_like(base.kind, kind), area=jnp.full_like(base.area, area))
    if orders is not None:
        one = one._replace(orders=orders)
    action: Action = jax.tree.map(lambda x: jnp.broadcast_to(x, (env.config.rounds, *x.shape)), one)
    return action


@pytest.mark.parametrize("kind", [MOVE_TO, FALL_BACK], ids=["move", "fall_back"])
def test_two_scripted_level1_teams_that_walk_into_each_other_lose_players(kind: int) -> None:
    env = _level1()
    lost = np.zeros(2)
    while not env.done:
        info = env.step(_walk(env, kind), _walk(env, kind))
        lost += [np.asarray(info.deaths).sum(), np.asarray(info.kills).sum()]
    assert lost.sum() > 0


def test_a_learner_that_orders_its_fire_held_and_a_crouch_on_a_move_gets_both() -> None:
    env = _level1(heads=True)
    env.batch.state["health"] = np.full_like(np.asarray(env.batch.state["health"]), HUGE)
    held = no_orders(env.learners)._replace(
        active=jnp.ones(env.learners, jnp.bool_), crouch=jnp.ones(env.learners, jnp.bool_)
    )
    team = np.asarray(env.batch.team)
    shots = np.zeros(2)
    engagement = next(i for i, h in enumerate(env.batch.hooks) if isinstance(h, JaxEngagement))
    before = np.asarray(env.batch.hook_state[engagement]["gun_clip"]).copy()
    for _ in range(60):
        env.step(_walk(env, MOVE_TO, held), _walk(env, MOVE_TO))
        clip = np.asarray(env.batch.hook_state[engagement]["gun_clip"])
        for side, of in enumerate((LEARNER_TEAM, OPPONENT_TEAM)):
            shots[side] += np.maximum(before - clip, 0)[:, team == of].sum()
        before = clip.copy()
    assert shots[0] == 0
    assert shots[1] > 0  # the scripted opponents see the learners, so there was something to shoot at
    assert np.asarray(env.batch.state["crouched"])[:, team == LEARNER_TEAM].all()


@functools.cache
def _sim() -> SimMap:
    return load_world(BSP)


def _level2(commanded: bool) -> Level2Env:
    stage = CurriculumStage("fire", Features(respawns=False, counterattacks=True, objectives="capture", stages=1))
    config = Level2Config(stage=stage, attackers=3, defenders=3, rounds=2, opponent_commanded=commanded)
    return Level2Env(_sim(), config, 3)


def _ordered(env: Level2Env, goal: int) -> Orders:
    zone = int(np.asarray(env.tables.zone)[0, 0])
    one = no_level2_orders(3)._replace(area=jnp.full(3, zone, jnp.int32), goal_kind=jnp.full(3, goal, jnp.int32))
    orders: Orders = jax.tree.map(lambda x: jnp.broadcast_to(x, (2, *x.shape)), one)
    return orders


def _lost(env: Level2Env, attack: int, defend: int | None) -> np.ndarray[Any, Any]:
    """How many attackers and defenders die in 30 s under these goals at the first objective."""
    team = np.asarray(env.batch.team)
    for _ in range(30):
        if env.done:
            break
        env.step(lambda _: _ordered(env, attack), None if defend is None else lambda _: _ordered(env, defend))
    dead = ~np.asarray(env.batch.state["alive"])
    return np.array([dead[:, team == side].sum() for side in np.unique(team)])


@pytest.mark.parametrize("goal", [GOAL_MOVE, GOAL_LEAVE], ids=["move", "leave"])
def test_two_level2_teams_with_the_same_walking_order_lose_players(goal: int) -> None:
    assert _lost(_level2(commanded=True), goal, goal).sum() > 0


def test_the_scripted_defenders_of_level2_shoot_in_a_counterattack() -> None:
    env = _level2(commanded=False)
    rules = next(i for i, h in enumerate(env.batch.hooks) if isinstance(h, JaxCheckpointRules))
    own = env.batch.hook_state[rules]
    own["phase"] = np.full_like(np.asarray(own["phase"]), _COUNTER)
    assert _lost(env, GOAL_HOLD, None)[0] > 0
