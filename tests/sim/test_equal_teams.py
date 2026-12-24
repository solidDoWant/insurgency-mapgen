"""On a mirrored map, two teams with the same orders and the same guns lose equally often."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level2env
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxprotection import JaxSpawnProtection
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.kits import kit_guns
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, Orders, no_orders, sample_episode
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.ordercontract import GOAL_HOLD
from tests.sim.support import on_motor, with_rays_like_nav

SIDE = 4
# A fight is won by a wide margin either way, so the mean of few rounds says little. With this many the control case is
# 18 standard errors from equal.
ROUNDS = 384
ATTACK, DEFEND = 2, 3


def _duel() -> SimMap:
    """The two spawns, 512 units apart in sight of each other, and an objective far from both that nobody sees."""
    spots = {1: (0.0, -256.0), 2: (0.0, 256.0), 3: (3000.0, 0.0)}
    areas = tuple(
        SimArea(
            i,
            (x, y, 0.0),
            0,
            ((x - 60, y - 60, 0), (x + 60, y - 60, 0), (x + 60, y + 60, 0), (x - 60, y + 60, 0)),
            None,
        )
        for i, (x, y) in spots.items()
    )
    ways = ((1, 2, 512.0), (1, 3, 3011.0), (2, 3, 3011.0))
    edges = tuple(SimEdge(a, b, d, d / 220.0, "walk") for s, t, d in ways for a, b in ((s, t), (t, s)))
    stage = SimStage(
        0,
        SimObjective("capture_zone", (*spots[3], 0.0), (3,)),
        SimZone("a", ATTACK, ((*spots[1], 0.0),), (1,)),
        SimZone("d", DEFEND, ((*spots[2], 0.0),), (2,)),
    )
    sees = visibility_matrix(list(spots), {1: [2], 2: [1], 3: []})
    return with_rays_like_nav(SimMap("duel", ATTACK, areas, edges, sees, (stage,)))


def _hold(area: int) -> Orders:
    base = no_orders(SIDE)
    one = base._replace(area=jnp.full(SIDE, area, jnp.int32), goal_kind=jnp.full(SIDE, GOAL_HOLD, jnp.int32))
    held: Orders = jax.tree.map(lambda x: jnp.broadcast_to(x, (ROUNDS, *x.shape)), one)
    return held


def _fight(monkeypatch: pytest.MonkeyPatch, defenders_health: float = 100.0) -> Level2Env:
    """Two teams of level 2 with the same guns and the same skill, each ordered to hold its spawn."""
    for name in ("attacker_weapons", "defender_weapons"):
        monkeypatch.setattr(level2env, name, lambda count: ["weapon_akm"] * count)
    # The game protects one side only, in its spawn.
    monkeypatch.setattr(
        level2env, "JaxSpawnProtection", lambda s: JaxSpawnProtection(replace(s, spawn_protect_time=0.0))
    )
    config = Level2Config(
        stage=LEVEL2_STAGES[1],
        attackers=SIDE,
        defenders=SIDE,
        rounds=ROUNDS,
        opponent_commanded=True,
        time_limit=60.0,
    )
    # The seed draws a strong and a weak team. Here all bots have the middle skill, at which every habit is 1.
    episode = replace(sample_episode(config, 3), composition="mixed", skill=(0.5,) * (2 * SIDE))
    env = Level2Env(_duel(), config, 3, episode=episode)
    health: Any = np.array(env.batch.state["health"])
    health[:, SIDE:] = defenders_health
    env.batch.state["health"] = health
    # The attackers draw their guns in the freeze before a round, and the bot team when the round begins. Here every gun
    # is in hand and racked, so neither side fires first.
    guns = env.batch.hook_state[next(i for i, h in enumerate(env.batch.hooks) if isinstance(h, JaxEngagement))]
    guns["gun_wait"] = np.zeros_like(np.asarray(guns["gun_wait"]))
    guns["gun_racked"] = np.ones_like(np.asarray(guns["gun_racked"]))
    # The bots start at random points of their spawn. Here each team stands in a row, 30 units apart, as the other one
    # does after a turn by 180 degrees.
    positions: Any = np.array(env.batch.positions)
    across = np.array([-45.0, -15.0, 15.0, 45.0], np.float32)
    positions[:, :SIDE, :2] = np.stack([across, np.full(SIDE, -256.0)], axis=1)
    positions[:, SIDE:, :2] = np.stack([-across, np.full(SIDE, 256.0)], axis=1)
    env.batch.state["positions"] = positions
    env.set_orders(_hold(1), side="attack")
    env.set_orders(_hold(2), side="defend")
    return env


@pytest.mark.parametrize("defenders_health", [100.0, 300.0])
def test_neither_side_of_level_2_wins_a_fight_of_equal_teams(
    monkeypatch: pytest.MonkeyPatch, defenders_health: float
) -> None:
    # The second case is the control: a side with an advantage shows. Less health is hardly a disadvantage, because most
    # hits kill a bot with full health too.
    env = _fight(monkeypatch, defenders_health)
    for _ in range(120):
        env.batch.step()
    dead = (~np.asarray(env.batch.alive)).reshape(ROUNDS, 2, SIDE).sum(axis=2)
    assert dead.mean() > 1.0
    lead = (dead[:, 0] - dead[:, 1]).astype(float)
    # Three standard errors of the mean difference between two equal teams.
    fair = abs(lead.mean()) < 3.0 * lead.std() / np.sqrt(ROUNDS)
    assert bool(fair) == (defenders_health == 100.0)


def test_the_body_of_a_standing_bot_stays_where_it_looks_when_its_target_dies(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _fight(monkeypatch)
    for _ in range(30):
        start = np.array(env.batch.positions)
        env.batch.step()
        stood = np.asarray(env.batch.alive) & (np.asarray(env.batch.positions) == start).all(axis=-1)
        body, view = np.asarray(env.batch.state["body_yaw"]), np.asarray(env.batch.state["view"])[..., 0]
        np.testing.assert_allclose(body[stood], view[stood], atol=1e-3)
    assert (~np.asarray(env.batch.alive)).any()
    assert stood.any()


def test_the_scripted_attackers_and_defenders_open_fire_in_the_same_tick() -> None:
    sim = _duel()
    batch = JaxBatch(
        sim,
        [
            *(AgentSpec(ATTACK, ((1,),)) for _ in range(2)),
            *(AgentSpec(DEFEND, ((2,),)) for _ in range(2)),
        ],
        seed=3,
        rounds=2,
        time_limit=20.0,
        hooks=(
            on_motor(scripted_policies(sim, attackers=ATTACK, defenders=DEFEND), (ATTACK, DEFEND)),
            JaxEngagement(["rifle"] * 4, guns=kit_guns(["weapon_akm"] * 4)),
        ),
        ends_on_arrival=False,
    )
    # Every bot has its gun in hand and racked, so the reaction alone decides when it fires.
    guns = batch.hook_state[1]
    guns["gun_wait"] = np.zeros_like(np.asarray(guns["gun_wait"]))
    guns["gun_racked"] = np.ones_like(np.asarray(guns["gun_racked"]))
    first = np.full(4, -1)
    for tick in range(20):
        batch.step()
        fired = np.asarray(batch.hook_state[1]["gun_shots"])[0] > 0
        first = np.where((first < 0) & fired, tick, first)
    assert (first >= 0).all()
    assert len(set(first.tolist())) == 1
