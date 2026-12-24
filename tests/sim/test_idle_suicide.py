"""A bot of the game that is idle for 60 s where no living enemy can see its area dies by its own hand and is back at
once (`mapgen.sim.jaxstock`, ``IDLE_KILL``)."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from mapgen.sim import jaxstock
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxPolicies
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.jaxstock import StockState, stock_policies
from tests.sim.jax_support import ATTACK, DEFEND
from tests.sim.test_jax_stock import QUIET, _Bots, _hold_map, _slot

# The attacker of `_Bots` stands in area 6, which no other area sees with `apart=6`.
LONG = 61.0
GOLDEN = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"


def _idle(bots: _Bots, since: float) -> None:
    bots.state = bots.state._replace(idle_since=jnp.full(3, since, jnp.float32))


def test_the_idle_time_is_the_one_read_from_the_game() -> None:
    reads = {r["name"]: r["expected"] for r in json.loads(GOLDEN.read_text())["static_reads"]}
    assert reads["bot.idle_suicide"]["seconds"] == jaxstock.IDLE_KILL


def test_a_bot_that_stands_60_seconds_where_no_enemy_can_see_it_dies() -> None:
    bots = _Bots(_hold_map(apart=6), nav=(3, 3, 3))
    assert not np.asarray(bots.call(QUIET).suicide).any()
    _idle(bots, QUIET + 0.1 - 59.0)
    assert not np.asarray(bots.call(QUIET + 0.1).suicide).any()
    _idle(bots, QUIET + 0.2 - LONG)
    assert np.asarray(bots.call(QUIET + 0.2).suicide).all()


def test_it_stays_where_the_area_of_a_living_enemy_sees_its_own() -> None:
    bots = _Bots(_hold_map(), nav=(3, 3, 3))
    bots.call(QUIET)
    _idle(bots, QUIET + 0.1 - LONG)
    assert not np.asarray(bots.call(QUIET + 0.1).suicide).any()


def test_a_shot_and_a_move_end_the_idle_time() -> None:
    bots = _Bots(_hold_map(apart=6), nav=(3, 3, 3))
    bots.call(QUIET)
    _idle(bots, QUIET + 0.1 - LONG)
    bots.nav[0] = 4
    orders = bots.call(QUIET + 0.1)
    assert list(np.asarray(orders.suicide)) == [False, True, True]
    assert float(bots.state.idle_since[0]) == np.float32(QUIET + 0.1)


def test_a_bot_on_guard_at_its_place_stays() -> None:
    bots = _Bots(_hold_map(apart=6), nav=(3, 3, 3))
    start = _slot(guards=True)
    bots.call(QUIET)
    bots.call(start)
    bots.nav[0] = 2
    bots.call(start + 0.1)
    bots.call(start + 0.2)
    _idle(bots, start + 0.3 - LONG)
    orders = bots.call(start + 0.3)
    assert bots.mode[0] == jaxstock.GUARD
    assert not bool(orders.suicide[0])


# The defender of the batch rounds stands here, which no other area sees. The attackers leave area 6 at once.
STANDS = 3


def _round(policies: JaxPolicies) -> JaxBatch:
    sim = _hold_map(apart=STANDS)
    agents = [AgentSpec(ATTACK, ((6,),)), AgentSpec(DEFEND, ((STANDS,),))]
    hooks = (policies, JaxCheckpointRules(sim))
    return JaxBatch(sim, agents, seed=3, rounds=1, time_limit=60.0, hooks=hooks, ends_on_arrival=False)


def test_the_stock_bot_dies_and_is_back_at_its_spawn_at_once() -> None:
    batch = _round(stock_policies(_hold_map(apart=STANDS), attackers=ATTACK, defenders=DEFEND))
    batch.step()
    since = f"state.{DEFEND}.{StockState._fields.index('idle_since')}"
    alive, lives = [], []
    for _ in range(100):
        # Idle for long at each decision until it dies; a walk or a place on guard still keeps it alive.
        if False not in alive:
            batch.hook_state[0][since] = np.full((1, 1), -100.0, np.float32)
        batch.step()
        alive.append(bool(np.asarray(batch.alive)[0, 1]))
        lives.append(int(np.asarray(batch.state["respawns"])[0, 1]))
        if lives[-1]:
            break
    assert alive.count(False) == 1, (alive, np.asarray(batch.positions)[0], batch.hook_state[0][since])
    assert lives[-1] == 1
    assert alive[-1]
    assert not alive[-2]
    # Back at the defenders' spawn in area 2.
    assert abs(float(np.asarray(batch.positions)[0, 1, 0]) - 1000.0) < 100.0


def test_a_round_without_bots_of_the_game_has_no_such_rule() -> None:
    sim = _hold_map(apart=STANDS)
    batch = _round(scripted_policies(sim, attackers=ATTACK, defenders=DEFEND))
    for _ in range(5):
        batch.step()
    assert "instant_spawn" not in batch.state
    assert np.asarray(batch.alive).all()
