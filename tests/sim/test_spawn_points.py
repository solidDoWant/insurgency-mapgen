"""Every player spawns at a spawn point of its own."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules
from mapgen.sim.jaxplay import ATTACK, DEFEND, spawn_agents
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import SimMap, SimZone
from mapgen.sim.spawnplaces import PLAYER_WIDTH, zone_places
from tests.sim.jax_support import corridor_map
from tests.sim.support import on_motor

# Four points for the attackers' three bots, all in area 1; the defenders' zone has one point for three bots.
POINTS = ((20.0, 20.0, 0.0), (20.0, 80.0, 0.0), (80.0, 20.0, 0.0), (80.0, 80.0, 0.0))


def _map() -> SimMap:
    sim = corridor_map()
    zone = SimZone("a", ATTACK, POINTS, (1,))
    return replace(sim, stages=tuple(replace(s, attacker_spawn=zone) for s in sim.stages))


def _least_gap(places: Any) -> float:
    return min(math.dist(a[:2], b[:2]) for i, a in enumerate(places) for b in places[:i])


def _batch(sim: SimMap, rounds: int) -> JaxBatch:
    motor = on_motor(scripted_policies(sim, attackers=ATTACK, defenders=DEFEND), (ATTACK, DEFEND))
    hooks = (motor, JaxCheckpointRules(sim))
    return JaxBatch(sim, spawn_agents(sim, 3, 3), seed=3, rounds=rounds, time_limit=60.0, hooks=hooks)


def test_a_zone_with_too_few_points_gives_the_others_a_place_inside_its_areas() -> None:
    sim = _map()
    stage = sim.stages[0]
    assert [p.point for p in zone_places(sim, stage.attacker_spawn, 3)] == list(POINTS)
    few = zone_places(sim, stage.defender_spawn, 5)
    assert few[0].point == (950.0, 50.0, 0.0)
    assert len(few) == 5
    assert {p.area for p in few} == {10}
    assert _least_gap([p.point for p in few]) >= PLAYER_WIDTH


@pytest.fixture(scope="module")
def batch() -> JaxBatch:
    return _batch(_map(), 16)


def test_players_start_at_random_spawn_points_and_never_two_at_one(batch: JaxBatch) -> None:
    start = np.asarray(batch.state["positions"])
    for one in start:
        assert {tuple(p) for p in one[:3].tolist()} <= set(POINTS)
        assert _least_gap(one[:3]) >= PLAYER_WIDTH
        assert _least_gap(one[3:]) >= PLAYER_WIDTH
    assert len({tuple(p) for p in start[:, 0].tolist()}) == len(POINTS)


def test_the_dead_come_back_at_free_points(batch: JaxBatch) -> None:
    rules = next(h for h in batch.hooks if isinstance(h, JaxCheckpointRules))
    core = {k: jax.numpy.asarray(np.asarray(v)[0]) for k, v in batch.state.items()}
    standing = core["positions"].at[0].set(jax.numpy.asarray(POINTS[2]))
    core = {**core, "positions": standing, "alive": jax.numpy.asarray([True, False, False, True, True, True])}
    seen = set()
    for seed in range(12):
        back = rules._respawn_dead(batch, core, 1, True, 0, ~rules._attacks, jax.random.key(seed))
        at = [tuple(p) for p in np.asarray(back["positions"])[:3].tolist()]
        assert np.asarray(back["alive"]).all()
        assert at[0] == POINTS[2]
        assert len(set(at)) == 3
        assert set(at) <= set(POINTS)
        seen.add(at[1])
    assert len(seen) == 3
