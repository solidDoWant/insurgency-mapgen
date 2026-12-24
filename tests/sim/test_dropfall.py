"""A drop edge costs the agent that walks it health by the engine's fall rule, and a deadly one kills."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.map import SimArea, SimMap
from tests.sim import parity_world as world
from tests.sim.jax_support import ATTACK, corridor_map


def _lowered(area: SimArea, drop: float) -> SimArea:
    x, y, z = area.center
    a, b, c, d = ((cx, cy, cz - drop) for cx, cy, cz in area.corners)
    return dataclasses.replace(area, center=(x, y, z - drop), corners=(a, b, c, d))


def _drop_map(drop: float, kind: str = "drop") -> SimMap:
    """The corridor with its second area `drop` units below the first, joined by one edge of `kind`."""
    base = corridor_map()
    areas = tuple(_lowered(a, drop) if a.id == 2 else a for a in base.areas)
    edges = tuple(dataclasses.replace(e, kind=kind) if (e.source, e.target) == (1, 2) else e for e in base.edges)
    return dataclasses.replace(base, areas=areas, edges=edges)


def _walk_the_edge(sim: SimMap) -> tuple[np.ndarray, np.ndarray]:
    """The health and the alive flag of an agent after it walks from area 1 to area 2."""
    batch = JaxBatch(sim, [AgentSpec(ATTACK, ((1, 2),))], seed=1, rounds=2, time_limit=10.0, ends_on_arrival=True)
    batch.run()
    return np.asarray(batch.state["health"])[:, 0], np.asarray(batch.state["alive"])[:, 0]


def _engine_loss(drop: float) -> float:
    """100 health at 720 units a second, none at 560, linear between, landing at sqrt(2 * 800 * drop)."""
    return max(math.sqrt(2 * 800 * drop) - 560, 0.0) / (720 - 560) * 100


@pytest.mark.parametrize("drop", [100.0, 196.0, 200.0, 250.0, 300.0])
def test_walking_a_drop_edge_costs_the_engines_fall_damage(drop: float) -> None:
    health, alive = _walk_the_edge(_drop_map(drop))
    assert alive.all()
    np.testing.assert_allclose(health, 100.0 - _engine_loss(drop), atol=1e-3)


@pytest.mark.parametrize("drop", [330.0, 500.0])
def test_walking_a_drop_edge_over_the_fatal_height_kills(drop: float) -> None:
    health, alive = _walk_the_edge(_drop_map(drop))
    assert not alive.any()
    assert (health == 0.0).all()


def test_a_walk_edge_down_the_same_height_costs_nothing() -> None:
    health, alive = _walk_the_edge(_drop_map(250.0, kind="walk"))
    assert alive.all()
    assert (health == 100.0).all()


@pytest.mark.parametrize(("drop", "cries"), [(100.0, 0), (250.0, 1)])
def test_a_scripted_agent_cries_in_the_one_tick_in_which_a_fall_hurts_it(drop: float, cries: int) -> None:
    # The round goes on after the arrival, so ticks follow in which the agent only stands.
    batch = JaxBatch(
        _drop_map(drop), [AgentSpec(ATTACK, ((1, 2),))], seed=1, rounds=1, time_limit=10.0, ends_on_arrival=False
    )
    health, heard = 100.0, []
    for _ in range(60):
        batch.step()
        now = float(np.asarray(batch.state["health"])[0, 0])
        pain = bool(np.asarray(batch.state["pain_fall"])[0, 0])
        assert pain == (now < health)
        heard, health = [*heard, pain], now
    assert not batch.finished
    assert sum(heard) == cries
    assert not heard[-1]


def _hook_walk(plateau: float) -> float:
    """The health a level 0 learner of level 1's world loses walking off a plateau `plateau` high onto the floor. The
    one opponent stands in a far corner and takes no shot at it."""
    start, floor = (96.0, 0.0, plateau), (192.0, 0.0, 0.0)
    source = world.yard(plateau)
    trace = world.run_level1(source, start, world.center_of(source, floor), 60)
    return float(trace.lost[-1])


def test_a_level1_learner_a_level0_walks_off_a_ledge_loses_the_fall_damage() -> None:
    assert _hook_walk(250.0) == pytest.approx(_engine_loss(250.0), abs=1e-3)


def test_a_level1_learner_a_level0_walks_off_a_ledge_over_the_fatal_height_dies() -> None:
    assert _hook_walk(330.0) == pytest.approx(100.0)
