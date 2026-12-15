"""A drop edge costs the agent that walks it health by the engine's fall rule, and a deadly one kills."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from mapgen.sim.core import AgentSpec
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.level1env import Level0Plug, Level1Config, level1_envs
from mapgen.sim.map import SimArea, SimMap
from mapgen.sim.regions import RegionSource
from tests.sim.jax_support import ATTACK, corridor_map
from tests.sim.support import with_rays_like_nav
from tests.sim.test_hullfall import _ledge_yard
from tests.sim.test_level0hook import _east_when_ordered
from tests.sim.test_level1env import no_action_batch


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


def _hook_walk(plateau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The start height, the end height and the health of every learner that a level 0 sends east off a plateau."""
    config = Level1Config(
        stage=LEVEL1[0].stage, learners=2, opponents_count=2, rounds=8, episode_seconds=6.0, bullet_damage=True
    )
    yard = _ledge_yard(top=plateau)
    sources = {"ledge_coop": RegionSource(with_rays_like_nav(yard.sim), yard.mesh)}
    (env,) = level1_envs(sources, config, 5, count=1, level0=Level0Plug(_east_when_ordered()))
    start = np.asarray(env.batch.positions)[:, : env.learners, 2]
    for _ in range(11):
        env.step(no_action_batch(env))
    end = np.asarray(env.batch.positions)[:, : env.learners, 2]
    return start, end, np.asarray(env.batch.state["health"])[:, : env.learners]


def test_a_level1_learner_a_level0_walks_off_a_ledge_loses_the_fall_damage() -> None:
    start, end, health = _hook_walk(250.0)
    dropped = (start > 200.0) & (end < 1.0)
    assert dropped.any()
    expected = 100.0 - _engine_loss(250.0)
    # The opponent's rounds may take more of it in some rounds, never less.
    assert (health[dropped] <= expected + 1e-3).all()
    assert np.isclose(health[dropped], expected, atol=1e-3).any()


def test_a_level1_learner_a_level0_walks_off_a_ledge_over_the_fatal_height_dies() -> None:
    start, end, health = _hook_walk(330.0)
    dropped = (start > 200.0) & (end < 1.0)
    assert dropped.any()
    assert (health[dropped] == 0.0).all()
