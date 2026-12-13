"""The batch filters sight with the ray matrix and a per-pair ray on the collision mesh."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.core import AgentSpec, Batch, SimCoreError
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from tests.sim.support import OPEN_AIR


def _map(nav_sees: bool, ray_sees: bool) -> SimMap:
    areas = tuple(
        SimArea(
            i,
            (i * 800.0, 0.0, 0.0),
            0,
            ((i * 800.0 - 50, 0, 0), (i * 800.0 + 50, 0, 0), (i * 800.0 + 50, 100, 0), (i * 800.0 - 50, 100, 0)),
            None,
        )
        for i in (0, 1)
    )
    nav = visibility_matrix([0, 1], {0: [1], 1: [0]} if nav_sees else {})
    rays = visibility_matrix([0, 1], {0: [1], 1: [0]} if ray_sees else {})
    edges = (SimEdge(0, 1, 800.0, 2.0, "walk"), SimEdge(1, 0, 800.0, 2.0, "walk"))
    return SimMap("rays", 2, areas, edges, nav, (), ray_visibility=rays)


def _first_seen(sim: SimMap, mesh: CollisionMesh | None) -> np.ndarray:
    agents = [AgentSpec(2, ((0,),)), AgentSpec(3, ((1,),))]
    batch = Batch(sim, agents, seed=1, rounds=1, time_limit=1.0, mesh=mesh, ends_on_arrival=False)
    batch.run()
    return batch.first_seen_time


def _wall() -> CollisionMesh:
    vertices = [(400, -1000, -10), (400, 1000, -10), (400, 1000, 400), (400, -1000, 400)]
    return CollisionMesh(vertices, [(0, 1, 2), (0, 2, 3)])


def test_agents_in_areas_only_the_ray_matrix_links_see_each_other() -> None:
    assert not np.isnan(_first_seen(_map(nav_sees=False, ray_sees=True), OPEN_AIR)).any()


def test_agents_in_areas_only_the_nav_links_do_not_see_each_other() -> None:
    assert np.isnan(_first_seen(_map(nav_sees=True, ray_sees=False), OPEN_AIR)).all()


def test_a_blocked_engagement_ray_stops_a_pair_the_ray_matrix_links() -> None:
    sim = _map(nav_sees=True, ray_sees=True)
    assert np.isnan(_first_seen(sim, _wall())).all()
    assert not np.isnan(_first_seen(sim, OPEN_AIR)).any()


def test_a_map_without_a_ray_matrix_is_refused_with_a_message_naming_it() -> None:
    sim = replace(_map(nav_sees=True, ray_sees=True), ray_visibility=None)
    with pytest.raises(SimCoreError, match="ray visibility matrix"):
        Batch(sim, [AgentSpec(2, ((0,),))], seed=0, rounds=1, time_limit=1.0, mesh=OPEN_AIR)


def test_a_map_built_in_code_needs_a_mesh() -> None:
    with pytest.raises(SimCoreError, match="collision mesh"):
        Batch(_map(True, True), [AgentSpec(2, ((0,),))], seed=0, rounds=1, time_limit=1.0)


def test_the_ray_matrix_is_the_same_on_any_number_of_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import map as sim_map  # noqa: PLC0415

    rng = np.random.default_rng(5)
    areas = tuple(
        SimArea(
            i,
            (float(x), float(y), 0.0),
            0,
            (
                (x - 20.0, y - 20.0, 0.0),
                (x + 20.0, y - 20.0, 0.0),
                (x + 20.0, y + 20.0, 0.0),
                (x - 20.0, y + 20.0, 0.0),
            ),
            None,
        )
        for i, (x, y) in enumerate(rng.uniform(-300, 700, (30, 2)))
    )
    sim = SimMap("m", None, areas, (), np.zeros((30, 4), np.uint8), ())
    mesh = _wall()
    monkeypatch.setattr(sim_map, "_RAY_THREADS", 1)
    serial = sim.with_ray_visibility(mesh).ray_visibility
    monkeypatch.setattr(sim_map, "_RAY_THREADS", 4)
    threaded = sim.with_ray_visibility(mesh).ray_visibility
    assert serial is not None
    assert threaded is not None
    assert 0 < int(np.unpackbits(serial).sum()) < 30 * 32
    assert serial.tobytes() == threaded.tobytes()
