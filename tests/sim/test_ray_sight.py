"""Line of sight by rays through the collision mesh, between points of two nav areas."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import load_nav
from mapgen.model.objectives import ObjectiveGraph
from mapgen.sim.map import SimArea, SimMap, SimMapError, sim_map_from_parts, visibility_matrix

FIXTURES = Path(__file__).parents[1] / "fixtures"


def square(cx: float, cy: float, half: float = 32.0) -> SimArea:
    corners = (
        (cx - half, cy + half, 0.0),
        (cx + half, cy + half, 0.0),
        (cx + half, cy - half, 0.0),
        (cx - half, cy - half, 0.0),
    )
    return SimArea(int(cx) * 1000 + int(cy), (cx, cy, 0.0), 0, corners, None)


def wall_mesh(x: float, height: float = 400.0) -> CollisionMesh:
    """A flat wall across the whole row of areas, in the plane `x`."""
    vertices = [(x, -1000, -10), (x, 1000, -10), (x, 1000, height), (x, -1000, height)]
    return CollisionMesh(vertices, [(0, 1, 2), (0, 2, 3)])


def row_map(xs: list[float], nav_sees: bool) -> SimMap:
    areas = tuple(square(x, 0.0) for x in xs)
    ids = [a.id for a in areas]
    sees = {a: [b for b in ids if b != a] for a in ids} if nav_sees else {}
    return SimMap("row", None, areas, (), visibility_matrix(ids, sees), ())


def test_a_wall_between_two_areas_blocks_the_rays_and_open_ground_does_not() -> None:
    sim = row_map([-500.0, 500.0, 900.0], nav_sees=True)
    left, right, far = (a.id for a in sim.areas)
    mesh = wall_mesh(0.0)
    assert not sim.ray_sees(mesh, left, right)
    assert sim.ray_sees(mesh, right, far)


def test_a_wall_lower_than_the_eye_does_not_block() -> None:
    sim = row_map([-500.0, 500.0], nav_sees=True)
    low = wall_mesh(0.0, height=40.0)
    assert sim.ray_sees(low, sim.areas[0].id, sim.areas[1].id)


def test_unknown_area_is_refused() -> None:
    sim = row_map([-500.0, 500.0], nav_sees=True)
    with pytest.raises(SimMapError):
        sim.ray_sees(wall_mesh(0.0), sim.areas[0].id, 12345)


def test_agreement_counts_disagreeing_pairs_by_direction() -> None:
    sim = row_map([-500.0, 500.0, 900.0], nav_sees=True)
    result = sim.ray_agreement(wall_mesh(0.0), count=100)
    # 6 ordered pairs: the 4 that cross the wall are nav-visible but blocked.
    assert (result.pairs, result.agree, result.nav_only, result.ray_only) == (6, 2, 4, 0)
    assert result.share == pytest.approx(2 / 6)
    blind = row_map([-500.0, 500.0, 900.0], nav_sees=False).ray_agreement(wall_mesh(0.0), count=100)
    assert (blind.agree, blind.nav_only, blind.ray_only) == (4, 0, 2)


def test_pair_sample_is_seeded_distinct_and_sorted() -> None:
    sim = row_map([float(x) for x in range(0, 800, 100)], nav_sees=True)
    first = sim.sample_area_pairs(20, seed=1)
    assert first == sim.sample_area_pairs(20, seed=1)
    assert first != sim.sample_area_pairs(20, seed=2)
    assert len(set(first)) == 20 == len(first)
    assert list(first) == sorted(first)
    assert all(a != b for a, b in first)
    assert len(sim.sample_area_pairs(1000)) == 8 * 7


def test_open_fixture_areas_are_seen_by_rays_on_the_compiled_map() -> None:
    name = "fixture_rooms"
    sim = sim_map_from_parts(
        name,
        load_nav(FIXTURES / name / f"{name}.nav"),
        ObjectiveGraph(name, None, (), ()),
        FIXTURES / name / f"{name}.bsp",
    )
    mesh = sim.collision_mesh()
    first, second = sim.areas[0].id, sim.areas[1].id
    assert sim.ray_sees(mesh, first, second)
    assert np.array_equal(
        sim.ray_sees_pairs(mesh, sim.sample_area_pairs()), sim.ray_sees_pairs(mesh, sim.sample_area_pairs())
    )
