"""Line of sight by rays through the collision mesh, between points of two nav areas."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import load_nav
from mapgen.model.objectives import ObjectiveGraph
from mapgen.sim.map import (
    SimArea,
    SimMap,
    SimMapError,
    ray_visibility_path,
    read_sim_map,
    sim_map_from_parts,
    visibility_matrix,
    write_sim_map,
)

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


def test_ray_matrix_links_open_pairs_only_and_is_symmetric() -> None:
    sim = row_map([-500.0, 500.0, 900.0], nav_sees=False).with_ray_visibility(wall_mesh(0.0))
    left, right, far = (a.id for a in sim.areas)
    assert sim.ray_visible_from(left) == ()
    assert sim.ray_visible_from(right) == (far,)
    assert sim.ray_visible(far, right)
    assert not sim.ray_visible(left, right)
    assert sim.sees(right, far) is False, "the nav matrix is left as it was"


def test_ray_matrix_leaves_out_areas_beyond_the_sight_range() -> None:
    sim = row_map([0.0, 4096.0, 4097.0], nav_sees=False).with_ray_visibility(CollisionMesh([], []))
    first, at_limit, beyond = (a.id for a in sim.areas)
    assert sim.ray_visible(first, at_limit)
    assert not sim.ray_visible(first, beyond)


def test_ray_matrix_is_needed_before_it_is_read() -> None:
    with pytest.raises(SimMapError):
        row_map([0.0, 100.0], nav_sees=True).ray_visible(0, 100)


def test_ray_matrix_files_round_trip_with_the_same_bytes(tmp_path: Path) -> None:
    sim = row_map([-500.0, 500.0, 900.0], nav_sees=False).with_ray_visibility(wall_mesh(0.0))
    sim = replace(sim, nav_sha256="ab" * 32)
    first = write_sim_map(sim, tmp_path / "a")
    second = write_sim_map(sim, tmp_path / "b")
    assert ray_visibility_path(first).read_bytes() == ray_visibility_path(second).read_bytes()
    back = read_sim_map(first)
    assert back.ray_visibility is not None
    assert sim.ray_visibility is not None
    assert np.array_equal(back.ray_visibility, sim.ray_visibility)
    other = replace(sim, nav_sha256="cd" * 32)
    write_sim_map(other, tmp_path / "c")
    ray_visibility_path(first).write_bytes(ray_visibility_path(tmp_path / "c" / "row.simmap.json").read_bytes())
    with pytest.raises(SimMapError):
        read_sim_map(first)


def test_fixture_map_gets_a_ray_matrix_that_matches_the_per_pair_check() -> None:
    name = "fixture_rooms"
    sim = sim_map_from_parts(
        name,
        load_nav(FIXTURES / name / f"{name}.nav"),
        ObjectiveGraph(name, None, (), ()),
        FIXTURES / name / f"{name}.bsp",
    )
    mesh = sim.collision_mesh()
    rayed = sim.with_ray_visibility(mesh)
    for a in sim.areas:
        for b in sim.areas:
            if a.id != b.id:
                assert rayed.ray_visible(a.id, b.id) == sim.ray_sees(mesh, a.id, b.id)
