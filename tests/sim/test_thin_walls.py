"""A wall thinner than the hull field's cell stops a hull, though no grid point of the field lies in it."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import _hullfield_build
from mapgen.sim.core.map_bridge_hull import _build_tiled_hull_field
from mapgen.sim.hullfield import (
    CELL,
    STANCE_HEIGHTS,
    HullField,
    build_field,
    hits_over,
    link_passable,
    mesh_triangles,
    tile_hits,
    with_thin_walls,
)

STAND, CROUCH, _ = STANCE_HEIGHTS
BOX = np.array([-200.0, -200.0, 200.0, 200.0])
GROUND = (-300.0, -300.0, -20.0, 300.0, 300.0, 0.0)
# The faces of a box by its corners, in the order of `itertools.product` over x, y and z, each wound to face out.
_QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def _mesh(
    *boxes: tuple[float, float, float, float, float, float], turn: float = 0.0, capped: bool = True
) -> CollisionMesh:
    """The mesh of the ground and `boxes` (min x, min y, min z, max x, max y, max z), the boxes turned by `turn`
    degrees about the z axis; without `capped` their tops and bottoms are left out, as the export leaves out the
    sides of a brush that another brush covers."""
    cos, sin = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    vertices: list[np.ndarray] = []
    faces: list[list[int]] = []
    for k, (x0, y0, z0, x1, y1, z1) in enumerate((GROUND, *boxes)):
        corners = np.array(list(itertools.product((x0, x1), (y0, y1), (z0, z1))), np.float64)
        if k:
            corners[:, :2] = corners[:, :2] @ np.array([[cos, sin], [-sin, cos]])
        vertices.append(corners)
        for a, b, c, d in _QUADS if capped or not k else _QUADS[:4]:
            faces += [[8 * k + a, 8 * k + b, 8 * k + c], [8 * k + a, 8 * k + c, 8 * k + d]]
    return CollisionMesh(np.concatenate(vertices), np.array(faces, np.int64))


def _field(
    *boxes: tuple[float, float, float, float, float, float], turn: float = 0.0, capped: bool = True
) -> HullField:
    return build_field(_mesh(*boxes, turn=turn, capped=capped), BOX, (-100.0, 300.0))


def _walks(field: HullField, start: tuple[float, float], end: tuple[float, float], height: float = STAND) -> bool:
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    ends = [jnp.asarray([*p, 0.0], jnp.float32) for p in (start, end)]
    return bool(link_passable(grid, ends[0], ends[1], height, 40))


# No top or bottom face widens the wall to a cell.
@pytest.mark.parametrize("offset", [float(k) for k in range(int(CELL))])
@pytest.mark.parametrize("axis", [0, 1])
def test_a_thin_wall_blocks_wherever_it_stands(axis: int, offset: float) -> None:
    near_side, far_side = 40.0 + offset, 44.0 + offset
    wall = (
        (-150.0, near_side, 0.0, 150.0, far_side, 100.0) if axis else (near_side, -150.0, 0.0, far_side, 150.0, 100.0)
    )
    field = _field(wall, capped=False)
    near, far = ((0.0, 0.0), (100.0, 0.0)) if not axis else ((0.0, 0.0), (0.0, 100.0))
    assert not _walks(field, near, far)
    assert not _walks(field, far, near)


@pytest.mark.parametrize("offset", [0.0, 2.0, 5.0])
def test_a_thin_slanted_wall_blocks(offset: float) -> None:
    field = _field((40.0 + offset, -150.0, 0.0, 43.0 + offset, 150.0, 500.0), turn=45.0)
    assert not _walks(field, (0.0, 0.0), (80.0, 80.0))
    assert _walks(field, (0.0, 0.0), (-80.0, -80.0))


@pytest.mark.parametrize("offset", [float(k) for k in range(int(CELL))])
def test_a_doorway_in_a_thin_wall_stays_open(offset: float) -> None:
    # A door frame 48 wide: the hull is 34, and a grid of 8-unit points keeps it open wherever the frame stands.
    x, y = 40.0 + offset, -24.0 + offset
    field = _field((x, -150.0, 0.0, x + 4.0, y, 500.0), (x, y + 48.0, 0.0, x + 4.0, 150.0, 500.0))
    assert _walks(field, (0.0, y + 24.0), (100.0, y + 24.0))


@pytest.mark.parametrize("offset", [float(k) for k in range(int(CELL))])
def test_a_thin_bar_at_chest_height_lets_a_crouched_hull_under(offset: float) -> None:
    field = _field((40.0 + offset, -150.0, 60.0, 44.0 + offset, 150.0, 66.0))
    assert not _walks(field, (0.0, 0.0), (100.0, 0.0))
    assert _walks(field, (0.0, 0.0), (100.0, 0.0), CROUCH)


@pytest.mark.parametrize("offset", [float(k) for k in range(int(CELL))])
def test_a_thin_curb_no_higher_than_a_step_stays_open(offset: float) -> None:
    field = _field((40.0 + offset, -150.0, 0.0, 44.0 + offset, 150.0, 16.0))
    assert _walks(field, (0.0, 0.0), (100.0, 0.0))


@pytest.mark.parametrize("offset", [float(k) for k in range(int(CELL))])
def test_the_top_of_a_thin_hanging_wall_still_takes_a_player(offset: float) -> None:
    # A balcony's edge without its top face: it closes the walk under it, not the walk at its height.
    field = _field((40.0 + offset, -150.0, 60.0, 44.0 + offset, 150.0, 90.0), capped=False)
    along = field.origin[0] + CELL * np.arange(field.floors.shape[0])
    near = np.flatnonzero(np.abs(along - (42.0 + offset)) <= CELL / 2)
    assert np.isclose(field.floors[near, field.floors.shape[1] // 2], 90.0).any()
    assert _walks(field, (0.0, 0.0), (100.0, 0.0), STANCE_HEIGHTS[-1])


# Tiles of 8 points meet every 64 units, so each offset puts a wall at another place about a seam.
@pytest.mark.parametrize("offset", [float(k) for k in range(2 * int(CELL))])
def test_thin_walls_are_the_same_in_a_field_built_in_tiles(offset: float) -> None:
    near = -12.0 + offset
    mesh = _mesh(
        (near, -150.0, 0.0, near + 3.0, 150.0, 100.0),
        (-150.0, near + 64.0, 60.0, 150.0, near + 67.0, 90.0),
        capped=False,
    )
    whole = _build_tiled_hull_field(mesh, BOX, (-100.0, 300.0), tile_cells=1000)
    tiled = _build_tiled_hull_field(mesh, BOX, (-100.0, 300.0), tile_cells=8)
    np.testing.assert_array_equal(tiled.floors, whole.floors)
    np.testing.assert_array_equal(tiled.free, whole.free)


def test_the_faces_of_a_mesh_are_worked_out_once_for_all_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    found = _hullfield_build._upright_faces
    monkeypatch.setattr(_hullfield_build, "_upright_faces", lambda t: calls.append(None) or found(t))
    mesh = _mesh((-12.0, -150.0, 0.0, -9.0, 150.0, 100.0))
    _build_tiled_hull_field(mesh, BOX, (-100.0, 300.0), tile_cells=8)
    assert len(calls) == 1


def test_changed_triangles_and_a_box_hit_once_give_the_same_thin_walls() -> None:
    triangles = mesh_triangles(_mesh((-12.0, -150.0, 0.0, -9.0, 150.0, 100.0)))
    before = triangles.upright
    # `replace` gives other triangles their own faces: the rows of the old ones would be stale.
    less = replace(
        triangles, tri=triangles.tri[:12], lo=triangles.lo[:12], hi=triangles.hi[:12], sheet=triangles.sheet[:12]
    )
    assert len(less.upright.ids) < len(before.ids)
    tile = tile_hits(triangles, BOX)
    once, each = (hits_over(triangles, t, (-100.0, 300.0)) for t in (with_thin_walls(triangles, tile), tile))
    assert once.thin is not None
    assert each.thin is not None
    assert len(once.thin.rays)
    for a, b in zip(once.thin, each.thin, strict=True):
        np.testing.assert_array_equal(a, b)
