"""Two kinds of wall that the lines of the hull field do not find by themselves: a solid that rises past the field's
height window, and an upright displacement face. Both stop a view, a round and a walk."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.hullfield import (
    STANCE_HEIGHTS,
    HullField,
    build_field,
    field_over,
    hull_move,
    hull_sight,
    mesh_triangles,
    pack_fields,
    tile_hits,
    walls_on_line,
)
from mapgen.sim.sightfield import grid_of, line_clear
from tests.sim.test_hull_clip import _box_mesh

BOX = np.array([-150.0, -100.0, 150.0, 100.0])
SPAN = (-100.0, 256.0)
GROUND = (-300.0, -300.0, -20.0, 300.0, 300.0, 0.0)
EYE = 65.0


def _with(
    boxes: list[tuple[float, ...]],
    quads: list[list[list[float]]] | None = None,
    *,
    clip: int = 0,
    no_hull: bool = False,
) -> CollisionMesh:
    """The ground and `boxes`, the last `clip` of them player clip, and displacement sheets of two triangles each."""
    solid = _box_mesh([GROUND, *boxes])
    vertices, faces = solid.vertices, solid.faces
    sheets = np.zeros(len(faces), np.bool_)
    clips = np.arange(len(faces)) >= len(faces) - 12 * clip
    for quad in quads or []:
        base = len(vertices)
        vertices = np.concatenate([vertices, np.array(quad, np.float64)])
        faces = np.concatenate([faces, np.array([[0, 1, 2], [0, 2, 3]], np.int64) + base])
        sheets, clips = np.append(sheets, [True, True]), np.append(clips, [False, False])
    return CollisionMesh(vertices, faces, None, clips, sheets, no_floor_faces=sheets & no_hull)


def _grid(field: HullField) -> tuple[jnp.ndarray, ...]:
    return tuple(jnp.asarray(part) for part in (field.floors, field.free, field.origin))


def _sees(field: HullField, z: float = EYE, y: float = 0.0) -> bool:
    """Whether both fields leave the line open: the one for the mover and the one for sight."""
    ends = jnp.array([[-90.0, y, z], [90.0, y, z]])
    clear = bool(line_clear(grid_of(field), ends[0], ends[1]))
    assert bool(hull_sight(_grid(field), ends[0], ends[1])) is clear
    return clear


def _walks_across(field: HullField, y: float = 0.0) -> bool:
    here = jnp.array([-90.0, y, 0.0])
    for _ in range(40):
        here = hull_move(_grid(field), here, here + jnp.array([6.0, 0.0, 0.0]), STANCE_HEIGHTS[0])
    return bool(here[0] > 60.0)


def _upright(x: float, top: float, bottom: float = 0.0, lean: float = 0.0) -> list[list[float]]:
    """A displacement face across the walk at `x`, its top `lean` units further on than its foot."""
    return [[x, -200.0, bottom], [x, 200.0, bottom], [x + lean, 200.0, top], [x + lean, -200.0, top]]


def _assert_wall(field: HullField) -> None:
    assert not _sees(field)
    assert not _walks_across(field)
    walls = walls_on_line(_grid(field), None, jnp.array([-90.0, 0.0, EYE]), jnp.array([90.0, 0.0, EYE]))
    assert int(walls.held) == 1
    assert -90.0 + float(walls.entry[0]) == pytest.approx(0.0, abs=12.0)


def test_open_ground_is_no_wall() -> None:
    field = build_field(_with([]), BOX, SPAN)
    assert _sees(field)
    assert _walks_across(field)


@pytest.mark.parametrize("bottom", [0.0, -20.0])
def test_a_wall_taller_than_the_height_window_stops_a_view_a_round_and_a_walk(bottom: float) -> None:
    _assert_wall(build_field(_with([(-8.0, -200.0, bottom, 8.0, 200.0, 600.0)]), BOX, SPAN))


def test_a_door_opening_under_a_tall_wall_stays_open() -> None:
    field = build_field(_with([(-8.0, -200.0, 110.0, 8.0, 200.0, 600.0)]), BOX, SPAN)
    assert _sees(field)
    assert _walks_across(field)
    assert not _sees(field, z=150.0)


def test_the_floor_under_a_solid_with_no_underside_is_kept() -> None:
    roof = _with([(-200.0, -200.0, 120.0, 200.0, 200.0, 140.0)])
    corners = roof.vertices[roof.faces]
    underside = (corners[:, :, 2] == 120.0).all(axis=1)
    mesh = CollisionMesh(roof.vertices, roof.faces[~underside])
    field = build_field(mesh, BOX, SPAN)
    assert _sees(field)
    assert _walks_across(field)


def test_tall_player_clip_stops_a_walk_and_no_view() -> None:
    field = build_field(_with([(-8.0, -200.0, 0.0, 8.0, 200.0, 600.0)], clip=1), BOX, SPAN)
    assert not _walks_across(field)
    assert _sees(field)


@pytest.mark.parametrize("clip", [0, 1])
def test_the_floor_under_two_solids_that_end_at_one_height_is_kept(clip: int) -> None:
    roof = (-150.0, -150.0, 120.0, 150.0, 150.0, 136.0)
    field = build_field(_with([roof, (-160.0, -170.0, 120.0, 150.0, 150.0, 600.0)], clip=clip), BOX, SPAN)
    assert _sees(field)
    assert _walks_across(field)


def test_the_floor_under_a_thin_plate_with_a_slanted_underside_is_kept() -> None:
    # A lamp on a ceiling: its flat top is a triangle thinner than a cell, which counts as a cell wide, and a wide one,
    # so a line near the edge they share meets both. Of the ceiling only the underside is there, as the export leaves
    # out the sides of a brush that show sky.
    ceiling = _with([(-200.0, -200.0, 200.0, 200.0, 200.0, 400.0)])
    steep = 0.45
    top = [[0.0, 0.0, 180.0], [30.0, 0.0, 180.0], [30.0, 6.0, 180.0], [0.0, 30.0, 180.0]]
    under = [[x, y, 150.0 + steep * x] for x, y, _ in top]
    plate = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]
    sides = [[a, a + 4, b + 4] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
    sides += [[a, b + 4, b] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
    heights = ceiling.vertices[ceiling.faces][:, :, 2]
    under_ceiling, ground = (heights == 200.0).all(axis=1), heights.max(axis=1) <= 0.0
    faces = np.concatenate([ceiling.faces[under_ceiling | ground], np.array(plate + sides) + len(ceiling.vertices)])
    mesh = CollisionMesh(np.concatenate([ceiling.vertices, np.array(top + under)]), faces)
    field = build_field(mesh, BOX, SPAN)
    assert np.isclose(field.floors, 0.0).any(axis=-1).all()


def test_the_floor_under_a_thin_slab_beside_a_wide_one_is_kept() -> None:
    # A strip thinner than a cell lies against a wide slab, both on one more slab: their tops are level and share an
    # edge, and so do their undersides.
    field = build_field(
        _with([(0.0, -100.0, 90.0, 60.0, 100.0, 100.0), (60.0, -100.0, 90.0, 64.0, 100.0, 100.0)]), BOX, SPAN
    )
    assert np.isclose(field.floors, 0.0).any(axis=-1).all()


@pytest.mark.parametrize("x", [0.0, 1.5, 3.5, 6.0])
@pytest.mark.parametrize("lean", [0.0, 5.0])
def test_an_upright_displacement_stops_a_view_a_round_and_a_walk_wherever_the_grid_lies(x: float, lean: float) -> None:
    _assert_wall(build_field(_with([], [_upright(x, 160.0, lean=lean)]), BOX, SPAN))


def test_a_view_passes_over_an_upright_displacement_and_a_bot_steps_up_a_low_one() -> None:
    field = build_field(_with([], [_upright(2.0, 40.0)]), BOX, SPAN)
    assert _sees(field)
    assert not _sees(field, z=30.0)
    assert not _walks_across(field)
    assert _walks_across(build_field(_with([], [_upright(2.0, 12.0)]), BOX, SPAN))


def test_a_displacement_flagged_no_hull_lets_the_mover_through() -> None:
    mesh = _with([], [_upright(2.0, 160.0)], no_hull=True)
    assert _walks_across(build_field(mesh_triangles(mesh), BOX, SPAN))
    solid = _with([], [_upright(2.0, 160.0)])
    assert not _walks_across(build_field(mesh_triangles(solid), BOX, SPAN))


def test_both_walls_are_in_a_field_cut_from_shared_hits_and_in_a_packed_field() -> None:
    mesh = _with([(-8.0, -200.0, 0.0, 8.0, 200.0, 600.0)], [_upright(50.0, 160.0)])
    triangles = mesh_triangles(mesh)
    built = build_field(triangles, BOX, SPAN)
    cut = field_over(triangles, tile_hits(triangles, BOX), SPAN)
    np.testing.assert_array_equal(built.floors, cut.floors)
    np.testing.assert_array_equal(built.free, cut.free)
    table, corners = pack_fields(built.floors[None], built.free[None], built.origin[None])
    packed = (jnp.asarray(table), None, jnp.asarray(corners[0]), 0)
    for x in (0.0, 50.0):
        ends = jnp.array([[x - 30.0, 0.0, EYE], [x + 30.0, 0.0, EYE]])
        assert not bool(hull_sight(packed, ends[0], ends[1]))
    stopped = hull_move(packed, jnp.array([-60.0, 0.0, 0.0]), jnp.array([0.0, 0.0, 0.0]), STANCE_HEIGHTS[0])
    assert float(stopped[0]) < -24.0
