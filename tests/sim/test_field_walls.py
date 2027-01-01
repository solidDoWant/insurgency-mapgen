"""Two kinds of wall that the lines of the hull field do not find by themselves: a solid that rises past the field's
height window, and an upright displacement face. Both stop a view, a round and a walk."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry import collision
from mapgen.geometry.collision import OPENING_CELL, CollisionMesh, Openings, Solid, openings_among
from mapgen.sim._hullfield_build import _no_hits, _open_undersides_from_depths
from mapgen.sim.hullfield import (
    STANCE_HEIGHTS,
    HullField,
    build_field,
    field_over,
    hull_move,
    hull_sight,
    mesh_triangles,
    opening_cells,
    pack_fields,
    tile_hits,
    unended_columns,
    walls_on_line,
)
from mapgen.sim.regions import read_mesh, write_mesh
from mapgen.sim.sightfield import blast_grid_of, grid_of, line_clear, solid_grid_of, top_of
from tests.sim.test_hull_clip import _box_mesh

BOX = np.array([-150.0, -100.0, 150.0, 100.0])
SPAN = (-100.0, 256.0)
# The heights of the hull's field, and those of a view.
WINDOWS = SPAN, (SPAN[0], top_of(SPAN))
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


def _planes(box: tuple[float, ...]) -> Solid:
    low, high = np.array(box[:3]), np.array(box[3:])
    return Solid(np.concatenate([np.eye(3), -np.eye(3)]), np.concatenate([high, -low]), low, high)


def _openings(*boxes: tuple[float, ...]) -> Openings:
    """What the export knows to be empty, over the cells of the ground, when `GROUND` and `boxes` are the solids."""
    side = np.arange(-300 // OPENING_CELL, 300 // OPENING_CELL)
    cells = np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2)
    return openings_among([_planes(box) for box in (GROUND, *boxes)], [], cells)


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


def test_a_glass_wall_past_the_height_window_closes_no_view_under_it() -> None:
    """A pane that the top of the window cuts, on a lintel: the line starts in glass, which stops no view. Counted as a
    solid, only the lintel's underside would end it, and the lintel would then reach down to the ground."""
    lintel, pane = (-8.0, -200.0, 110.0, 8.0, 200.0, 140.0), (-8.0, -200.0, 140.0, 8.0, 200.0, 600.0)
    whole = _with([lintel, pane])
    glass = np.arange(len(whole.faces)) >= len(whole.faces) - 12
    mesh = CollisionMesh(whole.vertices, whole.faces, None, None, None, glass_faces=glass)
    grid = grid_of(build_field(mesh, BOX, SPAN))
    ends = [jnp.array([[-90.0, 0.0, z], [90.0, 0.0, z]]) for z in (EYE, 125.0, 170.0, 230.0)]
    assert [bool(line_clear(grid, *line)) for line in ends] == [True, False, True, True]


def _lost(mesh: CollisionMesh, solids: list[Solid]) -> tuple[bool, int, int]:
    """Whether a view and a mover pass under what `mesh` holds once it has its openings, and how many columns hold a
    solid that nothing ends, without them and with them."""
    unended = [len(unended_columns(mesh, BOX, WINDOWS, (solids, [])))]
    mesh.openings = openings_among(solids, [], opening_cells(mesh, BOX, WINDOWS, (solids, [])))
    unended.append(len(unended_columns(mesh, BOX, WINDOWS, (solids, []))))
    field = build_field(mesh, BOX, SPAN)
    return _sees(field) and _walks_across(field), unended[0], unended[1]


def test_a_solid_that_lost_its_top_and_its_underside_ends_where_the_map_says() -> None:
    """A line from over the map never enters it. The field starts inside it, and no face says where it ends."""
    block = (-40.0, -150.0, 150.0, 40.0, 150.0, 900.0)
    whole = _with([block])
    level = np.ptp(whole.vertices[whole.faces][:, :, 2], axis=1) == 0
    own = np.arange(len(whole.faces)) >= len(whole.faces) - 12
    sees, before, after = _lost(
        CollisionMesh(whole.vertices, whole.faces[~(level & own)]), [_planes(GROUND), _planes(block)]
    )
    assert before > 0
    assert (sees, after) == (True, 0)


@pytest.mark.parametrize("top", [SPAN[1], top_of(SPAN)])
def test_a_solid_that_ends_at_the_very_top_of_a_field_fills_nothing_under_it(top: float) -> None:
    """Another one stands on it, so the line leaves one solid and enters the next at the height where it starts."""
    blocks: list[tuple[float, ...]] = [
        (-40.0, -150.0, 150.0, 40.0, 150.0, top),
        (-40.0, -150.0, top, 40.0, 150.0, 900.0),
    ]
    for some in (blocks, blocks[:1], blocks[1:]):
        assert _lost(_with(some), [_planes(GROUND), *map(_planes, some)]) == (True, 0, 0)


def test_a_solid_whose_narrow_underside_only_the_grid_of_a_view_misses_fills_nothing_under_it() -> None:
    """A face narrower than a cell is met by the lines beside it, further out the larger the cell is."""
    # A column of the grids is 3.5 units from the end of the beam, over the inner edge of its underside and beside it.
    end = np.floor(BOX[0]) - 0.5 + 4 * 38 + 3.5
    beam, under = (end - 4.4, -150.0, 150.0, end, 150.0, 200.0), (end - 1.0, -150.0, 150.0, end, 150.0, 200.0)
    parts = [_with([block]) for block in (beam, under)]
    corners = [part.vertices[part.faces] for part in parts]
    low = [(corner[:, :, 2] == 150.0).all(axis=1) for corner in corners]
    faces = np.concatenate([corners[0][~low[0]], corners[1][low[1]]])
    mesh, solids = CollisionMesh(faces.reshape(-1, 3), np.arange(3 * len(faces)).reshape(-1, 3)), [GROUND, beam]
    works, before, after = _lost(mesh, [_planes(solid) for solid in solids])
    assert before > 0
    assert (works, after) == (True, 0)


def test_a_gap_too_narrow_to_be_opened_is_no_solid_that_nothing_ends() -> None:
    """1.015 units between two solids are under 1.0 once an opening is rounded, and nothing that narrow is opened."""
    blocks: list[tuple[float, ...]] = [
        (-40.0, -150.0, 0.0, 40.0, 150.0, 100.005),
        (-40.0, -150.0, 101.02, 40.0, 150.0, 150.0),
    ]
    # The field ends in the ground, so the solids hang together down to its bottom.
    windows = [(GROUND[2] / 2, 256.0)]
    whole = _with(blocks)
    under = (whole.vertices[whole.faces][:, :, 2] == blocks[1][2]).all(axis=1)
    mesh, solids = CollisionMesh(whole.vertices, whole.faces[~under]), [_planes(GROUND), *map(_planes, blocks)]
    mesh.openings = openings_among(solids, [], opening_cells(mesh, BOX, windows, (solids, [])))
    assert len(unended_columns(mesh, BOX, windows, (solids, []))) == 0


def test_a_solid_over_a_field_whose_sloped_top_reaches_into_it_fills_nothing_under_it() -> None:
    """The line enters it through a face that the field knows, and leaves it by one that lies wholly over the field."""
    ground = _with([])
    side = [(-40.0, 250.0), (-10.0, 258.0), (40.0, 290.0), (40.0, 300.0)]
    corners = np.array([(x, y, z) for y in (-150.0, 150.0) for x, z in side])
    faces: list[tuple[int, int, int]] = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)]
    for a in range(4):
        b = (a + 1) % 4
        faces += [(a, a + 4, b), (b, a + 4, b + 4)]
    tri = corners[np.array(faces)]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    dists = (normals * tri[:, 0]).sum(axis=1)
    assert (corners @ normals.T <= dists + 1e-6).all()
    beam = Solid(normals, dists, corners.min(axis=0), corners.max(axis=0))
    mesh = CollisionMesh(
        np.concatenate([ground.vertices, corners]),
        np.concatenate([ground.faces, np.array(faces) + len(ground.vertices)]),
    )
    works, before, after = _lost(mesh, [_planes(GROUND), beam])
    assert before > 0
    assert (works, after) == (True, 0)


@pytest.mark.parametrize("kind", ["glass_faces", "grate_faces"])
def test_glass_and_a_fence_past_the_height_window_stop_what_they_stop_under_it(kind: str) -> None:
    """The line starts inside the pane or the fence, so no face of it says that it goes in."""
    whole = _with([(-8.0, -200.0, 40.0, 8.0, 200.0, 600.0)])
    marked = np.arange(len(whole.faces)) >= len(whole.faces) - 12
    field = build_field(CollisionMesh(whole.vertices, whole.faces, **{kind: marked}), BOX, SPAN)
    low, high = (jnp.array([[-90.0, 0.0, z], [90.0, 0.0, z]]) for z in (20.0, 170.0))
    assert [bool(line_clear(grid_of(field), *line)) for line in (low, high)] == [True, True]
    assert [bool(line_clear(solid_grid_of(field), *line)) for line in (low, high)] == [True, False]
    assert [bool(line_clear(blast_grid_of(field), *line)) for line in (low, high)] == [True, kind == "grate_faces"]


def test_the_floor_under_a_solid_with_no_underside_is_kept() -> None:
    roof = _with([(-200.0, -200.0, 120.0, 200.0, 200.0, 140.0)])
    corners = roof.vertices[roof.faces]
    underside = (corners[:, :, 2] == 120.0).all(axis=1)
    mesh = CollisionMesh(roof.vertices, roof.faces[~underside])
    mesh.openings = _openings((-200.0, -200.0, 120.0, 200.0, 200.0, 140.0))
    field = build_field(mesh, BOX, SPAN)
    assert _sees(field)
    assert _walks_across(field)


_MIDDLE = (-200.0, -200.0, 120.0, 200.0, 200.0, 140.0)
_HIGH = (-200.0, -200.0, 300.0, 200.0, 200.0, 320.0)


def _open_at(openings: Openings | None) -> tuple[bool, bool, bool]:
    """Whether the sight field leaves a line open in the gap over the ground, in a slab over it and in the gap over
    that, under a roof with no underside, when the mesh has no face of the slab: only `openings` can know it. The hull
    field is not asked: it has no floor on a slab without faces, so it has nothing open over it."""
    roof = _with([_HIGH])
    underside = (roof.vertices[roof.faces][:, :, 2] == _HIGH[2]).all(axis=1)
    mesh = CollisionMesh(roof.vertices, roof.faces[~underside])
    mesh.openings = openings
    grid = grid_of(build_field(mesh, BOX, (*SPAN[:1], 400.0)))
    ends = [jnp.array([[-90.0, 0.0, z], [90.0, 0.0, z]]) for z in (EYE, 130.0, 220.0)]
    low, middle, high = (bool(line_clear(grid, *line)) for line in ends)
    return low, middle, high


def test_the_openings_found_part_by_part_are_those_found_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(4)
    low = rng.uniform((-280.0, -280.0, 0.0), (200.0, 200.0, 150.0), (40, 3))
    sizes = rng.uniform(3.0, 80.0, (40, 3))
    solids = [_planes((*a, *(a + size))) for a, size in zip(low.tolist(), sizes, strict=True)]
    side = np.arange(-40, 40)
    cells = np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2)
    whole = openings_among(solids[:30], solids[30:], cells)
    monkeypatch.setattr(collision, "_OPENING_PART", 700)
    parts = openings_among(solids[:30], solids[30:], cells)
    assert whole.clip.any()
    assert not whole.clip.all()
    for name, column in zip(Openings.__annotations__, dataclasses.astuple(whole), strict=True):
        assert np.array_equal(column, getattr(parts, name)), name


def test_the_openings_over_and_under_a_very_thin_solid_never_touch() -> None:
    # Touching, they would open nothing: a line that leaves one solid where it enters the next stays in a solid. The
    # last of many cells is asked for, for heights once lost digits in later columns.
    top = 100.0 + 1e-5
    solids = [_planes(GROUND), _planes((-50.0, -50.0, 100.0, 50.0, 50.0, top))]
    alone = np.array([[0, 0]])
    many = np.concatenate([np.stack([np.full(16000, -100), np.arange(16000)], axis=1), alone])
    for cells in (alone, many):
        _, low, high = openings_among(solids, [], cells).of(np.array([[4.5, 3.5]]), clip=False)
        assert low.tolist() == [-np.inf, 0.0, 100.0 + collision.OPENING_STEP]
        assert high.tolist() == [-20.0, 100.0, np.inf]


def test_a_column_opens_the_gaps_between_its_solids_and_no_more() -> None:
    assert _open_at(None) == (False, False, False)
    assert _open_at(_openings(_MIDDLE, _HIGH)) == (True, False, True)
    # The planted fault: a list of solids that misses the slab opens through it.
    assert _open_at(_openings(_HIGH)) == (True, True, True)


def test_only_the_columns_inside_a_solid_stay_closed() -> None:
    openings = _openings((0.0, -50.0, 0.0, 10.0, 50.0, 100.0))
    xy = np.array([[-0.5, 0.5], [0.5, 0.5], [9.5, 0.5], [10.5, 0.5]])
    place, low, high = openings.of(xy, clip=False)
    over_ground = [bool(((low[place == k] <= 50.0) & (high[place == k] >= 50.0)).any()) for k in range(4)]
    assert over_ground == [True, False, False, True]


def _open_between(*boxes: tuple[float, ...], at: tuple[float, float] = (0.5, 0.5), z: float = 50.0) -> bool:
    """Whether the column at `at` is open at the height `z` between `boxes`."""
    _, low, high = _openings(*boxes).of(np.array([at]), clip=False)
    return bool(((low <= z) & (high >= z)).any())


def test_a_crack_between_two_pieces_of_a_wall_is_no_opening_and_a_gap_is_one() -> None:
    """A column falls in the crack, 0.8 units wide, where two pieces of a wall 16 thick meet."""
    left, right = (-8.0, -200.0, 0.0, 8.0, 0.1, 100.0), (-8.0, 0.9, 0.0, 8.0, 200.0, 100.0)
    assert not _open_between(left, right)
    assert not _open_between((-200.0, -8.0, 0.0, 0.1, 8.0, 100.0), (0.9, -8.0, 0.0, 200.0, 8.0, 100.0))
    # Over the lower piece there is no crack any more, so only its height is shut.
    assert _open_between(left, (*right[:5], 40.0))
    assert not _open_between(left, (*right[:5], 40.0), z=20.0)
    # The pieces 4 units apart, and one of them alone, half a unit beside the column.
    assert _open_between((*left[:4], -1.5, 100.0), (-8.0, 2.5, 0.0, 8.0, 200.0, 100.0))
    assert _open_between((*left[:4], 0.0, 100.0))


def test_a_solid_that_stays_in_a_crack_is_no_fault_of_the_build() -> None:
    """A wall past the bottom of the window, in two pieces: where a column falls between them, the mesh holds a solid
    that no piece ends. The mesh has no faces at the wall's two ends: a mesh that holds the wall as one closed solid
    says that there is no gap, and a view field keeps such a solid whole (`sightfield._plates`)."""
    corner = _grid(build_field(_with([]), BOX, SPAN))[2]
    x = float(corner[0]) + 8.0 * round((0.0 - float(corner[0])) / 8.0)
    for width, held in ((0.8, True), (12.0, False), (40.0, False)):
        low, high = x - 40.0, x + 40.0
        wall = _with([(low, -200.0, -300.0, high, 200.0, 600.0)])
        along = wall.vertices[wall.faces][:, :, 1]
        ends = (along == -200.0).all(axis=1) | (along == 200.0).all(axis=1)
        mesh = CollisionMesh(wall.vertices, wall.faces[~ends])
        halves = [
            _planes((low, -200.0, -300.0, x - width / 2, 200.0, 600.0)),
            _planes((x + width / 2, -200.0, -300.0, high, 200.0, 600.0)),
        ]
        solids = [_planes(GROUND), *halves]
        mesh.openings = openings_among(solids, [], opening_cells(mesh, BOX, WINDOWS, (solids, [])))
        assert len(unended_columns(mesh, BOX, WINDOWS, (solids, []))) == 0
        line = jnp.array([[x, -90.0, EYE], [x, 90.0, EYE]])
        assert bool(line_clear(grid_of(build_field(mesh, BOX, SPAN)), *line)) != held


def test_a_crack_that_runs_diagonally_is_no_opening() -> None:
    """Two halves of a slab, cut along a diagonal with 0.8 units between them; the column stands in the cut."""
    half = np.sqrt(0.5)
    slab = _planes((-60.0, -60.0, 0.0, 60.0, 60.0, 100.0))

    def cut(sign: float, width: float) -> Solid:
        # The side of the line x = y that `sign` names, half of `width` away from it.
        normal = np.array([[-sign * half, sign * half, 0.0]])
        return Solid(np.concatenate([slab.normals, normal]), np.append(slab.dists, -width / 2), slab.low, slab.high)

    for width, is_open in ((0.8, False), (4.0, True)):
        found = openings_among([cut(1.0, width), cut(-1.0, width)], [], np.array([[0, 0]]))
        _, low, high = found.of(np.array([[0.5, 0.5]]), clip=False)
        assert bool(((low <= 50.0) & (high >= 50.0)).any()) == is_open


def test_a_wall_under_a_solid_with_no_underside_still_stops_a_hull() -> None:
    wall = (-8.0, -200.0, 0.0, 8.0, 200.0, 100.0)
    roof = _with([wall, _HIGH])
    underside = (roof.vertices[roof.faces][:, :, 2] == _HIGH[2]).all(axis=1)
    mesh = CollisionMesh(roof.vertices, roof.faces[~underside])
    mesh.openings = _openings(wall, _HIGH)
    field = build_field(mesh, BOX, (*SPAN[:1], 400.0))
    assert not _sees(field)
    assert not _walks_across(field)
    assert _sees(field, z=220.0)


def test_a_solid_with_no_top_hides_no_gap_and_stays_solid() -> None:
    """A roof with no underside and a block with no top, which a wall stands on: a line down enters as many solids as
    it leaves. The gap under the roof opens, and the block stays, though no face says where it begins."""
    block, wall = (-8.0, -200.0, 0.0, 8.0, 200.0, 60.0), (-8.0, -200.0, 60.0, 8.0, 200.0, 100.0)
    whole = _with([block, wall, _HIGH])
    corners = whole.vertices[whole.faces]
    level = [(corners[:, :, 2] == z).all(axis=1) for z in (60.0, _HIGH[2])]
    # The wall has an underside at that height too: only the block's face, which looks up, goes.
    up = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2] > 0
    mesh = CollisionMesh(whole.vertices, whole.faces[~((level[0] & up) | level[1])])
    solids = [_planes(box) for box in (GROUND, block, wall, _HIGH)]
    cells = opening_cells(mesh, BOX, [(-20.0, 400.0)], (solids, []))
    assert {(-1, 0), (0, 0), (10, 5)} <= set(map(tuple, cells.tolist()))
    mesh.openings = openings_among(solids, [], cells)
    field = build_field(mesh, BOX, (*SPAN[:1], 400.0))
    assert [_sees(field, z=z) for z in (30.0, 80.0, 220.0)] == [False, False, True]


def test_the_underside_of_a_plate_without_a_top_ends_no_upright_displacement() -> None:
    """An upright displacement from 40 to 160, a plate in it whose top is left out, and a wall that rises into it: the
    line down leaves the plate, which it never entered. Taken for the end of the displacement, that would let the
    displacement's own end stand for the end of the wall."""
    wall, plate = (-3.0, -200.0, 0.0, 5.0, 200.0, 60.0), (-3.0, -200.0, 100.0, 5.0, 200.0, 120.0)
    whole = _with([wall, plate], [_upright(2.0, 160.0, bottom=40.0)])
    top = (whole.vertices[whole.faces][:, :, 2] == plate[5]).all(axis=1)
    assert whole.sheet_faces is not None
    mesh = CollisionMesh(whole.vertices, whole.faces[~top], None, None, whole.sheet_faces[~top])
    mesh.openings = _openings(wall, plate)
    field = build_field(mesh, BOX, SPAN)
    assert [_sees(field, z=z) for z in (30.0, 50.0, 80.0, 150.0, 180.0)] == [False] * 4 + [True]


def test_an_underside_at_the_very_top_of_an_upright_displacement_fills_nothing_under_it() -> None:
    """The line leaves a plate whose top is left out less than a thousandth of a unit under the place where it enters
    the displacement. At one height a line leaves first, so that exit ends no displacement."""
    plate = (-3.0, -200.0, 160.0017, 5.0, 200.0, 180.0)
    whole = _with([plate], [_upright(2.0, 160.0, bottom=40.0)])
    top = (whole.vertices[whole.faces][:, :, 2] == plate[5]).all(axis=1)
    assert whole.sheet_faces is not None
    mesh = CollisionMesh(whole.vertices, whole.faces[~top], None, None, whole.sheet_faces[~top])
    mesh.openings = _openings(plate)
    field = build_field(mesh, BOX, SPAN)
    assert [_sees(field, z=z) for z in (20.0, 80.0, 150.0)] == [True, False, False]


def test_only_cells_with_a_solid_that_is_not_there_are_kept() -> None:
    wall = (-8.0, -48.0, 0.0, 8.0, 48.0, 100.0)
    mesh = _with([wall])
    solids = [_planes(GROUND), _planes(wall)]
    assert len(opening_cells(mesh, BOX, [(-20.0, 400.0)], (solids, []))) == 0
    # Without the wall among the solids, its faces hold one that is not there.
    cells = opening_cells(mesh, BOX, [(-20.0, 400.0)], (solids[:1], []))
    assert cells.min(axis=0).tolist() == [-2, -7]
    assert cells.max(axis=0).tolist() == [1, 6]
    assert len(opening_cells(mesh, BOX, [(110.0, 400.0)], (solids[:1], []))) == 0


def test_the_openings_are_kept_in_the_mesh_file_and_a_file_without_them_opens_nothing(tmp_path: Path) -> None:
    mesh = _with([_HIGH])
    mesh.openings = _openings(_HIGH)
    write_mesh(tmp_path / "a.npz", mesh)
    kept = read_mesh(tmp_path / "a.npz").openings
    assert kept is not None
    for one, other in zip(mesh.openings.__dict__.values(), kept.__dict__.values(), strict=True):
        assert np.array_equal(one, other)
    mesh.openings = None
    write_mesh(tmp_path / "b.npz", mesh)
    assert read_mesh(tmp_path / "b.npz").openings is None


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
    mesh.openings = _openings((-200.0, -200.0, 200.0, 200.0, 200.0, 400.0), (0.0, 0.0, 150.0, 30.0, 30.0, 180.0))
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


def test_a_prop_piece_is_as_large_as_its_own_triangles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two boxes of one model share their points, as the pieces of a compound model do: the gap between them, wide
    enough for a player, is open."""
    corner = np.array([[0, 0, 0], [8, 0, 0], [0, 8, 0], [0, 0, 8]], float)
    points = np.concatenate([corner, corner + np.array([48.0, 0.0, 0.0])])
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    pieces = [(points, faces), (points, faces + 4)]
    monkeypatch.setattr(collision, "static_prop_pieces", lambda bsp, root: iter(pieces))
    monkeypatch.setattr(collision, "collision_brushes", lambda *_: iter(()))
    monkeypatch.setattr(collision, "labelled_collision_brushes", lambda *_, **__: iter(()))
    view, clips = collision.map_solids(cast(Any, None), Path())
    assert not clips
    assert [(s.low[0], s.high[0]) for s in view] == [(0.0, 8.0), (48.0, 56.0)]


@pytest.mark.parametrize(("gap", "opened"), [(1.3, True), (0.9, False)])
def test_a_hit_inside_a_solid_stretch_does_not_cut_a_gap_too_short_to_open(gap: float, opened: bool) -> None:
    """Two crates with `gap` between them, and a hit in the middle of it that ends nothing (a narrow side that a line
    grazes). Each half is under the 1 unit that gets opened. The minimum is for the gap as a whole."""
    under, over = 32.0, 32.0 + gap
    mesh = _with([])
    mesh.openings = _openings((-40.0, -150.0, 0.0, 40.0, 150.0, under), (-40.0, -150.0, over, 40.0, 150.0, 80.0))
    triangles = mesh_triangles(mesh)
    grid = tile_hits(mesh, BOX, 8.0)
    hits = _no_hits(triangles, grid.origin, grid.nx, grid.ny)
    middle = round((0.0 - hits.origin[0]) / 8.0) * hits.ny + round((0.0 - hits.origin[1]) / 8.0)
    z = np.array([80.0, over, under + gap / 2, under, 0.0])
    depth = np.array([1, 1, 1, 1, 0])
    rays = np.full(len(z), middle, np.int64)
    cut_rays, cut_z, cut_step = _open_undersides_from_depths(hits, triangles, 8.0, rays=rays, z=z, depth=depth)
    assert (cut_rays == middle).all()

    heights = np.concatenate([z, cut_z])
    steps = np.concatenate([np.diff(depth, prepend=0), cut_step])
    order = np.argsort(-heights, kind="stable")
    heights, steps = heights[order], steps[order]
    count = 0
    left = [count := max(count + int(step), 0) for step in steps]

    def held(at: float) -> bool:
        return left[int((heights > at).sum()) - 1] > 0

    assert held(under + gap / 4) is not opened
    assert held(under + 3 * gap / 4) is not opened
    assert held(under / 2)
    assert held((over + 80.0) / 2)
