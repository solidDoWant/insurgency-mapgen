"""What stops a view: roofs, clip, walls, hills and terrain in the sight field, and the same answer both ways."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import sightfield
from mapgen.sim.hullfield import HullField, blast_lines, build_field, mesh_triangles
from mapgen.sim.sight import pair_sight
from mapgen.sim.sightfield import (
    CELL,
    VIEW_CELL,
    SightFieldError,
    blast_grid_of,
    grid_of,
    line_clear,
    lines_clear,
    solid_grid_of,
    view_grid_of,
    with_view,
)
from tests.sim.test_field_walls import _grid, _openings, _walks_across, _with
from tests.sim.test_hullfield import BOX

SPAN = (-100.0, 300.0)
STANDING, CROUCHED = 69.0, 44.0
FAR = 90.0


def _mesh(*boxes: tuple[float, ...], quads: Any = None, clip: int = 0, no_hull: bool = False) -> CollisionMesh:
    return _with(list(boxes), quads, clip=clip, no_hull=no_hull)


def _field(mesh: CollisionMesh) -> HullField:
    return build_field(mesh_triangles(mesh), BOX, SPAN)


def _sees(field: HullField, a: float = STANDING, b: float = STANDING, y: float = 0.0) -> bool:
    ends = jnp.array([[-FAR, y, a], [FAR, y, b]])
    there, back = (bool(line_clear(grid_of(field), ends[i], ends[1 - i])) for i in (0, 1))
    assert there is back
    return there


def _prism(ridge: float, eaves: float = 0.0) -> CollisionMesh:
    """A solid roof 80 units deep along y whose two steep sides meet at `ridge` over x = 0."""
    ring = [(-20.0, eaves), (20.0, eaves), (0.0, ridge)]
    vertices = np.array([(x, y, z) for y in (-40.0, 40.0) for x, z in ring])
    faces = [(0, 1, 2), (5, 4, 3)]
    for i in range(3):
        j = (i + 1) % 3
        faces += [(i, i + 3, j), (j, i + 3, j + 3)]
    shape = np.array(faces, np.int64)
    corners = vertices[shape]
    volume = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum()
    return CollisionMesh(vertices, shape if volume > 0 else shape[:, ::-1])


def _joined(*parts: CollisionMesh) -> CollisionMesh:
    counts = np.cumsum([0, *(len(p.vertices) for p in parts)])
    faces = np.concatenate([np.asarray(p.faces) + n for p, n in zip(parts, counts, strict=False)])
    return CollisionMesh(np.concatenate([p.vertices for p in parts]), faces)


def test_two_players_see_each_other_over_a_steep_roof_and_not_through_it() -> None:
    assert _sees(_field(_joined(_mesh(), _prism(60.0))))
    assert not _sees(_field(_joined(_mesh(), _prism(90.0))))
    assert not _sees(_field(_joined(_mesh(), _prism(60.0))), CROUCHED, CROUCHED)


def test_a_player_clip_hides_nothing_and_still_stops_the_mover() -> None:
    wall = (-10.0, -200.0, 0.0, 10.0, 200.0, 200.0)
    clip, solid = _field(_mesh(wall, clip=1)), _field(_mesh(wall))
    assert _sees(clip)
    assert not _sees(solid)
    assert not _walks_across(clip)


def test_a_player_clip_is_no_cover_from_a_blast_and_a_wall_is() -> None:
    wall = (-10.0, -200.0, 0.0, 10.0, 200.0, 200.0)
    for floor in (0.0, 3.0):
        start, eye = jnp.array([-FAR, 0.0, floor + 1.0]), jnp.array([[FAR, 0.0, floor + STANDING]])
        for clip in (0, 1):
            field = _field(_mesh((-200.0, -200.0, -20.0, 200.0, 200.0, floor), wall, clip=clip))
            assert bool(blast_lines(_grid(field), grid_of(field), start, eye, 750.0)[0]) is bool(clip)


@pytest.mark.parametrize("offset", [0.0, 2.0, 5.0, 7.0])
def test_a_terrain_sheet_stops_a_line_from_above_it_to_below_it(offset: float) -> None:
    """A slope with nothing under it: a hill between two players hides them, and one low enough does not."""

    def hill(top: float) -> HullField:
        up = [[-60.0 + offset, -200.0, 0.0], [offset, -200.0, top], [offset, 200.0, top], [-60.0 + offset, 200.0, 0.0]]
        down = [[offset, -200.0, top], [60.0 + offset, -200.0, 0.0], [60.0 + offset, 200.0, 0.0], [offset, 200.0, top]]
        return _field(_mesh(quads=[up, down]))

    assert not _sees(hill(90.0))
    assert _sees(hill(60.0))
    assert not _sees(hill(60.0), CROUCHED, CROUCHED)


def test_terrain_without_a_hull_stops_a_view_and_not_a_walk() -> None:
    wall = [[0.0, -200.0, 0.0], [0.0, 200.0, 0.0], [0.0, 200.0, 200.0], [0.0, -200.0, 200.0]]
    field = _field(_mesh(quads=[wall], no_hull=True))
    assert not _sees(field)
    assert _walks_across(field)


def test_a_wall_taller_than_the_field_and_a_thin_fence_stop_a_view() -> None:
    assert not _sees(_field(_mesh((-10.0, -200.0, 0.0, 10.0, 200.0, 900.0))))
    # A plank one unit thick, whose middle is in no box's middle, still hides what is under it.
    plank = _field(_mesh((-FAR, -200.0, 57.0, FAR + 9.0, 200.0, 58.0)))
    assert not _sees(plank, STANDING, CROUCHED)
    assert _sees(plank)


def _placed(mesh: CollisionMesh, degrees: float, by: Any = (0.0, 0.0)) -> CollisionMesh:
    """`mesh` turned about the upright through (0, 0), then moved by `by`."""
    corners = np.array(mesh.vertices)
    corners[:, :2] = _turn(corners[:, :2], degrees) + np.asarray(by)
    return CollisionMesh(corners, mesh.faces)


def _turn(points: Any, degrees: float) -> Any:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.asarray(points, float) @ np.array([[c, s], [-s, c]])


def _open_share(mesh: CollisionMesh, places: Any, degrees: float, by: Any, skew: float = 0.0) -> float:
    """The share of the lines through the wall at x = 0 that are open. They cross the places y of the wall, `skew` units
    to the side of straight on, before all is turned and moved as `_placed` does."""
    whole = _joined(_mesh(), _placed(mesh, degrees, by))
    whole.openings = mesh.openings
    field = _field(whole)
    ends = [
        np.column_stack([_turn([(x, y + side) for y in places], degrees) + np.asarray(by), np.full(len(places), 64.0)])
        for x, side in ((-60.0, 0.0), (60.0, skew))
    ]
    look = jax.vmap(lambda a, b: line_clear(grid_of(field), a, b))
    return float(np.asarray(look(jnp.asarray(ends[0], jnp.float32), jnp.asarray(ends[1], jnp.float32))).mean())


SHIFTS = np.random.default_rng(1).uniform(-4.0, 4.0, (6, 2))


@pytest.mark.parametrize("degrees", [0.0, 15.0, 30.0, 45.0])
@pytest.mark.parametrize("thick", [1.0, 2.0, 4.0])
def test_a_plate_thinner_than_a_cell_stops_a_view_at_every_angle_to_the_grid(thick: float, degrees: float) -> None:
    """Between the middles of the cells there is room for the whole plate: before, up to all lines passed one of 1 unit.
    Those left go through the corner where two boxes meet."""
    plate = _mesh((-thick / 2, -150.0, 0.0, thick / 2, 150.0, 200.0))
    share = np.mean([_open_share(plate, np.arange(-60.0, 60.0, 1.5), degrees, by, 20.0) for by in SHIFTS])
    assert share <= (0.0 if degrees == 0.0 else 0.1)


@pytest.mark.parametrize("degrees", [0.0, 15.0, 30.0, 45.0])
def test_a_doorway_of_16_units_in_a_thin_wall_stays_open(degrees: float) -> None:
    wall = _mesh((-2.0, -150.0, 0.0, 2.0, -8.0, 200.0), (-2.0, 8.0, 0.0, 2.0, 150.0, 200.0))
    share = np.mean([_open_share(wall, np.linspace(-5.0, 5.0, 9), degrees, by) for by in SHIFTS])
    assert share >= 0.8


@pytest.mark.parametrize("fault", ["inwards", "missing"])
def test_a_wall_with_one_wrong_side_stops_a_view(fault: str) -> None:
    """The top of a wall 40 units thick faces inwards or is missing, so nothing on the way down enters the wall."""
    wall = _mesh((-20.0, -150.0, 0.0, 20.0, 150.0, 200.0))
    tri = np.asarray(wall.vertices)[np.asarray(wall.faces)]
    top = (tri[:, :, 2] > 199.0).all(axis=1)
    assert top.sum() == 2
    faces = np.asarray(wall.faces).copy()
    if fault == "inwards":
        faces[top] = faces[top][:, ::-1]
    else:
        faces = faces[~top]
    broken = CollisionMesh(np.asarray(wall.vertices), faces)
    assert _open_share(broken, np.arange(-60.0, 60.0, 1.5), 0.0, (0.0, 0.0)) == 0.0


def test_two_sides_that_meet_are_no_solid() -> None:
    """Two sides without a solid of the map behind them: the export knows that only the ground is there, so the space
    behind them stays open."""
    wall = _mesh((-20.0, -150.0, 0.0, 20.0, 150.0, 200.0))
    tri = np.asarray(wall.vertices)[np.asarray(wall.faces)]
    kept = (np.abs(tri[:, :, 0]) <= 20.0).all(axis=1) & (tri[:, :, 2] >= 0.0).all(axis=1)
    kept &= (tri[:, :, 1] < -149.0).all(axis=1) | (tri[:, :, 2] > 199.0).all(axis=1)
    assert kept.sum() == 4
    corner = CollisionMesh(np.asarray(wall.vertices), np.asarray(wall.faces)[kept])
    corner.openings = _openings()
    assert _open_share(corner, np.arange(-60.0, 60.0, 1.5), 0.0, (0.0, 0.0)) == 1.0


def test_slivers_alone_are_no_solid() -> None:
    """The narrow sides of a plate that runs across the grid, without its two wide ones, fill nothing between them."""
    ring = [(-60.0, -60.0), (60.0, 60.0), (60.0, 60.02), (-60.0, -59.98)]
    vertices = np.array([(x, y, z) for z in (40.0, 120.0) for x, y in ring])
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7]])
    field = _field(_joined(_mesh(), CollisionMesh(vertices, faces)))
    beside = jnp.array([[-40.0, 40.0, STANDING], [20.0, 40.0, STANDING]])
    assert bool(line_clear(grid_of(field), beside[0], beside[1]))


def _pieces(*sides: float, gap: tuple[float, float] | None = None) -> CollisionMesh:
    """The broad sides at each x of `sides` of a wall along y, facing away from x = 0 and cut into triangles of their
    own that share no corner, without the narrow sides. No piece lies between the y of `gap`."""
    corners = []
    for z in np.arange(0.0, 200.0, 25.0):
        for y in np.arange(-150.0, 150.0, 10.0):
            if gap is not None and gap[0] <= y < gap[1]:
                continue
            for x in sides:
                quad = np.array([(x, y, z), (x, y + 10.0, z), (x, y + 10.0, z + 25.0), (x, y, z + 25.0)])
                corners.append(quad[[0, 1, 2, 0, 2, 3]] if x >= 0 else quad[[2, 1, 0, 3, 2, 0]])
    points = np.concatenate(corners)
    return CollisionMesh(points, np.arange(len(points)).reshape(-1, 3))


@pytest.mark.parametrize("degrees", [0.0, 15.0, 30.0, 45.0])
@pytest.mark.parametrize("cell", [CELL, VIEW_CELL])
def test_a_thin_wall_cut_into_pieces_stops_a_view_and_its_doorway_does_not(degrees: float, cell: float) -> None:
    """No piece is a solid with a known shape, and no upright line meets the wall. Its sides say how thick it is."""
    places = np.arange(-60.0, 60.0, 1.5)

    def share(wall: CollisionMesh, places: Any, by: Any) -> float:
        whole = _joined(_mesh(), _placed(wall, degrees, by))
        field = with_view(_field(whole), mesh_triangles(whole), BOX, SPAN)
        ends = [
            np.column_stack([_turn([(x, y) for y in places], degrees) + np.asarray(by), np.full(len(places), 64.0)])
            for x in (-60.0, 60.0)
        ]
        grid = grid_of(field) if cell == CELL else view_grid_of(field)
        look = jax.vmap(lambda a, b: line_clear(grid, a, b))
        return float(np.asarray(look(jnp.asarray(ends[0], jnp.float32), jnp.asarray(ends[1], jnp.float32))).mean())

    whole = _mesh((-1.0, -150.0, 0.0, 1.0, 150.0, 200.0))
    for by in SHIFTS[:3]:
        # Those that pass the whole wall go through the corner where two boxes meet.
        assert share(_pieces(-1.0, 1.0), places, by) <= share(whole, places, by) < 0.2
    opened = _pieces(-1.0, 1.0, gap=(-10.0, 10.0))
    assert np.mean([share(opened, np.linspace(-5.0, 5.0, 9), by) for by in SHIFTS[:3]]) >= 0.8


@pytest.mark.parametrize("breaks", [False, True])
@pytest.mark.parametrize("x", [0.0, 3.0])
def test_glass_that_is_one_loose_face_stops_a_thrown_item_and_no_view(x: float, breaks: bool) -> None:
    """The window of a car is one face without a solid. The glass that breaks is apart, for the reader that knows
    which of it is whole."""
    ground, pane = _mesh(), _pieces(x)
    whole = _joined(ground, pane)
    glass = np.arange(len(whole.faces)) >= len(ground.faces)
    field = _field(CollisionMesh(whole.vertices, whole.faces, glass_faces=glass, pane_faces=glass & breaks))
    ends = jnp.array([[-FAR, 3.0, STANDING], [FAR, 3.0, STANDING]])
    for one, other in (ends, ends[::-1]):
        assert not bool(line_clear(solid_grid_of(field), one, other))
        assert not bool(line_clear(blast_grid_of(field), one, other))
        assert bool(line_clear(blast_grid_of(field, panes=False), one, other)) is breaks
        assert bool(line_clear(grid_of(field), one, other))


@pytest.mark.parametrize("up", [False, True])
def test_a_flat_loose_pane_stops_a_thing_that_falls_and_nothing_under_it(up: bool) -> None:
    ground, height = _mesh(), 71.0
    roof = np.array([[-60, -60, height], [60, -60, height], [60, 60, height], [-60, 60, height]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    whole = _joined(ground, CollisionMesh(roof, faces if up else faces[:, ::-1]))
    glass = np.arange(len(whole.faces)) >= len(ground.faces)
    mesh = CollisionMesh(whole.vertices, whole.faces, glass_faces=glass)
    mesh.openings = _openings()
    field = _field(mesh)
    over, under = jnp.array([1.0, 2.0, 150.0]), jnp.array([30.0, 2.0, 20.0])
    assert not bool(line_clear(solid_grid_of(field), over, under))
    assert bool(line_clear(solid_grid_of(field), under, jnp.array([-30.0, 2.0, 60.0])))
    assert bool(line_clear(grid_of(field), over, under))


def test_a_plank_that_tapers_stops_a_view_where_it_is_thinner_than_a_cell() -> None:
    """The wall is 9 units thick at one end and 1 at the other, so its thickest place says nothing of the rest."""
    corners = np.array([(-150.0, -4.5), (150.0, -0.5), (150.0, 0.5), (-150.0, 4.5)])[:, ::-1]
    points = np.array([(x, y, z) for z in (0.0, 200.0) for x, y in corners])
    sides = [(0, 3, 2, 1), (4, 5, 6, 7), *((i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4))]
    faces = np.array([t for a, b, c, d in sides for t in ((a, b, c), (a, c, d))])
    tri = points[faces]
    outward = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) > 0
    plank = CollisionMesh(points, faces if outward else faces[:, ::-1])
    share = [_open_share(plank, np.arange(-60.0, 100.0, 1.5), 0.0, (by, 0.0)) for by in (-3.0, 0.0, 2.0, 4.0)]
    assert max(share) == 0.0


def test_the_answer_for_a_random_pair_is_that_of_rays_on_the_mesh_and_the_same_both_ways() -> None:
    """Rays on the mesh are the reference. Only lines that pass a box's edge within a cell may differ."""
    boxes = [
        (-120.0, -60.0, 0.0, -88.0, 60.0, 52.0),
        (-40.0, -150.0, 0.0, -20.0, 40.0, 120.0),
        (30.0, 0.0, 0.0, 70.0, 120.0, 60.0),
        (90.0, -120.0, 0.0, 130.0, -40.0, 90.0),
    ]
    mesh = _mesh(*boxes)
    field = _field(mesh)
    rng = np.random.default_rng(7)
    a, b = (np.column_stack([rng.uniform(-180, 180, (4000, 2)), np.zeros(4000)]) for _ in range(2))
    a[:, 2] = b[:, 2] = np.where(np.arange(4000) % 2 == 0, STANDING, CROUCHED)
    outside = ~(mesh.inside_solid(a) | mesh.inside_solid(b))
    a, b = a[outside], b[outside]
    grid = grid_of(field)
    look = jax.jit(jax.vmap(lambda p, q: line_clear(grid, p, q)))
    x, y = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
    there, back = np.asarray(look(x, y)), np.asarray(look(y, x))
    clear = mesh.visible_many(np.stack([a, b], axis=1))
    assert (there != back).mean() < 0.005
    hidden_shown, visible_missed = there[~clear].mean(), (~there[clear]).mean()
    assert hidden_shown < 0.03
    assert visible_missed < 0.03


def test_the_eye_line_decides_alone_and_a_table_that_sees_nothing_hides_nobody() -> None:
    grid = grid_of(_field(_mesh()))
    points = jnp.array([[-FAR, 0.0, 0.0], [FAR, 0.0, 0.0]])
    blind = (jnp.zeros((2, 2, 1, 1), jnp.bool_), jnp.zeros((2, 4)))
    seen = pair_sight(blind, grid, jnp.arange(2), points, points + jnp.array([0.0, 0.0, STANDING]))
    assert np.asarray(seen).all()


def test_lines_to_one_vertical_are_what_each_line_is_alone_and_outside_the_field_is_open() -> None:
    grid = grid_of(_field(_mesh((-10.0, -200.0, 0.0, 10.0, 200.0, 50.0))))
    eye = jnp.array([-FAR, 0.0, STANDING])
    ends = jnp.array([[FAR, 0.0, z] for z in (4.0, 30.0, 60.0, 100.0)])
    assert lines_clear(grid, eye, ends).tolist() == [bool(line_clear(grid, eye, e)) for e in ends]
    far = jnp.array([0.0, 5000.0, 10.0])
    assert bool(line_clear(grid, far, far + jnp.array([100.0, 0.0, 0.0])))


def test_a_field_built_for_a_mover_alone_is_refused() -> None:
    empty = np.zeros((1, 1, 4), np.float32)
    with pytest.raises(SightFieldError):
        grid_of(HullField(np.zeros(2, np.float32), empty, empty))
    assert CELL == 8.0


def test_the_strips_the_solid_is_built_in_leave_no_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slope, a roof turned against the grid and a thin plate, all across the borders of the strips."""
    slope = [[[-90.0, -60.0, 40.0], [90.0, -60.0, 60.0], [90.0, 60.0, 90.0], [-90.0, 60.0, 50.0]]]
    plate = _mesh((-1.5, -150.0, 0.0, 1.5, 150.0, 200.0))
    for mesh in (_mesh((-70.0, -50.0, 0.0, 70.0, 50.0, 8.0), quads=slope), _joined(_prism(90.0), _placed(plate, 70.0))):
        built = []
        for strip in (256, 5):
            monkeypatch.setattr(sightfield, "_STRIP", strip)
            built.append(sightfield.build_sight_field(mesh_triangles(mesh), BOX, SPAN, VIEW_CELL).solid)
        assert built[0].any()
        np.testing.assert_array_equal(built[0], built[1])
