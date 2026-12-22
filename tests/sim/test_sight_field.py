"""What stops a view: roofs, clip, walls, hills and terrain in the sight field, and the same answer both ways."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.hullfield import HullField, blast_lines, build_field, mesh_triangles
from mapgen.sim.sight import pair_sight
from mapgen.sim.sightfield import CELL, SightFieldError, grid_of, line_clear, lines_clear
from tests.sim.test_field_walls import _grid, _walks_across, _with
from tests.sim.test_hullfield import BOX

SPAN = (-100.0, 300.0)
STANDING, CROUCHED = 69.0, 44.0
FAR = 90.0


def _mesh(*boxes: tuple[float, ...], quads: Any = None, clip: int = 0, no_hull: bool = False) -> CollisionMesh:
    return _with(list(boxes), quads, clip=clip, no_hull=no_hull)


def _field(mesh: CollisionMesh, *, no_hull: bool = False) -> HullField:
    return build_field(mesh_triangles(mesh, honour_no_hull=no_hull), BOX, SPAN)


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
    field = _field(_mesh(quads=[wall], no_hull=True), no_hull=True)
    assert not _sees(field)
    assert _walks_across(field)


def test_a_wall_taller_than_the_field_and_a_thin_fence_stop_a_view() -> None:
    assert not _sees(_field(_mesh((-10.0, -200.0, 0.0, 10.0, 200.0, 900.0))))
    # A plank one unit thick, whose middle is in no box's middle, still hides what is under it.
    plank = _field(_mesh((-FAR, -200.0, 57.0, FAR + 9.0, 200.0, 58.0)))
    assert not _sees(plank, STANDING, CROUCHED)
    assert _sees(plank)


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
