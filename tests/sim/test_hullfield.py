"""A bot's hull cannot end a move inside solid space: it steps up, ducks under, slides along walls."""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.clipcheck import clip_check
from mapgen.sim.hullfield import (
    CELL,
    HULL_HALF_WIDTH,
    STANCE_HEIGHTS,
    STEP_HEIGHT,
    HullField,
    build_field,
    field_hits,
    field_over,
    fields_from_hits,
    hull_move,
    hull_move_substeps,
    hull_moves,
    hull_sight,
    hull_sights,
    link_passable,
    mesh_triangles,
    pack_fields,
    tile_hits,
)
from mapgen.sim.jaxcache import drain_compiles

STAND, CROUCH, PRONE = STANCE_HEIGHTS
BOX = np.array([-200.0, -200.0, 200.0, 200.0])


def _boxes(*boxes: tuple[float, float, float, float, float, float]) -> CollisionMesh:
    """A mesh of axis-aligned boxes (min x, min y, min z, max x, max y, max z)."""
    vertices: list[np.ndarray] = []
    faces: list[list[int]] = []
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for x0, y0, z0, x1, y1, z1 in boxes:
        base = len(vertices) * 8
        vertices.append(np.array(list(itertools.product((x0, x1), (y0, y1), (z0, z1))), np.float64))
        corners = vertices[-1]
        middle = corners.mean(axis=0)
        for quad in quads:
            normal = np.cross(corners[quad[1]] - corners[quad[0]], corners[quad[2]] - corners[quad[0]])
            outward = normal @ (corners[list(quad)].mean(axis=0) - middle) >= 0
            side = quad if outward else (quad[0], quad[3], quad[2], quad[1])  # wind each side to face out
            a, b, c, d = (base + q for q in side)
            faces += [[a, b, c], [a, c, d]]
    return CollisionMesh(np.concatenate(vertices), np.array(faces, np.int64))


GROUND = (-300.0, -300.0, -20.0, 300.0, 300.0, 0.0)


def _field(*boxes: tuple[float, float, float, float, float, float]) -> HullField:
    return build_field(_boxes(GROUND, *boxes), BOX, (-100.0, 300.0))


def _move(field: HullField, start: list[float], end: list[float], height: float = STAND) -> np.ndarray:
    out = hull_move(
        (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin)),
        jnp.asarray(start, jnp.float32),
        jnp.asarray(end, jnp.float32),
        jnp.float32(height),
    )
    return np.asarray(out)


def _assert_stopped_at(out: np.ndarray, wall: float) -> None:
    """The hull moved toward a wall at x `wall` but stopped short of the 10-unit move, on the floor, its
    front inside the wall by less than the field's cell."""
    assert out[0] < 10.0
    assert out[0] + HULL_HALF_WIDTH < wall + CELL
    assert np.allclose(out[1:], [0.0, 0.0])


def test_a_blocked_hull_comes_up_close_to_the_wall() -> None:
    # The wall starts at x 20: a 10-unit move would put the hull's front at 27, half of it at 22.
    out = _move(_field((20.0, -100.0, 0.0, 40.0, 100.0, 120.0)), [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    assert out[0] > 0.0
    _assert_stopped_at(out, 20.0)


def test_a_move_on_open_ground_is_taken_with_the_feet_on_the_floor() -> None:
    out = _move(_field(), [0.0, 0.0, 5.0], [12.0, 5.0, 5.0])
    assert np.allclose(out, [12.0, 5.0, 0.0])


def test_a_step_of_18_units_is_climbed_and_one_higher_is_a_wall() -> None:
    # A block ahead (x from 20), its top at 18 units (the default of `sv_stepsize`, read in the server library), then
    # one unit higher.
    assert STEP_HEIGHT == 18.0
    climbed = _move(_field((20.0, -100.0, 0.0, 100.0, 100.0, STEP_HEIGHT)), [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    blocked = _move(_field((20.0, -100.0, 0.0, 100.0, 100.0, STEP_HEIGHT + 1.0)), [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    assert np.allclose(climbed, [10.0, 0.0, STEP_HEIGHT])
    _assert_stopped_at(blocked, 20.0)


def test_an_overhang_blocks_a_standing_hull_but_not_a_crouched_one() -> None:
    # A beam over the floor ahead whose underside is just above the crouched hull, below the standing one.
    field = _field((20.0, -100.0, CROUCH + 1.0, 100.0, 100.0, 120.0))
    standing = _move(field, [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], STAND)
    crouched = _move(field, [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], CROUCH)
    _assert_stopped_at(standing, 20.0)
    assert np.allclose(crouched, [10.0, 0.0, 0.0])


def test_a_hull_does_not_walk_into_a_pillar_on_the_floor() -> None:
    # A pillar taller than the hull, standing on the ground: inside it is solid, not a room as tall as it is.
    out = _move(_field((20.0, -100.0, 0.0, 60.0, 100.0, 200.0)), [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    _assert_stopped_at(out, 20.0)


def test_a_brush_inside_another_gives_no_floor() -> None:
    # A low block inside a tall one (overlapping brushes): the low block's top is inside solid space.
    field = _field((20.0, -100.0, 0.0, 60.0, 100.0, 200.0), (20.0, -100.0, 0.0, 60.0, 100.0, 10.0))
    out = _move(field, [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    _assert_stopped_at(out, 20.0)


def test_a_hull_fits_right_up_to_a_wall() -> None:
    # The wall starts at x 20; a hull centred at 2 reaches 19.
    out = _move(_field((20.0, -100.0, 0.0, 40.0, 100.0, 120.0)), [0.0, 0.0, 0.0], [2.0, 0.0, 0.0])
    assert np.allclose(out, [2.0, 0.0, 0.0])


def test_a_hull_walks_under_a_ceiling_of_two_stacked_slabs() -> None:
    # One slab's top is the other's bottom: both faces count, so the room under them stays open.
    field = _field((-150.0, -150.0, 100.0, 150.0, 150.0, 110.0), (-150.0, -150.0, 110.0, 150.0, 150.0, 130.0))
    out = _move(field, [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    assert np.allclose(out, [10.0, 0.0, 0.0])


def test_a_hull_blocked_across_slides_along_the_wall() -> None:
    # A wall ahead in x; the move has a y part, which is taken.
    out = _move(_field((20.0, -100.0, 0.0, 40.0, 100.0, 120.0)), [0.0, 0.0, 0.0], [10.0, 8.0, 0.0])
    assert np.allclose(out, [0.0, 8.0, 0.0])


def test_a_hull_inside_solid_space_is_let_out() -> None:
    # A spawn inside a crate: no place near it fits, so the move goes through rather than freeze the bot.
    out = _move(_field((-30.0, -30.0, 0.0, 30.0, 30.0, 40.0)), [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    assert np.allclose(out[:2], [10.0, 0.0])


def test_the_field_is_the_same_on_every_build() -> None:
    mesh = _boxes(GROUND, (20.0, -100.0, 0.0, 100.0, 100.0, 30.0), (-80.0, 40.0, 60.0, 0.0, 90.0, 70.0))
    first = build_field(mesh, BOX, (-100.0, 300.0))
    second = build_field(mesh, BOX, (-100.0, 300.0))
    assert first.floors.tobytes() == second.floors.tobytes()
    assert first.free.tobytes() == second.free.tobytes()


def test_the_clip_check_counts_a_surface_inside_the_hull_of_the_stance() -> None:
    # A beam whose underside is 60 over the floor: inside a standing hull, above a crouched one.
    mesh = _boxes(GROUND, (-50.0, -50.0, 60.0, 50.0, 50.0, 80.0))
    clipped, floating = clip_check(mesh, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 40.0]], [0, 1, 0])
    assert clipped.tolist() == [True, False, True]
    assert floating.tolist() == [False, False, True]


def test_the_clip_check_counts_a_hull_resting_on_a_ledge_with_its_centre_over_a_drop_as_supported() -> None:
    # A ledge up to x 0 at height 0, a pit floor 63 lower. The hull is 17 units either side of its centre.
    mesh = _boxes((-400.0, -100.0, -100.0, -63.0, 100.0, -63.0), (-400.0, -100.0, -63.0, 0.0, 100.0, 0.0))
    feet = [[16.0, 0.0, 0.0], [18.0, 0.0, 0.0], [-10.0, 0.0, 0.0]]
    _, floating = clip_check(mesh, feet, [0, 0, 0])
    assert floating.tolist() == [False, True, False]


def test_a_walkway_under_a_stack_of_thin_beams_keeps_its_floor() -> None:
    # More slabs stacked overhead (from x 20) than the field keeps floors: the walkway under them stays walkable.
    slabs = [(20.0, -150.0, 150.0 + 2.0 * k, 150.0, 150.0, 152.0 + 2.0 * k) for k in range(6)]
    out = _move(_field(*slabs), [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    assert np.allclose(out, [10.0, 0.0, 0.0])


def _link(field: HullField, start: list[float], end: list[float]) -> bool:
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    return bool(link_passable(grid, jnp.asarray(start, jnp.float32), jnp.asarray(end, jnp.float32), STAND, 40))


def test_a_link_through_a_wall_is_not_passable_and_one_beside_it_is() -> None:
    field = _field((40.0, -20.0, 0.0, 60.0, 20.0, 120.0))
    assert not _link(field, [0.0, 0.0, 0.0], [100.0, 0.0, 0.0])
    assert _link(field, [0.0, 60.0, 0.0], [100.0, 60.0, 0.0])


def test_a_link_down_a_drop_is_passable_and_back_up_it_is_not() -> None:
    # A platform 40 up from x -200 to 30: off its edge the hull falls to the ground; it cannot climb back.
    field = _field((-200.0, -200.0, 0.0, 30.0, 200.0, 40.0))
    assert _link(field, [0.0, 0.0, 40.0], [100.0, 0.0, 0.0])
    assert not _link(field, [100.0, 0.0, 0.0], [0.0, 0.0, 40.0])


def test_a_link_up_a_stair_step_is_passable() -> None:
    field = _field((40.0, -200.0, 0.0, 200.0, 200.0, STEP_HEIGHT))
    assert _link(field, [0.0, 0.0, 0.0], [100.0, 0.0, STEP_HEIGHT])


def test_a_link_from_an_area_centre_inside_a_crate_is_not_passable() -> None:
    # The mover lets a hull out of the crate, but a route must not start through it.
    field = _field((-30.0, -30.0, 0.0, 30.0, 30.0, 40.0))
    assert not _link(field, [0.0, 0.0, 0.0], [100.0, 0.0, 0.0])


def test_a_link_whose_start_overlaps_a_crate_is_not_passable_even_if_one_stride_clears_it() -> None:
    # The crate ends at x -14: a hull at 0 reaches -17, one stride on it is clear.
    field = _field((-40.0, -30.0, 0.0, -14.0, 30.0, 40.0))
    assert not _link(field, [0.0, 0.0, 0.0], [100.0, 0.0, 0.0])


def test_a_link_down_a_drop_the_fall_would_kill_is_not_passable() -> None:
    # The engine kills a player landing at 720 u/s or faster under gravity 800: from 324 units up.
    def drop(height: float) -> bool:
        field = build_field(
            _boxes((-300.0, -300.0, -20.0, 300.0, 300.0, 0.0), (-200.0, -200.0, 0.0, 30.0, 200.0, height)),
            BOX,
            (-100.0, height + 300.0),
        )
        return _link(field, [0.0, 0.0, height], [100.0, 0.0, 0.0])

    assert drop(320.0)
    assert not drop(324.0)


def test_a_link_down_steep_stairs_to_an_area_centre_on_a_low_step_is_passable() -> None:
    # Steps 10 high and 8 deep from a landing at 70: at x 36 the area lies on the step at 20, but the hull's
    # footprint still reaches the step at 40, which it stands on, as the engine's hull does.
    steps = [(8.0 * (k - 1), -200.0, 0.0, 8.0 * k, 200.0, 70.0 - 10.0 * k) for k in range(1, 7)]
    field = _field((-200.0, -200.0, 0.0, 0.0, 200.0, 70.0), *steps)
    assert _link(field, [-50.0, 0.0, 70.0], [36.0, 0.0, 20.0])


def test_a_wall_face_a_little_off_vertical_does_not_hide_the_floor_at_its_foot() -> None:
    # The exported mesh is not closed everywhere, so a wall face can stand alone; tilted by a fraction of a
    # degree, a vertical line through the grid point at the origin still crosses it.
    ground = _boxes(GROUND)
    wall = np.array([[-0.05, -50.0, 10.0], [-0.05, 50.0, 10.0], [0.05, 0.0, 60.0]])
    normal = np.cross(wall[1] - wall[0], wall[2] - wall[0])
    order = [0, 1, 2] if normal[2] > 0 else [0, 2, 1]
    mesh = CollisionMesh(
        np.concatenate([ground.vertices, wall]),
        np.concatenate([ground.faces, [[len(ground.vertices) + k for k in order]]]),
    )
    field = build_field(mesh, BOX, (-100.0, 300.0))
    i, j = (np.array([0.0, 0.0]) - BOX[:2]) / CELL
    assert 0.0 in field.floors[int(i), int(j)].tolist()


def test_a_hull_walks_under_two_slabs_that_meet_above_a_grid_line() -> None:
    # The slabs meet at x 40, on a line of the field's grid if it started at the box corner, and their
    # bottoms are at one height: the two faces leaving them there must both count.
    field = _field((0.0, -200.0, 100.0, 40.0, 200.0, 150.0), (40.0, -200.0, 100.0, 80.0, 200.0, 170.0))
    assert _link(field, [40.0, -60.0, 0.0], [40.0, 60.0, 0.0])


def test_a_tick_up_steep_stairs_climbs_in_short_moves_where_one_long_move_stops() -> None:
    # Steps 8 high and 8 deep from x 20: one 24-unit move puts the hull's front over more than a stair step
    # of rise, and it stops; two 12-unit moves climb at most two steps each, as the engine's short moves do.
    steps = [(20.0 + 8.0 * (k - 1), -200.0, 0.0, 200.0, 200.0, 8.0 * k) for k in range(1, 9)]
    field = _field(*steps)
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    start, end = jnp.asarray([0.0, 0.0, 0.0]), jnp.asarray([24.0, 0.0, 0.0])
    assert _move(field, [0.0, 0.0, 0.0], [24.0, 0.0, 0.0])[0] < 24.0
    climbed = np.asarray(hull_move_substeps(grid, start, end, jnp.float32(STAND)))
    assert np.allclose(climbed[:2], [24.0, 0.0])
    assert climbed[2] > STEP_HEIGHT


def test_a_free_tick_ends_where_one_move_puts_it() -> None:
    field = _field()
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    out = hull_move_substeps(grid, jnp.asarray([0.0, 0.0, 5.0]), jnp.asarray([13.0, 7.0, 5.0]), jnp.float32(STAND))
    assert np.array_equal(np.asarray(out), _move(field, [0.0, 0.0, 5.0], [13.0, 7.0, 5.0]))


# Steps 8 high and 8 deep from x 20 across the whole field: a 24-unit tick up them is blocked as one move and
# climbs as short moves, so every bot walking up them needs the split move in the same tick.
_STAIRS = tuple((20.0 + 8.0 * (k - 1), -200.0, 0.0, 200.0, 200.0, 8.0 * k) for k in range(1, 9))


def _batch_moves(field: HullField, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    count = len(starts)
    out = hull_moves(
        jnp.asarray(field.floors)[None],
        jnp.asarray(field.free)[None],
        jnp.zeros(count, jnp.int32),
        jnp.broadcast_to(jnp.asarray(field.origin), (count, 2)),
        jnp.asarray(starts, jnp.float32),
        jnp.asarray(ends, jnp.float32),
        jnp.full(count, STAND, jnp.float32),
        jnp.ones(count, jnp.bool_),
    )
    return np.asarray(out)


def _walk_up_the_stairs(field: HullField, ys: list[float], ticks: int) -> np.ndarray:
    """The feet of bots at y `ys` walking up the stairs in 24-unit ticks, one batch, tick by tick."""
    here = np.array([[0.0, y, 0.0] for y in ys], np.float32)
    path = []
    for _ in range(ticks):
        here = _batch_moves(field, here, here + np.array([24.0, 0.0, 0.0], np.float32))
        path.append(here)
    return np.stack(path, axis=1)


def test_a_bots_path_is_the_same_alone_and_among_many_blocked_bots() -> None:
    field = _field(*_STAIRS)
    others = [float(y) for y in np.linspace(-150.0, 150.0, 39)]
    alone = _walk_up_the_stairs(field, [0.0], 4)[0]
    # The bot comes last in a batch where every other bot is blocked on the stairs in the same tick.
    crowded = _walk_up_the_stairs(field, [*others, 0.0], 4)[-1]
    assert alone.tobytes() == crowded.tobytes()
    assert alone[-1][2] > 3 * STEP_HEIGHT


@pytest.mark.parametrize("blocked", [1, 4])
def test_every_blocked_bot_of_a_batch_gets_the_split_move_and_a_free_bot_the_whole_move(blocked: int) -> None:
    field = _field(*_STAIRS)
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    on_stairs = [[0.0, -100.0 + 50.0 * k, 0.0] for k in range(blocked)]
    # A bot on open ground, walking away from the stairs, is not blocked.
    starts = np.array([*on_stairs, [-100.0, 0.0, 0.0]], np.float32)
    ends = starts + np.array([[24.0, 0.0, 0.0]] * blocked + [[-24.0, 0.0, 0.0]], np.float32)
    alone = [
        np.asarray(hull_move_substeps(grid, jnp.asarray(s), jnp.asarray(e), jnp.float32(STAND)))
        for s, e in zip(starts, ends, strict=True)
    ]
    moved = _batch_moves(field, starts, ends)
    assert np.array_equal(moved, np.stack(alone))
    assert all(m[2] > STEP_HEIGHT for m in moved[:blocked])
    assert np.array_equal(moved[-1], _move(field, list(starts[-1]), list(ends[-1])))


def test_a_field_from_the_gathered_triangles_equals_one_from_the_mesh() -> None:
    mesh = _boxes(GROUND, (20.0, -100.0, 0.0, 40.0, 100.0, 120.0), (-80.0, -40.0, 0.0, -40.0, 0.0, 16.0))
    triangles = mesh_triangles(mesh)
    for box, span in [(BOX, (-100.0, 300.0)), (np.array([-50.0, -150.0, 60.0, 30.0]), (-10.0, 40.0))]:
        direct, gathered = build_field(mesh, box, span), build_field(triangles, box, span)
        for a, b in [(direct.origin, gathered.origin), (direct.floors, gathered.floors), (direct.free, gathered.free)]:
            assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("offset", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
def test_a_fence_thinner_than_a_cell_blocks_a_link_wherever_it_stands(offset: float) -> None:
    # Two units thick, so on some offsets no grid line of the field falls inside it.
    field = _field((40.0 + offset, -100.0, 0.0, 42.0 + offset, 100.0, 80.0))
    assert not _link(field, [0.0, 0.0, 0.0], [100.0, 0.0, 0.0])
    assert _link(field, [0.0, 120.0, 0.0], [100.0, 120.0, 0.0])


def _sight(field: HullField, eye: list[float], other: list[float]) -> bool:
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    return bool(hull_sight(grid, jnp.asarray(eye, jnp.float32), jnp.asarray(other, jnp.float32)))


def test_eye_line_through_a_wall_is_blocked() -> None:
    field = _field((-10.0, -200.0, 0.0, 10.0, 200.0, 200.0))
    assert not _sight(field, [-100, 0, 64], [100, 0, 64])


def test_eye_line_over_a_low_wall_and_in_the_open_is_clear() -> None:
    low = _field((-10.0, -200.0, 0.0, 10.0, 200.0, 30.0))
    assert _sight(low, [-100, 0, 64], [100, 0, 64])
    assert _sight(_field(), [-100, 0, 64], [100, 0, 64])


def test_a_one_cell_wall_across_the_longest_line_of_the_field_is_blocked() -> None:
    field = _field((-4.0, -200.0, 0.0, 4.0, 200.0, 200.0))
    assert not _sight(field, [-199, 199, 64], [199, -199, 64])


@settings(max_examples=25, deadline=None)
@given(
    wall=st.tuples(st.floats(-150, 100), st.floats(-150, 100), st.floats(5, 60), st.floats(5, 60), st.floats(1, 120)),
    eye=st.tuples(st.floats(-190, 190), st.floats(-190, 190), st.floats(20, 80)),
    end=st.tuples(st.floats(-190, 190), st.floats(-190, 190)),
    heights=st.lists(st.floats(-10, 120), min_size=1, max_size=6),
)
def test_lines_to_one_vertical_see_what_each_line_sees_on_its_own(
    wall: tuple[float, float, float, float, float],
    eye: tuple[float, float, float],
    end: tuple[float, float],
    heights: list[float],
) -> None:
    x, y, w, d, h = wall
    field = _field((x, y, 0.0, x + w, y + d, h), (x - 40.0, y, 0.0, x - 30.0, y + d, h / 2))
    floors, free, origin = field.floors, field.free, field.origin
    table, corners = pack_fields(floors[None], free[None], origin[None])
    grids = [
        (jnp.asarray(floors), jnp.asarray(free), jnp.asarray(origin)),
        (jnp.asarray(table), None, jnp.asarray(corners[0]), jnp.int32(0)),
    ]
    start = jnp.asarray(eye, jnp.float32)
    ends = jnp.asarray([[end[0], end[1], z] for z in heights], jnp.float32)
    for grid in grids:
        together = np.asarray(hull_sights(grid, start, ends))
        alone = np.array([bool(hull_sight(grid, start, e)) for e in ends])
        assert together.tolist() == alone.tolist()


def test_a_hull_beside_a_low_ledge_stands_on_the_highest_floor_under_its_footprint() -> None:
    # The ledge starts 10 units from the hull's centre, inside its 17-unit half width: the feet are on the ledge,
    # so the bot's height is above the floor under its centre.
    field = _field((10.0, -100.0, 0.0, 100.0, 100.0, 10.0))
    end = _move(field, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert end[2] == pytest.approx(10.0)


@settings(max_examples=40, deadline=None)
@given(
    boxes=st.lists(
        st.tuples(
            st.floats(-150, 100),
            st.floats(-150, 100),
            st.floats(-60, 150),
            st.floats(5, 90),
            st.floats(5, 90),
            st.floats(1, 90),
        ),
        min_size=1,
        max_size=8,
    ),
    spans=st.lists(st.tuples(st.floats(-100, 150), st.floats(0, 200)), min_size=1, max_size=4),
    corner=st.tuples(st.floats(-250, -100), st.floats(-250, -100)),
)
def test_a_field_cut_from_the_hits_of_a_box_equals_a_field_built_over_its_span(
    boxes: list[tuple[float, float, float, float, float, float]],
    spans: list[tuple[float, float]],
    corner: tuple[float, float],
) -> None:
    solids = [(x, y, z, x + w, y + d, z + h) for x, y, z, w, d, h in boxes]
    triangles = mesh_triangles(_boxes(GROUND, *solids))
    box = np.array([corner[0], corner[1], corner[0] + 400.3, corner[1] + 380.7])
    tile = tile_hits(triangles, box)
    for low, extra in spans:
        span = (low, low + extra)
        built = build_field(triangles, box, span)
        cut = field_over(triangles, tile, span)
        assert np.array_equal(built.origin, cut.origin)
        assert np.array_equal(built.floors, cut.floors)
        assert np.array_equal(built.free, cut.free)


@settings(max_examples=30, deadline=None)
@given(
    boxes=st.lists(
        st.tuples(
            st.floats(-150, 100),
            st.floats(-150, 100),
            st.floats(-60, 150),
            st.floats(5, 90),
            st.floats(5, 90),
            st.floats(1, 90),
        ),
        min_size=1,
        max_size=8,
    ),
    tiles=st.lists(
        st.tuples(st.floats(-250, 50), st.floats(-250, 50), st.floats(40, 300), st.floats(-100, 150)),
        min_size=2,
        max_size=5,
    ),
)
def test_fields_filled_together_equal_each_field_filled_alone(
    boxes: list[tuple[float, float, float, float, float, float]],
    tiles: list[tuple[float, float, float, float]],
) -> None:
    solids = [(x, y, z, x + w, y + d, z + h) for x, y, z, w, d, h in boxes]
    triangles = mesh_triangles(_boxes(GROUND, *solids))
    parts = [
        field_hits(triangles, np.array([x, y, x + size, y + size * 0.7]), (low, low + 200.0))
        for x, y, size, low in tiles
    ]
    together = fields_from_hits(parts)
    for part, field in zip(parts, together, strict=True):
        (alone,) = fields_from_hits([part])
        assert np.array_equal(alone.origin, field.origin)
        assert np.array_equal(alone.floors, field.floors)
        assert np.array_equal(alone.free, field.free)


def _wall_the_player_falls_through() -> CollisionMesh:
    """The ground and a wall across x 40 to 60 whose faces are all flagged as ones a player falls through."""
    ground = _boxes(GROUND)
    wall = _boxes((40.0, -20.0, 0.0, 60.0, 20.0, 120.0))
    faces = np.concatenate([ground.faces, wall.faces + len(ground.vertices)])
    flagged = np.arange(len(faces)) >= len(ground.faces)
    return CollisionMesh(np.concatenate([ground.vertices, wall.vertices]), faces, no_floor_faces=flagged)


def _link_over(triangles: object) -> bool:
    field = build_field(triangles, BOX, (-100.0, 300.0))  # type: ignore[arg-type]
    return _link(field, [0.0, 0.0, 0.0], [100.0, 0.0, 0.0])


def test_a_surface_a_player_falls_through_blocks_the_hull_unless_asked_to_honour_it() -> None:
    mesh = _wall_the_player_falls_through()
    assert not _link_over(mesh_triangles(mesh))
    assert not _link_over(mesh_triangles(mesh, honour_no_hull=False))
    assert _link_over(mesh_triangles(mesh, honour_no_hull=True))


def test_honouring_no_hull_leaves_a_mesh_without_such_faces_as_it_was() -> None:
    mesh = _boxes(GROUND, (40.0, -20.0, 0.0, 60.0, 20.0, 120.0))
    plain, honoured = mesh_triangles(mesh), mesh_triangles(mesh, honour_no_hull=True)
    assert plain.tri.tobytes() == honoured.tri.tobytes()
    assert not _link_over(honoured)


def test_building_a_field_compiles_no_program_to_move_its_inputs_to_the_device() -> None:
    # Moving a numpy block of a new shape with `jnp.asarray` compiles a copy program for that shape; a field is
    # built over many shapes, so it must use `jax.device_put`, which compiles nothing.
    jax.clear_caches()  # type: ignore[no-untyped-call]
    drain_compiles()
    build_field(_boxes(GROUND, (0.0, 0.0, 0.0, 40.0, 40.0, 60.0)), BOX, (-100.0, 300.0))
    compiled = drain_compiles()["compiled"]
    assert isinstance(compiled, dict)
    assert "jit(stage)" not in compiled
    assert compiled  # the hit and layer kernels did compile, so the census was running


def test_a_floor_under_hair_thin_faces_that_export_rounding_left_of_a_riser_is_still_a_floor() -> None:
    # The ground top is at 10. Rounding left two slivers of a vertical riser: one facing up a hair under the
    # ground top, one facing down a hair over it, each 0.003 wide. Seen from above they are walls.
    ground = _boxes((-300.0, -300.0, -20.0, 300.0, 300.0, 10.0))
    sliver = np.array(
        [
            [-100.0, 0.0, 10.0],
            [100.0, 0.0, 10.0],
            [100.0, 0.003, 10.0],
            [-100.0, 0.0, 10.0011],
            [100.0, 0.0, 10.0011],
            [100.0, 0.003, 10.0011],
        ]
    )
    vertices = np.concatenate([ground.vertices, sliver])
    n = len(ground.vertices)
    faces = np.concatenate([ground.faces, [[n, n + 1, n + 2], [n + 3, n + 5, n + 4]]])
    field = build_field(CollisionMesh(vertices, faces), BOX, (-100.0, 300.0))
    floors = np.asarray(field.floors)
    ix = round((0.0 - float(field.origin[0])) / CELL)
    for iy in range(round((-8.0 - float(field.origin[1])) / CELL), round((8.0 - float(field.origin[1])) / CELL)):
        assert 10.0 in floors[ix, iy].tolist()


def _lone_face_kept_as_floor(corners: list[list[float]]) -> bool:
    mesh = CollisionMesh(np.array(corners, np.float64), np.array([[0, 1, 2]]))
    return len(tile_hits(mesh, BOX).ids) == 1


@pytest.mark.parametrize(("width", "kept"), [(0.009, False), (0.011, True)])
def test_a_flat_face_counts_as_floor_only_when_wider_than_the_sliver_limit(width: float, kept: bool) -> None:
    assert _lone_face_kept_as_floor([[0.0, 0.0, 5.0], [100.0, 0.0, 5.0], [100.0, width, 5.0]]) is kept


def test_a_sliver_turned_across_the_axes_is_a_wall() -> None:
    # A 0.003-wide strip along the diagonal: its box on the axes is 70 units each way.
    diagonal = [[0.0, 0.0, 5.0], [70.0, 70.0, 5.0], [70.0 + 0.0021, 70.0 - 0.0021, 5.0]]
    assert _lone_face_kept_as_floor(diagonal) is False


def _many_box_mesh() -> CollisionMesh:
    rng = np.random.default_rng(3)
    boxes = [(-300.0, -300.0, -20.0, 300.0, 300.0, 0.0)]
    for _ in range(40):
        x, y = rng.uniform(-250, 200, 2)
        w, d, h = rng.uniform(5, 90, 3)
        boxes.append((float(x), float(y), 0.0, float(x + w), float(y + d), float(h)))
    return _boxes(*boxes)


def test_the_hits_do_not_depend_on_how_many_blocks_wait_for_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import hullfield  # noqa: PLC0415

    mesh = _many_box_mesh()
    expected = build_field(mesh, BOX, (-100.0, 300.0))
    monkeypatch.setattr(hullfield, "_WAITING_BYTES", 1)
    flushed = build_field(mesh, BOX, (-100.0, 300.0))
    assert flushed.floors.tobytes() == expected.floors.tobytes()
    assert flushed.free.tobytes() == expected.free.tobytes()


def test_a_tiles_blocks_come_to_the_host_together(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import hullfield  # noqa: PLC0415

    blocks: list[int] = []
    fetches: list[int] = []
    block_kernel, fetch = hullfield._hits_block, jax.device_get

    def counted_kernel(*args: object, **kwargs: object) -> object:
        blocks.append(1)
        return block_kernel(*args, **kwargs)

    def counted_fetch(waiting: list[object]) -> object:
        fetches.append(len(waiting))
        return fetch(waiting)

    monkeypatch.setattr(hullfield, "_hits_block", counted_kernel)
    monkeypatch.setattr(jax, "device_get", counted_fetch)
    build_field(_many_box_mesh(), BOX, (-100.0, 300.0))
    assert len(blocks) > 1
    assert fetches == [len(blocks)]


@pytest.mark.parametrize(
    ("backend", "counts", "expected"),
    [
        ("cpu", [1, 64, 65, 129, 600], [64, 64, 128, 256, 1024]),
        ("gpu", [1, 64, 65, 129, 600], [64, 64, 256, 256, 1024]),
    ],
)
def test_device_calls_are_padded_to_few_row_counts(
    monkeypatch: pytest.MonkeyPatch, backend: str, counts: list[int], expected: list[int]
) -> None:
    from mapgen.sim import hullfield  # noqa: PLC0415

    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    assert [hullfield._padded_rows(n) for n in counts] == expected
