"""The collision mesh built from brushes, and the segment visibility tests on it."""

from collections.abc import Sequence

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from srctools.bsp import Brush, BrushSide, Plane, TexData, TexInfo
from srctools.const import BSPContents, SurfFlags
from srctools.math import Vec

from mapgen.geometry import BrushPlanes, brush_planes, mesh_from_brushes
from mapgen.geometry.collision import CollisionMesh, Stops


def box_planes(mins: tuple[float, float, float], maxs: tuple[float, float, float]) -> BrushPlanes:
    """An axis-aligned box as six outward planes."""
    normals = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    dists = np.array([maxs[0], -mins[0], maxs[1], -mins[1], maxs[2], -mins[2]], dtype=np.float64)
    return BrushPlanes(normals, dists, np.ones(6, dtype=np.bool_))


def srctools_box(
    contents: BSPContents,
    top_flags: SurfFlags = SurfFlags.NONE,
    bevels: Sequence[tuple[tuple[float, float, float], float]] = (),
) -> Brush:
    """A 0..64 cube as a srctools brush, as the BSP reader gives it, with `bevels` as further planes."""
    planes = box_planes((0, 0, 0), (64, 64, 64))
    sides = []
    for index, (normal, dist) in enumerate(zip(planes.normals, planes.dists, strict=True)):
        is_top = index == 4
        info = TexInfo(
            Vec(),
            0.0,
            Vec(),
            0.0,
            Vec(),
            0.0,
            Vec(),
            0.0,
            top_flags if is_top else SurfFlags.NONE,
            TexData("tools/test", Vec(), 64, 64),
        )
        sides.append(BrushSide(Plane(Vec(*normal), float(dist)), info, -1, False))  # ty: ignore[not-iterable]
    for normal, dist in bevels:
        sides.append(BrushSide(Plane(Vec(*normal), dist), sides[0].texinfo, -1, True))
    return Brush(contents, sides)


# A wall in the plane x = 0..16 from y = -256 to 256, z = 0 to 128, with a
# doorway from y = -32 to 32 up to z = 96.
DOORWAY_WALL = [
    box_planes((0, -256, 0), (16, -32, 128)),
    box_planes((0, 32, 0), (16, 256, 128)),
    box_planes((0, -32, 96), (16, 32, 128)),
]


def test_a_segment_through_a_wall_is_blocked() -> None:
    mesh = mesh_from_brushes(DOORWAY_WALL)
    assert not mesh.visible((-100, 100, 64), (100, 100, 64))


def test_a_segment_through_an_open_doorway_is_visible() -> None:
    mesh = mesh_from_brushes(DOORWAY_WALL)
    assert mesh.visible((-100, 0, 64), (100, 0, 64))


def test_a_segment_that_stops_short_of_a_wall_is_visible() -> None:
    mesh = mesh_from_brushes(DOORWAY_WALL)
    assert mesh.visible((-100, 100, 64), (-1, 100, 64))


def test_a_segment_ending_on_a_wall_surface_is_visible() -> None:
    mesh = mesh_from_brushes(DOORWAY_WALL)
    assert mesh.visible((-100, 100, 64), (0, 100, 64))


def test_a_segment_over_the_top_of_a_wall_is_visible() -> None:
    mesh = mesh_from_brushes(DOORWAY_WALL)
    assert mesh.visible((-100, 100, 200), (100, 100, 200))


def test_a_slanted_brush_blocks_by_its_planes() -> None:
    # The box 0..64 cut by the plane x + z <= 96 (a ramp facing +x+z). That
    # plane meets x = 0 at z = 96, outside the box, which is not a corner.
    box = box_planes((0, 0, 0), (64, 64, 64))
    slope = np.array([[1.0, 0.0, 1.0]]) / np.sqrt(2)
    wedge = BrushPlanes(
        np.concatenate([box.normals, slope]),
        np.concatenate([box.dists, [96 / np.sqrt(2)]]),
        np.ones(7, dtype=np.bool_),
    )
    mesh = mesh_from_brushes([wedge])
    assert not mesh.visible((10, 32, -10), (10, 32, 40))
    # Above the slope, inside the box's bounds but outside the wedge.
    assert mesh.visible((60, 32, 50), (60, 32, 70))
    # Above the box, past the plane x = 0.
    assert mesh.visible((-10, 32, 80), (10, 32, 80))


def test_the_mesh_has_two_triangles_per_box_face() -> None:
    mesh = mesh_from_brushes([box_planes((0, 0, 0), (64, 64, 64))])
    assert mesh.faces.shape == (12, 3)
    assert {tuple(vertex) for vertex in mesh.vertices} == {
        (x, y, z) for x in (0.0, 64.0) for y in (0.0, 64.0) for z in (0.0, 64.0)
    }


def test_an_empty_mesh_blocks_nothing() -> None:
    mesh = mesh_from_brushes([])
    assert mesh.visible((0, 0, 0), (100, 100, 100))
    assert mesh.visible_many(np.zeros((3, 2, 3))).tolist() == [True, True, True]


@pytest.mark.parametrize(
    "contents",
    [
        BSPContents.SOLID,
        BSPContents.SOLID | BSPContents.DETAIL,
        BSPContents.WINDOW | BSPContents.SOLID,
        BSPContents.OPAQUE,
    ],
)
def test_brushes_that_block_sight_go_into_the_mesh(contents: BSPContents) -> None:
    planes = brush_planes(srctools_box(contents))
    assert planes is not None
    mesh = mesh_from_brushes([planes])
    assert not mesh.visible((-10, 32, 32), (100, 32, 32))


@pytest.mark.parametrize("contents", [BSPContents.WINDOW | BSPContents.TRANSLUCENT, BSPContents.GRATE])
def test_sight_passes_glass_and_a_fence_and_a_walk_does_not(contents: BSPContents) -> None:
    planes = brush_planes(srctools_box(contents))
    assert planes is not None
    mesh = mesh_from_brushes([planes])
    assert mesh.visible((-10, 32, 32), (100, 32, 32))
    assert not mesh.walkable((-10, 32, 32), (100, 32, 32))
    # A blast has to tell the two apart.
    assert mesh.glass_faces.all() == bool(contents & BSPContents.WINDOW)
    assert mesh.grate_faces.all() == bool(contents & BSPContents.GRATE)


@pytest.mark.parametrize(
    "contents",
    [
        BSPContents.PLAYER_CLIP,
        BSPContents.PLAYER_CLIP | BSPContents.DETAIL,
        BSPContents.NPC_CLIP,
        BSPContents.AREAPORTAL,
        BSPContents.EMPTY,
    ],
)
def test_clip_and_portal_brushes_stay_out_of_the_mesh(contents: BSPContents) -> None:
    assert brush_planes(srctools_box(contents)) is None


@pytest.mark.parametrize("flag", [SurfFlags.SKYBOX_2D, SurfFlags.SKYBOX_3D])
def test_sky_sides_stay_out_of_the_mesh(flag: SurfFlags) -> None:
    planes = brush_planes(srctools_box(BSPContents.SOLID, top_flags=flag))
    assert planes is not None
    mesh = mesh_from_brushes([planes])
    # Down through the top face into the box: only the sky side is in the way.
    assert mesh.visible((32, 32, 100), (32, 32, 32))
    assert not mesh.visible((-10, 32, 32), (100, 32, 32))


def test_bevel_planes_neither_add_a_face_nor_take_one_away() -> None:
    """The compiler's copy of the top, tilted by rounding, runs 0.03 units below the corners at x 64."""
    tilt = 0.03 / 64
    planes = brush_planes(srctools_box(BSPContents.SOLID, bevels=[((tilt, 0.0, 1.0), 64.0)]))
    assert planes is not None
    mesh = mesh_from_brushes([planes])
    assert mesh.faces.shape == (12, 3)
    assert not mesh.visible((60, 32, 100), (60, 32, 32))


def test_brush_entities_are_moved_to_their_origin() -> None:
    planes = brush_planes(srctools_box(BSPContents.SOLID), offset=Vec(1000, 0, 0))
    assert planes is not None
    mesh = mesh_from_brushes([planes])
    assert mesh.visible((-10, 32, 32), (100, 32, 32))
    assert not mesh.visible((990, 32, 32), (1100, 32, 32))


coordinates = st.floats(min_value=-300, max_value=300, allow_nan=False, allow_infinity=False)


@settings(max_examples=50, deadline=None)
@given(arrays(np.float64, st.tuples(st.integers(1, 40), st.just(2), st.just(3)), elements=coordinates))
def test_the_batch_and_single_segment_tests_agree(segments: np.ndarray) -> None:
    mesh = mesh_from_brushes(DOORWAY_WALL)
    batch = mesh.visible_many(segments)
    assert batch.dtype == np.bool_
    assert batch.shape == (len(segments),)
    assert batch.tolist() == [mesh.visible(start, end) for start, end in segments]


def test_the_batch_test_on_a_known_set() -> None:
    mesh = mesh_from_brushes(DOORWAY_WALL)
    segments = np.array(
        [
            [(-100, 100, 64), (100, 100, 64)],
            [(-100, 0, 64), (100, 0, 64)],
            [(-100, 0, 110), (100, 0, 110)],
            [(-100, 300, 64), (100, 300, 64)],
        ]
    )
    assert mesh.visible_many(segments).tolist() == [False, True, False, True]


def test_the_mesh_is_the_same_on_every_build() -> None:
    first = mesh_from_brushes(DOORWAY_WALL)
    second = mesh_from_brushes(DOORWAY_WALL)
    assert first.vertices.tobytes() == second.vertices.tobytes()
    assert first.faces.tobytes() == second.faces.tobytes()


def test_player_clip_brushes_are_selected_when_asked_and_solid_ones_excluded() -> None:
    clip = brush_planes(srctools_box(BSPContents.PLAYER_CLIP), contents=BSPContents.PLAYER_CLIP)
    solid_clip = brush_planes(
        srctools_box(BSPContents.SOLID | BSPContents.PLAYER_CLIP),
        contents=BSPContents.PLAYER_CLIP,
        exclude=BSPContents.SOLID,
    )
    assert clip is not None
    assert solid_clip is None


def test_player_clip_faces_hold_a_player_up_but_do_not_block_sight() -> None:
    # A solid floor at z 0 (a 16 thick slab) and a player clip box from z 0 to 64 standing on it.
    floor = mesh_from_brushes([box_planes((-256, -256, -16), (256, 256, 0))])
    clip = mesh_from_brushes([box_planes((0, 0, 0), (64, 64, 64))])
    vertices = np.concatenate([floor.vertices, clip.vertices])
    faces = np.concatenate([floor.faces, clip.faces + len(floor.vertices)])
    marks = np.arange(len(faces)) >= len(floor.faces)
    mesh = CollisionMesh(vertices, faces, clip_faces=marks)
    assert mesh.visible((-10, 32, 32), (100, 32, 32))
    assert not mesh.inside_solid([(32, 32, 32)])[0]
    assert mesh.floor_below([(32, 32, 100), (200, 32, 100)]).tolist() == [64.0, 0.0]
    without = CollisionMesh(vertices, faces)
    assert not without.visible((-10, 32, 32), (100, 32, 32))


@pytest.mark.parametrize("turned", [False, True])
def test_a_point_in_a_solid_that_touches_another_is_inside(turned: bool) -> None:
    # Cubes side by side, as a map's walls are cut: a ray from a point in one leaves it where it enters the next.
    corners = [(x, y, z) for x in (-64, 0, 64) for y in (-64, 0, 64) for z in (-64, 0, 64)]
    boxes = [box_planes((x, y, z), (x + 64, y + 64, z + 64)) for x, y, z in corners]
    mesh = mesh_from_brushes(boxes[::-1] if turned else boxes)
    steps = np.arange(4.5, 64.0, 8.0)
    inside = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1).reshape(-1, 3)
    assert mesh.inside_solid(inside).all()
    assert not mesh.inside_solid(inside + np.array([128.0, 0.0, 0.0])).any()


def _clip_box_mesh(no_floor: bool = False) -> CollisionMesh:
    clip = mesh_from_brushes([box_planes((0, 0, 0), (64, 64, 64))])
    count = len(clip.faces)
    return CollisionMesh(
        clip.vertices,
        clip.faces,
        clip_faces=np.ones(count, dtype=np.bool_),
        no_floor_faces=np.full(count, no_floor, dtype=np.bool_),
    )


def test_a_player_cannot_walk_through_player_clip_though_sight_passes() -> None:
    mesh = _clip_box_mesh()
    assert mesh.visible((-10, 32, 32), (100, 32, 32))
    assert not mesh.walkable((-10, 32, 32), (100, 32, 32))
    assert mesh.walkable((-10, 100, 32), (100, 100, 32))


def test_a_player_cannot_walk_through_a_solid_wall() -> None:
    wall = mesh_from_brushes([box_planes((0, 0, 0), (64, 64, 64))])
    assert not wall.walkable((-10, 32, 32), (100, 32, 32))
    assert wall.walkable_many([[(-10, 100, 32), (100, 100, 32)], [(-10, 32, 32), (100, 32, 32)]]).tolist() == [
        True,
        False,
    ]


def test_a_surface_a_player_falls_through_does_not_stop_walking() -> None:
    assert _clip_box_mesh(no_floor=True).walkable((-10, 32, 32), (100, 32, 32))


def _screens() -> CollisionMesh:
    """Five upright squares across x: glass at 10, a pane at 20, a fence at 30, player clip at 40, metal at 50."""
    square = np.array([[0.0, -10.0, -10.0], [0.0, 10.0, -10.0], [0.0, 10.0, 10.0], [0.0, -10.0, 10.0]])
    vertices = np.concatenate([square + np.array([x, 0.0, 0.0]) for x in (10.0, 20.0, 30.0, 40.0, 50.0)])
    faces = np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4 * k for k in range(5)])
    of = np.repeat(np.arange(5), 2)
    return CollisionMesh(
        vertices,
        faces,
        clip_faces=of == 3,
        glass_faces=of <= 1,
        pane_faces=of == 1,
        grate_faces=of == 2,
        face_materials=np.where(of == 4, 7, 3).astype(np.uint8),
    )


@pytest.mark.parametrize(
    ("what", "stops"), [("view", [50.0]), ("blast", [10.0, 20.0, 50.0]), ("grenade", [10.0, 20.0, 30.0, 50.0])]
)
def test_glass_stops_a_blast_and_a_grenade_and_a_fence_only_a_grenade(what: Stops, stops: list[float]) -> None:
    mesh = _screens()
    starts = np.array([5.0, 15.0, 25.0, 35.0, 45.0])
    segments = np.zeros((5, 2, 3))
    segments[:, 0, 0], segments[:, 1, 0] = starts, starts + 10.0
    met = np.array([x in stops for x in (10.0, 20.0, 30.0, 40.0, 50.0)])
    assert mesh.open_many(segments, what).tolist() == (~met).tolist()
    # From the start of the row to its end: the first that stops it, with that face's own marks and material.
    found = mesh.first_hits(np.array([[[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]]]), what)
    assert found.hit.tolist() == [True]
    assert found.points[0].tolist() == pytest.approx([stops[0], 0.0, 0.0])
    assert found.normals[0].tolist() == pytest.approx([-1.0, 0.0, 0.0])
    assert int(found.materials[0]) == (7 if stops[0] == 50.0 else 3)


def test_a_hit_tells_a_pane_from_other_glass_and_the_inside_of_a_face_from_its_outside() -> None:
    mesh = _screens()
    row = [[[x, 0.0, 0.0], [x + 10.0, 0.0, 0.0]] for x in (5.0, 15.0, 35.0)]
    found = mesh.first_hits(np.array(row))
    assert found.hit.tolist() == [True, True, False]
    assert found.pane.tolist() == [False, True, False]
    back = mesh.first_hits(np.array(row)[:, ::-1])
    assert (found.inside[:2] != back.inside[:2]).all()
    assert back.normals[:2, 0].tolist() == pytest.approx([1.0, 1.0])
