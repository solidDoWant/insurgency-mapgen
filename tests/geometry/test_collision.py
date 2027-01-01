"""The collision mesh built from brushes, and the segment visibility tests on it."""

from collections.abc import Sequence
from typing import Any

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


def test_openings_among_fast_prisms_sloped_and_solid_spans_indexed_match_scalar_reference() -> None:
    """Fast `openings_among` and `solid_spans_indexed` match the scalar reference bit-for-bit across boxes, rotated
    prisms, sloped wedges, and clips."""
    from mapgen.geometry._openings_fast import SolidIndex, solid_spans_indexed  # noqa: PLC0415
    from mapgen.geometry.collision import (  # noqa: PLC0415
        OPENING_CELL,
        Solid,
        _cell_keys,
        _empty_rows,
        _merge_spans,
        both_spans,
        crack_spans,
        openings_among,
        solid_spans,
    )

    rng = np.random.default_rng(2027)

    def _box(lo: list[float], hi: list[float]) -> Solid:
        lo_a, hi_a = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        n = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float64)
        d = np.array([hi_a[0], -lo_a[0], hi_a[1], -lo_a[1], hi_a[2], -lo_a[2]], np.float64)
        return Solid(n, d, lo_a, hi_a)

    def _rot_prism(
        center: tuple[float, float], size: tuple[float, float], z_span: tuple[float, float], angle: float
    ) -> Solid:
        cx, cy = center
        w, h = size
        z0, z1 = z_span
        c, s = float(np.cos(angle)), float(np.sin(angle))
        n = np.array([[c, s, 0], [-c, -s, 0], [-s, c, 0], [s, -c, 0], [0, 0, 1], [0, 0, -1]], np.float64)
        pts = np.array(
            [
                [cx + dx * c - dy * s, cy + dx * s + dy * c, z]
                for dx in (-w / 2, w / 2)
                for dy in (-h / 2, h / 2)
                for z in (z0, z1)
            ],
            np.float64,
        )
        return Solid(n, (pts @ n.T).max(axis=0), pts.min(axis=0), pts.max(axis=0))

    def _sloped_wedge(center: tuple[float, float], size: tuple[float, float], z_span: tuple[float, float]) -> Solid:
        cx, cy = center
        w, h = size
        z0, z1 = z_span
        pts = np.array(
            [
                [cx - w / 2, cy - h / 2, z0],
                [cx + w / 2, cy - h / 2, z0],
                [cx + w / 2, cy + h / 2, z0],
                [cx - w / 2, cy + h / 2, z0],
                [cx - w / 2, cy - h / 2, z1],
                [cx - w / 2, cy + h / 2, z1],
            ],
            np.float64,
        )
        slope = np.array([z1 - z0, 0.0, w], np.float64)
        n = np.array([[-1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], slope / np.linalg.norm(slope)], np.float64)
        return Solid(n, (pts @ n.T).max(axis=0), pts.min(axis=0), pts.max(axis=0))

    view = [
        _box([x, y, z0], [x + w, y + h, z0 + dz])
        for x, y, w, h, z0, dz in zip(
            rng.uniform(0, 96, 40),
            rng.uniform(0, 96, 40),
            rng.uniform(8, 28, 40),
            rng.uniform(8, 28, 40),
            rng.uniform(0, 48, 40),
            rng.uniform(8, 48, 40),
            strict=True,
        )
    ]
    view += [
        _rot_prism((x, y), (w, h), (z0, z0 + dz), a)
        for x, y, w, h, z0, dz, a in zip(
            rng.uniform(0, 96, 40),
            rng.uniform(0, 96, 40),
            rng.uniform(8, 28, 40),
            rng.uniform(8, 28, 40),
            rng.uniform(0, 48, 40),
            rng.uniform(8, 48, 40),
            rng.uniform(0.1, 1.5, 40),
            strict=True,
        )
    ]
    view += [
        _sloped_wedge((x, y), (w, h), (z0, z0 + dz))
        for x, y, w, h, z0, dz in zip(
            rng.uniform(0, 96, 25),
            rng.uniform(0, 96, 25),
            rng.uniform(8, 28, 25),
            rng.uniform(8, 28, 25),
            rng.uniform(0, 48, 25),
            rng.uniform(8, 48, 25),
            strict=True,
        )
    ]
    clips = [
        _box([float(x), float(y), 0.0], [float(x) + 20.0, float(y) + 20.0, 48.0])
        for x, y in rng.uniform(0, 96, (15, 2))
    ]
    clips += [
        _rot_prism((float(x), float(y)), (18.0, 12.0), (8.0, 64.0), float(a))
        for x, y, a in zip(rng.uniform(0, 96, 10), rng.uniform(0, 96, 10), rng.uniform(0.2, 1.3, 10), strict=True)
    ]

    gx, gy = np.meshgrid(np.arange(0, 12), np.arange(0, 12), indexing="ij")
    cells = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.int64)
    side = np.arange(OPENING_CELL, dtype=np.float64)
    offsets64 = np.stack(np.meshgrid(side, side, indexing="ij"), axis=-1).reshape(-1, 2) + 0.5

    seen = solid_spans(view, cells, offsets64)
    every = both_spans(seen, solid_spans(clips, cells, offsets64))
    cracks_v, cracks_a = crack_spans(view, clips, cells, offsets64)
    ref_parts = []
    for clip, sp in ((False, both_spans(seen, cracks_v)), (True, both_spans(every, cracks_a))):
        c, lo, hi, m = _empty_rows(sp, len(cells), merged=False)
        ref_parts.append((_cell_keys(cells[c]), lo, hi, m, np.full(len(c), clip)))

    indexed = (SolidIndex(view), SolidIndex(clips))
    fast = openings_among(view, clips, cells, indexed=indexed)
    np.testing.assert_array_equal(fast.keys, np.concatenate([p[0] for p in ref_parts]))
    np.testing.assert_array_equal(fast.low, np.concatenate([p[1] for p in ref_parts]))
    np.testing.assert_array_equal(fast.high, np.concatenate([p[2] for p in ref_parts]))
    np.testing.assert_array_equal(fast.mask, np.concatenate([p[3] for p in ref_parts]))
    np.testing.assert_array_equal(fast.clip, np.concatenate([p[4] for p in ref_parts]))

    offsets4 = np.array([[0.5, 0.5], [0.5, 4.5], [4.5, 0.5], [4.5, 4.5]], np.float64)
    for sols, idx in ((view, indexed[0]), (clips, indexed[1])):
        ref_s = _merge_spans(solid_spans(sols, cells, offsets4))
        fast_s = _merge_spans(solid_spans_indexed(idx, cells, offsets4))
        for k in range(3):
            np.testing.assert_array_equal(fast_s[k], ref_s[k])


def test_collect_rect_pairs_grid_index_and_shared_spans_match_reference() -> None:
    """Sparse/dense `_GridIndex` pair collection and optimized `_shared_spans` match brute-force references."""
    from mapgen.geometry._openings_fast import _build_grid_index, _collect_rect_pairs  # noqa: PLC0415
    from mapgen.geometry.collision import _merge_spans, _shared_spans  # noqa: PLC0415

    rng = np.random.default_rng(77)
    # Build a sparse 64x64 grid (only perimeter + random scattered cells active, like border specs).
    at = np.full((64, 64), -1, dtype=np.int64)
    cid = 0
    for x in range(64):
        for y in range(64):
            if x in (0, 63) or y in (0, 63) or rng.random() < 0.05:
                at[x, y] = cid
                cid += 1
    g_idx = _build_grid_index(at)
    sids = np.arange(300, dtype=np.intp)
    cx0 = rng.integers(0, 64, size=300, dtype=np.int64)
    cx1 = np.minimum(cx0 + rng.integers(0, 64, size=300, dtype=np.int64), 63)
    cy0 = rng.integers(0, 64, size=300, dtype=np.int64)
    cy1 = np.minimum(cy0 + rng.integers(0, 64, size=300, dtype=np.int64), 63)

    ref_s, ref_c = _collect_rect_pairs(sids, cx0=cx0, cx1=cx1, cy0=cy0, cy1=cy1, at=at, grid_idx=None)
    fast_s, fast_c = _collect_rect_pairs(sids, cx0=cx0, cx1=cx1, cy0=cy0, cy1=cy1, at=at, grid_idx=g_idx)
    np.testing.assert_array_equal(fast_s, ref_s)
    np.testing.assert_array_equal(fast_c, ref_c)

    # Empty grid edge case.
    empty_at = np.full((8, 8), -1, dtype=np.int64)
    es, ec = _collect_rect_pairs(
        sids[:5],
        cx0=cx0[:5] % 8,
        cx1=cx0[:5] % 8,
        cy0=cy0[:5] % 8,
        cy1=cy0[:5] % 8,
        at=empty_at,
        grid_idx=_build_grid_index(empty_at),
    )
    assert len(es) == 0
    assert len(ec) == 0

    # `_shared_spans` parity across unsorted/sorted, 0/1/many spans per column, and asymmetric sizes.
    def _ref_shared(
        one: tuple[np.ndarray, np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        order = np.argsort(other[0], kind="stable")
        col, lo, hi = other[0][order], other[1][order], other[2][order]
        first = np.searchsorted(col, one[0])
        count = np.searchsorted(col, one[0], side="right") - first
        mine = np.repeat(np.arange(len(count)), count)
        theirs = np.arange(len(mine)) - np.repeat(np.cumsum(count) - count, count) + first[mine]
        bot, top = np.maximum(one[1][mine], lo[theirs]), np.minimum(one[2][mine], hi[theirs])
        full = top > bot
        return one[0][mine[full]], bot[full], top[full]

    for n1, n2 in ((120, 400), (400, 120), (50, 50)):
        c1 = rng.integers(0, 80, size=n1, dtype=np.int64)
        l1 = rng.uniform(-50.0, 50.0, size=n1)
        h1 = l1 + rng.uniform(1.0, 30.0, size=n1)
        c2 = rng.integers(0, 80, size=n2, dtype=np.int64)
        l2 = rng.uniform(-50.0, 50.0, size=n2)
        h2 = l2 + rng.uniform(1.0, 30.0, size=n2)
        one_sp = (c1, l1, h1)
        other_sp = (c2, l2, h2)
        ref_m = _merge_spans(_ref_shared(one_sp, other_sp))
        got_unsorted = _merge_spans(_shared_spans(one_sp, other_sp, other_sorted=False))
        o2 = np.argsort(c2, kind="stable")
        got_sorted = _merge_spans(_shared_spans(one_sp, (c2[o2], l2[o2], h2[o2]), other_sorted=True))
        for k in range(3):
            np.testing.assert_array_equal(got_unsorted[k], ref_m[k])
            np.testing.assert_array_equal(got_sorted[k], ref_m[k])


def test_eval_cvx_pairs_5shifts_gpu_matches_cpu_exact_including_borderline(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPU 5-shift convex evaluator matches CPU `_eval_cvx_chunk_5shifts` bit-for-bit on prisms, sloped solids, and
    borderline plane/AABB points."""
    from mapgen.geometry import _openings_fast as of  # noqa: PLC0415
    from mapgen.geometry._openings_gpu import eval_cvx_pairs_5shifts_gpu  # noqa: PLC0415
    from mapgen.geometry.collision import Solid, _merge_spans, openings_among  # noqa: PLC0415

    rng = np.random.default_rng(4242)

    def _rot_prism(
        center: tuple[float, float], size: tuple[float, float], z_span: tuple[float, float], angle: float
    ) -> Solid:
        cx, cy = center
        w, h = size
        z0, z1 = z_span
        c, s = float(np.cos(angle)), float(np.sin(angle))
        n = np.array([[c, s, 0], [-c, -s, 0], [-s, c, 0], [s, -c, 0], [0, 0, 1], [0, 0, -1]], np.float64)
        pts = np.array(
            [
                [cx + dx * c - dy * s, cy + dx * s + dy * c, z]
                for dx in (-w / 2, w / 2)
                for dy in (-h / 2, h / 2)
                for z in (z0, z1)
            ],
            np.float64,
        )
        return Solid(n, (pts @ n.T).max(axis=0), pts.min(axis=0), pts.max(axis=0))

    def _sloped_wedge(center: tuple[float, float], size: tuple[float, float], z_span: tuple[float, float]) -> Solid:
        cx, cy = center
        w, h = size
        z0, z1 = z_span
        pts = np.array(
            [
                [cx - w / 2, cy - h / 2, z0],
                [cx + w / 2, cy - h / 2, z0],
                [cx + w / 2, cy + h / 2, z0],
                [cx - w / 2, cy + h / 2, z0],
                [cx - w / 2, cy - h / 2, z1],
                [cx - w / 2, cy + h / 2, z1],
            ],
            np.float64,
        )
        slope = np.array([z1 - z0, 0.0, w], np.float64)
        n = np.array([[-1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], slope / np.linalg.norm(slope)], np.float64)
        return Solid(n, (pts @ n.T).max(axis=0), pts.min(axis=0), pts.max(axis=0))

    # Include solids at large world coordinates (~4096) and exact half-integer edges (borderline points!).
    bx, by = 4096.0, -4096.0
    solids = [
        _rot_prism((bx + 20.5, by + 20.5), (17.0, 11.0), (0.0, 48.0), 0.7853981633974483),
        _rot_prism((bx + 32.0, by + 32.0), (24.0, 16.0), (8.0, 64.0), 0.35),
        _sloped_wedge((bx + 40.5, by + 24.5), (20.0, 18.0), (4.0, 52.0)),
    ]
    for _ in range(15):
        solids.append(
            _rot_prism(
                (bx + float(rng.uniform(4, 60)), by + float(rng.uniform(4, 60))),
                (float(rng.uniform(6, 20)), float(rng.uniform(6, 20))),
                (0.0, float(rng.uniform(16, 64))),
                float(rng.uniform(0.1, 1.5)),
            )
        )
    for _ in range(10):
        solids.append(
            _sloped_wedge(
                (bx + float(rng.uniform(4, 60)), by + float(rng.uniform(4, 60))),
                (float(rng.uniform(8, 22)), float(rng.uniform(8, 22))),
                (float(rng.uniform(0, 16)), float(rng.uniform(24, 64))),
            )
        )

    idx = of.SolidIndex(solids)
    gx, gy = np.meshgrid(np.arange(512, 522), np.arange(-512, -502), indexing="ij")
    cells = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.int64)

    # Compare GPU kernel directly against CPU `_eval_cvx_chunk_5shifts` per bucket.
    for bi, bucket in enumerate(idx.buckets):
        if bucket is None:
            continue
        sub_sids = np.flatnonzero(idx.bucket_id == bi)
        if not len(sub_sids):
            continue
        ps = np.repeat(sub_sids, len(cells))
        pc = np.tile(np.arange(len(cells), dtype=np.int64), len(sub_sids))
        mx = cells[pc, 0].astype(np.float64) * 8.0 + 4.0
        my = cells[pc, 1].astype(np.float64) * 8.0 + 4.0
        c_dot = (
            (mx[:, None] * bucket.v_nx[idx.bucket_pos[ps]] + my[:, None] * bucket.v_ny[idx.bucket_pos[ps]])
            if bucket.pv
            else None
        )

        cpu_out: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(5)]
        of._eval_cvx_chunk_5shifts(idx, bucket, ps, pc, cells=cells, out=cpu_out)
        gpu_out: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(5)]
        assert eval_cvx_pairs_5shifts_gpu(
            idx, bucket, ps, pc, cells=cells, mx=mx, my=my, c_dot=c_dot, out=gpu_out, interpret=True
        )

        for s_i in range(5):
            c_m = _merge_spans(of._concat_spans(cpu_out[s_i]))
            g_m = _merge_spans(of._concat_spans(gpu_out[s_i]))
            for k in range(3):
                np.testing.assert_array_equal(g_m[k], c_m[k])

    # End-to-end `openings_among` parity with GPU convex evaluation forced on vs off.
    monkeypatch.setattr(of, "_gpu_openings_enabled", lambda: False)
    cpu_op = openings_among(solids, [], cells, indexed=(idx, of.SolidIndex([])))
    monkeypatch.setattr(of, "_gpu_openings_enabled", lambda: True)
    gpu_op = openings_among(solids, [], cells, indexed=(idx, of.SolidIndex([])))
    for g_arr, c_arr in (
        (gpu_op.keys, cpu_op.keys),
        (gpu_op.low, cpu_op.low),
        (gpu_op.high, cpu_op.high),
        (gpu_op.mask, cpu_op.mask),
        (gpu_op.clip, cpu_op.clip),
    ):
        np.testing.assert_array_equal(g_arr, c_arr)


def _assert_openings_equal(got: Any, ref: Any) -> None:
    for g_arr, c_arr in (
        (got.keys, ref.keys),
        (got.low, ref.low),
        (got.high, ref.high),
        (got.mask, ref.mask),
        (got.clip, ref.clip),
    ):
        np.testing.assert_array_equal(g_arr, c_arr)


def test_openings_vram_span_primitives_match_cpu_exact() -> None:
    """VRAM `_merge_spans_into`, `_shared_spans_gpu`, `_drop_covered_gpu`, and `_empty_rows_gpu` match CPU exact."""
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.geometry import _openings_fast as of  # noqa: PLC0415
    from mapgen.geometry import _openings_vram as ov  # noqa: PLC0415
    from mapgen.geometry.collision import _empty_rows, _merge_spans, _shared_spans  # noqa: PLC0415

    rng = np.random.default_rng(7711)
    n_cells, span_cap, row_cap = 16, 4096, 1024
    n_cols = n_cells * 64

    def _rand_spans(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = rng.integers(0, n_cols, size=n, dtype=np.int64)
        lo = rng.integers(-64, 128, size=n).astype(np.float64) * 0.25
        hi = lo + rng.integers(1, 32, size=n).astype(np.float64) * 0.25
        return c, lo, hi

    def _to_gpu(sp: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        c = np.full(span_cap, ov._SENTINEL_COL, dtype=np.int32)
        lo, hi = np.zeros(span_cap, dtype=np.float32), np.zeros(span_cap, dtype=np.float32)
        m = len(sp[0])
        c[:m], lo[:m], hi[:m] = sp[0].astype(np.int32), sp[1].astype(np.float32), sp[2].astype(np.float32)
        return jnp.asarray(c), jnp.asarray(lo), jnp.asarray(hi)

    def _from_gpu(sp: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = np.asarray(sp[0], dtype=np.int64)
        valid = c < ov._SENTINEL_COL
        return c[valid], np.asarray(sp[1], dtype=np.float64)[valid], np.asarray(sp[2], dtype=np.float64)[valid]

    a_cpu, b_cpu = _rand_spans(600), _rand_spans(600)
    am_cpu, bm_cpu = _merge_spans(a_cpu), _merge_spans(b_cpu)
    am_gpu, ov_a, _ = ov._merge_spans_into(*_to_gpu(a_cpu), out_cap=span_cap, cell_cap=n_cells)
    bm_gpu, ov_b, _ = ov._merge_spans_into(*_to_gpu(b_cpu), out_cap=span_cap, cell_cap=n_cells)
    assert not bool(ov_a)
    assert not bool(ov_b)
    for g, r in zip(_from_gpu(am_gpu), am_cpu, strict=True):
        np.testing.assert_array_equal(g, r)
    for g, r in zip(_from_gpu(bm_gpu), bm_cpu, strict=True):
        np.testing.assert_array_equal(g, r)

    sh_cpu = _merge_spans(_shared_spans(am_cpu, bm_cpu, other_sorted=True))
    sh_gpu_raw, ov_s, _ = ov._shared_spans_gpu(am_gpu, bm_gpu, out_cap=span_cap, cell_cap=n_cells)
    sh_gpu, ov_sm, _ = ov._merge_spans_into(*sh_gpu_raw, out_cap=span_cap, cell_cap=n_cells)
    assert not bool(ov_s)
    assert not bool(ov_sm)
    for g, r in zip(_from_gpu(sh_gpu), sh_cpu, strict=True):
        np.testing.assert_array_equal(g, r)

    drop_cpu = _merge_spans(of._drop_covered(bm_cpu, am_cpu, of._cover_meta(am_cpu, n_cols)))
    drop_gpu, ov_d, _ = ov._merge_spans_into(*ov._drop_covered_gpu(bm_gpu, am_gpu), out_cap=span_cap, cell_cap=n_cells)
    assert not bool(ov_d)
    for g, r in zip(_from_gpu(drop_gpu), drop_cpu, strict=True):
        np.testing.assert_array_equal(g, r)

    er_cpu = _empty_rows(am_cpu, n_cells, merged=True)
    ec, elo, ehi, emlo, emhi, en, eov, _ = ov._empty_rows_gpu(
        am_gpu, jnp.int32(n_cells), cell_cap=n_cells, row_cap=row_cap
    )
    assert not bool(eov)
    n_rows = int(en)
    mask64 = np.asarray(emlo[:n_rows], dtype=np.uint64) | (np.asarray(emhi[:n_rows], dtype=np.uint64) << np.uint64(32))
    np.testing.assert_array_equal(np.asarray(ec[:n_rows], dtype=np.int64), er_cpu[0])
    np.testing.assert_array_equal(np.asarray(elo[:n_rows], dtype=np.float32), er_cpu[1])
    np.testing.assert_array_equal(np.asarray(ehi[:n_rows], dtype=np.float32), er_cpu[2])
    np.testing.assert_array_equal(mask64, er_cpu[3])


def _vram_test_scene(rng: np.random.Generator) -> tuple[list[Any], list[Any], np.ndarray]:
    """Build a complex multi-story scene with boxes, rotated prisms, sloped wedges, clips, and a holed cell grid."""
    from mapgen.geometry.collision import Solid  # noqa: PLC0415

    def _box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Solid:
        n = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float64)
        d = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]], np.float64)
        return Solid(n, d, np.array(lo, np.float64), np.array(hi, np.float64))

    def _rot_prism(
        center: tuple[float, float], size: tuple[float, float], z_span: tuple[float, float], angle: float
    ) -> Solid:
        cx, cy = center
        w, h = size
        z0, z1 = z_span
        c, s = float(np.cos(angle)), float(np.sin(angle))
        n = np.array([[c, s, 0], [-c, -s, 0], [-s, c, 0], [s, -c, 0], [0, 0, 1], [0, 0, -1]], np.float64)
        pts = np.array(
            [
                [cx + dx * c - dy * s, cy + dx * s + dy * c, z]
                for dx in (-w / 2, w / 2)
                for dy in (-h / 2, h / 2)
                for z in (z0, z1)
            ],
            np.float64,
        )
        return Solid(n, (pts @ n.T).max(axis=0), pts.min(axis=0), pts.max(axis=0))

    def _sloped_wedge(
        center: tuple[float, float], size: tuple[float, float], z_span: tuple[float, float], *, invert: bool = False
    ) -> Solid:
        cx, cy = center
        w, h = size
        z0, z1 = z_span
        if not invert:
            pts = np.array(
                [
                    [cx - w / 2, cy - h / 2, z0],
                    [cx + w / 2, cy - h / 2, z0],
                    [cx + w / 2, cy + h / 2, z0],
                    [cx - w / 2, cy + h / 2, z0],
                    [cx - w / 2, cy - h / 2, z1],
                    [cx - w / 2, cy + h / 2, z1],
                ],
                np.float64,
            )
            slope = np.array([z1 - z0, 0.0, w], np.float64)
            n = np.array([[-1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], slope / np.linalg.norm(slope)], np.float64)
        else:
            pts = np.array(
                [
                    [cx - w / 2, cy - h / 2, z1],
                    [cx + w / 2, cy - h / 2, z1],
                    [cx + w / 2, cy + h / 2, z1],
                    [cx - w / 2, cy + h / 2, z1],
                    [cx + w / 2, cy - h / 2, z0],
                    [cx + w / 2, cy + h / 2, z0],
                ],
                np.float64,
            )
            slope = np.array([z1 - z0, 0.0, -w], np.float64)
            n = np.array([[1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, 1], slope / np.linalg.norm(slope)], np.float64)
        return Solid(n, (pts @ n.T).max(axis=0), pts.min(axis=0), pts.max(axis=0))

    bx, by = 4096.0, -4096.0
    view_solids: list[Solid] = [
        _box((bx - 16.0, by - 16.0, -16.0), (bx + 96.0, by + 96.0, 0.0)),
        _box((bx + 8.0, by + 8.0, 48.0), (bx + 72.0, by + 72.0, 56.0)),
        _box((bx + 8.0, by + 8.0, 104.0), (bx + 72.0, by + 72.0, 112.0)),
        _box((bx + 16.0, by + 8.0, 0.0), (bx + 24.0, by + 40.0, 48.0)),
        _box((bx + 24.6, by + 8.0, 0.0), (bx + 32.0, by + 40.0, 48.0)),
        _box((bx + 8.0, by + 44.0, 0.0), (bx + 48.0, by + 52.0, 48.0)),
        _box((bx + 8.0, by + 52.5, 0.0), (bx + 48.0, by + 60.0, 48.0)),
        _box((bx + 40.0, by + 16.0, 0.0), (bx + 48.0, by + 24.0, 48.0)),
        _box((bx + 48.5, by + 24.5, 0.0), (bx + 56.0, by + 32.0, 48.0)),
        _box((bx + 4.0, by + 4.0, 10.0 - 1e-12), (bx + 12.0, by + 12.0, 20.0 + 1e-12)),
        _rot_prism((bx + 28.5, by + 28.5), (14.0, 10.0), (0.0, 48.0), 0.7853981633974483),
        _sloped_wedge((bx + 52.5, by + 44.5), (18.0, 16.0), (4.0, 44.0), invert=False),
        _sloped_wedge((bx + 60.5, by + 20.5), (16.0, 14.0), (60.0, 96.0), invert=True),
    ]
    for _ in range(8):
        view_solids.append(
            _rot_prism(
                (bx + float(rng.uniform(4, 72)), by + float(rng.uniform(4, 72))),
                (float(rng.uniform(5, 16)), float(rng.uniform(5, 16))),
                (float(rng.uniform(0, 16)), float(rng.uniform(32, 72))),
                float(rng.uniform(0.1, 1.5)),
            )
        )
    clip_solids: list[Solid] = [
        _box((bx + 20.0, by + 20.0, 0.0), (bx + 36.0, by + 36.0, 32.0)),
        _box((bx + 36.5, by + 20.0, 0.0), (bx + 44.0, by + 36.0, 32.0)),
        _sloped_wedge((bx + 30.0, by + 56.0), (16.0, 12.0), (0.0, 40.0), invert=False),
    ]
    gx, gy = np.meshgrid(np.arange(512, 520), np.arange(-512, -504), indexing="ij")
    all_cells = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.int64)
    keep_mask = np.ones(len(all_cells), dtype=np.bool_)
    keep_mask[rng.choice(len(all_cells), size=14, replace=False)] = False
    return view_solids, clip_solids, all_cells[keep_mask]


def test_openings_among_vram_e2e_matches_cpu_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end VRAM `openings_among` matches CPU reference with 0 diffs across multi-story boxes, rotated prisms,
    upward/downward sloped convex solids, clips, axis/border/diagonal cracks, and borderline coordinates."""
    from mapgen.geometry import _openings_fast as of  # noqa: PLC0415
    from mapgen.geometry import _openings_vram as ov  # noqa: PLC0415
    from mapgen.geometry import collision as col_mod  # noqa: PLC0415
    from mapgen.geometry.collision import openings_among  # noqa: PLC0415

    view_solids, clip_solids, cells = _vram_test_scene(np.random.default_rng(9001))
    indexed = (of.SolidIndex(view_solids), of.SolidIndex(clip_solids))

    monkeypatch.setattr(col_mod, "_use_vram_openings", lambda _n: False)
    cpu_op = openings_among(view_solids, clip_solids, cells, indexed=indexed)
    monkeypatch.setattr(col_mod, "_use_vram_openings", lambda _n: True)
    vram_op = openings_among(view_solids, clip_solids, cells, indexed=indexed)
    _assert_openings_equal(vram_op, cpu_op)

    # View-only (no clips) parity.
    empty_idx = of.SolidIndex([])
    monkeypatch.setattr(col_mod, "_use_vram_openings", lambda _n: False)
    cpu_nc = openings_among(view_solids, [], cells, indexed=(indexed[0], empty_idx))
    monkeypatch.setattr(col_mod, "_use_vram_openings", lambda _n: True)
    vram_nc = openings_among(view_solids, [], cells, indexed=(indexed[0], empty_idx))
    _assert_openings_equal(vram_nc, cpu_nc)

    # Clean multi-story boxes + cracks must execute 100% on device with zero CPU fallback cells.
    clean_boxes = view_solids[:9]
    clean_idx = (of.SolidIndex(clean_boxes), empty_idx)
    fallback_calls: list[int] = []
    orig_fallback = ov.opening_rows_indexed

    def _spy_fallback(*args: Any, **kwargs: Any) -> Any:
        fallback_calls.append(len(args[2]))
        return orig_fallback(*args, **kwargs)

    monkeypatch.setattr(ov, "opening_rows_indexed", _spy_fallback)
    monkeypatch.setattr(col_mod, "_use_vram_openings", lambda _n: True)
    vram_clean = openings_among(clean_boxes, [], cells, indexed=clean_idx)
    assert fallback_calls == []
    monkeypatch.setattr(col_mod, "_use_vram_openings", lambda _n: False)
    _assert_openings_equal(vram_clean, openings_among(clean_boxes, [], cells, indexed=clean_idx))
