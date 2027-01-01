"""Ladders and jump-reachable surfaces outside the nav."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import trimesh

from mapgen.analyze.climbs import (
    _FLAT_NORMAL_Z,
    MAX_SAMPLES,
    SAMPLE_SPACING,
    _cut,
    _on_triangles,
    _patches,
    _standing_points,
    describe_ladder,
    match_nav_ladders,
    reachable_surfaces,
)
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import NavLadder, NavMesh
from mapgen.sim.map import SimArea
from mapgen.sim.spawnplaces import areas_of
from tests.analyze.test_doors import area, mesh


def box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> trimesh.Trimesh:
    b = trimesh.creation.box(extents=(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
    b.apply_translation(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2))
    assert isinstance(b, trimesh.Trimesh)
    return b


def collision(*boxes: trimesh.Trimesh) -> CollisionMesh:
    return CollisionMesh(np.concatenate([b.vertices for b in boxes]), _faces(boxes))


def _faces(boxes: tuple[trimesh.Trimesh, ...]) -> np.ndarray:
    out, used = [], 0
    for b in boxes:
        out.append(b.faces + used)
        used += len(b.vertices)
    return np.concatenate(out)


NAV = mesh(area(1, 0.0))  # x 0..100, y 0..100, z 0


def test_box_40_high_beside_the_nav_is_listed() -> None:
    found = reachable_surfaces(collision(box((110, 20, 0), (150, 60, 40))), NAV)
    assert found == [
        {
            "position": [130.0, 40.0, 40.0],
            "size": [40.0, 40.0],
            "height": 40.0,
            "nav_area": 1,
            "entries": [{"nav_area": 1, "height": 40.0}],
        }
    ]


def test_jump_height_limit_is_exactly_48() -> None:
    assert len(reachable_surfaces(collision(box((110, 20, 0), (150, 60, 48))), NAV)) == 1
    assert reachable_surfaces(collision(box((110, 20, 0), (150, 60, 52))), NAV) == []


def test_top_smaller_than_the_hull_is_not_listed() -> None:
    assert reachable_surfaces(collision(box((110, 20, 0), (130, 40, 40))), NAV) == []
    assert len(reachable_surfaces(collision(box((110, 20, 0), (142, 52, 40))), NAV)) == 1


def test_top_under_a_low_ceiling_is_not_listed() -> None:
    ceiling = box((100, 0, 70), (200, 100, 80))
    assert reachable_surfaces(collision(box((110, 20, 0), (150, 60, 40)), ceiling), NAV) == []
    high = box((100, 0, 112), (200, 100, 120))
    assert len(reachable_surfaces(collision(box((110, 20, 0), (150, 60, 40)), high), NAV)) == 1


def test_top_far_from_any_nav_area_is_not_listed() -> None:
    assert reachable_surfaces(collision(box((160, 20, 0), (200, 60, 40))), NAV) == []


def test_surface_output_is_identical_across_runs() -> None:
    m = collision(box((110, 20, 0), (150, 60, 40)), box((20, 110, 0), (60, 150, 30)))
    first = json.dumps(reachable_surfaces(m, NAV), sort_keys=True)
    assert first == json.dumps(reachable_surfaces(m, NAV), sort_keys=True)
    assert len(json.loads(first)) == 2


def test_ladder_lists_its_top_bottom_and_length() -> None:
    ladder = describe_ladder(7, "func_ladder", [0, 0, 16], [8, 8, 216])
    assert ladder["id"] == 7
    assert ladder["top"] == [4.0, 4.0, 216.0]
    assert ladder["bottom"] == [4.0, 4.0, 16.0]
    assert ladder["length"] == 200.0


def test_ladder_is_joined_when_a_nav_ladder_ends_at_it() -> None:
    near = NavLadder(5, 32.0, (4.0, 4.0, 216.0), (4.0, 4.0, 16.0), 200.0, 0, 0, 0, 0, 0, 0)
    far = NavLadder(6, 32.0, (500.0, 4.0, 216.0), (500.0, 4.0, 16.0), 200.0, 0, 0, 0, 0, 0, 0)
    ladders = [describe_ladder(7, "func_ladder", [0, 0, 16], [8, 8, 216])]
    nav = nav_with(near, far)
    match_nav_ladders(ladders, nav)
    assert ladders[0]["nav_ladders"] == [5]
    assert ladders[0]["joined_by_nav"] is True
    unjoined = [describe_ladder(8, "func_ladder", [900, 0, 16], [908, 8, 216])]
    match_nav_ladders(unjoined, nav)
    assert unjoined[0]["joined_by_nav"] is False


def nav_with(*ladders: NavLadder) -> NavMesh:
    return replace(mesh(area(1, 0.0)), ladders=tuple(ladders))


def _with_clip(solid: tuple[trimesh.Trimesh, ...], clip: tuple[trimesh.Trimesh, ...]) -> CollisionMesh:
    boxes = (*solid, *clip)
    marks = np.concatenate(
        [np.zeros(len(b.faces), dtype=bool) for b in solid] + [np.ones(len(b.faces), dtype=bool) for b in clip]
    )
    return CollisionMesh(np.concatenate([b.vertices for b in boxes]), _faces(boxes), clip_faces=marks)


def test_top_under_player_clip_is_not_listed() -> None:
    ledge = box((110, 20, 0), (150, 60, 40))
    roof_clip = box((100, 0, 60), (200, 100, 70))
    assert len(reachable_surfaces(_with_clip((ledge,), ()), NAV)) == 1
    assert reachable_surfaces(_with_clip((ledge,), (roof_clip,)), NAV) == []


def test_top_behind_a_player_clip_wall_is_not_listed() -> None:
    ledge = box((110, 20, 0), (150, 60, 40))
    wall_clip = box((102, 0, 0), (108, 100, 120))
    assert reachable_surfaces(_with_clip((ledge,), (wall_clip,)), NAV) == []


def test_top_inside_a_hurt_volume_is_not_listed() -> None:
    ledge = collision(box((110, 20, 0), (150, 60, 40)))
    assert reachable_surfaces(ledge, NAV, [((125.0, 35.0, 30.0), (135.0, 45.0, 60.0))]) == []
    assert len(reachable_surfaces(ledge, NAV, [((125.0, 35.0, 113.0), (135.0, 45.0, 130.0))])) == 1


def test_top_whose_centre_is_over_the_margin_outside_the_nav_footprint_is_not_listed() -> None:
    # Nav x 0..100, margin 256: a centre at x 355 is inside, 357 is outside.
    assert len(reachable_surfaces(collision(box((110, 20, 0), (600, 60, 40))), NAV)) == 1
    assert reachable_surfaces(collision(box((110, 20, 0), (604, 60, 40))), NAV) == []


def test_small_hurt_volume_does_not_drop_a_large_top() -> None:
    roof = collision(box((110, 20, 0), (590, 60, 40)))
    # A brush at the far end touches the hull at only the last column of the standing points (columns 256 apart).
    assert len(reachable_surfaces(roof, NAV, [((580.0, 0.0, 30.0), (600.0, 80.0, 60.0))])) == 1
    # One over the whole first four columns of points drops it.
    assert reachable_surfaces(roof, NAV, [((100.0, 0.0, 30.0), (480.0, 80.0, 60.0))]) == []


def _outside_x(limit: float) -> Callable[[Any], Any]:
    return lambda pts: np.asarray(pts)[:, 0] > limit


def test_top_whose_standing_points_are_mostly_outside_the_world_is_not_listed() -> None:
    ledge = collision(box((110, 20, 0), (590, 60, 40)))
    # The grid's x columns are 126, 246, 366, 486, 574: three of five outside is "most".
    assert reachable_surfaces(ledge, NAV, (), _outside_x(300.0)) == []
    # Two of five outside is not.
    assert len(reachable_surfaces(ledge, NAV, (), _outside_x(400.0))) == 1


def test_outside_test_asks_for_points_one_hull_height_above_the_top() -> None:
    seen: list[float] = []

    def outside(pts: np.ndarray) -> np.ndarray:
        seen.extend(pts[:, 2].tolist())
        return np.zeros(len(pts), dtype=bool)

    reachable_surfaces(collision(box((110, 20, 0), (150, 60, 40))), NAV, (), outside)
    assert set(seen) == {112.0}


def _l_shaped_top() -> CollisionMesh:
    """One flat patch at z 40: an arm x 110..590, y 20..60 and a leg x 110..150, y 60..300."""
    corners = [(110, 20), (590, 20), (590, 60), (150, 60), (150, 300), (110, 300)]
    vertices = np.array([(x, y, 40.0) for x, y in corners])
    # The L is star-shaped from its first corner, so a fan from it covers the L exactly.
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]])
    return CollisionMesh(vertices, faces)


def test_hurt_volume_over_the_notch_of_an_l_shaped_top_does_not_drop_it() -> None:
    top = _l_shaped_top()
    over_notch = [((160.0, 70.0, 30.0), (600.0, 310.0, 60.0))]
    assert len(reachable_surfaces(top, NAV, over_notch)) == 2  # the arm and the leg
    # A volume over the arm's own faces still drops it.
    assert reachable_surfaces(top, NAV, [((100.0, 0.0, 30.0), (600.0, 310.0, 60.0))]) == []


def test_outside_test_is_asked_only_about_points_on_the_faces_of_an_l_shaped_top() -> None:
    top = _l_shaped_top()
    seen: list[tuple[float, float]] = []

    def outside(pts: np.ndarray) -> np.ndarray:
        seen.extend((float(x), float(y)) for x, y, _ in pts)
        return np.zeros(len(pts), dtype=bool)

    reachable_surfaces(top, NAV, (), outside)
    assert seen
    assert all(y <= 60.0 or x <= 150.0 for x, y in seen)


def test_l_shaped_top_with_a_wall_over_the_notch_corner_is_still_listed() -> None:
    wall = box((160, 70, 41), (600, 310, 200))
    assert len(reachable_surfaces(_with_extra(_l_shaped_top(), wall), NAV)) == 2


def test_top_under_a_clip_roof_over_most_of_its_faces_is_not_listed() -> None:
    top = box((110, 20, 0), (590, 60, 40))
    roof = box((110, 20, 41), (400, 60, 60))
    assert reachable_surfaces(collision(top, roof), NAV) == []
    small_roof = box((110, 20, 41), (200, 60, 60))
    assert len(reachable_surfaces(collision(top, small_roof), NAV)) == 1


def _ring_top() -> CollisionMesh:
    """One flat patch at z 40: a rim 40 wide around a hole x 150..550, y 60..460."""
    outer = [(110, 20), (590, 20), (590, 500), (110, 500)]
    inner = [(150, 60), (550, 60), (550, 460), (150, 460)]
    vertices = np.array([(x, y, 40.0) for x, y in outer + inner])
    faces = [face for i in range(4) for j in [(i + 1) % 4] for face in ((i, j, 4 + j), (i, 4 + j, 4 + i))]
    return CollisionMesh(vertices, np.array(faces))


@pytest.mark.parametrize(
    ("top", "notch", "area_of_faces"),
    [(_l_shaped_top(), (250.0, 150.0), 480 * 40 + 40 * 240), (_ring_top(), (350.0, 260.0), 480 * 480 - 400 * 400)],
    ids=["l_shape", "ring"],
)
def test_no_surface_holds_a_spawn_point_in_the_notch_of_a_top(
    top: CollisionMesh, notch: tuple[float, float], area_of_faces: float
) -> None:
    # Area 2 is the floor of the notch, 40 under the top.
    nav = mesh(area(1, 0.0), area(2, 200.0))
    sim = [
        SimArea(
            a.id,
            (a.north_west[0] + 50.0, 50.0, 0.0),
            0,
            _corners(a.north_west[0], 0.0, a.south_east[0], 100.0, 0.0),
            None,
        )
        for a in nav.areas
    ]
    floor = SimArea(
        3, (notch[0], notch[1], 0.0), 0, _corners(notch[0] - 20, notch[1] - 20, notch[0] + 20, notch[1] + 20, 0.0), None
    )
    surfaces = reachable_surfaces(top, nav)
    for k, surface in enumerate(surfaces):
        (x, y, z), (w, h) = surface["position"], surface["size"]
        assert min(w, h) >= 32
        sim.append(SimArea(10 + k, (x, y, z), 0, _corners(x - w / 2, y - h / 2, x + w / 2, y + h / 2, z), None))
    assert areas_of([*sim, floor], [(*notch, 0.0)]) == [3]
    # The rectangles lie on the faces, and none lies on another.
    tri = top.vertices[top.faces]
    boxes = [(s["position"][0], s["position"][1], s["size"][0] / 2, s["size"][1] / 2) for s in surfaces]
    for x, y, hx, hy in boxes:
        grid = np.array([(a, b) for a in np.linspace(x - hx, x + hx, 41) for b in np.linspace(y - hy, y + hy, 41)])
        assert _on_triangles(grid, tri).all()
    for i, (x, y, hx, hy) in enumerate(boxes):
        for u, v, gx, gy in boxes[i + 1 :]:
            assert abs(x - u) >= hx + gx or abs(y - v) >= hy + gy
    # The cut leaves nothing of them out (a part that no nav area reaches is no surface).
    assert sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in _cut(tri)) == area_of_faces


def _corners(x0: float, y0: float, x1: float, y1: float, z: float) -> Any:
    return ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))


@pytest.mark.parametrize(
    ("width", "depth", "degrees", "side"),
    [(200, 200, 30.0, 273.205), (200, 100, 45.0, 212.132)],  # 54% and 44% of the box
    ids=["square", "two_to_one"],
)
def test_turned_rectangle_top_keeps_its_box(width: float, depth: float, degrees: float, side: float) -> None:
    turn = np.radians(degrees)
    rotation = np.array([(np.cos(turn), -np.sin(turn)), (np.sin(turn), np.cos(turn))])
    corners = np.array([(-width, -depth), (width, -depth), (width, depth), (-width, depth)]) / 2
    xy = corners @ rotation.T + (230, 120)
    top = CollisionMesh(np.column_stack([xy, np.full(4, 40.0)]), np.array([(0, 1, 2), (0, 2, 3)]))
    (surface,) = reachable_surfaces(top, NAV)
    assert surface["size"] == pytest.approx([side, side], abs=0.01)


def test_cut_covers_a_square_however_its_faces_lie() -> None:
    # A fan around an inner point: no single face holds the cells that the inner edges cross.
    corners = [(110, 20), (350, 20), (350, 260), (110, 260), (199, 101)]
    vertices = np.array([(x, y, 40.0) for x, y in corners])
    top = CollisionMesh(vertices, np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]))
    assert _cut(top.vertices[top.faces]) == [(110.0, 20.0, 350.0, 260.0)]


def test_slanted_strip_is_cut_into_rectangles_on_its_faces_and_the_same_each_time() -> None:
    # A strip 96 wide at 45 degrees from the nav.
    half = 96 / 2**0.5
    corners = [(110 + half, 20), (410 + half, 320), (410 - half, 320), (110 - half, 20)]
    vertices = np.array([(x, y, 40.0) for x, y in corners])
    top = CollisionMesh(vertices, np.array([(0, 1, 2), (0, 2, 3)]))
    surfaces = reachable_surfaces(top, NAV)
    assert surfaces
    assert surfaces == reachable_surfaces(top, NAV)
    tri = top.vertices[top.faces]
    for surface in surfaces:
        (x, y, _), (w, h) = surface["position"], surface["size"]
        assert min(w, h) >= 32
        grid = np.array(
            [(a, b) for a in np.linspace(x - w / 2, x + w / 2, 21) for b in np.linspace(y - h / 2, y + h / 2, 21)]
        )
        # The faces' edges are read to hundredths of a unit.
        inward = grid + np.sign(np.array([x, y]) - grid) * 0.05
        assert _on_triangles(inward, tri).all()


def _with_extra(mesh_: CollisionMesh, extra: trimesh.Trimesh) -> CollisionMesh:
    faces = np.concatenate([mesh_.faces, extra.faces + len(mesh_.vertices)])
    return CollisionMesh(np.concatenate([mesh_.vertices, extra.vertices]), faces)


def test_long_top_has_standing_points_closer_than_the_spacing_and_never_more_than_the_cap() -> None:
    tri = np.array(
        [[(0, 0, 40), (4000, 0, 40), (4000, 4000, 40)], [(0, 0, 40), (4000, 4000, 40), (0, 4000, 40)]], float
    )
    points = _standing_points(0, 0, 4000, 4000, 40.0, triangles=tri)
    xs = np.unique(points[:, 0])
    assert np.diff(xs).max() < SAMPLE_SPACING
    assert len(points) <= MAX_SAMPLES
    huge = _standing_points(0, 0, 40000, 40000, 40.0, triangles=tri * 10)
    assert 0 < len(huge) <= MAX_SAMPLES


def test_thin_diagonal_top_with_no_grid_point_on_it_gets_its_face_centroids() -> None:
    tri = np.array([[(100, 300, 40), (900, 720, 40), (900, 724, 40)]], float)
    points = _standing_points(100, 300, 900, 724, 40.0, triangles=tri)
    assert points.tolist() == [[1900 / 3, 1744 / 3, 40.0]]


def test_patches_matches_trimesh_facets_and_singletons_exactly() -> None:
    # Mix multi-face box tops, an L-shaped coplanar patch, a singleton triangle, and a tilted non-flat face.
    b1 = box((110, 20, 0), (150, 60, 40))
    b2 = box((200, 20, 0), (260, 80, 35))
    solo_v = np.array([(300.0, 20.0, 40.0), (360.0, 20.0, 40.0), (330.0, 80.0, 40.0)], dtype=np.float64)
    solo_f = np.array([[0, 1, 2]], dtype=np.int64)
    tilted_v = np.array([(400.0, 20.0, 0.0), (460.0, 20.0, 0.0), (430.0, 80.0, 30.0)], dtype=np.float64)
    tilted_f = np.array([[0, 1, 2]], dtype=np.int64)
    l_mesh = _l_shaped_top()

    verts_list = [b1.vertices, b2.vertices, l_mesh.vertices, solo_v, tilted_v]
    faces_list = []
    used = 0
    for v, f in (
        (b1.vertices, b1.faces),
        (b2.vertices, b2.faces),
        (l_mesh.vertices, l_mesh.faces),
        (solo_v, solo_f),
        (tilted_v, tilted_f),
    ):
        faces_list.append(f + used)
        used += len(v)
    cm = CollisionMesh(np.concatenate(verts_list), np.concatenate(faces_list))

    got = _patches(cm)

    # Reference implementation directly via trimesh.Trimesh properties.
    tri = cm.vertices[cm.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    up = (lengths > 0) & (normals[:, 2] >= _FLAT_NORMAL_Z * np.where(lengths > 0, lengths, 1.0))
    flat = trimesh.Trimesh(cm.vertices, cm.faces[up], process=True)
    grouped: list[list[int]] = [list(map(int, g)) for g in flat.facets]
    seen = {f for g in grouped for f in g}
    grouped += [[f] for f in range(len(flat.faces)) if f not in seen]
    expected = [
        (flat.vertices[np.unique(flat.faces[g])], float(flat.area_faces[g].sum()), flat.vertices[flat.faces[g]])
        for g in grouped
    ]

    assert len(got) == len(expected)
    for (g_pts, g_area, g_tri), (e_pts, e_area, e_tri) in zip(got, expected, strict=True):
        assert np.array_equal(g_pts, e_pts)
        assert g_area == e_area
        assert np.array_equal(g_tri, e_tri)


def test_covered_top_skips_outside_and_preserves_exact_surfaces() -> None:
    # A box whose top sits at z=5 over NAV (z=0, covered within STEP_HEIGHT=18) beside a reachable ledge at z=40.
    covered_box = box((10, 10, 0), (90, 90, 5))
    ledge = box((110, 20, 0), (150, 60, 40))
    cm = collision(covered_box, ledge)
    seen_z: list[float] = []

    def outside(pts: np.ndarray) -> np.ndarray:
        seen_z.extend(pts[:, 2].tolist())
        return np.zeros(len(pts), dtype=bool)

    found = reachable_surfaces(cm, NAV, (), outside)
    assert len(found) == 1
    assert found[0]["position"] == [130.0, 40.0, 40.0]
    assert set(seen_z) == {112.0}
