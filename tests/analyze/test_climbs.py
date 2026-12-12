"""Ladders and jump-reachable surfaces outside the nav."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import trimesh

from mapgen.analyze.climbs import brush_ladder_boxes, describe_ladder, match_nav_ladders, reachable_surfaces
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import NavLadder, NavMesh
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
    assert found == [{"position": [130.0, 40.0, 40.0], "size": [40.0, 40.0], "height": 40.0, "nav_area": 1}]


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


def _brush(contents: int, planes: list[tuple[tuple[float, float, float], float]]) -> SimpleNamespace:
    sides = [
        SimpleNamespace(plane=SimpleNamespace(normal=SimpleNamespace(x=n[0], y=n[1], z=n[2]), dist=d))
        for n, d in planes
    ]
    return SimpleNamespace(contents=contents, sides=sides)


_BOX: list[tuple[tuple[float, float, float], float]] = [
    ((-1, 0, 0), -722.0),
    ((1, 0, 0), 726.0),
    ((0, -1, 0), -1740.0),
    ((0, 1, 0), 1780.0),
    ((0, 0, -1), -32.0),
    ((0, 0, 1), 392.0),
]


def test_brush_with_ladder_contents_gives_its_box() -> None:
    boxes = brush_ladder_boxes([_brush(0x20000000 | 0x8, _BOX)])
    assert boxes == [([722.0, 1740.0, 32.0], [726.0, 1780.0, 392.0])]


def test_brush_without_ladder_contents_is_not_a_ladder() -> None:
    assert brush_ladder_boxes([_brush(0x1, _BOX), _brush(0x20000000 >> 1, _BOX)]) == []


def test_ladder_brush_missing_a_side_is_skipped() -> None:
    assert brush_ladder_boxes([_brush(0x20000000, _BOX[:5])]) == []
