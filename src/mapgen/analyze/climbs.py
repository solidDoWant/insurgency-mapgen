"""Ladders, and standable surfaces a player can jump onto that the nav does not cover.

Ladders come from the BSP entity lump (brush ladder classes) and are matched to
the nav file's ladders by position. Surfaces come from the collision mesh
(``mapgen.geometry.collision``): the flat, upward-facing faces of brushes (and
of static props that have a physics model), grouped into coplanar patches with
trimesh. A patch is listed when all of these hold:

- it is at most ``MAX_JUMP_HEIGHT`` above a nav area whose box lies within
  ``ADJACENT_MARGIN`` units of it in x and y (the area it is reached from);
- it is at least the player hull wide in both directions and its area is at
  least the hull's footprint;
- the hull's height is free above it, tested with vertical rays from the
  centre and the four hull-inset corners;
- no nav area already covers its centre at about its height.

Heights use the mean corner height of a nav area. The output holds numbers and
ids only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import trimesh
from numpy.typing import NDArray

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import NavLadder, NavMesh

Vec3 = tuple[float, float, float]

LADDER_CLASSES = ("func_ladder", "func_simpleladder")
# The brush contents bit the engine uses to make a volume climbable (CONTENTS_LADDER).
CONTENTS_LADDER = 0x20000000
# The class name given to a ladder that is a world brush, not an entity.
BRUSH_LADDER_CLASS = "brush_ladder"

# Highest ledge a standing or crouch jump clears, measured in the engine
# (docs/design/game-mechanics.md).
MAX_JUMP_HEIGHT = 48.0
# The player hull is 32 x 32 units and 72 high standing: the Source SDK's
# VEC_HULL_MIN/MAX, which the nav's own eye height of 64 agrees with.
HULL_WIDTH = 32.0
HULL_HEIGHT = 72.0
# Nav areas stay about a hull half-width off walls, so a ledge beside a wall
# can be this far from the area that reaches it.
ADJACENT_MARGIN = 24.0
# A surface closer than this to the floor of an adjacent area is not a ledge.
MIN_HEIGHT = 1.0
# The engine's step height: a nav area this close to a surface in height
# already covers it.
STEP_HEIGHT = 18.0
# A ladder's brush matches a nav ladder whose end lies this close to its bounds.
LADDER_MARGIN = 32.0
# A face counts as flat and upward when its normal's z is at least this.
_FLAT_NORMAL_Z = 0.999


def describe_ladder(index: int, ent_class: str, mins: Sequence[float], maxs: Sequence[float]) -> dict[str, Any]:
    """One brush ladder: its box, top, bottom and length."""
    cx, cy = (mins[0] + maxs[0]) / 2, (mins[1] + maxs[1]) / 2
    return {
        "id": index,
        "classname": ent_class,
        "bounds": {"mins": [round(c, 3) for c in mins], "maxs": [round(c, 3) for c in maxs]},
        "top": [round(cx, 3), round(cy, 3), round(maxs[2], 3)],
        "bottom": [round(cx, 3), round(cy, 3), round(mins[2], 3)],
        "length": round(maxs[2] - mins[2], 3),
    }


def brush_ladder_boxes(brushes: Iterable[Any]) -> list[tuple[list[float], list[float]]]:
    """The boxes of the brushes whose contents carry the ladder flag, in brush order.

    A map can make a ladder from a world brush with a ladder texture instead of a ladder
    entity. Each box comes from the brush's axis-aligned planes: a plane `n . x = d` with `n`
    along one axis bounds that axis. A brush with a side missing on any axis is skipped, as
    its extent is unknown.
    """
    boxes: list[tuple[list[float], list[float]]] = []
    for brush in brushes:
        if not int(getattr(brush.contents, "value", brush.contents)) & CONTENTS_LADDER:
            continue
        lo = [-math.inf] * 3
        hi = [math.inf] * 3
        for side in brush.sides:
            normal, dist = side.plane.normal, float(side.plane.dist)
            for axis, comp in enumerate((normal.x, normal.y, normal.z)):
                if abs(comp) == 1.0:
                    if comp > 0:
                        hi[axis] = min(hi[axis], dist)
                    else:
                        lo[axis] = max(lo[axis], -dist)
        if all(math.isfinite(v) for v in lo + hi):
            boxes.append((lo, hi))
    return boxes


def _near(point: Vec3, mins: Sequence[float], maxs: Sequence[float]) -> bool:
    return all(mins[i] - LADDER_MARGIN <= point[i] <= maxs[i] + LADDER_MARGIN for i in range(3))


def match_nav_ladders(ladders: list[dict[str, Any]], nav: NavMesh) -> None:
    """Add `nav_ladders` (ids of nav ladders whose top or bottom is at the brush) and `joined_by_nav`."""
    navs: Sequence[NavLadder] = nav.ladders
    for ladder in ladders:
        b = ladder["bounds"]
        found = sorted(
            n.id for n in navs if _near(n.top, b["mins"], b["maxs"]) or _near(n.bottom, b["mins"], b["maxs"])
        )
        ladder["nav_ladders"] = found
        ladder["joined_by_nav"] = bool(found)


def _patches(mesh: CollisionMesh) -> list[tuple[NDArray[np.float64], float]]:
    """Each flat upward patch of the mesh as its vertices and its area."""
    if len(mesh.faces) == 0:
        return []
    tri = mesh.vertices[mesh.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    up = (lengths > 0) & (normals[:, 2] >= _FLAT_NORMAL_Z * np.where(lengths > 0, lengths, 1.0))
    if not up.any():
        return []
    flat = trimesh.Trimesh(mesh.vertices, mesh.faces[up], process=True)
    grouped: list[list[int]] = [list(map(int, g)) for g in flat.facets]
    seen = {f for g in grouped for f in g}
    grouped += [[f] for f in range(len(flat.faces)) if f not in seen]
    return [(flat.vertices[np.unique(flat.faces[g])], float(flat.area_faces[g].sum())) for g in grouped]


def reachable_surfaces(mesh: CollisionMesh, nav: NavMesh) -> list[dict[str, Any]]:
    """Standable tops the nav leaves out that a jump from an adjacent nav area reaches."""
    areas = nav.areas
    if not areas:
        return []
    ax0 = np.array([min(a.north_west[0], a.south_east[0]) for a in areas])
    ax1 = np.array([max(a.north_west[0], a.south_east[0]) for a in areas])
    ay0 = np.array([min(a.north_west[1], a.south_east[1]) for a in areas])
    ay1 = np.array([max(a.north_west[1], a.south_east[1]) for a in areas])
    az = np.array([sum(c[2] for c in a.corners) / 4 for a in areas])
    ids = np.array([a.id for a in areas])

    candidates: list[tuple[float, float, float, float, float, int, float]] = []
    for pts, patch_area in _patches(mesh):
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        if x1 - x0 < HULL_WIDTH or y1 - y0 < HULL_WIDTH:
            continue
        z = float(pts[:, 2].mean())
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if patch_area < HULL_WIDTH * HULL_WIDTH:
            continue
        covered = (ax0 <= cx) & (cx <= ax1) & (ay0 <= cy) & (cy <= ay1) & (np.abs(az - z) <= STEP_HEIGHT)
        if covered.any():
            continue
        gap_x = np.maximum(0.0, np.maximum(ax0 - x1, x0 - ax1))
        gap_y = np.maximum(0.0, np.maximum(ay0 - y1, y0 - ay1))
        rise = z - az
        reach = (
            (gap_x <= ADJACENT_MARGIN) & (gap_y <= ADJACENT_MARGIN) & (rise >= MIN_HEIGHT) & (rise <= MAX_JUMP_HEIGHT)
        )
        if not reach.any():
            continue
        # The lowest rise is the easiest jump; the lowest id breaks ties.
        order = np.lexsort((ids[reach], rise[reach]))[0]
        candidates.append((x0, y0, x1, y1, z, int(ids[reach][order]), float(rise[reach][order])))
    if not candidates:
        return []

    inset = HULL_WIDTH / 2
    segments = []
    for x0, y0, x1, y1, z, _, _ in candidates:
        xs, ys = (x0 + inset, (x0 + x1) / 2, x1 - inset), (y0 + inset, (y0 + y1) / 2, y1 - inset)
        for px, py in ((xs[0], ys[0]), (xs[2], ys[0]), (xs[0], ys[2]), (xs[2], ys[2]), (xs[1], ys[1])):
            segments.append(((px, py, z), (px, py, z + HULL_HEIGHT)))
    clear = mesh.visible_many(np.array(segments)).reshape(len(candidates), 5).all(axis=1)

    found = [
        {
            "position": [round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3), round(z, 3)],
            "size": [round(x1 - x0, 3), round(y1 - y0, 3)],
            "height": round(rise, 3),
            "nav_area": area,
        }
        for (x0, y0, x1, y1, z, area, rise), ok in zip(candidates, clear, strict=True)
        if ok
    ]
    return sorted(found, key=lambda s: (s["position"][2], s["position"][0], s["position"][1], s["nav_area"]))
