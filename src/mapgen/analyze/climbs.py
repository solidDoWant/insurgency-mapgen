"""Ladders, and standable surfaces a player can jump onto that the nav does not cover.

Ladders come from the BSP: the ladder entities (brush ladder classes) and the
brushes with ladder contents. They are matched to the nav file's ladders by
position. Surfaces come from the collision mesh
(``mapgen.geometry.collision``): the flat, upward-facing faces of brushes (and
of static props that have a physics model), grouped into coplanar patches with
trimesh. A patch is listed when all of these hold:

- it is at most ``MAX_JUMP_HEIGHT`` above a nav area whose box lies within
  ``ADJACENT_MARGIN`` units of it in x and y (the area it is reached from);
- it is at least the player hull wide in both directions and its area is at
  least the hull's footprint;
- the hull's height is free above most of those points, tested with vertical rays;
- no nav area already covers its centre at about its height;
- its centre lies inside the nav's footprint (plus ``PLAY_MARGIN``) and not more than ``OUTSIDE_DEPTH`` below the
  lowest nav area;
- most of the standing points on its faces (at most `SAMPLE_SPACING` apart) are not covered by the hull touching a
  lethal kill or teleport volume
  (``hurt_boxes``), and most of the points one hull height above it are not outside the BSP's playable world
  (``outside``: a leaf with no cluster or a solid leaf);
- no player clip stands over it, or between it and the nav area (the mesh must hold the player clip faces, as
  `load_collision_mesh(..., player_clip=True)` gives). Out-of-bounds volumes are not in the BSP's brushes as such;
  the footprint and hurt-volume rules above drop them.

Heights use the mean corner height of a nav area. The output holds numbers and
ids only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import trimesh
from numpy.typing import NDArray

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import NavLadder, NavMesh

Vec3 = tuple[float, float, float]

LADDER_CLASSES = ("func_ladder", "func_simpleladder")
# The class of a ladder read from a brush with ladder contents rather than from a ladder entity.
BRUSH_LADDER_CLASS = "ladder_brush"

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
# Standing points on a top are at most this far apart, and a top has at most MAX_SAMPLES of them.
SAMPLE_SPACING = 256.0
MAX_SAMPLES = 400
# A surface keeps at most this many nav areas as entries (the lowest rises first).
MAX_ENTRIES = 4
# Height above a surface at which the hop to it is tested for player-clip walls: above any ledge a jump clears.
HOP_HEIGHT = 54.0
# A surface whose centre is further than this outside the xy box of the nav areas, or lower than OUTSIDE_DEPTH
# under the lowest nav area, is out of bounds.
PLAY_MARGIN = 256.0
OUTSIDE_DEPTH = 48.0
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


def _patches(mesh: CollisionMesh) -> list[tuple[NDArray[np.float64], float, NDArray[np.float64]]]:
    """Each flat upward patch of the mesh as its vertices, its area and its triangles (an array of shape (n, 3, 3))."""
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
    return [
        (flat.vertices[np.unique(flat.faces[g])], float(flat.area_faces[g].sum()), flat.vertices[flat.faces[g]])
        for g in grouped
    ]


Candidate = tuple[float, float, float, float, float, tuple[tuple[int, float], ...]]


def _on_triangles(xy: NDArray[np.float64], triangles: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Which of the points (n, 2) lie inside or on one of the triangles (m, 3, 3), seen from above."""
    a, b, c = (triangles[None, :, i, :2] for i in range(3))
    p = xy[:, None, :]

    def side(u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
        return (v[..., 0] - u[..., 0]) * (p[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (p[..., 0] - u[..., 0])

    d1, d2, d3 = side(a, b), side(b, c), side(c, a)
    eps = 1e-9
    inside = ((d1 >= -eps) & (d2 >= -eps) & (d3 >= -eps)) | ((d1 <= eps) & (d2 <= eps) & (d3 <= eps))
    return np.asarray(inside.any(axis=1))


def _standing_points(
    x0: float, y0: float, x1: float, y1: float, z: float, *, triangles: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Standing points on a top's faces, for every rule that samples the top.

    A grid over the top's box, a hull half-width in from its edges and at most SAMPLE_SPACING apart, keeps the
    points that lie on a face: a patch that is not a rectangle (an L shape) has no floor over its notch. A grid
    that would pass MAX_SAMPLES points gets wider cells. When no grid point lands on a face (a thin or diagonal
    patch), the centroids of the faces stand in, at most MAX_SAMPLES of them."""
    inset = HULL_WIDTH / 2
    x_lo, x_hi, y_lo, y_hi = x0 + inset, x1 - inset, y0 + inset, y1 - inset
    nx = max(2, math.ceil((x_hi - x_lo) / SAMPLE_SPACING) + 1)
    ny = max(2, math.ceil((y_hi - y_lo) / SAMPLE_SPACING) + 1)
    if nx * ny > MAX_SAMPLES:
        scale = math.sqrt(MAX_SAMPLES / (nx * ny))
        nx, ny = max(2, int(nx * scale)), max(2, int(ny * scale))
    gx, gy = np.meshgrid(np.linspace(x_lo, x_hi, nx), np.linspace(y_lo, y_hi, ny))
    points = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
    on_faces = _on_triangles(points[:, :2], triangles)
    if on_faces.any():
        return points[on_faces]
    centroids = triangles.mean(axis=1)
    if len(centroids) > MAX_SAMPLES:
        centroids = centroids[np.linspace(0, len(centroids) - 1, MAX_SAMPLES).astype(int)]
    return np.column_stack([centroids[:, :2], np.full(len(centroids), z)])


def _hurt_share(points: NDArray[np.float64], boxes: Sequence[tuple[Vec3, Vec3]]) -> float:
    """The share of standing points whose hull (footprint and height) touches one of the boxes."""
    hit = np.zeros(len(points), dtype=np.bool_)
    half = HULL_WIDTH / 2
    for lo, hi in boxes:
        hit |= (
            (points[:, 0] + half >= lo[0])
            & (points[:, 0] - half <= hi[0])
            & (points[:, 1] + half >= lo[1])
            & (points[:, 1] - half <= hi[1])
            & (points[:, 2] + HULL_HEIGHT >= lo[2])
            & (points[:, 2] <= hi[2])
        )
    return float(hit.mean())


def _hop_segments(
    candidates: Sequence[Candidate],
    ids: NDArray[np.int_],
    boxes: tuple[NDArray[np.float64], ...],
) -> list[tuple[Vec3, Vec3]]:
    """For each entry of each candidate, the head-height segment from the nearest point of its nav area to the
    nearest point of its top."""
    ax0, ax1, ay0, ay1 = boxes
    by_id = {int(i): k for k, i in enumerate(ids)}
    hops: list[tuple[Vec3, Vec3]] = []
    for x0, y0, x1, y1, z, entries in candidates:
        for area_id, _ in entries:
            k = by_id[area_id]
            px = min(max((ax0[k] + ax1[k]) / 2, x0), x1)
            py = min(max((ay0[k] + ay1[k]) / 2, y0), y1)
            qx, qy = min(max(px, ax0[k]), ax1[k]), min(max(py, ay0[k]), ay1[k])
            hops.append(((qx, qy, z + HOP_HEIGHT), (px, py, z + HOP_HEIGHT)))
    return hops


def _listed(
    candidates: Sequence[Candidate], headroom: NDArray[np.bool_], hop_clear: NDArray[np.bool_]
) -> list[dict[str, Any]]:
    """The surfaces with headroom and at least one entry whose hop is clear (`hop_clear` holds one flag per entry
    of every candidate, in order)."""
    flags = iter(hop_clear)
    found = []
    for (x0, y0, x1, y1, z, entries), free in zip(candidates, headroom, strict=True):
        usable = [(area, rise) for area, rise in entries if next(flags)]
        if not free or not usable:
            continue
        found.append(
            {
                "position": [round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3), round(z, 3)],
                "size": [round(x1 - x0, 3), round(y1 - y0, 3)],
                "height": round(usable[0][1], 3),
                "nav_area": usable[0][0],
                "entries": [{"nav_area": area, "height": round(rise, 3)} for area, rise in usable],
            }
        )
    return found


def reachable_surfaces(
    mesh: CollisionMesh,
    nav: NavMesh,
    hurt_boxes: Sequence[tuple[Vec3, Vec3]] = (),
    outside: Callable[[NDArray[np.float64]], NDArray[np.bool_]] | None = None,
) -> list[dict[str, Any]]:
    """Standable tops the nav leaves out that a jump from an adjacent nav area reaches. Each has `entries`: the
    nav areas it is reached from (at most ``MAX_ENTRIES``); `nav_area` and `height` are those of the first.

    `hurt_boxes` are the (low, high) corners of the kill and teleport volumes; a top where most standing points
    have a hull touching one is left out. `outside` says for an array of points which lie outside the playable
    world (``mapgen.geometry.collision.OutsideWorld``); a top whose standing points, one hull height up, are mostly
    outside is left out."""
    areas = nav.areas
    if not areas:
        return []
    ax0 = np.array([min(a.north_west[0], a.south_east[0]) for a in areas])
    ax1 = np.array([max(a.north_west[0], a.south_east[0]) for a in areas])
    ay0 = np.array([min(a.north_west[1], a.south_east[1]) for a in areas])
    ay1 = np.array([max(a.north_west[1], a.south_east[1]) for a in areas])
    az = np.array([sum(c[2] for c in a.corners) / 4 for a in areas])
    ids = np.array([a.id for a in areas])
    # The playable space: the nav's footprint with a margin, and no deeper than OUTSIDE_DEPTH under its lowest area.
    play_x0, play_x1 = float(ax0.min()) - PLAY_MARGIN, float(ax1.max()) + PLAY_MARGIN
    play_y0, play_y1 = float(ay0.min()) - PLAY_MARGIN, float(ay1.max()) + PLAY_MARGIN
    play_floor = float(az.min()) - OUTSIDE_DEPTH

    candidates: list[Candidate] = []
    top_samples: list[NDArray[np.float64]] = []
    for pts, patch_area, triangles in _patches(mesh):
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        if x1 - x0 < HULL_WIDTH or y1 - y0 < HULL_WIDTH:
            continue
        z = float(pts[:, 2].mean())
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if patch_area < HULL_WIDTH * HULL_WIDTH:
            continue
        if not (play_x0 <= cx <= play_x1 and play_y0 <= cy <= play_y1) or z < play_floor:
            continue
        samples = _standing_points(x0, y0, x1, y1, z, triangles=triangles)
        if _hurt_share(samples, hurt_boxes) > 0.5:
            continue
        if outside is not None and outside(samples + np.array([0.0, 0.0, HULL_HEIGHT])).mean() > 0.5:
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
        # The lowest rise is the easiest jump; the lowest id breaks ties. Only the first MAX_ENTRIES areas count.
        order = np.lexsort((ids[reach], rise[reach]))[:MAX_ENTRIES]
        entries = tuple((int(ids[reach][i]), float(rise[reach][i])) for i in order)
        candidates.append((x0, y0, x1, y1, z, entries))
        top_samples.append(samples)
    if not candidates:
        return []

    # Player clip blocks the walk, so a top where most standing points are under a clip roof is not one a player
    # stands on.
    segments = np.concatenate([[(p, p + np.array([0.0, 0.0, HULL_HEIGHT])) for p in pts] for pts in top_samples])
    walkable = mesh.walkable_many(segments)
    clear = np.array(
        [chunk.mean() > 0.5 for chunk in np.split(walkable, np.cumsum([len(p) for p in top_samples])[:-1])]
    )
    # A clip wall between an area and the top stops that hop: test a segment at head height from the nearest
    # point of the area to the nearest point of the top.
    hop_clear = mesh.walkable_many(np.array(_hop_segments(candidates, ids, (ax0, ax1, ay0, ay1))))
    found = _listed(candidates, clear, hop_clear)
    return sorted(found, key=lambda s: (s["position"][2], s["position"][0], s["position"][1], s["nav_area"]))
