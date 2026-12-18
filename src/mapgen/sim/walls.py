"""Floor-plan slices of a collision mesh, for the 2D replay player.

A slice is where the mesh crosses a horizontal plane at a player's eye height: the line segments of the walls
that stop sight and movement at that height. The player draws them so that a gap between two nav areas is not
mistaken for a wall. The output is a function of the mesh and the region only, so it is byte-stable.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import trimesh

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim.map import SimArea
from mapgen.sim.regions import Region, area_bounds

# How far beyond the rectangle of the areas the slice reaches, in Hammer units.
MARGIN: Final = 200.0
# Eye heights closer than this share one slice.
LEVEL_MERGE: Final = 48.0
# The most segments kept for one slice.
MAX_SEGMENTS: Final = 3000
# The most areas kept outside the region.
MAX_OUTSIDE: Final = 1500


def eye_levels(centers: np.ndarray[Any, Any]) -> list[float]:
    """The slice heights of a region: the eye height above the floors, floors within `LEVEL_MERGE` merged."""
    levels: list[float] = []
    for z in sorted({float(c[2]) + EYE_HEIGHT for c in centers}):
        if not levels or z - levels[-1] >= LEVEL_MERGE:
            levels.append(z)
    return levels


def wall_slices(mesh: CollisionMesh, region: Region) -> list[dict[str, Any]]:
    """For each eye level of the region, `{"z", "segments"}`: wall segments `[x0, y0, x1, y1]` near its areas."""
    if region.bounds is None or not len(mesh.faces):
        return []
    lo = region.bounds[:, :2].min(axis=0) - MARGIN
    hi = region.bounds[:, 2:].max(axis=0) + MARGIN
    vertices = mesh.vertices
    inside = np.all((vertices[:, :2] >= lo) & (vertices[:, :2] <= hi), axis=1)
    faces = mesh.faces[inside[mesh.faces].any(axis=1)]
    if not len(faces):
        return [{"z": round(z, 1), "segments": []} for z in eye_levels(region.centers)]
    near = trimesh.Trimesh(vertices, faces, process=False, validate=False)
    slices = []
    for z in eye_levels(region.centers):
        found = trimesh.intersections.mesh_plane(near, [0.0, 0.0, 1.0], [0.0, 0.0, z], return_faces=False)  # type: ignore[no-untyped-call]
        segments = np.round(np.asarray(found, np.float64).reshape(-1, 2, 3)[:, :, :2].reshape(-1, 4), 1)
        keep = np.all((segments[:, :2] >= lo) & (segments[:, :2] <= hi), axis=1)
        keep |= np.all((segments[:, 2:] >= lo) & (segments[:, 2:] <= hi), axis=1)
        rows = sorted(map(tuple, segments[keep].tolist()))[:MAX_SEGMENTS]
        slices.append({"z": round(z, 1), "segments": [list(r) for r in rows]})
    return slices


def outside_areas(areas: Sequence[SimArea], region: Region) -> list[list[float]]:
    """The map's walkable areas near the region but not in it, as `[x0, y0, x1, y1, z]` (rectangle and centre height).

    The player draws them faintly so that ground the episode never uses is not mistaken for a drop or a wall.
    "Near" is the rectangle of the region's areas grown by `MARGIN`."""
    if region.bounds is None:
        return []
    lo = region.bounds[:, :2].min(axis=0) - MARGIN
    hi = region.bounds[:, 2:].max(axis=0) + MARGIN
    inside = set(region.area_ids)
    found = []
    for area in areas:
        if area.id in inside:
            continue
        x0, y0, x1, y1 = (float(v) for v in area_bounds(area))
        if x1 < lo[0] or x0 > hi[0] or y1 < lo[1] or y0 > hi[1]:
            continue
        found.append([round(v, 1) for v in (x0, y0, x1, y1, float(area.center[2]))])
    return sorted(found)[:MAX_OUTSIDE]
