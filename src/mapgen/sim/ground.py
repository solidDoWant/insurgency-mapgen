"""Heights from the collision mesh instead of the nav.

The nav mesh keeps the walking links, but its heights can be stale: a nav built on another compile of the
map puts areas tens of units above the floor the game's players stand on. Players stand on the BSP's collision,
so each area's centre and corners are moved to the first mesh surface below them.

- An area whose surface below is farther than `SNAP_LIMIT` (or missing) is *floating*: it keeps its place in
  the map, but every edge into or out of it is dropped, so nobody walks there.
- A point within `SNAP_TOLERANCE` of its surface keeps its height, so maps whose nav already sits on the
  mesh come out unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from mapgen.geometry.collision import CollisionMesh
    from mapgen.sim.map import SimArea, SimMap

# Rays start this far above the nav height, so a surface a little above it still counts as the ground.
HEADROOM: Final = 40.0
# The farthest an area is moved down to reach its surface (map units).
SNAP_LIMIT: Final = 128.0
# A point this close to its surface (map units) is left where the nav put it.
SNAP_TOLERANCE: Final = 4.0


@dataclass(frozen=True)
class GroundReport:
    """What `snap_to_ground` did: areas moved by more than the tolerance, and areas dropped as floating."""

    moved: tuple[int, ...]
    floating: tuple[int, ...]


def _ground_heights(mesh: CollisionMesh, points: np.ndarray) -> np.ndarray:
    """The first surface at or below `HEADROOM` above each point, in z, with NaN where there is none within
    `SNAP_LIMIT` below the point."""
    heights = np.full(len(points), np.nan, dtype=np.float64)
    intersector = mesh._intersector
    if intersector is None or len(points) == 0:
        return heights
    origins = points + np.array([0.0, 0.0, HEADROOM])
    _, rays, hits = intersector.intersects_id(
        origins, np.tile([0.0, 0.0, -1.0], (len(origins), 1)), multiple_hits=False, return_locations=True
    )
    found = hits[:, 2]
    close = (points[rays, 2] - found) <= SNAP_LIMIT
    heights[rays[close]] = found[close]
    return heights


def _snapped(heights: np.ndarray, z: np.ndarray) -> np.ndarray:
    """`z` moved to `heights` wherever they differ by more than the tolerance (NaN heights keep `z`)."""
    far = np.abs(heights - z) > SNAP_TOLERANCE
    return np.where(far, heights, z)


def snap_to_ground(sim: SimMap, mesh: CollisionMesh) -> tuple[SimMap, GroundReport]:
    """The map with every area's centre and corners on `mesh`'s ground, and the report of what moved."""
    areas = sim.areas
    count = len(areas)
    points = np.zeros((count, 5, 3), dtype=np.float64)
    for i, area in enumerate(areas):
        points[i, 0] = area.center
        points[i, 1:] = area.corners
    ground = _ground_heights(mesh, points.reshape(-1, 3)).reshape(count, 5)
    centre_ground = ground[:, 0]
    floating = np.isnan(centre_ground)
    moved: list[int] = []
    new_areas: list[SimArea] = []
    for i, area in enumerate(areas):
        if floating[i]:
            new_areas.append(area)
            continue
        centre_z = float(_snapped(centre_ground[i : i + 1], np.array([area.center[2]]))[0])
        shift = centre_z - area.center[2]
        # A corner with no surface of its own moves with the centre.
        corner_z = np.array([c[2] for c in area.corners]) + shift
        own = ground[i, 1:]
        corner_z = np.where(np.isnan(own), corner_z, _snapped(own, np.array([c[2] for c in area.corners])))
        if shift != 0.0 or any(corner_z[k] != area.corners[k][2] for k in range(4)):
            moved.append(area.id)
        corners = tuple((c[0], c[1], float(z)) for c, z in zip(area.corners, corner_z, strict=True))
        new_areas.append(
            replace(area, center=(area.center[0], area.center[1], centre_z), corners=corners)  # type: ignore[arg-type]
        )
    dropped = {a.id for a, gone in zip(areas, floating, strict=True) if gone}
    edges = tuple(e for e in sim.edges if e.source not in dropped and e.target not in dropped)
    report = GroundReport(tuple(sorted(moved)), tuple(sorted(dropped)))
    return replace(sim, areas=tuple(new_areas), edges=edges), report
