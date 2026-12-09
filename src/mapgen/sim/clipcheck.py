"""Whether bot positions sit inside the geometry or float above it, by the bot's stance.

A position is **clipped** when a surface of the collision mesh crosses the column over its x and y from a
little above the feet (`FEET_SLACK`) to the top of its hull (`hullfield.STANCE_HEIGHTS`), and **floating**
when no surface lies from `FLOAT_REACH` below the feet to `FEET_SLACK` above them. The column is read with
vertical rays on the mesh (trimesh), as the operator's replay check does, with the hull's height in place of
one standing height.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
import trimesh

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.hullfield import STANCE_HEIGHTS

# Units above the feet a surface may be before it counts as inside the hull: a stair edge, a rounded floor.
FEET_SLACK: Final = 8.0
# Units below the feet within which a floor must be.
FLOAT_REACH: Final = 24.0


def clip_check(
    mesh: CollisionMesh, points: npt.ArrayLike, stances: npt.ArrayLike
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """For each feet position (N x 3) and stance (N, an index of `STANCE_HEIGHTS`): clipped, floating."""
    feet = np.asarray(points, np.float64).reshape(-1, 3)
    heights = np.asarray(STANCE_HEIGHTS, np.float64)[np.asarray(stances, np.int64).reshape(-1)]
    clipped = np.zeros(len(feet), np.bool_)
    floating = np.ones(len(feet), np.bool_)
    if len(feet) == 0 or len(mesh.faces) == 0:
        return clipped, floating
    shape = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False, validate=False)
    top = float(mesh.vertices[:, 2].max()) + 10.0
    origins = np.column_stack([feet[:, :2], np.full(len(feet), top)])
    directions = np.tile([0.0, 0.0, -1.0], (len(feet), 1))
    hits, rays, _ = shape.ray.intersects_location(origins, directions, multiple_hits=True)
    z = hits[:, 2] - feet[rays, 2]
    inside = (z > FEET_SLACK) & (z < heights[rays])
    under = (z <= FEET_SLACK) & (z >= -FLOAT_REACH)
    clipped[np.unique(rays[inside])] = True
    floating[np.unique(rays[under])] = False
    return clipped, floating
