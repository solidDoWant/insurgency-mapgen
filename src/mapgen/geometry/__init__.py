"""World geometry built from a compiled map: the collision mesh and ray casts."""

from mapgen.geometry.collision import (
    BrushPlanes,
    CollisionMesh,
    brush_planes,
    collision_brushes,
    load_collision_mesh,
    mesh_from_brushes,
    place_prop,
    static_prop_pieces,
)
from mapgen.geometry.displacement import Displacement, DisplacementError, displaced_grid, read_displacements
from mapgen.geometry.phy import ConvexPiece, PhyError, read_phy, read_phy_file

__all__ = [
    "BrushPlanes",
    "CollisionMesh",
    "ConvexPiece",
    "Displacement",
    "DisplacementError",
    "PhyError",
    "brush_planes",
    "collision_brushes",
    "displaced_grid",
    "load_collision_mesh",
    "mesh_from_brushes",
    "place_prop",
    "read_displacements",
    "read_phy",
    "read_phy_file",
    "static_prop_pieces",
]
