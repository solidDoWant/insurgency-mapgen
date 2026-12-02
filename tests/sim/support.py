"""Helpers for simulator tests on maps built in code."""

from __future__ import annotations

from dataclasses import replace

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.map import SimMap

# A world with nothing in it: no ray is ever blocked.
OPEN_AIR = CollisionMesh([], [])


def with_rays_like_nav(sim: SimMap) -> SimMap:
    """The map with a ray matrix equal to its nav matrix, for tests that only need some sight filter."""
    return replace(sim, ray_visibility=sim.visibility.copy())
