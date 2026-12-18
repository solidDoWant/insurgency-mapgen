"""The view angles from one point to another."""

from __future__ import annotations

import math

from mapgen.sim.policy import Vec3


def look_at(origin: Vec3, target: Vec3) -> tuple[float, float]:
    """The yaw and pitch, in degrees, from `origin` to `target`."""
    dx, dy, dz = (t - o for t, o in zip(target, origin, strict=True))
    return math.degrees(math.atan2(dy, dx)), math.degrees(math.atan2(dz, math.hypot(dx, dy)))
