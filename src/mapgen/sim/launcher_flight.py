"""The flight of a launcher round, shared by both cores (`xp` is `numpy` or `jax.numpy`).

A fired round leaves the shooter's eye toward the aim point, turned by the shooter's aim error and the
launcher's own spread. Its flight is sampled `SUBSTEPS` times a tick for at most `MAX_FLIGHT_TICKS` ticks:

* a rocket starts at ``rocketstartspeed`` and speeds up at ``rocketacceleration`` to ``rockettopspeed`` along
  its line, with no gravity; a grenade round keeps its start speed along the line and falls at its gravity;
* each sample finds the nav area under the round: the area whose rectangle holds its (x, y), the nearest by
  floor height when several do.

The round stops at the first sample where (i) no nav area is under it, or (ii) the launch area does not see
that area in the map's ray matrix (the same area-to-area sight the bullets use): it has hit a wall, and it
stops at the last sample that was clear, in that sample's area. It also stops where its height drops to the
floor of the area under it: it lands there. A round still flying after `MAX_FLIGHT_TICKS` stops at its last
sample. This is an area-level approximation of the engine's trace against world geometry: the core holds no
wall geometry.

A round that stops before its arming delay (counted from the launch) is a dud: it makes no blast, and a
player within `DIRECT_HIT_RADIUS` of where it stops takes the round's impact damage at its impact speed. These
inside-arming rules are the operator's interim reading of the server library until a live run confirms them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from mapgen.sim.core import TICK
from mapgen.sim.launchers import LauncherTableError, load_table

# Samples of the flight in one tick: a 40 mm round moves 300 units a tick, more than a corridor area is long.
SUBSTEPS: Final = 8
MAX_FLIGHT_TICKS: Final = 64
# A dud hits a player directly when it stops within a player's half width (`mapgen.sim.hullfield`) of the player.
DIRECT_HIT_RADIUS: Final = 16.0
# The height over the player's feet that a direct hit reaches: a standing player.
DIRECT_HIT_HEIGHT: Final = 72.0
STANCES: Final = ("stand", "move", "aimed")
# The launcher spread of the stages until the game's spread is measured: none, so the only error is the
# shooter's own aim. Interim, not a measured value.
INTERIM_LAUNCHER_SPREAD: Final = {"stand": 0.0, "move": 0.0, "aimed": 0.0}


@dataclass(frozen=True)
class RoundValues:
    """The flight values of one launcher round (units, seconds)."""

    start_speed: float
    acceleration: float
    top_speed: float
    gravity: float
    arm_delay: float
    impact_speeds: tuple[float, ...]
    impact_damage: tuple[float, ...]


def round_values(entity: str, rows: Mapping[str, Any] | None = None) -> RoundValues:
    """The values of the round `entity` (``rocket_rpg7``) from the launcher table: the first row by weapon name
    that fires it."""
    table = load_table() if rows is None else rows
    for _, row in sorted(table.items()):
        if row.get("entity") != entity:
            continue
        projectile, arming = row["projectile"], row["arming"]

        def value(section: Mapping[str, Any], key: str, default: float) -> float:
            cell = section.get(key)
            return float(cell["value"]) if isinstance(cell, dict) and "value" in cell else default

        start = value(projectile, "rocketstartspeed", 0.0)
        if start <= 0:
            raise LauncherTableError(f"{entity}: no start speed in the launcher table")
        curve = row["blast"].get("impact_damage_by_speed") or {}
        speeds = sorted((float(k), float(v["value"])) for k, v in curve.items())
        return RoundValues(
            start_speed=start,
            acceleration=value(projectile, "rocketacceleration", 0.0),
            top_speed=max(value(projectile, "rockettopspeed", start), start),
            gravity=value(projectile, "gravity", 0.0),
            arm_delay=value(arming, "delay", 0.0),
            impact_speeds=tuple(s for s, _ in speeds) or (0.0,),
            impact_damage=tuple(d for _, d in speeds) or (0.0,),
        )
    raise LauncherTableError(f"no launcher in the table fires {entity}")


def spread_degrees(spread: Mapping[str, float]) -> tuple[float, float, float]:
    """The launcher spread setting (degrees by stance) as a tuple in `STANCES` order; every stance is needed."""
    missing = [s for s in STANCES if s not in spread]
    if missing or any(not math.isfinite(spread[s]) or spread[s] < 0 for s in STANCES):
        raise ValueError(f"launcher_spread needs degrees of 0 or more for {', '.join(STANCES)}: {dict(spread)}")
    return (float(spread["stand"]), float(spread["move"]), float(spread["aimed"]))


def flight_times(steps: int = MAX_FLIGHT_TICKS * SUBSTEPS) -> Sequence[float]:
    return [TICK * (k + 1) / SUBSTEPS for k in range(steps)]


def turned(xp: Any, direction: Any, yaw: Any, pitch: Any) -> Any:
    """`direction` (a unit vector) turned by `yaw` and `pitch` (radians)."""
    flat = xp.hypot(direction[0], direction[1])
    heading = xp.arctan2(direction[1], direction[0]) + yaw
    rise = xp.arctan2(direction[2], flat) + pitch
    return xp.stack([xp.cos(rise) * xp.cos(heading), xp.cos(rise) * xp.sin(heading), xp.sin(rise)])


def fly(  # noqa: PLR0917
    xp: Any,
    origin: Any,
    direction: Any,
    values: Any,
    launch_area: Any,
    rects: Any,
    heights: Any,
    sight: Any,
    times: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Where one round stops: (the tick of the flight it stops in, from 1; its point; its area index; whether it
    was armed; its speed there). `values` is (start speed, acceleration, top speed, gravity, arm delay)."""
    start, accel, top, gravity, arm = (values[i] for i in range(5))
    to_top = xp.where(accel > 0, (top - start) / xp.where(accel > 0, accel, 1.0), 0.0)
    climbing = times < to_top
    along = xp.where(
        climbing,
        start * times + 0.5 * accel * times**2,
        start * to_top + 0.5 * accel * to_top**2 + top * (times - to_top),
    )
    speed = xp.where(climbing, start + accel * times, top)
    points = origin[None, :] + along[:, None] * direction[None, :]
    points = points - xp.stack([0.0 * times, 0.0 * times, 0.5 * gravity * times**2], axis=-1)
    # The area under each sample: inside its rectangle, the nearest floor by height.
    x, y = points[:, 0:1], points[:, 1:2]
    inside = (x >= rects[None, :, 0]) & (x <= rects[None, :, 2]) & (y >= rects[None, :, 1]) & (y <= rects[None, :, 3])
    width = rects[None, :, 2] - rects[None, :, 0]
    depth = rects[None, :, 3] - rects[None, :, 1]
    u = xp.clip(xp.where(width > 0, (x - rects[None, :, 0]) / xp.where(width > 0, width, 1.0), 0.0), 0.0, 1.0)
    v = xp.clip(xp.where(depth > 0, (y - rects[None, :, 1]) / xp.where(depth > 0, depth, 1.0), 0.0), 0.0, 1.0)
    h = heights[None]
    floor = h[..., 0] * (1 - u) * (1 - v) + h[..., 1] * u * (1 - v) + h[..., 2] * u * v + h[..., 3] * (1 - u) * v
    gap = xp.where(inside, xp.abs(points[:, 2:3] - floor), xp.inf)
    area = xp.argmin(gap, axis=1)
    covered = inside.any(axis=1)
    under = xp.take_along_axis(floor, area[:, None], axis=1)[:, 0]
    seen = sight[launch_area][area] | (area == launch_area)
    wall = ~covered | ~seen
    landed = covered & seen & (points[:, 2] <= under)
    stop = wall | landed
    count = times.shape[0]
    index = xp.where(stop.any(), xp.argmax(stop), count - 1)
    hits_wall = wall[index]
    # A wall stop goes back to the last clear sample (the launch point for the first one).
    back = xp.maximum(index - 1, 0)
    first = index == 0
    point = xp.where(hits_wall, xp.where(first, origin, points[back]), points[index])
    point = xp.where(landed[index] & ~hits_wall, xp.concatenate([points[index, :2], under[index][None]]), point)
    where = xp.where(hits_wall, xp.where(first, launch_area, area[back]), area[index])
    elapsed = times[index]
    falling = gravity * elapsed
    impact = xp.hypot(speed[index], falling)
    tick = (index // SUBSTEPS + 1).astype(xp.int32)
    return tick, point, where, elapsed >= arm, impact


def impact_damage(xp: Any, speed: Any, speeds: Any, damage: Any) -> Any:
    """The direct-hit damage of a dud at `speed` from the round's impact curve (flat past its ends)."""
    return xp.interp(speed, speeds, damage)


__all__ = [
    "DIRECT_HIT_HEIGHT",
    "DIRECT_HIT_RADIUS",
    "INTERIM_LAUNCHER_SPREAD",
    "MAX_FLIGHT_TICKS",
    "STANCES",
    "SUBSTEPS",
    "RoundValues",
    "flight_times",
    "fly",
    "impact_damage",
    "round_values",
    "spread_degrees",
    "turned",
]
