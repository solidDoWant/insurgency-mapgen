"""The flight of a launcher round, shared by both cores (`xp` is `numpy` or `jax.numpy`).

A fired round leaves the shooter's eye toward the aim point, turned by the shooter's aim error and the
launcher's own spread. Its flight is sampled `SUBSTEPS` times a tick for at most `MAX_FLIGHT_TICKS` ticks:

* a rocket starts at ``rocketstartspeed`` and speeds up at ``rocketacceleration`` to ``rockettopspeed`` along
  its line, with no gravity; a grenade round keeps its start speed along the line and falls at its gravity;
* each sample finds the nav area under the round: the area whose rectangle holds its (x, y), the nearest by
  floor height when several do. A coarse grid (`area_grid`, cells of `GRID_CELL` units) lists the areas whose
  rectangle meets each cell, so a sample checks only those areas, not every area of the map.

The round stops at the first sample where (i) no nav area is under it, or (ii) the launch area does not see
that area in the map's ray matrix (the same area-to-area sight the bullets use): it has hit a wall, and it
stops at the last sample that was clear, in that sample's area. It also stops where its height drops to the
floor of the area under it: it lands there. A round still flying after `MAX_FLIGHT_TICKS` stops at its last
sample. This is an area-level approximation of the engine's trace against world geometry: the core holds no
wall geometry.

A round that stops before its arming delay (counted from the launch) is a dud: it makes no blast and, as
measured in the game, it does no damage to a player it hits.

The flight values in `MEASURED_FLIGHT` are the operator's measurements in the game, not the theater's: the
engine's gravity, drag, arming time and the time a rocket takes to appear differ from the theater keys.

Not modelled: the rocket's wobble (up to about 1.3 degrees at 2000 units), so a rocket flies straight.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from mapgen.sim.core import TICK
from mapgen.sim.launchers import LauncherTableError, load_table

# Samples of the flight in one tick: a 40 mm round moves 300 units a tick, more than a corridor area is long.
SUBSTEPS: Final = 8
MAX_FLIGHT_TICKS: Final = 64
# The stances of the `launcher_spread` setting. ``aimed`` is reserved: nothing uses it yet.
STANCES: Final = ("stand", "move", "aimed")
# The side of a cell of the area grid, units.
GRID_CELL: Final = 256.0
# The launcher spread of the stages: the launch angle was measured as 0 degrees for every launcher, standing and
# strafing (operator measurement of the launchers, 30 shots each), and a round does not take the shooter's sideways
# speed. The aimed (iron-sight) spread is not measured yet; it keeps 0.
INTERIM_LAUNCHER_SPREAD: Final = {"stand": 0.0, "move": 0.0, "aimed": 0.0}


# The engine arms a round this long after the theater's `ArmDelay`: 3 game ticks at 64 a second, measured as
# 0.04-0.05 s for the 40 mm rounds (HE 0.16-0.17 s in all, smoke 0.09-0.11 s). The exact HE arm time between
# ticks is not measured yet: the sum of the theater delay and this is kept.
ARM_EXTRA_SECONDS: Final = 3 / 64
# Game ticks per second: a rocket's ``RocketAcceleration`` is added once a game tick.
GAME_TICK_RATE: Final = 64
# The theater's `ArmDelay` of the 40 mm smoke round (0.06 s), which the launcher table lacks for it.
SMOKE_THEATER_DELAY: Final = {"grenade_m203_smoke": 0.06, "grenade_m79_smoke": 0.06, "grenade_gp25_smoke": 0.06}
# Measured by the operator in the game (launcher runs on the 11 launchers), by entity:
# (gravity u/s^2, horizontal drag u/s^2, seconds from the trigger until the round appears).
# 40 mm rounds: gravity 675 and drag 92 (3000 -> 2949 u/s in 0.42 s); the napalm round 680, no drag; the rifle
# grenade 800, no drag; rockets none, and a rocket appears 0.31 s (RPG-7) or 0.34 s (AT4) after the trigger.
MEASURED_FLIGHT: Final = {
    "grenade_m203_he": (675.0, 92.0, 0.0),
    "grenade_m203_smoke": (675.0, 92.0, 0.0),
    "grenade_m203_incid": (675.0, 92.0, 0.0),
    "grenade_gp25_he": (675.0, 92.0, 0.0),
    "grenade_gp25_smoke": (675.0, 92.0, 0.0),
    "grenade_m79": (675.0, 92.0, 0.0),
    "grenade_m79_smoke": (675.0, 92.0, 0.0),
    "grenade_m79_napalm": (680.0, 0.0, 0.0),
    "grenade_rifle_enfield": (800.0, 0.0, 0.0),
    "rocket_rpg7": (0.0, 0.0, 0.31),
    "rocket_at4": (0.0, 0.0, 0.34),
}


@dataclass(frozen=True)
class RoundValues:
    """The flight values of one launcher round (units, seconds)."""

    start_speed: float
    acceleration: float
    top_speed: float
    gravity: float
    arm_delay: float
    drag: float
    appear_delay: float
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

        def value(section: Mapping[str, Any], key: str, default: float | None) -> float:
            cell = section.get(key)
            if isinstance(cell, dict) and "value" in cell:
                return float(cell["value"])
            if default is None:
                raise LauncherTableError(f"{entity}: no {key} in the launcher table")
            return default

        start = value(projectile, "rocketstartspeed", None)
        if start <= 0:
            raise LauncherTableError(f"{entity}: no start speed in the launcher table")
        # A round arms after a delay, or on touch (a rocket); a row with neither does not say when it arms.
        if "delay" in arming:
            arm_delay = value(arming, "delay", None)
        elif arming.get("on_touch") is True or (
            isinstance(arming.get("on_touch"), dict) and arming["on_touch"].get("value") is True
        ):
            arm_delay = 0.0
        else:
            raise LauncherTableError(f"{entity}: the launcher table gives no arming delay and no on_touch")
        gravity = value(projectile, "gravity", None)
        acceleration = value(projectile, "rocketacceleration", 0.0)
        drag = appear = 0.0
        if entity in MEASURED_FLIGHT:
            gravity, drag, appear = MEASURED_FLIGHT[entity]
        if acceleration > 0:
            # The theater's 400 is per game tick, not per second.
            acceleration *= GAME_TICK_RATE
        arm_delay = SMOKE_THEATER_DELAY.get(entity, arm_delay)
        if arm_delay > 0:
            arm_delay += ARM_EXTRA_SECONDS
        curve = row["blast"].get("impact_damage_by_speed") or {}
        speeds = sorted((float(k), float(v["value"])) for k, v in curve.items())
        if arm_delay > 0 and not speeds:
            raise LauncherTableError(f"{entity}: a round with an arming delay needs its impact damage curve")
        return RoundValues(
            start_speed=start,
            acceleration=acceleration,
            top_speed=max(value(projectile, "rockettopspeed", start), start),
            gravity=gravity,
            arm_delay=arm_delay,
            drag=drag,
            appear_delay=appear,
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


def area_grid(rects: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, np.dtype[np.int32]]]:
    """The area grid of the area rectangles (N x 4: min x, min y, max x, max y): its corner (x, y), its size in
    cells (x, y) and, for each cell (x major), the areas whose rectangle meets it, padded with -1. All three are
    arrays, so the JAX core takes them as loop inputs, not as constants of one map."""
    boxes = np.asarray(rects, dtype=np.float64)
    if len(boxes) == 0:
        return np.zeros(2), np.ones(2, dtype=np.int32), np.full((1, 1), -1, dtype=np.int32)
    low = boxes[:, :2].min(axis=0)
    size = np.maximum(np.ceil((boxes[:, 2:].max(axis=0) - low) / GRID_CELL).astype(int), 1)
    first = np.clip(np.floor((boxes[:, :2] - low) / GRID_CELL).astype(int), 0, size - 1)
    last = np.clip(np.floor((boxes[:, 2:] - low) / GRID_CELL).astype(int), 0, size - 1)
    members: list[list[int]] = [[] for _ in range(int(size[0] * size[1]))]
    for area in range(len(boxes)):
        for gx in range(first[area, 0], last[area, 0] + 1):
            for gy in range(first[area, 1], last[area, 1] + 1):
                members[gx * int(size[1]) + gy].append(area)
    width = max([1, *(len(m) for m in members)])
    cells = np.full((len(members), width), -1, dtype=np.int32)
    for c, m in enumerate(members):
        cells[c, : len(m)] = m
    return low, size.astype(np.int32), cells


def flight_times(steps: int = MAX_FLIGHT_TICKS * SUBSTEPS) -> Sequence[float]:
    return [TICK * (k + 1) / SUBSTEPS for k in range(steps)]


def turned(xp: Any, direction: Any, yaw: Any, pitch: Any) -> Any:
    """`direction` (a unit vector) turned by `yaw` and `pitch` (radians)."""
    flat = xp.hypot(direction[0], direction[1])
    heading = xp.arctan2(direction[1], direction[0]) + yaw
    rise = xp.arctan2(direction[2], flat) + pitch
    return xp.stack([xp.cos(rise) * xp.cos(heading), xp.cos(rise) * xp.sin(heading), xp.sin(rise)])


def area_under(xp: Any, points: Any, rects: Any, heights: Any, grid: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
    """The nav area under each of `points` (N x 3): inside its rectangle, the nearest floor by height, among the areas
    of the point's grid cell. Returns each point's area index, whether any area is under it, and that floor's height."""
    corner, size, cells = grid
    gx0, gy0, nx, ny = corner[0], corner[1], size[0], size[1]
    x, y = points[:, 0:1], points[:, 1:2]
    ix, iy = xp.floor((x[:, 0] - gx0) / GRID_CELL), xp.floor((y[:, 0] - gy0) / GRID_CELL)
    on_grid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    cell = xp.clip(ix, 0, nx - 1).astype(xp.int32) * ny + xp.clip(iy, 0, ny - 1).astype(xp.int32)
    candidates = cells[cell]
    known = (candidates >= 0) & on_grid[:, None]
    picked = xp.maximum(candidates, 0)
    r, h = rects[picked], heights[picked]
    inside = known & (x >= r[..., 0]) & (x <= r[..., 2]) & (y >= r[..., 1]) & (y <= r[..., 3])
    width = r[..., 2] - r[..., 0]
    depth = r[..., 3] - r[..., 1]
    u = xp.clip(xp.where(width > 0, (x - r[..., 0]) / xp.where(width > 0, width, 1.0), 0.0), 0.0, 1.0)
    v = xp.clip(xp.where(depth > 0, (y - r[..., 1]) / xp.where(depth > 0, depth, 1.0), 0.0), 0.0, 1.0)
    floor = h[..., 0] * (1 - u) * (1 - v) + h[..., 1] * u * (1 - v) + h[..., 2] * u * v + h[..., 3] * (1 - u) * v
    gap = xp.where(inside, xp.abs(points[:, 2:3] - floor), xp.inf)
    nearest = xp.argmin(gap, axis=1)
    area = xp.take_along_axis(picked, nearest[:, None], axis=1)[:, 0]
    covered = inside.any(axis=1)
    under = xp.take_along_axis(floor, nearest[:, None], axis=1)[:, 0]
    return area, covered, under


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
    grid: tuple[Any, Any, Any],
) -> tuple[Any, Any, Any, Any, Any]:
    """Where one round stops: (the tick of the flight it stops in, from 1; its point; its area index; whether it
    was armed; its speed there). `values` is (start speed, acceleration, top speed, gravity, arm delay, drag,
    appear delay); `grid` is `area_grid` of `rects`, as arrays of `xp`. A round is at the eye until it appears."""
    start, accel, top, gravity, arm, drag, appear = (values[i] for i in range(7))
    times = xp.maximum(times - appear, 0.0)
    to_top = xp.where(accel > 0, (top - start) / xp.where(accel > 0, accel, 1.0), 0.0)
    climbing = times < to_top
    along = xp.where(
        climbing,
        start * times + 0.5 * accel * times**2,
        start * to_top + 0.5 * accel * to_top**2 + top * (times - to_top),
    )
    along = along - 0.5 * drag * times**2
    speed = xp.where(climbing, start + accel * times, top) - drag * times
    points = origin[None, :] + along[:, None] * direction[None, :]
    points = points - xp.stack([0.0 * times, 0.0 * times, 0.5 * gravity * times**2], axis=-1)
    area, covered, under = area_under(xp, points, rects, heights, grid)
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
    # The velocity there: the speed along the line, less the fall since launch.
    velocity = speed[index] * direction - xp.stack([0.0 * elapsed, 0.0 * elapsed, gravity * elapsed])
    impact = xp.linalg.norm(velocity)
    tick = (index // SUBSTEPS + 1).astype(xp.int32)
    return tick, point, where, elapsed >= arm, impact


__all__ = [
    "GRID_CELL",
    "INTERIM_LAUNCHER_SPREAD",
    "MAX_FLIGHT_TICKS",
    "STANCES",
    "SUBSTEPS",
    "RoundValues",
    "area_grid",
    "area_under",
    "flight_times",
    "fly",
    "round_values",
    "spread_degrees",
    "turned",
]
