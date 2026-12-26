"""The flight of a launcher round, for NumPy and JAX callers (`xp` is `numpy` or `jax.numpy`).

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

The flight, arming, dud and sight values come from the launcher table (`mapgen.sim.launchers`), where each
measured value carries its source: the engine's gravity, drag, arming time and the time a rocket takes to appear
differ from the theater keys.

A rocket wobbles (`wobble_turns`, static read of `CBaseRocketMissile::AccelerateThink`): at the launch and then every
``rocketwobblefrequency`` seconds its nose turns by an even draw of up to ``rocketwobble`` degrees each way, in yaw and
in pitch. The turns add up. Each game tick adds the acceleration along the nose, so the flight follows the nose.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.joined import rows_of
from mapgen.sim.launchers import LauncherTableError, load_table

# Samples of the flight in one tick: a 40 mm round moves 300 units a tick, more than a corridor area is long.
SUBSTEPS: Final = 8
MAX_FLIGHT_TICKS: Final = 64
# In a field of walls each sample step is read at this many places: at 5000 units a second they are a cell apart.
STEP_PARTS: Final = 8
# The stances of the `launcher_spread` setting. ``aimed`` is reserved: nothing uses it yet.
STANCES: Final = ("stand", "move", "aimed")
# The side of a cell of the area grid, units.
GRID_CELL: Final = 256.0
# The launcher spread of the stages: the launch angle was measured as 0 degrees for every launcher, standing and
# strafing (operator measurement of the launchers, 30 shots each), and a round does not take the shooter's sideways
# speed. The first motion of a rocket is as wide aimed as from the hip, and its wobble gives all of it.
INTERIM_LAUNCHER_SPREAD: Final = {"stand": 0.0, "move": 0.0, "aimed": 0.0}


def _number(cells: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    cell = cells.get(key)
    return float(cell["value"]) if isinstance(cell, dict) and "value" in cell else default


def acts_as(row: Mapping[str, Any]) -> str:
    """The kind of explosive whose effect the round of the launcher `row` has where it goes off: "fire" for one that
    leaves a burning area, "smoke" for one that makes a cloud, "launcher" for one that only blows up."""
    if _number(row["blast"], "areadamageamount") > 0.0:
        return "fire"
    if row["entity_class"] == "grenade_smoke":
        return "smoke"
    if _number(row["blast"], "detonatedamage") <= 0.0 or _number(row["blast"], "detonatedamageradius") <= 0.0:
        raise LauncherTableError(f"{row['weapon']}: not modelled: a round that neither blows up nor burns nor smokes")
    return "launcher"


def deafens(row: Mapping[str, Any]) -> bool:
    """Whether the blast of the round deafens: the theater turns it off for some rounds that burn."""
    return _number(row["blast"], "deafen", 1.0) != 0.0


def kit_launchers(rows: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """The launchers of the launcher table that a kit can bring, in name order. Each round flies, wobbles and goes off
    with the values of its own row. A row with a value that no rule plays, or without a measured one, is an error."""
    table = load_table() if rows is None else rows
    names = tuple(sorted(table))
    for name in names:
        row = table[name]
        lacks = [k for k in ("switch_time", "switch_out_time", "reload_time") if k not in row["timing"]]
        lacks += [k for k in ("impact_seen", "rocketstartspeed", "gravity") if k not in row["projectile"]]
        lacks += [k for k in ("shot_db", "impact_db") if k not in row["sound"]]
        if lacks:
            raise LauncherTableError(f"{name}: no {', '.join(lacks)}; add it to launcher_measurements.json")
        acts_as(row)
        if _number(row["rounds"], "clip_rounds", 1.0) != 1.0:
            raise LauncherTableError(f"{name}: not modelled: more than one round in a clip")
        if _number(row["projectile"], "fusetime") > 0.0:
            raise LauncherTableError(f"{name}: not modelled: a round with a fuse")
        if row["entity_class"] != "rocket" and _number(row["projectile"], "impactdetonation") == 0.0:
            raise LauncherTableError(f"{name}: not modelled: a round that does not go off where it hits")
    return names


def under_gun(row: Mapping[str, Any]) -> bool:
    """Whether the launcher `row` is under a gun: it comes out only with that gun in the hands."""
    return bool(row["carry"]["kind"] == "underbarrel")


def under_launchers() -> dict[tuple[str, str], int]:
    """For each upgrade that puts a launcher under a gun, with each gun that it fits: the row of `KIT_LAUNCHERS`."""
    rows = [(i, load_table()[name]["carry"]) for i, name in enumerate(KIT_LAUNCHERS)]
    return {(gun, c["upgrade"]): i for i, c in rows if c["kind"] == "underbarrel" for gun in c["hosts"]}


def launcher_in_use(core: Mapping[str, Any], agents: Any, count: Any) -> tuple[Any, Any]:
    """The row of `KIT_LAUNCHERS` that `agents` use next with `count` rounds left, and whether it is under a gun. A
    player with a launcher of its own (``kit_launcher``) and one under a gun (``kit_under``: its row or -1, its rounds
    and the place of its gun in ``kit_guns``) uses up the rounds of the first one first."""
    import jax.numpy as jnp  # noqa: PLC0415

    under = core["kit_under"][agents]
    is_under = (under[..., 0] >= 0) & (count <= under[..., 1])
    return jnp.where(is_under, under[..., 0], core["kit_launcher"][agents]), is_under


def rounds_held(row: Mapping[str, Any], extra: int = 0) -> int:
    """How many rounds a player starts with for the launcher `row`: the loaded one, and the clips that the weapon and
    the worn vest (`extra`) give, up to the ``carry`` of the ammunition (static read of
    `CPlayerWeaponPurchase::GiveWeapon` and `CINSWeaponMagazines::AddMags`)."""
    rounds = row["rounds"]
    given = int(_number(rounds, "clips_at_spawn")) + extra
    return 1 + min(given, int(_number(rounds, "clips_carried")))


# In the order of ``kit_launcher`` in the core state.
KIT_LAUNCHERS: Final = kit_launchers()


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
    impact_seen_seconds: float
    dud_seen_seconds: float
    wobble: float = 0.0
    wobble_interval: float = 0.0


def row_of(entity: str) -> str:
    """The weapon whose row of the launcher table gives the round `entity` its values (`round_values`)."""
    for name, row in sorted(load_table().items()):
        if row.get("entity") == entity:
            return name
    raise LauncherTableError(f"no launcher of the table fires {entity}")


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
        # A round arms after a delay counted from the launch (the measured `arm_after_launch`, else the theater's
        # delay), or on touch (a rocket); a row with neither does not say when it arms.
        if "arm_after_launch" in arming:
            arm_delay = value(arming, "arm_after_launch", None)
        elif "delay" in arming:
            arm_delay = value(arming, "delay", None)
        elif arming.get("on_touch") is True or (
            isinstance(arming.get("on_touch"), dict) and arming["on_touch"].get("value") is True
        ):
            arm_delay = 0.0
        else:
            raise LauncherTableError(f"{entity}: the launcher table gives no arming delay and no on_touch")
        sight = projectile.get("impact_seen")
        if not isinstance(sight, dict) or "clear_seconds" not in sight:
            raise LauncherTableError(f"{entity}: no impact_seen in the launcher table")
        # The rocket's acceleration is per game tick in the theater; the table holds the per second value.
        accel_key = (
            "rocketacceleration_per_second" if "rocketacceleration_per_second" in projectile else "rocketacceleration"
        )
        return RoundValues(
            start_speed=start,
            acceleration=value(projectile, accel_key, 0.0),
            top_speed=max(value(projectile, "rockettopspeed", start), start),
            gravity=value(projectile, "gravity", None),
            arm_delay=arm_delay,
            drag=value(projectile, "drag", 0.0),
            appear_delay=value(projectile, "appear_delay", 0.0),
            impact_seen_seconds=float(sight["clear_seconds"]),
            dud_seen_seconds=value(arming, "dud_seen_seconds", 0.0),
            wobble=value(projectile, "rocketwobble", 0.0),
            wobble_interval=value(projectile, "rocketwobblefrequency", 0.0),
        )
    raise LauncherTableError(f"no launcher in the table fires {entity}")


def kit_rounds() -> tuple[RoundValues, ...]:
    """The round of each of `KIT_LAUNCHERS`."""
    table = load_table()
    rows = [table[name] for name in KIT_LAUNCHERS]
    rounds = tuple(round_values(row["entity"]) for row in rows)
    check_wobble(rounds)
    return rounds


def check_wobble(rounds: Sequence[RoundValues]) -> None:
    """Refuse rockets that turn at different times: one row of draws serves every round of a hook. A round that does not
    wobble fits any of them."""
    if len({r.wobble_interval for r in rounds if r.wobble > 0}) > 1:
        raise LauncherTableError("the rockets of one hook wobble at one interval, and the table differs")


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


def wobble_count(interval: float) -> int:
    """How many turns of a rocket that wobbles every `interval` seconds the longest flight holds."""
    return math.ceil(MAX_FLIGHT_TICKS * TICK / interval) if interval > 0 else 0


def wobble_turns(  # noqa: PLR0917
    xp: Any, times: Any, values: Any, wobble: Any, interval: float, draws: Any
) -> Any:
    """N x 2: how far (radians, yaw and pitch) the flight of a rocket has turned off its first line at each of the N
    `times` after the trigger. `values` are those of `fly`, and `draws` (`wobble_count` x 2) are even draws in -1..1.

    The rocket has its start speed along the first line, and the acceleration then adds speed along the nose. So the
    first turn has the share of the speed that was added since the launch. At the top speed the engine cuts the sum
    back to it each tick, so what is left of an older line fades with the time constant top speed / acceleration."""
    start, accel, top, appear = values[0], values[1], values[2], values[6]
    flown = xp.maximum(times - appear, 0.0)
    # A round without a motor has no wobble: any acceleration keeps its turns at 0.
    accel = xp.where(accel > 0, accel, 1.0)
    fade = top / accel
    to_top = (top - start) / accel
    left = start / (start + accel * xp.minimum(flown, to_top)) * xp.exp(-xp.maximum(flown - to_top, 0.0) / fade)
    since = flown[:, None] - interval * xp.arange(1, draws.shape[0])[None, :]
    later = 1.0 - xp.exp(-xp.maximum(since, 0.0) / fade)
    shares = xp.concatenate([(1.0 - left)[:, None], later], axis=1)
    return xp.radians(wobble) * (shares @ draws)


def area_under(xp: Any, points: Any, rects: Any, heights: Any, grid: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
    """The nav area under each of `points` (N x 3): inside its rectangle, the nearest floor by height, among the areas
    of the point's grid cell. Returns each point's area index, whether any area is under it, and that floor's height."""
    corner, size, cells = grid
    gx0, gy0, nx, ny = corner[0], corner[1], size[0], size[1]
    x, y = points[:, 0:1], points[:, 1:2]
    ix, iy = xp.floor((x[:, 0] - gx0) / GRID_CELL), xp.floor((y[:, 0] - gy0) / GRID_CELL)
    on_grid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    cell = xp.clip(ix, 0, nx - 1).astype(xp.int32) * ny + xp.clip(iy, 0, ny - 1).astype(xp.int32)
    candidates = rows_of(cells, cell, -1)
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


def open_share(solid: tuple[Any, ...], starts: Any, ends: Any, passed: Callable[[Any], Any] | None = None) -> Any:
    """How much of each step from `starts` to `ends` (N x 3) comes before its first solid place (1: all of it).
    `passed` says which places (..., 3) are open whatever the field holds there."""
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.sim.sightfield import solid_at  # noqa: PLC0415

    parts = (jnp.arange(STEP_PARTS, dtype=jnp.float32) + 1.0) / STEP_PARTS
    places = starts[:, None] + (ends - starts)[:, None] * parts[None, :, None]
    held = solid_at(solid, places)
    if passed is not None:
        held &= ~passed(places)
    clear = jnp.cumprod(~held, axis=1).sum(axis=1)
    return clear / STEP_PARTS


def travelled(xp: Any, values: Any, times: Any) -> tuple[Any, Any]:
    """How far a round with the `values` of `fly` has flown along its line at `times` (seconds since it appeared), and
    its speed there."""
    start, accel, top, drag = values[0], values[1], values[2], values[5]
    to_top = xp.where(accel > 0, (top - start) / xp.where(accel > 0, accel, 1.0), 0.0)
    climbing = times < to_top
    along = xp.where(
        climbing,
        start * times + 0.5 * accel * times**2,
        start * to_top + 0.5 * accel * to_top**2 + top * (times - to_top),
    )
    along = along - 0.5 * drag * times**2
    return along, xp.where(climbing, start + accel * times, top) - drag * times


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
    turns: Any = None,
    solid: tuple[Any, ...] | None = None,
    passed: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Where one round stops: (the tick of the flight it stops in, from 1; its point; its area index; whether it
    was armed; its speed there). `values` is (start speed, acceleration, top speed, gravity, arm delay, drag,
    appear delay); `grid` is `area_grid` of `rects`, as arrays of `xp`. A round is at the eye until it appears.
    `turns` (`wobble_turns`) is how far a rocket has turned off `direction` at each time.

    With the field `solid` (`sightfield.solid_grid_of`, JAX only) the round stops at the first solid place on its way:
    a wall, a pane, a fence. `passed` says which places are open all the same, because what stood there broke.
    Without a field it stops where no nav area is under it, or one that the launch area does not see."""
    gravity, arm, appear = values[3], values[4], values[6]
    times = xp.maximum(times - appear, 0.0)
    along, speed = travelled(xp, values, times)
    points = origin[None, :] + along[:, None] * direction[None, :]
    points = points - xp.stack([0.0 * times, 0.0 * times, 0.5 * gravity * times**2], axis=-1)
    if turns is not None:
        lines = turned(xp, direction, turns[:, 0], turns[:, 1]).T
        steps = along - xp.concatenate([0.0 * along[:1], along[:-1]])
        points = points + xp.cumsum(steps[:, None] * (lines - direction[None, :]), axis=0)
    area, covered, under = area_under(xp, points, rects, heights, grid)
    seen = sight[launch_area, area] | (area == launch_area)
    wall = ~covered | ~seen
    share = None
    if solid is not None:
        starts = xp.concatenate([origin[None], points[:-1]])
        share = open_share(solid, starts, points, passed)
        wall, seen = share < 1.0, True
    landed = covered & seen & (points[:, 2] <= under)
    stop = wall | landed
    count = times.shape[0]
    index = xp.where(stop.any(), xp.argmax(stop), count - 1)
    hits_wall = wall[index]
    # A wall stop goes back to the last clear sample (the launch point for the first one).
    back = xp.maximum(index - 1, 0)
    first = index == 0
    last = xp.where(first, origin, points[back])
    if share is not None:
        last = last + (points[index] - last) * share[index]
        hits_wall = hits_wall & ~landed[index]
        # The area of the stop is the last one that the round flew over.
        over = covered & (xp.arange(count) <= back)
        first = ~over.any()
        back = count - 1 - xp.argmax(over[::-1])
    point = xp.where(hits_wall, last, points[index])
    point = xp.where(landed[index] & ~hits_wall, xp.concatenate([points[index, :2], under[index][None]]), point)
    where = xp.where(hits_wall, xp.where(first, launch_area, area[back]), area[index])
    elapsed = times[index]
    # The velocity there: the speed along the line, less the fall since launch.
    velocity = speed[index] * (direction if turns is None else lines[index]) - xp.stack(
        [0.0 * elapsed, 0.0 * elapsed, gravity * elapsed]
    )
    impact = xp.linalg.norm(velocity)
    tick = (index // SUBSTEPS + 1).astype(xp.int32)
    return tick, point, where, elapsed >= arm, impact


__all__ = [
    "GRID_CELL",
    "INTERIM_LAUNCHER_SPREAD",
    "KIT_LAUNCHERS",
    "MAX_FLIGHT_TICKS",
    "STANCES",
    "SUBSTEPS",
    "RoundValues",
    "acts_as",
    "area_grid",
    "area_under",
    "check_wobble",
    "deafens",
    "flight_times",
    "fly",
    "kit_launchers",
    "kit_rounds",
    "launcher_in_use",
    "open_share",
    "round_values",
    "rounds_held",
    "row_of",
    "spread_degrees",
    "travelled",
    "turned",
    "under_gun",
    "under_launchers",
    "wobble_count",
    "wobble_turns",
]
