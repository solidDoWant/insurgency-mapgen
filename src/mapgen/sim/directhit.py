"""A thrown grenade that touches a player: it hurts an enemy, and it flies off the body or goes off there.

A static read of `CBaseGrenade::VPhysicsUpdate` (frags, smokes, flashes, charges and the fire grenade with a fuse).
The engine check agrees (one map, an m67 and an m18 at some 1,000 units a second):

- **Enemy.** It takes the theater's `ImpactDamage` at the grenade's speed (`taken`): 20 at 1,000 units a second. The
  grenade keeps `ENEMY_KEEPS` of what it keeps off a teammate: 0.06 (measured 0.04 to 0.10).
- **Teammate.** It takes nothing. The grenade is mirrored at the body and keeps its `Elasticity`, 0.4 (measured 0.34 to
  0.43).
- **Contact fuse.** It goes off there, at either (measured: 7 of 7 at each).

A molotov does none of this: it flies through players and breaks on the ground behind them.

The game mirrors the grenade at the face of the part of the body that it meets. The simulator has no such faces. It
takes the body as round and the place that is hit as any of those the grenade can meet, and a round body throws what
hits it evenly in every direction (`any_way`). The 12 contacts measured fit that: they went forward, back and to both
sides.

The simulator knows a throw by its start, its end and its time in the air. `contact` flies one tick of the arc between
them and finds the first player whose box it enters. `fly_on` flies the grenade from there until it lies or goes off."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim.bullet_hits import interp
from mapgen.sim.grenadebounce import CONTACT_FRICTION, FLOORS, SLIDE
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.launcher_flight import area_under, open_share

# What a grenade keeps off an enemy, of what it keeps off a teammate: two factors of the game, 0.3 and 0.5.
ENEMY_KEEPS: Final = 0.3 * 0.5
# The straight pieces that the arc of one tick is cut into.
PIECES: Final = 3
# The points of the flight off a body, and the seconds between two of them.
POINTS: Final = 100
STEP: Final = 0.025
# How high over the floor the way of a sliding grenade is read, and in how many parts.
_LOW: Final = 8.0
_PARTS: Final = 8


def taken(curve: Any, speed: Any) -> Any:
    """The health that a touch at `speed` takes, by the `curve` (P x 2: speeds and healths) of `ImpactDamage`."""
    return interp(speed, curve[:, 0], curve[:, 1])


def any_way(key: Any) -> Any:
    """A direction (a unit vector), every one as likely: where a round body throws what hits it anywhere."""
    way = jax.random.normal(key, (3,))
    return way / jnp.maximum(jnp.linalg.norm(way), 1e-6)


def contact(  # noqa: PLR0917 - the pieces of a throw
    start: Any, end: Any, air: Any, gravity: float, since: Any, until: Any, feet: Any, heights: Any, there: Any
) -> tuple[Any, Any, Any]:
    """The first of the players of `there` (A, bool; `feet` A x 3 and `heights` A) that a grenade touches from `since`
    to `until` seconds after it left `start`, on its way to `end` in `air` seconds: A, bool, at most one true. Then
    its speed there and the place. It touches nobody whose hull overlaps the thrower's: teammates walk through each
    other, and such a grenade would never leave the thrower. For the same reason it does not touch the body again that
    it flew off."""
    there = there & (jnp.abs(feet[:, :2] - start[:2]).max(axis=-1) >= 2 * HULL_HALF_WIDTH)
    air = jnp.maximum(air, 1e-3)
    down = jnp.asarray([0.0, 0.0, gravity], jnp.float32)
    leaves = (end - start) / air + 0.5 * down * air
    times = (since + jnp.maximum(until - since, 0.0) * jnp.linspace(0.0, 1.0, PIECES + 1))[:, None]
    points = start + leaves * times - 0.5 * down * times**2
    first, step = points[:-1, None], (points[1:] - points[:-1])[:, None]  # P x 1 x 3
    half = jnp.asarray([HULL_HALF_WIDTH, HULL_HALF_WIDTH, 0.0], jnp.float32)
    low, high = feet - half, feet + half + heights[:, None] * jnp.asarray([0.0, 0.0, 1.0], jnp.float32)
    # The slab test: the share of each piece at which it enters and leaves each box.
    step = jnp.where(jnp.abs(step) < 1e-6, 1e-6, step)
    a, b = (low - first) / step, (high - first) / step
    enters, exits = jnp.minimum(a, b).max(axis=-1), jnp.maximum(a, b).min(axis=-1)
    hit = there & (enters <= exits) & (exits >= 0.0) & (enters <= 1.0)
    when = jnp.where(hit, jnp.arange(PIECES)[:, None] + jnp.maximum(enters, 0.0), jnp.inf).min(axis=0)
    who = (when == when.min()) & jnp.isfinite(when)
    who = who & (jnp.cumsum(who) == 1)
    seconds = since + jnp.where(who.any(), when.min(), 0.0) / PIECES * (until - since)
    place = start + leaves * seconds - 0.5 * down * seconds**2
    return who, jnp.linalg.norm(leaves - down * seconds), place


def fly_on(  # noqa: PLR0917
    start: Any,
    leaves: Any,
    gravity: Any,
    left: Any,
    shape: Any,
    area: Any,
    floor: tuple[Any, Any, tuple[Any, Any, Any]],
    sight: Any,
    solid: tuple[Any, ...] | None = None,
    passed: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any, Any]:
    """Where a grenade that leaves `start` (over `area`) with the velocity `leaves` is `left` seconds later, the area
    there, and its seconds until it lies on a floor (`left` when it does not get there).

    It flies until the first solid place of the field `solid` (but for those that are open by `passed`) or the floor
    (`floor`: the areas' rectangles, their corner heights and their grid). At a wall it falls to the foot. On the floor
    it slides as `mapgen.sim.grenadebounce` says for its `shape` on concrete: the areas have no material. Without a
    field it stops where no area is under it, or one that the start does not see (`sight`)."""
    rects, heights, grid = floor
    down = jnp.asarray([0.0, 0.0, 1.0], jnp.float32)

    def ground(points: Any) -> tuple[Any, Any, Any]:
        return area_under(jnp, points, rects, heights, grid)

    def share_of(starts: Any, ends: Any, there: Any, covered: Any) -> Any:
        """How much of each way is open."""
        if solid is not None:
            return open_share(solid, starts, ends, passed)
        return (covered & (sight[area, there] | (there == area))).astype(jnp.float32)

    times = jnp.minimum(STEP * jnp.arange(1, POINTS + 1), left)
    points = start + leaves * times[:, None] - 0.5 * gravity * down * times[:, None] ** 2
    starts = jnp.concatenate([start[None], points[:-1]])
    there, covered, under = ground(points)
    share = share_of(starts, points, there, covered)
    lands = covered & (points[:, 2] <= under) & (start[2] > under - _LOW)
    stops = lands | (share < 1.0)
    k = jnp.where(stops.any(), jnp.argmax(stops), POINTS - 1)
    air, down_there = times[k], lands[k]
    at = jnp.where(down_there, points[k].at[2].set(under[k]), starts[k] + (points[k] - starts[k]) * share[k])
    # The last area that it flew over.
    over = covered & (jnp.arange(POINTS) <= k)
    where = jnp.where(over.any(), there[POINTS - 1 - jnp.argmax(over[::-1])], area)

    # A wall takes its speed, and it falls.
    foot, on, height = (leaf[0] for leaf in ground(at[None]))
    hits = stops[k] & ~down_there
    fall = jnp.where(hits & on, jnp.sqrt(2.0 * jnp.maximum(at[2] - height, 0.0) / gravity), 0.0)
    fell = jnp.minimum(fall, left - air)
    at = at - down * 0.5 * gravity * fell**2
    where = jnp.where(hits & on, foot, where)

    # The floor takes the speed into it, and friction the rest.
    speed = jnp.linalg.norm(leaves[:2])
    into = jnp.maximum(gravity * air - leaves[2], 0.0)
    slowing = jnp.asarray(SLIDE, jnp.float32)[shape, FLOORS.index("concrete")]
    along = jnp.maximum(speed - jnp.asarray(CONTACT_FRICTION, jnp.float32)[shape] * into, 0.0)
    slides = jnp.minimum(left - air, along / slowing)
    far = jnp.where(down_there, along * slides - 0.5 * slowing * slides**2, 0.0)
    way = far * leaves.at[2].set(0.0) / jnp.maximum(speed, 1e-3)
    ways = at + jnp.linspace(0.0, 1.0, _PARTS + 1)[:, None] * way
    there, covered, under = ground(ways)
    ways = ways + _LOW * down
    free = covered[1:] & (share_of(ways[:-1], ways[1:], there[1:], covered[1:]) >= 1.0)
    last = jnp.cumprod(free.astype(jnp.int32)).sum()
    slid = down_there & (last > 0)
    at = jnp.where(slid, jnp.stack([*ways[last, :2], under[last]]), at)
    return at, jnp.where(slid, there[last], where), air + fell


__all__ = ["ENEMY_KEEPS", "PIECES", "any_way", "contact", "fly_on", "taken"]
