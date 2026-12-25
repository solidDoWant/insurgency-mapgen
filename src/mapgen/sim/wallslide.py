"""How a walking hull goes on when a wall blocks it: along the wall, whatever direction the wall has.

The game's walk (static read of the server library, `CINSGameMovement::UpdatePosition` and `WalkMove`) takes the part of
the move that leads into the wall away and goes on with the rest, so a hull that pushes at an angle keeps the speed that
its push has along the wall, and keeps it as its velocity. In a corner the second wall does the same with the rest.

The hull field (`mapgen.sim.hullfield`) has no planes, only samples 8 units apart. The direction of the wall comes from
the samples round the contact (`_normal`): the free side is where the fewer solid ones are. Between the samples a
slanted wall is a staircase, and a hull can sink into it by up to a step, deeper than the wall's plane lets it in the
game. Out of there no move along the wall fits, so a slide is also tried `NUDGE` units further out. A hull takes the
longest of its tries that fits: the whole move, the slides, the parts of the move along the field's axes (which are
exact for the many walls that lie on them), and half the move, up to the wall.

The map build walks its links with the older rule of `hullfield.hull_move`, which slides along the two axes only, and
its result is sealed with the code of that module. This module is the one that bots play.
"""

from __future__ import annotations

import math
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import hullfield
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, STEP_HEIGHT, SUBSTEPS

# How far out of the wall (units) a slide is tried too: the deepest step in the samples of a slanted wall.
NUDGE: Final = CELL
# The samples within this distance (units) of the contact give the wall's direction, the nearer ones more.
_NEAR: Final = 30.0
# The contact is taken this far (units) before the middle of the solids that stop the hull, on the hull's side: so a
# wall one sample thick has all its samples on one side.
_BACK: Final = 8.0
# The share of a batch's bots whose blocked move runs in the usual case (`moves`).
_BLOCKED_SHARE: Final = 0.25


def _square(first: int, last: int) -> np.ndarray:
    """The steps (in cells) from `first` to `last` on both axes, N x 2."""
    steps = np.arange(first, last + 1)
    return np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)


# The cells under a hull, and those within `_NEAR` of a point, as steps from the cell just past the point.
_UNDER: Final = _square(-3, 2)
_ROUND: Final = _square(-4, 3)


def _solids(grid: tuple[Any, ...], z: Any, point: Any, steps: np.ndarray, height: Any) -> tuple[Any, Any, Any]:
    """The cells `steps` from `point` (x and y): their places, whether each stops a hull of `height` with its feet at
    `z`, as `hullfield._fits` has it, and whether the field holds it at all."""
    floors, free, origin = grid[:3]
    size = jnp.array(hullfield._extent(floors))
    cell = jnp.floor((point - origin[:2]) / CELL).astype(jnp.int32) + 1 + steps
    held = ((cell >= 0) & (cell < size)).all(axis=-1)
    inside = jnp.clip(cell, 0, size - 1)
    at = (inside[:, 0], inside[:, 1])
    f, room = hullfield._heights(floors, free, at if len(grid) == 3 else (grid[3], *at), origin)
    under = jnp.where(f <= z + STEP_HEIGHT, f, -jnp.inf)
    floor = jnp.max(under, axis=-1)
    roof = floor + jnp.take_along_axis(room, jnp.argmax(under, axis=-1)[:, None], axis=-1)[:, 0]
    wall = jnp.any((f > z + STEP_HEIGHT) & (f < z + height), axis=-1)
    return origin[:2] + cell * CELL, wall | ~jnp.isfinite(floor) | (roof < z + height), held


def _normal(grid: tuple[Any, ...], start: Any, delta: Any, height: Any) -> jax.Array:
    """The unit vector (x and y) out of the wall that stops a hull on its way from `start` by `delta`; 0 where no
    solid shows (a step that only the hull's own rise makes too high)."""
    end = start[:2] + delta
    places, solid, held = _solids(grid, start[2], end, _UNDER, height)
    stops = solid & held & (jnp.abs(places - end) <= HULL_HALF_WIDTH).all(axis=-1)
    middle = (places * stops[:, None]).sum(axis=0) / jnp.maximum(stops.sum(), 1)
    contact = middle - delta / jnp.maximum(jnp.linalg.norm(delta), 1e-6) * _BACK
    places, solid, held = _solids(grid, start[2], contact, _ROUND, height)
    offset = places - contact
    weight = jnp.maximum(1.0 - (offset**2).sum(axis=-1) / _NEAR**2, 0.0) * held
    # The solids' middle against the middle of all samples, which lies off the contact itself.
    share = (solid * weight).sum() / jnp.maximum(weight.sum(), 1e-6)
    out = (offset * ((share - solid) * weight)[:, None]).sum(axis=0)
    size = jnp.linalg.norm(out)
    result: jax.Array = jnp.where(stops.any() & (size > 1e-3), out / jnp.maximum(size, 1e-6), 0.0)
    return result


def _fits(grid: tuple[Any, ...], z: Any, places: Any, height: Any) -> tuple[Any, Any]:
    return jax.vmap(lambda xy: hullfield._fits(grid, z, xy, height, STEP_HEIGHT))(places)


def _whole(grid: tuple[Any, ...], start: Any, end: Any, height: Any) -> tuple[Any, Any]:
    """Whether the hull makes the whole move from `start` toward `end`, and its place then. A hull that does not fit
    where it stands (a spawn inside a prop) is let out."""
    ok, floor = _fits(grid, start[2], jnp.stack([end[:2], start[:2]]), height)
    z = jnp.where(jnp.isfinite(floor[0]), floor[0], start[2])
    return ok[0] | ~ok[1], jnp.concatenate([end[:2], z[None]])


def _slide(grid: tuple[Any, ...], start: Any, delta: Any, normal: Any, height: Any) -> jax.Array:
    """Where the hull ends that moves by `delta` (x and y) from `start` at a wall with this `normal`: the longest of its
    tries that fits, or `start`."""
    along = delta - jnp.minimum(delta @ normal, 0.0) * normal
    ways = jnp.stack(
        [
            delta,
            along,
            along + NUDGE * normal,
            delta * jnp.array([1.0, 0.0]),
            delta * jnp.array([0.0, 1.0]),
            0.5 * delta,
        ]
    )
    # The step out of the wall counts for nothing, and the first of two equals wins.
    size = jnp.sum(ways.at[2].set(along) ** 2, axis=-1)
    places = start[:2] + ways
    ok, floor = _fits(grid, start[2], places, height)
    ok = ok & jnp.isfinite(floor)
    pick = jnp.argmax(jnp.where(ok, size, -1.0))
    return jnp.where(ok[pick], jnp.concatenate([places[pick], floor[pick][None]]), start)


def _blocked_move(grid: tuple[Any, ...], start: Any, end: Any, height: Any) -> jax.Array:
    """The move of a blocked hull as `SUBSTEPS` equal parts, each from where the last ended: a corner or steep stairs
    that one long move does not pass, the engine's short moves do. Unrolled: a loop on the device would read the field
    again on every pass."""
    part = (end[:2] - start[:2]) / SUBSTEPS
    normal = _normal(grid, start, end[:2] - start[:2], height)
    here = start
    for _ in range(SUBSTEPS):
        here = _slide(grid, here, part, normal, height)
    result: jax.Array = here
    return result


def move(grid: tuple[Any, ...], start: Any, end: Any, height: Any) -> jax.Array:
    """Where a hull of `height` that stands at `start` (feet, 3) and moves toward `end` (x and y used) ends the tick on
    the field `grid` (as `hullfield._fits` takes it): there, or as far along the walls that block it as the game
    goes."""
    free, whole = _whole(grid, start, end, height)
    result: jax.Array = jnp.where(free, whole, _blocked_move(grid, start, end, height))
    return result


def moves(  # noqa: PLR0917
    floors: Any,
    free: Any,
    map_ids: Any,
    origins: Any,
    starts: Any,
    ends: Any,
    heights: Any,
    active: Any,
) -> jax.Array:
    """`move` for a batch of bots (leading axis): bot i moves from `starts[i]` toward `ends[i]` on map `map_ids[i]`'s
    field (`floors`, `free`, origin `origins[i]`; a packed table and `None`, as `hullfield._fits` takes them). Only the
    `active` bots are held to the walls.

    The blocked moves, most of the memory traffic, run for a fixed number of rows (`_BLOCKED_SHARE` of the bots) filled
    with the blocked bots, or for every bot in a step with more of them. There is no device loop: its condition goes to
    the host on every pass on a GPU. Each bot ends where `move` alone puts it, whatever the others do."""
    bots = starts.shape[0]

    def whole(m: Any, origin: Any, start: Any, end: Any, height: Any) -> tuple[Any, Any]:
        return _whole((floors, free, origin, m), start, end, height)

    def slide(m: Any, origin: Any, start: Any, end: Any, height: Any) -> jax.Array:
        return _blocked_move((floors, free, origin, m), start, end, height)

    args = tuple(jnp.asarray(a) for a in (map_ids, origins, starts, ends, heights))
    fits, moved = jax.vmap(whole)(*args)
    blocked = active & ~fits
    rows = max(1, math.ceil(bots * _BLOCKED_SHARE))

    def few() -> Any:
        # Rows past the blocked bots repeat bot 0; only a blocked bot keeps its place.
        picked = jnp.nonzero(blocked, size=rows, fill_value=0)[0]
        return moved.at[picked].set(jax.vmap(slide)(*(a[picked] for a in args)))

    slid = jax.lax.cond(jnp.sum(blocked) <= rows, few, lambda: jax.vmap(slide)(*args))
    result: jax.Array = jnp.where(blocked[:, None], slid, moved)
    return result


__all__ = ["NUDGE", "move", "moves"]
