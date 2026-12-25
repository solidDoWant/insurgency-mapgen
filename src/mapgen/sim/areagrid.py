"""Which nav area a point stands in, looked up in a grid of candidate areas made once for each map.

`area_grid` splits the box around a map's areas into cells. A cell lists the areas a point in it can stand on, and
the areas that can be the nearest one when it stands on none. Both lists are in the order of the areas, so the lookup
tests a few areas and gives the area a test of all of them gives. A point outside the box, or far from every area, is
tested against every area. A map of at most `DIRECT_AREAS` areas has no grid.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.hullfield import STEP_HEIGHT
from mapgen.sim.joined import whole

# With so few areas a test of all of them costs no more than the lookup.
DIRECT_AREAS: Final = 48
CELL: Final = (64.0, 64.0, 64.0)
# How far the grid reaches past the areas. The hull field, which holds the bots, reaches 64 units past them.
_PAD: Final = 128.0
# A cell that can be farther than this from every area is not listed: its points are tested against every area.
_REACH: Final = 256.0
# Candidates tested at a time.
_CHUNK: Final = 4
# Units the float32 arithmetic of the lookup can be off by.
_SLACK: Final = 0.5
# Columns of cells along each side of the blocks the grid is made in.
_BLOCK: Final = 8


class Lists(NamedTuple):
    """One list of areas for each cell, in the order x, y, z (z fastest)."""

    start: Any  # where each cell's list begins in `areas`
    count: Any
    areas: Any


class AreaGrid(NamedTuple):
    origin: Any  # 3
    dims: Any  # 3
    under: Lists  # the areas a point of the cell can stand on; the last cell, for a point outside the box, has none
    near: Lists  # the areas that can be the nearest; the last cell has every area, and so has an unlisted one
    rows: Any  # N x 8: each area's rectangle and corner heights


def height_at(rects: Any, heights: Any, xy: Any) -> Any:
    """The surface height of areas (rectangle ... x 4, corner heights ... x 4) at `xy`, bilinear between the corners;
    outside the rectangle, that of its nearest point."""
    width, depth = rects[..., 2] - rects[..., 0], rects[..., 3] - rects[..., 1]
    u = jnp.where(width > 0, (xy[..., 0] - rects[..., 0]) / jnp.where(width > 0, width, 1.0), 0.0)
    v = jnp.where(depth > 0, (xy[..., 1] - rects[..., 1]) / jnp.where(depth > 0, depth, 1.0), 0.0)
    u, v = jnp.clip(u, 0.0, 1.0), jnp.clip(v, 0.0, 1.0)
    h = heights
    return h[..., 0] * (1 - u) * (1 - v) + h[..., 1] * u * (1 - v) + h[..., 2] * u * v + h[..., 3] * (1 - u) * v


def _block(rects: Any, low: Any, high: Any, columns: Any, floors: Any) -> tuple[tuple[Any, Any], tuple[Any, Any], Any]:
    """The candidates of the cells over the `columns` (C x 2, their low corners) at the layers `floors` (F, their low
    heights), among the areas given: the pairs (cell, area) of the areas a point can stand on and of those that can be
    the nearest, and which cells (C x F) are not listed. A cell's number is its column's times F plus its layer."""
    ends, tops = columns + CELL[:2], floors + CELL[2]
    before, after = rects[None, :, :2] - ends[:, None], columns[:, None] - rects[None, :, 2:]
    near2 = (np.maximum(np.maximum(before, after) - _SLACK, 0.0) ** 2).sum(axis=-1)[:, None]
    # The farthest a point of the cell can be from the rectangle, along each axis.
    beyond = np.maximum(rects[None, :, :2] - columns[:, None], ends[:, None] - rects[None, :, 2:])
    far2 = ((np.maximum(beyond, 0.0) + _SLACK) ** 2).sum(axis=-1)[:, None]
    up = np.maximum(np.maximum(low - tops[:, None], floors[:, None] - high) - _SLACK, 0.0)
    most = np.maximum(np.abs(high - floors[:, None]), np.abs(tops[:, None] - low)) + _SLACK
    nearest = (far2 + most[None] ** 2).min(axis=-1, keepdims=True)
    # An area that holds the whole cell and is under all of it: every point stands on it or on a higher one.
    covers = (beyond.max(axis=-1) <= -_SLACK)[:, None] & (high <= floors[:, None] + STEP_HEIGHT - _SLACK)
    ground = np.where(covers, low, -np.inf).max(axis=-1, keepdims=True)
    under = (near2 == 0.0) & (low <= tops[:, None] + STEP_HEIGHT + _SLACK) & (high >= ground - _SLACK)
    close = (near2 + up[None] ** 2 <= nearest) & (ground == -np.inf)
    unlisted = (nearest[..., 0] > _REACH**2) & (ground[..., 0] == -np.inf)
    close &= ~unlisted[..., None]

    def pairs(mask: Any) -> tuple[Any, Any]:
        column, layer, area = np.nonzero(mask)
        return column * len(floors) + layer, area

    return pairs(under), pairs(close), unlisted


def area_grid(rects: Any, heights: Any, size: Callable[[int], int] = lambda n: n) -> AreaGrid | None:
    """The grid of the areas with these rectangles (N x 4) and corner heights (N x 4), or None for a map small enough
    to test every area. `size` gives the length each axis is padded to (`JaxBatch.size`)."""
    rects, heights = np.asarray(rects, np.float64), np.asarray(heights, np.float64)
    n = len(rects)
    if size(n) <= DIRECT_AREAS:
        return None
    low, high = heights.min(axis=1), heights.max(axis=1)
    box = np.array([rects[:, 0].min(), rects[:, 1].min(), low.min()]) - _PAD
    top = np.array([rects[:, 2].max(), rects[:, 3].max(), high.max()]) + _PAD
    dims = np.ceil((top - box) / CELL).astype(np.int64)
    floors = box[2] + np.arange(dims[2]) * CELL[2]
    total = int(dims.prod())
    everything = np.zeros(total, bool)
    found: tuple[list[Any], list[Any]] = ([], [])
    for x in range(0, dims[0], _BLOCK):
        for y in range(0, dims[1], _BLOCK):
            at = np.stack(
                np.meshgrid(
                    np.arange(x, min(x + _BLOCK, dims[0])), np.arange(y, min(y + _BLOCK, dims[1])), indexing="ij"
                ),
                axis=-1,
            ).reshape(-1, 2)
            columns = box[:2] + at * CELL[:2]
            gap = np.maximum(rects[:, :2] - columns.max(axis=0) - CELL[:2], columns.min(axis=0) - rects[:, 2:])
            some = np.flatnonzero((np.maximum(gap, 0.0) ** 2).sum(axis=-1) <= (_REACH + 1.0) ** 2)
            first = (at[:, 0] * dims[1] + at[:, 1]) * dims[2]
            if not len(some):
                everything[(first[:, None] + np.arange(dims[2])).ravel()] = True
                continue
            *listed, unlisted = _block(rects[some], low[some], high[some], columns, floors)
            everything[(first[:, None] + np.arange(dims[2]))[unlisted]] = True
            for pairs, (cell, area) in zip(found, listed, strict=True):
                pairs.append((first[cell // len(floors)] + cell % len(floors), some[area]))

    def lists(pairs: list[Any], last: Any) -> Lists:
        cell, area = (np.concatenate([p[k] for p in pairs]) for k in (0, 1))
        # The cells after the box: the padded ones, which nothing reads, and the one outside it.
        cells = size(total)
        count = np.concatenate([np.bincount(cell, minlength=total), np.zeros(cells - total, np.int64), [len(last)]])
        start = np.cumsum(count) - count
        areas = np.concatenate([area[np.lexsort((area, cell))], last])
        if len(last):
            start[:total][everything], count[:total][everything] = start[-1], count[-1]
        length = size(max(len(areas), 1))
        return Lists(
            start.astype(np.int32), count.astype(np.int32), np.pad(areas, (0, length - len(areas))).astype(np.int32)
        )

    rows = np.concatenate([rects, heights], axis=1).astype(np.float32)
    return AreaGrid(
        origin=box.astype(np.float32),
        dims=dims.astype(np.int32),
        under=lists(found[0], np.zeros(0, np.int64)),
        near=lists(found[1], np.arange(n)),
        rows=np.pad(rows, ((0, size(n) - n), (0, 0))),
    )


def _floors(rows: Any, xy: Any) -> Any:
    """`height_at` of the areas (`rows`, ... x K x 8) as a sum of steps from one corner, so the floor of a flat area is
    exactly its height and flat areas that meet at one height tie."""
    width, depth = rows[..., 2] - rows[..., 0], rows[..., 3] - rows[..., 1]
    u = jnp.where(width > 0, (xy[..., 0] - rows[..., 0]) / jnp.where(width > 0, width, 1.0), 0.0)
    v = jnp.where(depth > 0, (xy[..., 1] - rows[..., 1]) / jnp.where(depth > 0, depth, 1.0), 0.0)
    u, v = jnp.clip(u, 0.0, 1.0), jnp.clip(v, 0.0, 1.0)
    a, b, c, d = rows[..., 4], rows[..., 5], rows[..., 6], rows[..., 7]
    return a + u * (b - a) + v * (d - a) + u * v * ((a - b) + (c - d))


def _under(rows: Any, position: Any, real: Any) -> Any:
    """The floor of each area (`rows`, ... x K x 8) that holds its point (... x 3) at most a step above it, else
    -inf. `real`: which areas count."""
    xy = position[..., None, :2]
    floor = _floors(rows, xy)
    inside = ((xy >= rows[..., :2]) & (xy <= rows[..., 2:4])).all(axis=-1)
    return jnp.where(real & inside & (floor <= position[..., None, 2] + STEP_HEIGHT), floor, -jnp.inf)


def _apart(rows: Any, position: Any, real: Any) -> Any:
    """The squared distance of each point to the nearest point of each area, by its floor there."""
    xy = position[..., None, :2]
    flat = jnp.sum((xy - jnp.clip(xy, rows[..., :2], rows[..., 2:4])) ** 2, axis=-1)
    floor = _floors(rows, xy)
    return jnp.where(real, flat + (floor - position[..., None, 2]) ** 2, jnp.inf)


def _first_best(
    rows: Any, lists: Lists, slot: Any, position: Any, score: Callable[[Any, Any, Any], Any]
) -> tuple[Any, Any]:
    """The first area of each point's list with the highest `score`, and that score (-inf when none has one). A point
    with the slot -1 is not looked up."""
    start, count = lists.start[slot], jnp.where(slot >= 0, lists.count[slot], 0)
    longest = count.max()

    def look(c: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
        done, best, value = c
        k = done + jnp.arange(_CHUNK)
        ids = lists.areas[jnp.minimum(start[..., None] + k, lists.areas.shape[0] - 1)]
        found = score(rows[ids], position, k < count[..., None])
        at = jnp.argmax(found, axis=-1)[..., None]
        there = jnp.take_along_axis(found, at, axis=-1)[..., 0]
        # An earlier area wins a tie, as in one test of all of them.
        better = there > value
        best = jnp.where(better, jnp.take_along_axis(ids, at, axis=-1)[..., 0], best)
        return done + _CHUNK, best, jnp.where(better, there, value)

    begin = (jnp.int32(0), jnp.zeros(count.shape, jnp.int32), jnp.full(count.shape, -jnp.inf, jnp.float32))
    _, best, value = jax.lax.while_loop(lambda c: c[0] < longest, look, begin)
    return best, value


def area_at(grid: AreaGrid | None, rects: Any, heights: Any, real: Any, position: Any) -> Any:
    """The index of the area each point (... x 3) stands in: of the areas whose rectangle holds it in x and y, the one
    with the highest floor at most a step above it, so a bot in the air is over the area it falls to; with none, the
    area whose rectangle is nearest in x and y and whose floor is nearest in height. `real`: how many of the `rects`
    are areas (the rest is padding)."""
    if grid is None:
        rows = jnp.concatenate([whole(rects, 0.0), whole(heights, 0.0)], axis=-1)
        counts = jnp.arange(rows.shape[0]) < real
        under = _under(rows, position, counts)
        near = jnp.argmin(_apart(rows, position, counts), axis=-1)
        return jnp.where(under.max(axis=-1) > -jnp.inf, jnp.argmax(under, axis=-1), near).astype(jnp.int32)
    cell = jnp.floor((position - grid.origin) / jnp.asarray(CELL, jnp.float32))
    # A point above the box stands on what a point of the highest layer stands on.
    layer = jnp.minimum(cell[..., 2:], grid.dims[2] - 1.0)
    outside = grid.near.count.shape[0] - 1

    def slot(cell: Any) -> Any:
        inside = ((cell >= 0) & (cell < grid.dims)).all(axis=-1)
        at = jnp.where(inside[..., None], cell, 0).astype(jnp.int32)
        return jnp.where(inside, (at[..., 0] * grid.dims[1] + at[..., 1]) * grid.dims[2] + at[..., 2], outside)

    over = slot(jnp.concatenate([cell[..., :2], layer], axis=-1))
    below, floor = _first_best(grid.rows, grid.under, over, position, _under)
    stands = floor > -jnp.inf
    near, _ = _first_best(grid.rows, grid.near, jnp.where(stands, -1, slot(cell)), position, lambda *a: -_apart(*a))
    return jnp.where(stands, below, near).astype(jnp.int32)


area_at_jit = jax.jit(area_at)
