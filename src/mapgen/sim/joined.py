"""Tables of several maps, end to end in one array.

Environments that play side by side in one compiled loop need inputs of one shape, and maps differ in size. Filled up
to one shape, the walls of the training maps would take more than twice the memory. So each kind of grid is one array
that holds the grids of all maps one after the other (`Joined`), and an environment says where its own begins and how
large it is. These are small inputs, so maps of any size share a program and one copy of the grids.

`mapgen.sim.mapshare.join_maps` joins the grids of maps, and `join_tables` any other table."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import hullfield


@jax.tree_util.register_pytree_node_class
class Joined:
    """The table of one map inside `values`, which holds that table of several maps.

    It is read as the map's own array is: `shape` and `[...]` with one index for each axis of `sizes`, by numbers or
    arrays of them. The entries lie in `values` from `start` on. `sizes` are numbers of the running program, so code
    that needs a fixed count takes `most` or `sides`: the largest `samples` (of a line through the table) and the
    largest size of each axis of any of the maps."""

    values: Any
    start: Any
    sizes: Any
    samples: Any
    most: int
    sides: tuple[int, ...]

    def __init__(self, values: Any, start: Any, sizes: Any, samples: Any, fixed: tuple[int, tuple[int, ...]]) -> None:
        self.values, self.start, self.sizes, self.samples = values, start, sizes, samples
        self.most, self.sides = fixed

    def tree_flatten(self) -> tuple[tuple[Any, ...], tuple[int, tuple[int, ...]]]:
        return (self.values, self.start, self.sizes, self.samples), (self.most, self.sides)

    @classmethod
    def tree_unflatten(cls, fixed: tuple[int, tuple[int, ...]], parts: tuple[Any, ...]) -> Joined:
        return cls(*parts, fixed)

    @property
    def shape(self) -> tuple[Any, ...]:
        return (*(self.sizes[k] for k in range(self.sizes.shape[0])), *self.values.shape[1:])

    @property
    def ndim(self) -> int:
        return int(self.sizes.shape[0]) + self.values.ndim - 1

    @property
    def dtype(self) -> Any:
        return self.values.dtype

    def __getitem__(self, at: Any) -> Any:
        at = at if isinstance(at, tuple) else (at,)
        lead = self.sizes.shape[0]
        if len(at) < lead:
            raise IndexError(f"a joined table needs an index for each of its {lead} axes, not {len(at)}")
        row: Any = 0
        for k in range(lead):
            # An index outside the table reads what an array gives: from its end for a negative one, else the last
            # entry.
            size, one = self.sizes[k], jnp.asarray(at[k])
            row = row * size + jnp.clip(jnp.where(one < 0, one + size, one), 0, size - 1)
        return self.values[(self.start + row, *at[lead:])]


def shape_of(table: Any) -> tuple[int, ...]:
    """The shape of the table of one map, joined or not, as numbers of the host."""
    if not isinstance(table, Joined):
        return tuple(np.shape(table))
    return (*(int(n) for n in np.asarray(table.sizes)), *table.values.shape[1:])


def host_table(table: Any) -> np.ndarray[Any, Any]:
    """The table of one map, joined or not, on the host."""
    if not isinstance(table, Joined):
        return np.asarray(table)
    sizes = tuple(int(n) for n in table.sizes)
    start = int(table.start)
    return np.asarray(table.values[start : start + math.prod(sizes)]).reshape(*sizes, *table.values.shape[1:])


def line_numbers(table: Any, samples: Callable[[], int]) -> tuple[Any, Any]:
    """The numbers (from 1 on) of the places where a line through `table` is read, as floats, and a function that
    divides by how many there are plus a number. `samples` counts them for a table with an array of its own.

    In a joined table every line gets as many places as on the map with the most. Those past the map's own count are
    its last one again, which changes no answer."""
    if not isinstance(table, Joined):
        count = samples()
        return jnp.arange(count, dtype=jnp.float32) + 1.0, lambda value, more: value / (count + more)
    numbers = jnp.minimum(jnp.arange(table.most), table.samples - 1).astype(jnp.float32) + 1.0
    # The compiler makes a division by a fixed number a product with its inverse. This one gives the same bytes.
    return numbers, lambda value, more: value * (1.0 / (table.samples.astype(jnp.float32) + more))


def line_samples(nx: int, ny: int) -> int:
    """The places at which `hullfield.hull_sights` reads a line in a field of `nx` x `ny` cells."""
    return math.ceil(math.hypot(nx, ny)) + 1


def hull_sight(grid: tuple[Any, ...], eye: Any, other: Any) -> jax.Array:
    """`hullfield.hull_sight` in the hull grid `grid` of one map, joined or not. That module builds the maps, and maps
    built by other code are refused, so the reading of a joined grid is here."""
    floors = grid[0]
    if not isinstance(floors, Joined):
        # A grid of several maps with their number as a fourth entry too (level 0's state).
        return hullfield.hull_sight(grid, eye, other)
    free, origin = grid[1:]
    (nx, ny), cells = floors.shape[:2], hullfield.CELL
    numbers, over = line_numbers(floors, lambda: 0)
    t = over(numbers, 1.0)
    points = eye[:2] + (other[:2] - eye[:2]) * t[:, None]
    cell = jnp.round((points - origin[:2]) / cells).astype(jnp.int32)
    inside = (cell[:, 0] >= 0) & (cell[:, 0] < nx) & (cell[:, 1] >= 0) & (cell[:, 1] < ny)
    at = jnp.clip(cell[:, 0], 0, nx - 1), jnp.clip(cell[:, 1], 0, ny - 1)
    floor, room = hullfield._heights(floors, free, at, origin)
    z = (eye[2] + (other[2] - eye[2]) * t)[:, None]
    open_here = jnp.any((floor <= z) & (z <= floor + room), axis=-1)
    known = jnp.any(floor > -jnp.inf, axis=-1)
    clear: jax.Array = jnp.all(open_here | ~known | ~inside)
    return clear


def whole(table: Any, fill: Any) -> Any:
    """`table`, for code that goes through all its rows. A joined one, of a single axis of its own, comes as an array
    with as many rows as the largest map has: past the map's own they hold `fill`."""
    if not isinstance(table, Joined):
        return table
    if table.sizes.shape[0] != 1:
        raise IndexError("only a joined table with one axis of its own can be read whole")
    row = jnp.arange(table.sides[0])
    own = row < table.sizes[0]
    held = table[jnp.where(own, row, 0)]
    return jnp.where(own.reshape(-1, *[1] * (held.ndim - 1)), held, jnp.asarray(fill, held.dtype))


def rows_of(table: Any, at: Any, fill: Any) -> Any:
    """`table[at]`, where `at` has an index for each axis of its own but the last, for code that goes through the whole
    rows. Those of a joined table are as long as the longest of any map: past the map's own entries they hold `fill`."""
    before = at if isinstance(at, tuple) else (at,)
    if not isinstance(table, Joined) or table.sizes.shape[0] <= len(before):
        return table[at]
    column = jnp.arange(table.sides[-1])
    own = column < table.sizes[-1]
    held = table[(*(jnp.asarray(k)[..., None] for k in before), jnp.where(own, column, 0))]
    return jnp.where(own.reshape(-1, *[1] * (table.values.ndim - 1)), held, jnp.asarray(fill, held.dtype))


def most_rows(table: Any) -> int:
    """The rows of `table`, in a joined one the most of any map: a fixed number, for an array with one entry a row."""
    return table.sides[0] if isinstance(table, Joined) else int(table.shape[0])


def longest_side(table: Any, nx: int, ny: int) -> int:
    """The larger of `nx` and `ny`, the cells of the grid `table` along x and y; in a joined one that of any map."""
    return max(table.sides) if isinstance(table, Joined) else max(nx, ny)


def join_tables(tables: Sequence[Any], lead: int, samples: Sequence[int] | None = None) -> list[Joined]:
    """`tables`, one of each map, in one array on the device. They may differ in their first `lead` axes. `samples` are
    the places at which a line through each is read."""
    sizes = [t.shape[:lead] for t in tables]
    starts = np.cumsum([0, *(math.prod(size) for size in sizes)])
    if starts[-1] > np.iinfo(np.int32).max:
        raise ValueError(f"{starts[-1]} entries are too many for one array")
    xp: Any = np if all(isinstance(t, np.ndarray) for t in tables) else jnp
    values = jnp.asarray(xp.concatenate([t.reshape(-1, *t.shape[lead:]) for t in tables]))
    counts = [1] * len(tables) if samples is None else list(samples)
    fixed = max(counts), tuple(max(axis) for axis in zip(*sizes, strict=True))
    i32 = jnp.int32
    return [
        Joined(values, jnp.asarray(start, i32), jnp.asarray(size, i32), jnp.asarray(count, i32), fixed)
        for start, size, count in zip(starts, sizes, counts, strict=False)
    ]


__all__ = [
    "Joined",
    "host_table",
    "hull_sight",
    "join_tables",
    "line_numbers",
    "line_samples",
    "longest_side",
    "most_rows",
    "rows_of",
    "shape_of",
    "whole",
]
