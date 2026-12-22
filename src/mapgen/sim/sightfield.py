"""What stops a view: a grid of solid and open space built from the collision mesh, and the test of a line in it.

The hull field (`mapgen.sim.hullfield`) is made for feet. It keeps the floors that a bot can stand on, so it knows
nothing about the air over a steep roof, and it holds player clip, which stops a player and no view. This field is
made for eyes and bullets. Each cell of a square grid is a column of small boxes, `RISE` units high, and one bit
says whether a box is solid. World brushes, displacements and solid props fill boxes; player clip does not. A
displacement with no hull collision stops a view, whatever the mover does with it.

- A closed solid fills the boxes whose middle it holds, along the vertical line through the middle of the cell. A
  solid thinner than a box fills the one box it lies in.
- A displacement is an open sheet. It fills every box that it touches, so no line gets from above it to below it.

Glass, fences and grates fill no box: people see through them. Both are kept apart (`SightField.glass` and
`SightField.grate`), because glass stops a blast and both stop a thrown grenade and a rocket.

A line is clear when none of the boxes at its sample points is solid. A sample reads one 32-bit word. Outside the
grid every place is open."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.sim import hullfield
from mapgen.sim.hullfield import HullField, MeshTriangles

# The side of a cell on the ground and the height of a box, units.
CELL: Final = 8.0
RISE: Final = 4.0
_WORD: Final = 32


class SightFieldError(ValueError):
    """A world without a sight field."""


@dataclass(frozen=True)
class SightField:
    """`solid` (nx x ny x words, 32-bit): bit b of word w is the box number 32 w + b from the bottom.
    `origin` (4): the x and y of the middle of cell (0, 0), the height of the bottom, and the side of a cell. `glass`
    and `grate` hold the boxes of the glass and of the fences and grates in the same form, which `solid` leaves out:
    None when there is none."""

    solid: npt.NDArray[np.uint32]
    origin: npt.NDArray[np.float32]
    glass: npt.NDArray[np.uint32] | None = None
    grate: npt.NDArray[np.uint32] | None = None


def build_sight_field(
    triangles: MeshTriangles, box: npt.NDArray[np.float64], z_span: tuple[float, float], cell: float = CELL
) -> SightField:
    """The field over `box` (min x, min y, max x, max y) and the heights of `z_span`."""
    solid, origin = _solid_boxes(hullfield.sight_triangles(triangles), box, z_span, cell)

    def apart(marked: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint32] | None:
        part = _marked_triangles(triangles, marked, box, z_span)
        return None if part is None else _solid_boxes(part, box, z_span, cell)[0]

    mesh = triangles.mesh
    if mesh is None:
        return SightField(solid, origin)
    return SightField(solid, origin, apart(mesh.glass_faces), apart(mesh.grate_faces))


def _marked_triangles(
    triangles: MeshTriangles,
    marked: npt.NDArray[np.bool_],
    box: npt.NDArray[np.float64],
    z_span: tuple[float, float],
) -> MeshTriangles | None:
    """The faces `marked` of the mesh of `triangles` when any of them reaches into the field."""
    mesh = triangles.mesh
    if mesh is None or not marked.any():
        return None
    tri = np.asarray(mesh.vertices, np.float64)[np.asarray(mesh.faces)[marked]]
    low, high = tri.min(axis=1), tri.max(axis=1)
    if not ((high >= [*box[:2], z_span[0]]) & (low <= [*box[2:], z_span[1]])).all(axis=1).any():
        return None
    return MeshTriangles(tri, low, high, np.zeros(len(tri), np.bool_), mesh=None, clip=False)


def _solid_boxes(
    view: MeshTriangles, box: npt.NDArray[np.float64], z_span: tuple[float, float], cell: float
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float32]]:
    """The `solid` and `origin` of the field of the faces `view`."""
    boxes = math.ceil((z_span[1] - z_span[0]) / RISE)
    words = math.ceil(boxes / _WORD)
    bottom = float(z_span[0])
    ends = (bottom, bottom + words * _WORD * RISE)
    hits = hullfield.field_hits(view, box, ends, cell)
    rays, high, low = hullfield.solid_stretches(hits, bottom)
    first = np.ceil((low - bottom) / RISE - 0.5).astype(np.int64)
    last = np.ceil((high - bottom) / RISE - 0.5).astype(np.int64) - 1
    thin = last < first
    middle = np.floor(((low + high) / 2 - bottom) / RISE).astype(np.int64)
    first, last = np.where(thin, middle, first), np.where(thin, middle, last)
    sheets = hullfield.sheet_columns(view, box, cell)
    rays = np.concatenate([rays, sheets.rays])
    first = np.concatenate([first, np.floor((sheets.low - bottom) / RISE).astype(np.int64)])
    last = np.concatenate([last, np.floor((sheets.high - bottom) / RISE).astype(np.int64)])
    solid = _filled(rays, first, last, hits.nx * hits.ny, words)
    origin = np.array([*hits.origin, bottom, cell], np.float32)
    return solid.reshape(hits.nx, hits.ny, words), origin


def _filled(
    rays: npt.NDArray[np.int64], first: npt.NDArray[np.int64], last: npt.NDArray[np.int64], cells: int, words: int
) -> npt.NDArray[np.uint32]:
    """The words of `cells` columns with the boxes `first` to `last` of each run filled in its column `rays`."""
    out = np.zeros((cells, words), np.uint32)
    order = np.argsort(rays, kind="stable")
    rays, first, last = rays[order], first[order], last[order]
    for word in range(words):
        low, high = np.maximum(first - word * _WORD, 0), np.minimum(last - word * _WORD, _WORD - 1)
        some = np.flatnonzero(high >= low)
        if len(some) == 0:
            continue
        mask = (np.uint64(1) << (high[some] - low[some] + 1).astype(np.uint64)) - np.uint64(1)
        mask = (mask << low[some].astype(np.uint64)).astype(np.uint32)
        column = rays[some]
        start = np.flatnonzero(np.concatenate([[True], column[1:] != column[:-1]]))
        out[column[start], word] = np.bitwise_or.reduceat(mask, start)
    return out


def lines_clear(grid: tuple[Any, ...], eye: Any, ends: Any) -> jax.Array:
    """Whether the straight line from `eye` to each of `ends` (points, k x 3) that share one ground position stays in
    open space of the field `grid`: its `solid` and `origin`, or those of several maps (map first) and the map's
    index."""
    solid, origin = grid[:2]
    if len(grid) == 3:
        origin = origin[grid[2]] if origin.ndim == 2 else origin
    nx, ny, words = solid.shape[-3:]
    # The longest line in the field gets a sample in every cell. A line that rises through at most half of the field's
    # height gets one in every box; a taller one can pass a sheet or a floor thinner than two boxes.
    samples = max(math.ceil(math.hypot(nx, ny)), words * _WORD // 2) + 1
    t = (jnp.arange(samples, dtype=jnp.float32) + 1.0) / (samples + 1.0)
    ground = eye[:2] + (ends[0, :2] - eye[:2]) * t[:, None]
    at = jnp.round((ground - origin[:2]) / origin[3]).astype(jnp.int32)
    inside = (at[:, 0] >= 0) & (at[:, 0] < nx) & (at[:, 1] >= 0) & (at[:, 1] < ny)
    i, j = jnp.clip(at[:, 0], 0, nx - 1), jnp.clip(at[:, 1], 0, ny - 1)
    z = eye[2] + (ends[:, 2:3] - eye[2]) * t[None, :]
    level = jnp.floor((z - origin[2]) / RISE).astype(jnp.int32)
    inside = inside & (level >= 0) & (level < words * _WORD)
    level = jnp.clip(level, 0, words * _WORD - 1)
    cell = (i, j, level // _WORD) if len(grid) == 2 else (grid[2], i, j, level // _WORD)
    hit = (solid[cell] >> (level % _WORD).astype(jnp.uint32)) & 1
    clear: jax.Array = ~jnp.any((hit == 1) & inside, axis=-1)
    return clear


def grid_of(field: HullField) -> tuple[jax.Array, jax.Array]:
    """The `grid` of `lines_clear` for the sight field that comes with the hull field `field`."""
    if field.sight is None:
        raise SightFieldError("this hull field has no sight field: build it with hullfield.build_field")
    return jnp.asarray(field.sight.solid), jnp.asarray(field.sight.origin)


def blast_grid_of(field: HullField) -> tuple[jax.Array, jax.Array]:
    """`grid_of` with the glass as solid: what stops a blast."""
    solid, origin = grid_of(field)
    assert field.sight is not None
    glass = field.sight.glass
    return solid if glass is None else solid | jnp.asarray(glass), origin


def solid_grid_of(field: HullField) -> tuple[jax.Array, jax.Array]:
    """`grid_of` with the glass, the fences and the grates as solid: what stops a thing that flies."""
    solid, origin = blast_grid_of(field)
    assert field.sight is not None
    grate = field.sight.grate
    return solid if grate is None else solid | jnp.asarray(grate), origin


def solid_at(grid: tuple[Any, ...], points: Any) -> jax.Array:
    """Whether the box of the field `grid` (its `solid` and `origin`) at each of `points` (..., 3) is solid."""
    return hullfield._boxes_solid(grid, points)


def line_clear(grid: tuple[Any, ...], eye: Any, other: Any) -> jax.Array:
    """`lines_clear` for one line, between two points (3)."""
    result: jax.Array = lines_clear(grid, eye, other[None])[0]
    return result


__all__ = [
    "CELL",
    "RISE",
    "SightField",
    "SightFieldError",
    "blast_grid_of",
    "build_sight_field",
    "grid_of",
    "line_clear",
    "lines_clear",
    "solid_at",
    "solid_grid_of",
]
