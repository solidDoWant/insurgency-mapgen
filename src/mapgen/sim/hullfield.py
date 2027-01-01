"""The player's hull against the collision mesh: a layered height field per region, and the move rule on it.

A bot moves as a box (the player hull) that may not end a tick inside solid space. The field is built once per
region from the collision mesh (world brushes, displacements, solid static props and player clip) with vertical
lines on a square grid (numpy): each cell keeps up to `LAYERS` walkable floors, lowest first, and the free height above
each up to the next surface. Of more floors, those that a crouched hull fits on and those near an area stay (`_chosen`).
A solid that rises past the field's height window (a tall wall) is found by a point test at the top of each line, and a
displacement face too upright for the lines stands as a wall in every cell it
crosses. A cell that is solid from top to bottom holds one floor at infinity. A move reads only the cells under the
hull's footprint, so it costs the same for every bot and fuses into the jitted step.

The move rule follows the engine's ground movement: the hull may step up at most `STEP_HEIGHT` and falls down
any drop, it stands on the highest floor under its footprint that it can reach, and it fits only where every
cell of that footprint has a floor in reach and the free height over it holds its stance's height.
When the whole move does not fit, it slides along x, then along y, then takes a part of the move, else it
stays. A bot whose own place does not fit (a spawn inside a prop) is let out, so it is never stuck.
`hull_move_substeps` moves a blocked tick again as short moves, as the engine does, so a hull gets round a
corner or up steep stairs that one long move does not.
`link_passable` walks a hull along a nav link with this rule: a route uses only the links a hull can pass.

A field can also keep the material code of each solid (`HullField.materials`), for `walls_on_line`, which
gives the walls a line crosses.

Hull sizes come from the Insurgency server's view vectors (`g_InsViewVectors`, set by a static initializer of
`server_srv.so`, sha256 `HULL_SOURCE_SHA256`): a 34 x 34 box, 75 high standing, 49 crouched, 24 prone.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh

if TYPE_CHECKING:
    from mapgen.sim.sightfield import SightField

from mapgen.sim._hullfield_build import (
    _AREA_BLOCK,  # noqa: F401
    _CLIP_BLOCK,  # noqa: F401
    _DEFAULT_MAX_RASTER_WORKERS,  # noqa: F401
    _DEFAULT_MAX_TILE_WORKERS,  # noqa: F401
    _EDGE,  # noqa: F401
    _FLAT_NZ,  # noqa: F401
    _HEIGHT_DIGITS,  # noqa: F401
    _HITS_BLOCK,  # noqa: F401
    _SAME,  # noqa: F401
    _SLIVER_SPAN,  # noqa: F401
    _TIE,  # noqa: F401
    _WALL_EDGE,  # noqa: F401
    _WALL_NZ,  # noqa: F401
    CELL,
    CLEARANCE,
    HULL_HALF_WIDTH,
    LAYERS,
    OPEN,  # noqa: F401
    PAD,  # noqa: F401
    STANCE_HEIGHTS,
    STEP_HEIGHT,
    UNKNOWN_MATERIAL,
    WALKABLE_NZ,  # noqa: F401
    FieldHits,
    MeshTriangles,
    SheetWalls,  # noqa: F401
    TileHits,
    _area_distance,
    _begun,  # noqa: F401
    _chosen,  # noqa: F401
    _depths,  # noqa: F401
    _faces,  # noqa: F401
    _fill_layers,
    _floor_materials,
    _grid,  # noqa: F401
    _half_cell_grids,  # noqa: F401
    _HalfCellGrids,  # noqa: F401
    _heights_in_cells,  # noqa: F401
    _hit_order,
    _Hits,  # noqa: F401
    _hits_chunk_np,  # noqa: F401
    _hits_over_with_inside,  # noqa: F401
    _is_wall,  # noqa: F401
    _joined_walls,  # noqa: F401
    _left_inside,  # noqa: F401
    _may_widen,  # noqa: F401
    _more_than,  # noqa: F401
    _no_hits,  # noqa: F401
    _open_undersides,  # noqa: F401
    _ordered,  # noqa: F401
    _ranked,  # noqa: F401
    _raster_workers,  # noqa: F401
    _repeats,  # noqa: F401
    _row_grids,  # noqa: F401
    _scan_layers_np,  # noqa: F401
    _shadow_width,  # noqa: F401
    _side_widths,  # noqa: F401
    _split_hits,  # noqa: F401
    _stand_thin_walls,
    _store_kept,  # noqa: F401
    _tile_field_workers,
    _to_the_bottom,  # noqa: F401
    _upright_walls,  # noqa: F401
    _vertical_hits,  # noqa: F401
    _vertical_hits_many,  # noqa: F401
    _with_solids,  # noqa: F401
    batch_tile_inside,  # noqa: F401
    field_hits,
    field_hits_many,  # noqa: F401
    hits_over_many,
    mesh_triangles,
    opening_cells,  # noqa: F401
    opening_cells_with_parts,  # noqa: F401
    sheet_columns,  # noqa: F401
    sight_triangles,  # noqa: F401
    solid_stretches,  # noqa: F401
    tile_hits,  # noqa: F401
    tile_hits_many,  # noqa: F401
    unended_columns,  # noqa: F401
    with_thin_walls,  # noqa: F401
)
from mapgen.sim._hullfield_gpu import (
    fill_fields_batch_gpu_device,
    fill_layers_batch_gpu,
    gpu_hullfield_available,
)

HULL_SOURCE_SHA256: Final = "5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483"
# The most walls `walls_on_line` gives for one line. A round stops at the wall after them.
MAX_WALLS: Final = 4
# A stretch of solid shorter than this (units) is a touch, not a wall.
_GRAZE: Final = 0.01
# Two stretches of solid with less open space than this (units) between them are one wall.
_JOIN: Final = 0.1
# A packed field (`pack_fields`) keeps each height as a 16-bit integer count of this many units above its map's
# base height: a move reads half the bytes, and a height is at most half a step off.
HEIGHT_STEP: Final = 0.125
# The packed code of a slot with no floor, and the highest code (a roof above it is read at that height).
_NO_FLOOR: Final = int(np.iinfo(np.int16).min)
_TOP: Final = int(np.iinfo(np.int16).max)
# A packed field keeps this much room (units) over its highest floor below its highest code: a standing hull
# and every eye line between two bots on the field stay under a roof read at the top.
_HEADROOM: Final = 2 * STANCE_HEIGHTS[0]
# The parts of a blocked move a hull tries, largest first, when no whole move or slide fits.
_PARTS: Final = (0.5, 0.25, 0.125)


@dataclass(frozen=True)
class HullField:
    """`floors` (nx x ny x LAYERS, -inf where no floor) and `free` (the same shape) over the grid whose cell
    (0, 0) is at `origin` (x, y). `materials` (the same shape) holds, for each floor, the material code of the
    solid under it (`UNKNOWN_MATERIAL` where there is no floor), and is None for a field built without codes. A
    cell that is solid over the whole height window has one floor, at inf, with no free height: a cell with
    no floor at all is one where nothing is known. `sight` is what stops a view over the same box
    (`mapgen.sim.sightfield`), None for a field that only a mover reads.

    With doors that a player opens, `gates` holds them (`mapgen.sim.doors.DoorGates`) and `passage` is the field without
    them, which a hull moves against. The field itself keeps them closed, and so does `sight`. Without such doors both
    are None."""

    origin: npt.NDArray[np.float32]
    floors: npt.NDArray[np.float32]
    free: npt.NDArray[np.float32]
    materials: npt.NDArray[np.uint8] | None = None
    passage: HullField | None = None
    gates: Any = None
    sight: SightField | None = None


def hits_over(triangles: MeshTriangles, tile: TileHits, z_span: tuple[float, float]) -> FieldHits:
    """The hits of `field_over(triangles, tile, z_span)`."""
    return hits_over_many(triangles, [(tile, z_span)])[0]


def field_over(triangles: MeshTriangles, tile: TileHits, z_span: tuple[float, float]) -> HullField:
    """`build_field(triangles, tile.box, z_span, tile.cell)`, from the hits of `tile`."""
    return fields_from_hits([hits_over(triangles, tile, z_span)])[0]


def build_field(
    mesh: CollisionMesh | MeshTriangles, box: npt.NDArray[np.float64], z_span: tuple[float, float], cell: float = CELL
) -> HullField:
    """The field over `box` (min x, min y, max x, max y) from the mesh's triangles between the heights of
    `z_span`. Every face counts (player clip blocks a player as a wall does). Faces other than displacements
    bound closed solids and face out of them, so a floor under a crate (the crate's underside on it) has no
    room. Deterministic: the hits are sorted. Many fields over one mesh take its `mesh_triangles`."""
    from mapgen.sim.sightfield import build_sight_field  # noqa: PLC0415

    triangles = mesh if isinstance(mesh, MeshTriangles) else mesh_triangles(mesh)
    field = fields_from_hits([field_hits(triangles, box, z_span, cell)])[0]
    return replace(field, sight=build_sight_field(triangles, box, z_span, cell))


def _finish_field_from_layers(
    p: FieldHits, floors: npt.NDArray[np.float32], free: npt.NDArray[np.float32]
) -> HullField:
    """Attach materials, solid-from-top cells, and thin walls to `(floors, free)`."""
    materials = _floor_materials(p, floors)
    if p.full is not None and len(p.full):
        # A line that starts inside a solid and meets no floor below it is solid all the way.
        i, j = np.divmod(p.full, p.ny)
        closed = ~np.isfinite(floors[i, j]).any(axis=1)
        floors[i[closed], j[closed], 0] = np.inf
        if materials is not None and p.full_material is not None:
            materials[i[closed], j[closed], 0] = p.full_material[closed]
    if p.thin is not None:
        _stand_thin_walls(floors, free, p.thin, materials)
    return HullField(p.origin, floors, free, materials)


def _field_from_hits_one(p: FieldHits) -> HullField:
    """Build one `HullField` from its `FieldHits`."""
    floors = np.full((p.nx, p.ny, LAYERS), -np.inf, np.float32)
    free = np.zeros((p.nx, p.ny, LAYERS), np.float32)
    if len(p.rays):
        inner = np.zeros(len(p.rays), np.bool_) if p.inner is None else p.inner
        # Highest hit first; at one height, the faces that leave a solid before those that enter one.
        order = _hit_order(p.rays, p.faces, p.crossing[p.faces], p.heights)
        _fill_layers(
            floors=floors,
            free=free,
            rays=p.rays[order],
            heights=p.heights[order],
            faces=p.faces[order],
            crossing=p.crossing,
            walkable=p.walkable,
            ny=p.ny,
            inner=inner[order],
            from_area=lambda ray, floor: _area_distance(p, ray, floor),
        )
    return _finish_field_from_layers(p, floors, free)


def fields_from_hits(parts: Sequence[FieldHits]) -> list[HullField]:
    """The field of each of `parts`. On a GPU with Pallas-Triton available, sorts and scans all parts in
    batched device calls; on CPU, each part is sorted and scanned independently in memory-bounded batches
    across CPU threads so large tile runs keep peak host RAM strictly bounded."""
    if not parts:
        return []
    if gpu_hullfield_available() and any(len(p.rays) for p in parts):
        layers = fill_layers_batch_gpu(parts)
        return [_finish_field_from_layers(p, floors, free) for p, (floors, free) in zip(parts, layers, strict=True)]
    if len(parts) <= 1:
        return [_field_from_hits_one(p) for p in parts]
    n_workers = min(_tile_field_workers(), len(parts))
    if n_workers <= 1:
        return [_field_from_hits_one(p) for p in parts]
    out: list[HullField] = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for start in range(0, len(parts), n_workers):
            out.extend(pool.map(_field_from_hits_one, parts[start : start + n_workers]))
    return out


def device_grids_from_hits(
    parts: Sequence[FieldHits],
    *,
    pad_bucket: int = 1,
    flat: bool = False,
) -> list[tuple[Any, ...]]:
    """Build device-resident grid tuples for `parts`, keeping `(floors, free)` on GPU.

    On GPU with Pallas-Triton available (and when no floor material codes are requested), runs layer scan,
    solid-from-top marking, and thin-wall stamping directly on device so callers such as `hullroutes._walk_jobs`
    never copy `(floors, free)` back and forth between host and device. When `flat=True`, returns 6-tuples
    `(flat_floors, flat_free, origin, offset, nx, ny)` referencing the shared `(cells_pad, LAYERS)` flat buffers
    directly with zero 3D grid extraction or padding bloat. Otherwise returns 3-tuples `(floors, free, origin)`;
    when `pad_bucket > 1`, 3D grids are extracted directly into `(nx_pad, ny_pad, LAYERS)` multiples of
    `pad_bucket` on device. Falls back to `fields_from_hits` on CPU.
    """
    if not parts:
        return []
    has_gpu_batch = parts[0]._gpu_batch is not None
    if (
        gpu_hullfield_available()
        and all(p.material is None for p in parts)
        and (has_gpu_batch or any(len(p.rays) for p in parts))
    ):
        return list(fill_fields_batch_gpu_device(parts, pad_bucket=pad_bucket, flat=flat))
    fields = fields_from_hits(parts)
    if flat or pad_bucket <= 1:
        return [(f.floors, f.free, f.origin) for f in fields]
    out: list[tuple[Any, ...]] = []
    for f in fields:
        nx, ny = f.floors.shape[:2]
        px, py = -nx % pad_bucket, -ny % pad_bucket
        if px or py:
            pad = ((0, px), (0, py), (0, 0))
            out.append((np.pad(f.floors, pad, constant_values=-np.inf), np.pad(f.free, pad), f.origin))
        else:
            out.append((f.floors, f.free, f.origin))
    return out


def pack_fields(
    floors: npt.NDArray[np.float32], free: npt.NDArray[np.float32], origins: npt.NDArray[np.float32]
) -> tuple[npt.NDArray[np.int16], npt.NDArray[np.float32]]:
    """The fields of several maps (map first: floors, free heights and corners) packed for the device: one table
    (map, x, y, layer, 2) holding each floor and the roof over it (floor plus free height) side by side, as counts
    of `HEIGHT_STEP` above each map's base height, `_NO_FLOOR` where there is no floor; and each corner with the
    base height as a third entry. A cell's floors and roofs are next to each other, so a read of a cell touches
    one stretch of memory, not one in each of two tables. The base is a whole unit near the middle of the map's
    floors, so a floor on the step's grid is kept exactly; any other height is at most half a step off. Raises
    `ValueError` when a map's floors span more than the codes hold."""
    has = np.isfinite(floors)
    solid = np.isposinf(floors)
    bases = np.zeros(len(floors), np.float64)
    for m in range(len(floors)):
        if has[m].any():
            lo, hi = float(floors[m][has[m]].min()), float(floors[m][has[m]].max())
            bases[m] = round((lo + hi) / 2)
            if max(bases[m] - lo, hi + _HEADROOM - bases[m]) / HEIGHT_STEP > _TOP:
                raise ValueError(f"the floors of map {m} span {hi - lo:.0f} units, more than a packed field holds")
    base = bases[:, None, None, None]
    floor_codes = np.where(has, np.round((np.where(has, floors, 0.0) - base) / HEIGHT_STEP), _NO_FLOOR)
    roofs = np.where(has, floors.astype(np.float64) + free, 0.0)
    roof_codes = np.where(has, np.clip(np.round((roofs - base) / HEIGHT_STEP), _NO_FLOOR + 1, _TOP), _NO_FLOOR)
    # A solid cell's floor at infinity is packed as the highest code, above every bot.
    floor_codes, roof_codes = np.where(solid, _TOP, floor_codes), np.where(solid, _TOP, roof_codes)
    corners = np.concatenate([origins.astype(np.float32), bases.astype(np.float32)[:, None]], axis=1)
    return np.stack([floor_codes, roof_codes], axis=-1).astype(np.int16), corners


def _extent(floors: Any) -> tuple[int, int]:
    """The number of cells along x and y of a field's floors, or of a packed field's table (`pack_fields`)."""
    shape = floors.shape[:-1] if floors.dtype == jnp.int16 else floors.shape
    return shape[-3], shape[-2]


def _heights(floors: Any, free: Any, at: Any, origin: Any) -> tuple[Any, Any]:
    """The floors and free heights of the cells `at` of a field: read as they are, or, when `free` is `None`,
    unpacked from the floor and roof codes of a packed field's table `floors` (`pack_fields`) with the base
    height `origin[2]`."""
    if free is not None:
        return floors[at], free[at]
    codes = floors[at]
    floor_codes, top = codes[..., 0], codes[..., 1]
    floor = jnp.where(floor_codes == _NO_FLOOR, -jnp.inf, origin[2] + floor_codes.astype(jnp.float32) * HEIGHT_STEP)
    room = (top.astype(jnp.int32) - floor_codes.astype(jnp.int32)).astype(jnp.float32) * HEIGHT_STEP
    return floor, room


def _fits(grid: tuple[Any, ...], z: Any, xy: Any, height: Any, rise: Any) -> tuple[Any, Any]:
    """Whether a hull of `height` with its feet near `z` fits with its centre at `xy`, and the floor it then
    stands on: the highest floor under the footprint at most `rise` above `z`. `grid` is a field's floors, free
    heights and origin, or the floors and free heights of several maps (map first), the origin and the map, or a
    flat-indexed 6-tuple `(flat_floors, flat_free, origin, offset, nx, ny)`; the fields may be packed
    (`pack_fields`: the table in place of the floors, and `None` in place of the free heights)."""
    span = round(2 * HULL_HALF_WIDTH / CELL) + 1
    if len(grid) == 6:
        floors, free, origin, offset, nx, ny = grid
        base = jnp.floor((xy - HULL_HALF_WIDTH - origin[:2]) / CELL).astype(jnp.int32) + 1
        ii = base[0] + jnp.arange(span)
        jj = base[1] + jnp.arange(span)
        inside = ((ii >= 0) & (ii < nx))[:, None] & ((jj >= 0) & (jj < ny))[None, :]
        near = (origin[0] + ii * CELL <= xy[0] + HULL_HALF_WIDTH)[:, None] & (
            origin[1] + jj * CELL <= xy[1] + HULL_HALF_WIDTH
        )[None, :]
        ci = jnp.clip(ii, 0, jnp.maximum(nx - 1, 0))[:, None]
        cj = jnp.clip(jj, 0, jnp.maximum(ny - 1, 0))[None, :]
        flat_idx = jnp.minimum(offset + ci * ny + cj, jnp.int32(floors.shape[0] - 1))
        f, room = floors[flat_idx], free[flat_idx]
    else:
        floors, free, origin = grid[:3]
        nx, ny = _extent(floors)
        base = jnp.floor((xy - HULL_HALF_WIDTH - origin[:2]) / CELL).astype(jnp.int32) + 1
        ii = base[0] + jnp.arange(span)
        jj = base[1] + jnp.arange(span)
        inside = ((ii >= 0) & (ii < nx))[:, None] & ((jj >= 0) & (jj < ny))[None, :]
        # The grid points under the footprint: the window of `span` points may reach past its far side.
        near = (origin[0] + ii * CELL <= xy[0] + HULL_HALF_WIDTH)[:, None] & (
            origin[1] + jj * CELL <= xy[1] + HULL_HALF_WIDTH
        )[None, :]
        cells = (jnp.clip(ii, 0, nx - 1)[:, None], jnp.clip(jj, 0, ny - 1)[None, :])
        # A grid of several maps (a fourth entry, the map's index) is read in place: slicing out the map's field
        # first lets XLA copy the whole field for every bot.
        at = cells if len(grid) == 3 else (grid[3], *cells)
        f, room = _heights(floors, free, at, origin)
    f = jnp.where(inside[..., None], f, -jnp.inf)
    reach = (f <= z + rise) & near[..., None]
    support = jnp.max(jnp.where(reach, f, -jnp.inf))
    # A floor that rises into the hull (above what the hull can reach, below its top) is a wall.
    wall = jnp.any((f > z + rise) & (f < support + height) & near[..., None])
    # In each cell, the floor the hull's feet are over and the roof above it.
    under = jnp.where(reach, f, -jnp.inf)
    layer = jnp.argmax(under, axis=-1)
    floor = jnp.max(under, axis=-1)
    roof = floor + jnp.take_along_axis(room, layer[..., None], axis=-1)[..., 0]
    low = jnp.any(jnp.isfinite(floor) & (roof < support + height + CLEARANCE))
    # A cell with no floor in reach is solid up to its lowest floor, or open to nothing.
    solid = jnp.any(~jnp.isfinite(floor) & near)
    return ~solid & ~wall & ~low & jnp.all(inside | ~near), support


def stands_at(grid: tuple[Any, ...], point: Any, height: Any) -> jax.Array:
    """Whether a hull of `height` with its feet at `point` (3) stands there: it fits, and the floor under it is
    at most a step below its feet, so it does not fall on its first move."""
    ok, support = _fits(grid, point[2], point[:2], height, STEP_HEIGHT)
    result: jax.Array = ok & jnp.isfinite(support) & (point[2] - support <= STEP_HEIGHT)
    return result


def body_fits(grid: tuple[Any, ...], point: Any) -> jax.Array:
    """Whether a player with its feet at `point` (3) fits there in each stance (one bool for each of
    `STANCE_HEIGHTS`)."""
    result: jax.Array = jnp.stack([_fits(grid, point[2], point[:2], h, STEP_HEIGHT)[0] for h in STANCE_HEIGHTS])
    return result


def hull_move(grid: tuple[Any, ...], start: Any, end: Any, height: Any, rise: Any = STEP_HEIGHT) -> jax.Array:
    """Where a hull of `height` that stands at `start` (feet, 3) and moves toward `end` (x and y used) ends
    the tick, on the field `grid` (its floors, free heights and origin): the whole move, else the move along x
    only, else along y only, else a part of the move (`_PARTS`, so a hull comes up close to a wall), else
    `start`, with its feet on the floor there. A `start` that does not fit itself lets the whole move through."""
    return _move_by(grid, start, end[:2] - start[:2], height, rise)


def _tries(start: Any, delta: Any) -> jax.Array:
    """The points (x and y) a hull at `start` moving by `delta` tries, best first: the whole move, along x, along
    y, the parts of the move (`_PARTS`), and `start`."""
    return jnp.stack(
        [
            start[:2] + delta,
            start[:2] + delta * jnp.array([1.0, 0.0]),
            start[:2] + delta * jnp.array([0.0, 1.0]),
            *(start[:2] + delta * part for part in _PARTS),
            start[:2],
        ]
    )


def _move_by(grid: tuple[Any, ...], start: Any, delta: Any, height: Any, rise: Any = STEP_HEIGHT) -> jax.Array:
    """`hull_move` from `start` by `delta` (x and y)."""
    tries = _tries(start, delta)
    ok, floor = jax.vmap(lambda xy: _fits(grid, start[2], xy, height, rise))(tries)
    return _picked(start, tries, ok, floor)


def _picked(start: Any, tries: Any, ok: Any, floor: Any) -> jax.Array:
    """Where a hull at `start` ends among its `tries`, given whether each fits (`ok`) and its floor."""
    # A slide with nothing along its axis goes nowhere: it must not win over a part of the move.
    moves = jnp.any(tries != start[:2], axis=-1).at[-1].set(True)
    stuck = ~ok[-1]
    ok = ok & moves
    ok = ok.at[0].set(ok[0] | stuck)
    pick = jnp.argmax(ok)
    xy = jnp.where(ok[pick], tries[pick], start[:2])
    z = jnp.where(ok[pick] & jnp.isfinite(floor[pick]), floor[pick], start[2])
    result: jax.Array = jnp.concatenate([xy, z[None]])
    return result


# A tick whose whole move is blocked or slides is moved again as this many equal parts, each from where the last
# ended: a corner that one long move cannot get round, the engine's short moves can.
SUBSTEPS: Final = 2
# A whole move that ends this near (units) its target was not blocked.
_FREE_SLACK: Final = 1e-2


def _split_move(grid: tuple[Any, ...], start: Any, end: Any, height: Any, substeps: int) -> jax.Array:
    """The `substeps` moves of an equal part of the move from `start` toward `end`, each from where the last
    ended. Unrolled, not a loop: a loop on the device would read the field again on every pass."""
    part = (end[:2] - start[:2]) / substeps
    here = start
    for _ in range(substeps):
        here = _move_by(grid, here, part, height)
    result: jax.Array = here
    return result


# The tries of the split move's first part that are tries of the whole move too: a half (`SUBSTEPS` 2) of the
# move scaled by a part is the whole move scaled by half that part, exactly, since both are powers of two.
# Index pairs (first part's try, whole move's try) in `_tries` order.
_SHARED: Final = ((0, 3), (3, 4), (4, 5), (6, 6))
_OWN: Final = (1, 2, 5)


def _whole_move(grid: tuple[Any, ...], start: Any, end: Any, height: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`hull_move` from `start` toward `end`, with whether each of its tries fits and its floor, which the
    split move's first part reuses (`_split_rest`)."""
    tries = _tries(start, end[:2] - start[:2])
    ok, floor = jax.vmap(lambda xy: _fits(grid, start[2], xy, height, STEP_HEIGHT))(tries)
    return _picked(start, tries, ok, floor), ok, floor


def _split_rest(grid: tuple[Any, ...], start: Any, end: Any, height: Any, tested: tuple[Any, Any]) -> jax.Array:
    """`_split_move` (`SUBSTEPS` parts) from `start` toward `end`, given whether each of the whole move's tries
    fits and its floor (`tested`, from `_whole_move`): the first part tests only the footprints the whole move
    did not, 10 footprints, not 14."""
    ok, floor = tested
    part = (end[:2] - start[:2]) / SUBSTEPS
    first_tries = _tries(start, part)
    own_ok, own_floor = jax.vmap(lambda xy: _fits(grid, start[2], xy, height, STEP_HEIGHT))(
        first_tries[jnp.array(_OWN)]
    )
    order = [0] * len(first_tries)
    for mine, theirs in _SHARED:
        order[mine] = theirs
    for k, mine in enumerate(_OWN):
        order[mine] = ok.shape[0] + k
    pick = jnp.array(order)
    here = _picked(start, first_tries, jnp.concatenate([ok, own_ok])[pick], jnp.concatenate([floor, own_floor])[pick])
    for _ in range(SUBSTEPS - 1):
        here = _move_by(grid, here, part, height)
    return here


# The share of a batch's bots whose split move runs in the usual case: in a GPU profile of level-0 training about
# a fifth of the bots were blocked in each step. A step with more blocked bots runs the split move for every bot.
_SPLIT_SHARE: Final = 0.25


def hull_move_substeps(grid: tuple[Any, ...], start: Any, end: Any, height: Any, substeps: int = SUBSTEPS) -> jax.Array:
    """`hull_move` from `start` toward `end`, and when that move does not reach `end` (a wall blocked it or it
    slid), the `substeps` moves of an equal part of it instead, each from where the last ended. A free move ends
    where `hull_move` puts it."""
    whole = hull_move(grid, start, end, height)
    stepped = _split_move(grid, start, end, height, substeps)
    free = jnp.linalg.norm(whole[:2] - end[:2]) <= _FREE_SLACK
    result: jax.Array = jnp.where(free, whole, stepped)
    return result


def hull_moves(  # noqa: PLR0917
    floors: Any,
    free: Any,
    map_ids: Any,
    origins: Any,
    starts: Any,
    ends: Any,
    heights: Any,
    active: Any,
) -> jax.Array:
    """`hull_move_substeps` for a batch of bots (leading axis): bot i moves from `starts[i]` toward `ends[i]` on
    map `map_ids[i]`'s field (`floors`, `free`, origin `origins[i]`; a packed table and `None`, as `_fits`
    takes them). The `active` bots whose whole move did not reach its end take the `SUBSTEPS` split move; the
    others keep the whole move.

    Every bot makes the whole move. The split move runs for a fixed number of rows (`_SPLIT_SHARE` of the
    bots), filled with the blocked bots, so its footprints are not tested for the bots that throw it away; a step
    with more blocked bots runs it for every bot. Both are one pass of fused kernels with no device loop: a loop's
    condition goes to the host on every pass on a GPU. Each bot ends where `hull_move_substeps` alone puts it,
    whatever the other bots do."""
    bots = starts.shape[0]

    def whole(m: Any, origin: Any, start: Any, end: Any, height: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _whole_move((floors, free, origin, m), start, end, height)

    moved, ok, floor = jax.vmap(whole)(map_ids, origins, starts, ends, heights)
    blocked = active & (jnp.linalg.norm(moved[:, :2] - ends[:, :2], axis=-1) > _FREE_SLACK)

    def split(m: Any, origin: Any, move: tuple[Any, Any, Any], tested: tuple[Any, Any]) -> jax.Array:
        return _split_rest((floors, free, origin, m), *move, tested)

    rows = max(1, math.ceil(bots * _SPLIT_SHARE))

    def few() -> jax.Array:
        # Rows past the blocked bots repeat bot 0: each computes the same place, and only a blocked bot keeps it.
        picked = jnp.nonzero(blocked, size=rows, fill_value=0)[0]
        args = (map_ids, origins, (starts, ends, heights), (ok, floor))
        some: jax.Array = moved.at[picked].set(jax.vmap(split)(*jax.tree.map(lambda a: a[picked], args)))
        return some

    def every() -> jax.Array:
        stepped: jax.Array = jax.vmap(split)(map_ids, origins, (starts, ends, heights), (ok, floor))
        return stepped

    stepped = jax.lax.cond(jnp.sum(blocked) <= rows, few, every)
    result: jax.Array = jnp.where(blocked[:, None], stepped, moved)
    return result


# The engine's fall limits (`server_srv.so`, sha256 `HULL_SOURCE_SHA256`): the ConVar defaults
# `mp_fall_speed_fatal` "720" and `sv_gravity` "800". A fall lands at sqrt(2 * gravity * height), so a drop
# higher than this kills a player.
FATAL_FALL_SPEED: Final = 720.0
GRAVITY: Final = 800.0
FATAL_DROP: Final = FATAL_FALL_SPEED**2 / (2 * GRAVITY)
# The engine's fall damage (`CINSRules::FlPlayerFallDamage` at 0x239130 and `FallingDamageForSpeed` at 0x239090 of
# the same library): the health lost on landing at speed v is `FULL_HEALTH * (v - SAFE) / (FATAL - SAFE)`, none at or
# below the safe speed. The ConVar defaults are `mp_fall_speed_safe` "560" and `mp_fall_speed_fatal` "720"
# (`mp_fall_damage_threshold` "0" drops no damage). A landing at the fatal speed costs a full health.
SAFE_FALL_SPEED: Final = 560.0
FALL_FULL_HEALTH: Final = 100.0
# The highest drop that costs no health: landing at the safe speed.
SAFE_DROP: Final = SAFE_FALL_SPEED**2 / (2 * GRAVITY)


def fall_damage(speed: Any) -> jax.Array:
    """The health a player loses landing at downward `speed` (units a second), by the engine's rule."""
    return jnp.maximum(speed - SAFE_FALL_SPEED, 0.0) * (FALL_FULL_HEALTH / (FATAL_FALL_SPEED - SAFE_FALL_SPEED))


def drop_damage(drop: Any) -> jax.Array:
    """The health a player loses falling `drop` units from rest and landing at once (the rule of `fall_step`
    without the time in the air): none for a drop of a stair step or less, else `fall_damage` at the speed of
    contact, `sqrt(2 * GRAVITY * drop)`."""
    height = jnp.maximum(drop, 0.0)
    return jnp.where(height > STEP_HEIGHT, fall_damage(jnp.sqrt(2.0 * GRAVITY * height)), 0.0)


def fall_step(z: Any, speed: Any, floor: Any, dt: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One tick of a hull's fall: its feet at height `z`, falling at `speed` (downward, units a second, 0 on the
    ground), with the ground `floor` under the place the move ended (the mover's height). Returns the feet height,
    the downward speed after the tick and the speed it landed at this tick (0 if it did not land).

    A hull whose floor is at most a step below stands on it. A lower floor is a fall: gravity (`GRAVITY`) adds to
    the speed each tick, the hull drops by the distance that covers (exact for constant gravity), and it lands on
    the tick that distance reaches the floor. The landing speed is the speed at contact, `sqrt(speed**2 + 2 *
    GRAVITY * gap)`, so it does not depend on the length of the tick."""
    gap = z - floor
    falling = (speed > 0.0) | (gap > STEP_HEIGHT)
    after = speed + GRAVITY * dt
    drop = (speed + after) / 2.0 * dt
    lands = falling & (drop >= gap)
    height = jnp.where(falling & ~lands, z - drop, floor)
    new_speed = jnp.where(falling & ~lands, after, 0.0)
    contact = jnp.sqrt(speed * speed + 2.0 * GRAVITY * jnp.maximum(gap, 0.0))
    return height, new_speed, jnp.where(lands, contact, 0.0)


# Length of one stride (units) when a hull is walked along a nav link to test it: half a cell, so no wall
# thinner than a cell is stepped over.
STRIDE: Final = CELL / 2


def link_passable(
    grid: tuple[Any, ...],
    start: Any,
    end: Any,
    height: Any,
    strides: int,
    *,
    reach: float = CELL,
    moves: Any = None,
) -> jax.Array:
    """Whether a standing hull walked from `start` toward `end` (feet, 3) on the field `grid` gets there in
    `strides` moves of `STRIDE`: it fits at `start` and after every move (it is never let out of solid
    space), climbs at most a stair step, survives every drop (`FATAL_DROP`), and ends within `reach` of `end` along the
    ground and at most a stair step from the floor a hull placed at `end` stands on. With `moves` (a traced count
    of at most `strides`), only that many of the moves are made and the rest leave the hull where it is, so a walk
    compiled for a longer length gives the result of a walk of `moves`."""

    def one(here: jax.Array, index: Any) -> tuple[jax.Array, jax.Array]:
        offset = end[:2] - here[:2]
        distance = jnp.linalg.norm(offset)
        move = offset * jnp.minimum(1.0, STRIDE / jnp.maximum(distance, 1e-6))
        target = here.at[:2].add(move)
        moved = hull_move(grid, here, target, height)
        # The mover lets a hull out of solid space; a link must not lead through it that way.
        fits, _ = _fits(grid, moved[2], moved[:2], height, 0.0)
        good = fits & (here[2] - moved[2] < FATAL_DROP)
        if moves is None:
            return moved, good
        made = index < moves
        return jnp.where(made, moved, here), good | ~made

    there, fitted = jax.lax.scan(one, start, None if moves is None else jnp.arange(strides), length=strides)
    starts, _ = _fits(grid, start[2], start[:2], height, STEP_HEIGHT)
    # On stairs the hull stands on the highest step under its footprint, above the area's own height: the
    # walk ends at the height a hull placed at `end` stands on.
    _, settled = _fits(grid, end[2], end[:2], height, STEP_HEIGHT)
    level = jnp.where(jnp.isfinite(settled), settled, end[2])
    close = jnp.linalg.norm((there - end)[:2]) <= reach
    result: jax.Array = close & (jnp.abs(there[2] - level) <= STEP_HEIGHT) & jnp.all(fitted) & starts
    return result


def hull_sight(grid: tuple[Any, ...], eye: Any, other: Any) -> jax.Array:
    """Whether the straight line from `eye` to `other` (points, 3) stays in open space of the field `grid`
    (floors, free heights and origin, as `hull_move` takes them): at each sample point, in the nearest cell,
    the height is between a floor and the roof over it. A cell with no floor at all is not read as a wall:
    nothing is known there. Without a wall in the field every line is clear."""
    result: jax.Array = hull_sights(grid, eye, other[None])[0]
    return result


def hull_sights(grid: tuple[Any, ...], eye: Any, ends: Any) -> jax.Array:
    """`hull_sight` from `eye` to each of `ends` (points, (k, 3)) that share one ground position and differ in
    height only. The lines then cross the same cells, so the cells are read once for all of them."""
    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    # No line inside the field is longer than its diagonal, so that many samples put one in every cell it
    # crosses, as the field has no finer detail: a thin wall of the field is never stepped over.
    samples = math.ceil(math.hypot(nx, ny)) + 1
    t = (jnp.arange(samples, dtype=jnp.float32) + 1.0) / (samples + 1.0)
    points = eye[:2] + (ends[0, :2] - eye[:2]) * t[:, None]
    cell = jnp.round((points - origin[:2]) / CELL).astype(jnp.int32)
    inside = (cell[:, 0] >= 0) & (cell[:, 0] < nx) & (cell[:, 1] >= 0) & (cell[:, 1] < ny)
    i, j = jnp.clip(cell[:, 0], 0, nx - 1), jnp.clip(cell[:, 1], 0, ny - 1)
    at = (i, j) if len(grid) == 3 else (grid[3], i, j)
    f, room = _heights(floors, free, at, origin)
    z = (eye[2] + (ends[:, 2:3] - eye[2]) * t[None, :])[..., None]
    open_here = jnp.any((f <= z) & (z <= f + room), axis=-1)
    known = jnp.any(f > -jnp.inf, axis=-1)
    clear: jax.Array = jnp.all(open_here | ~known | ~inside, axis=-1)
    return clear


def _boxes_solid(grid: tuple[Any, ...], points: Any) -> jax.Array:
    """Whether the box of the sight field `grid` (as `sightfield.lines_clear` takes it, for one map) at each of `points`
    (..., 3) is solid."""
    from mapgen.sim.sightfield import _WORD, RISE  # noqa: PLC0415

    solid, origin = grid
    nx, ny, words = solid.shape
    at = jnp.round((points[..., :2] - origin[:2]) / origin[3]).astype(jnp.int32)
    level = jnp.floor((points[..., 2] - origin[2]) / RISE).astype(jnp.int32)
    place = jnp.concatenate([at, level[..., None]], axis=-1)
    top = jnp.asarray([nx, ny, words * _WORD]) - 1
    inside = jnp.all((place >= 0) & (place <= top), axis=-1)
    i, j, level = jnp.moveaxis(jnp.clip(place, 0, top), -1, 0)
    hit = (solid[i, j, level // _WORD] >> (level % _WORD).astype(jnp.uint32)) & 1
    result: jax.Array = (hit == 1) & inside
    return result


def blast_lines(grid: tuple[Any, ...], view: Any, start: Any, ends: Any, reach: float) -> jax.Array:
    """Whether the line from a blast at `start` to each of `ends` (points, (k, 3)) meets no wall. A line longer than
    `reach` counts as closed.

    A wall is a place that both `hull_sight` and the sight field `view` (`sightfield.lines_clear`) read as solid. The
    hull field alone holds the player clip, which stops no blast, and has no air over a steep roof. The sight field
    alone takes the ground under a flat line for a wall. A blast lies on the floor, and a cell of the field holds one
    height for `CELL` units of ground. So the line starts above the floor of its own cell, and a floor blocks it only
    when it rises more than half a cell above it: a slope is no cover, and all real cover is higher."""
    from mapgen.sim.sightfield import RISE  # noqa: PLC0415

    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    samples = math.ceil(reach / CELL) + 1

    def cells(points: jax.Array) -> tuple[Any, Any, Any]:
        cell = jnp.round((points - origin[:2]) / CELL).astype(jnp.int32)
        inside = (cell[..., 0] >= 0) & (cell[..., 0] < nx) & (cell[..., 1] >= 0) & (cell[..., 1] < ny)
        i, j = jnp.clip(cell[..., 0], 0, nx - 1), jnp.clip(cell[..., 1], 0, ny - 1)
        return (*_heights(floors, free, (i, j) if len(grid) == 3 else (grid[3], i, j), origin), inside)

    own, _, inside = cells(start[None, :2])
    ground = jnp.max(jnp.where(inside[:, None] & (own <= start[2] + STEP_HEIGHT), own, -jnp.inf))
    start = start.at[2].set(jnp.maximum(start[2], ground + 1.0))
    line = ends - start
    length = jnp.linalg.norm(line, axis=-1)
    share = (jnp.arange(samples, dtype=jnp.float32) + 1.0) / (samples + 1.0)
    points = start + line[:, None] * share[None, :, None]
    f, room, inside = cells(points[..., :2])
    z = points[..., 2:]
    open_here = jnp.any((f - CELL / 2 <= z) & (z <= f + room), axis=-1)
    solid = ~open_here & jnp.any(jnp.isfinite(f), axis=-1) & inside
    # A box of the sight field can stand up to half its height out of a flat floor: read it from one box up.
    solid &= _boxes_solid(view, points.at[..., 2].max(start[2] + RISE))
    return (length <= reach) & ~jnp.any(solid, axis=1)


def players_on_line(start: Any, ends: Any, feet: Any, heights: Any, solid: Any) -> jax.Array:
    """Whether the line from `start` to each of `ends` (points, (k, 3)) meets the hull of another player than the
    k-th: players at `feet` ((k, 3)) of `heights` (k), those that count marked in `solid` (k)."""
    half = jnp.asarray([HULL_HALF_WIDTH, HULL_HALF_WIDTH, 0.0])
    low, high = feet - half, feet + half + heights[:, None] * jnp.asarray([0.0, 0.0, 1.0])
    line = ends - start
    line = jnp.where(jnp.abs(line) < 1e-6, 1e-6, line)[:, None]  # k x 1 x 3
    one, two = (low - start) / line, (high - start) / line  # k x k x 3
    enter = jnp.max(jnp.minimum(one, two), axis=-1)
    leave = jnp.min(jnp.maximum(one, two), axis=-1)
    meets = (jnp.maximum(enter, 0.0) <= jnp.minimum(leave, 1.0)) & solid[None] & ~jnp.eye(len(feet), dtype=jnp.bool_)
    result: jax.Array = jnp.any(meets, axis=1)
    return result


class Walls(NamedTuple):
    """The walls on a line, nearest first, in `max_walls` slots. `material` is each wall's code, `entry` the
    distance from the shooter to where the line goes in (inf in an empty slot) and `thickness` the distance from
    there to where it comes out (0 in an empty slot). `held` is the number of filled slots. A round stops at
    the distance `stop_at`: the first wall of unknown material, or the wall after the last slot (inf: neither)."""

    material: jax.Array
    entry: jax.Array
    thickness: jax.Array
    held: jax.Array
    stop_at: jax.Array


@functools.partial(jax.jit, static_argnames=("max_walls",))
def walls_on_line(
    grid: tuple[Any, ...], materials: Any, shooter: Any, target: Any, max_walls: int = MAX_WALLS
) -> Walls:
    """The `Walls` that the straight line from `shooter` to `target` (points, 3) crosses in the field `grid` (as
    `hull_sight` takes it). `materials` is `HullField.materials` (map first for a grid of several maps), or None:
    every wall is then unknown.

    Solid is what `hull_sight` reads as solid, but every cell the line crosses is read over the exact length of
    the line in it, not at sample points. So the field's cells set the accuracy: a wall is at least one cell
    (`CELL`) thick. A wall that two materials make has the code at its entry, and is unknown when any part of it
    is. A line that ends inside a solid has that wall end at the target."""
    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    delta = target - shooter
    length = jnp.linalg.norm(delta)

    def crossings(axis: int, cells: int) -> jax.Array:
        lines = origin[axis] + (jnp.arange(cells + 1, dtype=jnp.float32) - 0.5) * CELL
        step = jnp.where(jnp.abs(delta[axis]) < 1e-6, 1e-6, delta[axis])
        return jnp.clip((lines - shooter[axis]) / step, 0.0, 1.0)

    # The line cut at every cell border: parts of it (as shares of its length), each in one cell.
    cuts = jnp.sort(jnp.concatenate([jnp.zeros(1), crossings(0, nx), crossings(1, ny), jnp.ones(1)]))
    first, last = cuts[:-1], cuts[1:]
    middle = shooter[:2] + delta[:2] * ((first + last) / 2)[:, None]
    cell = jnp.round((middle - origin[:2]) / CELL).astype(jnp.int32)
    inside = (cell[:, 0] >= 0) & (cell[:, 0] < nx) & (cell[:, 1] >= 0) & (cell[:, 1] < ny)
    i, j = jnp.clip(cell[:, 0], 0, nx - 1), jnp.clip(cell[:, 1], 0, ny - 1)
    at = (i, j) if len(grid) == 3 else (grid[3], i, j)
    f, room = _heights(floors, free, at, origin)
    codes = jnp.zeros(f.shape, jnp.uint8) if materials is None else materials[at]
    has = f > -jnp.inf
    # The solid spans of a cell, lowest first: under each floor, and above the last one (of unknown material).
    edge = jnp.full((len(first), 1), jnp.inf)
    low = jnp.concatenate([-edge, jnp.where(has, f + room, jnp.inf)], axis=1)
    high = jnp.concatenate([jnp.where(has, f, jnp.inf), edge], axis=1)
    codes = jnp.concatenate([jnp.where(has, codes, UNKNOWN_MATERIAL), jnp.zeros((len(first), 1), jnp.uint8)], axis=1)
    za, zb = shooter[2] + delta[2] * first[:, None], shooter[2] + delta[2] * last[:, None]
    rise = jnp.where(jnp.abs(delta[2]) < 1e-3, 1e-3, delta[2])
    one, two = (low - shooter[2]) / rise, (high - shooter[2]) / rise
    enter = jnp.clip(jnp.minimum(one, two), first[:, None], last[:, None])
    leave = jnp.clip(jnp.maximum(one, two), first[:, None], last[:, None])
    # A cell with no floor at all is not read as a wall, as in `hull_sight`.
    solid = (low < jnp.maximum(za, zb)) & (high > jnp.minimum(za, zb)) & (jnp.any(has, axis=1) & inside)[:, None]
    solid &= (leave - enter) * length > _GRAZE

    def along(values: jax.Array) -> jax.Array:
        """`values` of the spans in the order the line meets them: a falling line meets the highest first."""
        return jnp.where(delta[2] < 0, values[:, ::-1], values).ravel()

    enter, leave, solid, codes = along(enter), along(leave), along(solid), along(codes)
    reached = jax.lax.cummax(jnp.where(solid, leave, -1.0))
    before = jnp.concatenate([-jnp.ones(1), reached[:-1]])
    start = solid & ((enter - before) * length > _JOIN)
    number = jnp.cumsum(start) - 1
    # Slot `max_walls` takes every wall past the slots, and the one after it every part that is not solid.
    slot = jnp.where(solid, jnp.minimum(number, max_walls), max_walls + 1)
    slots = max_walls + 2
    entry = jnp.full(slots, jnp.inf).at[slot].min(enter * length)
    exit_ = jnp.zeros(slots).at[slot].max(leave * length)
    code = jnp.zeros(slots, jnp.uint8).at[slot].max(jnp.where(start, codes, UNKNOWN_MATERIAL))
    unknown = jnp.zeros(slots, jnp.bool_).at[slot].max(solid & (codes == UNKNOWN_MATERIAL))
    used = jnp.arange(max_walls)
    count = jnp.minimum(jnp.sum(start), max_walls)
    filled = used < count
    stop_at = jnp.minimum(jnp.min(jnp.where(unknown[:max_walls], entry[:max_walls], jnp.inf)), entry[max_walls])
    return Walls(
        jnp.where(unknown[:max_walls], UNKNOWN_MATERIAL, code[:max_walls]),
        jnp.where(filled, entry[:max_walls], jnp.inf),
        jnp.where(filled, exit_[:max_walls] - entry[:max_walls], 0.0),
        count,
        stop_at,
    )


# Bot against bot. The engine (`server_srv.so`, sha256 `HULL_SOURCE_SHA256`) makes a player solid to another's
# movement by contents: `CINSPlayer::PlayerSolidMask` (0x2829d0) puts the player contents (0x2000000) and the
# mover's own team bit (0x800 for team 2, 0x1000 for team 3) in the mask of a move. The trace asks the player it
# hits through `CINSPlayer::ShouldCollide` (0x282890): for the player collision groups (5 and 8) a hit player
# blocks only when the mask holds the other team's bit, so enemies block each other and teammates pass through
# each other, and a hit player whose `m_iPlayerFlags` has bit 0x80 set (in his spawn zone,
# `CINSPlayer::InSpawnZone` at 0x283960) blocks no one. `CINSRules::ShouldCollide` (0x22ea80) passes player
# against player on to the base rules, which collide. A hit player's box stops the move as a wall does.
# Not modelled: the spawn-zone exemption (a caller with spawn zones clears `solid` for those bots), and a rare
# special link between two players (a handle at +0x1d30 of a player held by a global object) that also
# turns the collision off.


def hull_penetration(a: Any, b: Any, height_a: Any, height_b: Any) -> jax.Array:
    """How deep the hull at `a` (feet, (..., 3)) reaches into the hull at `b`: the smaller of the two ground
    overlaps of the boxes, or 0 when they do not overlap (boxes that only touch, or one above the other)."""
    depth = 2 * HULL_HALF_WIDTH - jnp.abs(a[..., :2] - b[..., :2])
    vertical = (a[..., 2] < b[..., 2] + height_b) & (b[..., 2] < a[..., 2] + height_a)
    result: jax.Array = jnp.where(vertical & jnp.all(depth > 0.0, axis=-1), jnp.min(depth, axis=-1), 0.0)
    return result


def head_floor(at: Any, start_z: Any, others: Any, other_heights: Any, enemy: Any) -> jax.Array:
    """The height a falling hull at `at` (feet, (..., 3)) lands on when it ends the step over an `enemy` hull at
    `others` (same shape; `other_heights` and `enemy` drop the last axis): the top of his box, when the boxes
    overlap on the ground and the top is no higher than the height `start_z` the faller started the step at.
    `-inf` when there is no such enemy. A hull that started above an enemy's head lands on it, never in it."""
    near = jnp.all(jnp.abs(at[..., :2] - others[..., :2]) < 2 * HULL_HALF_WIDTH, axis=-1)
    top = others[..., 2] + other_heights
    result: jax.Array = jnp.where(enemy & near & (top <= start_z + 1e-3), top, -jnp.inf)
    return result


def _clear_of(
    tries: Any, start: Any, height: Any, others: Any, other_heights: Any, *, enemy: Any, swept: Any = None
) -> jax.Array:
    """Whether each of `tries` (batch x tries x 3) for bots that stand at `start` (batch x 3) keeps clear of the
    `enemy` bots among `others` (batch x bots x 3): it reaches no deeper into any of them than the start does, so
    a bot that overlaps an enemy (a spawn on top of him) may walk out but never further in. Nor may it pass
    through him: its offset from his centre along the line between the two (in x and y) keeps its sign. With
    `swept` (batch x tries), the box of a try is that tall from its feet, so it covers the height range a fall
    sweeps through."""
    reach = height[:, None, None] if swept is None else swept[:, :, None]
    deep = hull_penetration(tries[:, :, None], others[:, None], reach, other_heights[:, None])
    now = hull_penetration(start[:, None], others, height[:, None], other_heights)
    line = start[:, None, :2] - others[..., :2]
    along = jnp.sum((tries[:, :, None, :2] - others[:, None, ..., :2]) * line[:, None], axis=-1)
    same_side = (now[:, None] <= 0.0) | (along > 0.0) | jnp.all(line == 0.0, axis=-1)[:, None]
    ok = ((deep <= now[:, None]) & same_side) | ~enemy[:, None]
    result: jax.Array = jnp.all(ok, axis=-1)
    return result


def players_move(
    starts: Any,
    ends: Any,
    heights: Any,
    teams: Any,
    solid: Any,
    *,
    world: Callable[[jax.Array, jax.Array], jax.Array],
) -> jax.Array:
    """Where the bots of a batch of episodes (batch x bots x 3) end a step when they block their enemies, as the
    engine's players do. Bot i moves from `starts` toward `ends` with a hull of `heights` (batch x bots);
    `teams` (batch x bots) are their teams, and a bot that is not `solid` (dead, not spawned) neither blocks nor
    is blocked. `world(starts, ends)` moves every bot against the map and returns where it ends (the hull mover).

    The engine moves one player after another, each against the others where they stand then; so does this:
    bot i is tested against the bots before it at their new places and the bots after it at their starts. A move
    into an enemy is cut first, as a wall cuts it: the whole move, else the slide along x, then along y, then a
    part of the move, else none. The world then moves the cut move, and a bot whose world move would still end in
    an enemy (a wall turned its slide into him) stays where it was. So bots that start apart never overlap.
    The cost is two box tests per pair of bots and try: O(bots squared) per episode, vectorised over the batch."""
    places, _floors = _players_pass(starts, ends, heights, teams, solid, world=world, fall=None)
    return places


def players_fall(
    starts: Any,
    ends: Any,
    heights: Any,
    teams: Any,
    solid: Any,
    *,
    world: Callable[[jax.Array, jax.Array], jax.Array],
    air_height: Callable[[int, jax.Array, jax.Array], jax.Array],
    falls: Any,
) -> tuple[jax.Array, jax.Array]:
    """`players_move` for bots that can fall: the places (batch x bots x 3, the world's) and the floor each bot
    falls against this step (batch x bots). The caller applies the fall to that floor with the function behind
    `air_height`, so the height it gives a bot is the height this pass tested it at.

    `air_height(i, z, floor)` is the feet height bot i ends the step at when it starts at `z` (batch x 1) over
    `floor` (batch x tries); `falls` (batch x bots) marks the bots that can be in the air (the others end at
    the world's height, their floor). A falling bot's floor is the floor under its place: under the world's
    move, or under its start when an enemy holds it there. If it ends over an enemy whose head it started
    above, it lands on his head (`head_floor`): the floor is the higher of the two. It is tested over the whole
    height it sweeps, from its end height up to its start height plus its own height. So an enemy far below
    does not hold it, one at its height does, and one it falls onto is landed on, never entered. The bots after
    it are tested against it at its end height, whether it moved or was held."""
    return _players_pass(starts, ends, heights, teams, solid, world=world, fall=(air_height, falls))


def _players_pass(
    starts: Any,
    ends: Any,
    heights: Any,
    teams: Any,
    solid: Any,
    *,
    world: Callable[[jax.Array, jax.Array], jax.Array],
    fall: tuple[Callable[[int, jax.Array, jax.Array], jax.Array], Any] | None,
) -> tuple[jax.Array, jax.Array]:
    """The two passes of `players_move` (cut, then kept), with the fall of `players_fall` in the second."""
    bots = starts.shape[1]
    enemy = (teams[:, :, None] != teams[:, None, :]) & solid[:, :, None] & solid[:, None, :]

    def sequential(
        targets: Any, tries_of: Callable[[int, Any], Any], start_floor: Any = None
    ) -> tuple[jax.Array, jax.Array]:
        placed: jax.Array = starts
        floors: jax.Array = starts[..., 2]
        shown: jax.Array = starts  # where the others are tested: a falling bot at its end height
        for i in range(bots):
            tries = tries_of(i, targets)
            seen, reach, floor = tries, None, tries[..., 2]
            if fall is not None and start_floor is not None:
                air_height, falls = fall
                z0 = starts[:, i, None, 2]
                # The last try is the start: a held bot falls to the floor under it, not to its start height.
                under = tries[..., 2].at[:, -1].set(start_floor[:, i])
                head = jnp.max(
                    head_floor(tries[:, :, None], z0[..., None], shown[:, None], heights[:, None], enemy[:, i, None]),
                    axis=-1,
                )
                floor = jnp.where(falls[:, i, None], jnp.maximum(under, head), tries[..., 2])
                end = jnp.where(falls[:, i, None], air_height(i, z0, floor), tries[..., 2])
                seen = tries.at[..., 2].set(end)
                # The box spans the height swept from the end up to the start, less a thousandth so that a box
                # that only touches the top of the sweep (a bot standing on the head it left) is not hit.
                reach = heights[:, i, None] + jnp.maximum(z0 - end - 1e-3, 0.0)
            ok = _clear_of(seen, starts[:, i], heights[:, i], shown, heights, enemy=enemy[:, i], swept=reach)
            pick = jnp.argmax(ok.at[:, -1].set(True), axis=-1)  # the last try, the start, is always allowed
            placed = placed.at[:, i].set(jnp.take_along_axis(tries, pick[:, None, None], axis=1)[:, 0])
            shown = shown.at[:, i].set(jnp.take_along_axis(seen, pick[:, None, None], axis=1)[:, 0])
            floors = floors.at[:, i].set(jnp.take_along_axis(floor, pick[:, None], axis=1)[:, 0])
        return placed, floors

    def cut(i: int, targets: Any) -> jax.Array:
        start, end = starts[:, i], targets[:, i]
        delta = end - start
        slide_x = jnp.concatenate([end[:, :1], start[:, 1:2], end[:, 2:]], axis=-1)
        slide_y = jnp.concatenate([start[:, :1], end[:, 1:2], end[:, 2:]], axis=-1)
        parts = [start + part * delta for part in _PARTS]
        return jnp.stack([end, slide_x, slide_y, *parts, start], axis=1)

    def kept(i: int, targets: Any) -> jax.Array:
        return jnp.stack([targets[:, i], starts[:, i]], axis=1)

    moved = world(starts, sequential(ends, cut)[0])
    if fall is None:
        return sequential(moved, kept)
    # The floor under each bot's start, for a bot an enemy holds there in the air.
    return sequential(moved, kept, world(starts, starts)[..., 2])
