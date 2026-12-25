"""The solids that a bullet meets: a hull field that knows how thin a wall is.

A hull field (`mapgen.sim.hullfield`) casts one vertical line down each cell of 8 units. A wall of 4 units is then 8
thick or not there at all, by where it stands. A hull does not care, but a rifle's round goes through about 4 units of
anything solid, so for a round that decides every thin wall, door and pane.

`round_field` starts from the hull field of the faces that stop a round and builds again each cell that the top of a
thin solid reaches: every solid of the cell with the share of the cell's ground that it covers. A line that goes `d`
units through the cell then goes `d` x share through the solid. For a line across a wall the sum over its cells is the
thickness of the wall, at any angle and wherever the wall stands on the grid. A line along a wall, in the same cells
but beside it, would lose power too, so a caller asks the sight field first whether the line is open.

`HullField.materials` of such a field holds both: the material code in the low byte and the share, in 255ths, in the
high byte (`pack`). `mapgen.sim.bullet_pierce.solid_on_line` reads them."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullfield
from mapgen.sim.hullfield import CELL, UNKNOWN_MATERIAL, HullField, MeshTriangles

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

# A top narrower than this (units, seen from above) belongs to a thin solid. It is two cells, so that a wall as thick as
# a cell gets its true thickness too.
THIN: Final = 2 * CELL
# The most solids that a cell keeps, the lowest first. A frame, a fence of boards or a shelf over a floor has more than
# the floors that a hull can stand on (`hullfield.LAYERS`), and a round does not meet a solid that finds no place. More
# places cost each read of a line time and find few more walls.
LAYERS: Final = 5
# Faces that look up or down less than this are walls and cover no ground.
_FLAT: Final = 0.05
# Faces of one cell this close in height (units) are one surface.
_SAME: Final = 2.0
# Two solids fill as much of a cell when their shares differ by no more than this.
_ALIKE: Final = 0.1
# The least share of a cell worth keeping.
_LEAST: Final = 1.0 / 255
# Pairs of a triangle and a cell in one block.
_BLOCK: Final = 1 << 18
# Set in the code of a solid that sight passes: glass that no round breaks. Material codes are below it.
CLEAR: Final = 128


@dataclass(frozen=True)
class FieldWithRounds(HullField):
    """A hull field that also holds what a bullet meets over the same box (`round_field`), with its doors closed."""

    rounds: HullField | None = None


def with_rounds(field: HullField, rounds: HullField) -> FieldWithRounds:
    return FieldWithRounds(**{f.name: getattr(field, f.name) for f in fields(HullField)}, rounds=rounds)


def solids_of(field: HullField) -> HullField:
    """What a bullet meets: the field for rounds of `field`, or `field` itself when it has none."""
    rounds = getattr(field, "rounds", None)
    return field if rounds is None else rounds


def with_layers(field: HullField, layers: int) -> HullField:
    """`field` with room for `layers` floors in each cell. The added ones are empty, as those that a cell lacks."""
    more = [(0, 0), (0, 0), (0, layers - field.floors.shape[-1])]
    if not more[-1][1]:
        return field
    codes, unknown = field.materials, UNKNOWN_MATERIAL
    if codes is not None and codes.dtype == np.uint16:
        unknown = pack(UNKNOWN_MATERIAL, 1.0)
    return replace(
        field,
        floors=np.pad(field.floors, more, constant_values=-np.inf),
        free=np.pad(field.free, more),
        materials=None if codes is None else np.pad(codes, more, constant_values=unknown),
    )


def has_clear(field: HullField) -> bool:
    """Whether a round can meet a solid of `field` on a line that is open to sight."""
    return field.materials is not None and bool((field.materials & CLEAR).any())


def costs(by_code: Any) -> tuple[Any, Any]:
    """The power that a unit of each code of a field takes from a round, from that of each material code (256): on a
    line that is shut, and on one that is open to sight, where only solids that sight passes count."""
    plain = np.asarray(by_code)[:CLEAR]
    return np.concatenate([plain, plain]), np.concatenate([np.zeros_like(plain), plain])


def pack(code: Any, share: Any) -> npt.NDArray[np.uint16]:
    """The entry of a solid of material `code` that covers `share` (0 to 1) of its cell. No solid has the share 0."""
    part = np.clip(np.round(np.asarray(share, np.float64) * 255), 1, 255).astype(np.uint16)
    return np.asarray(part << 8 | np.asarray(code, np.uint16), np.uint16)


def covered(tri: Floats, middle: Floats, half: float) -> Floats:
    """The area of each triangle (N x 3 x 2, seen from above) inside the square of half width `half` about its `middle`
    (N x 2)."""
    points = tri - middle[:, None]
    for axis in (0, 1):
        for side in (-half, half):
            # Each edge gets the point where it crosses the side. With every point outside then moved onto the side, the
            # parts outside have no area.
            after = np.roll(points, -1, axis=1)
            run = after[..., axis] - points[..., axis]
            flat = np.abs(run) < 1e-12
            at = np.clip((side - points[..., axis]) / np.where(flat, 1.0, run), 0.0, 1.0)
            cut = points + (after - points) * np.where(flat, 0.0, at)[..., None]
            points = np.stack([points, cut], axis=2).reshape(len(tri), -1, 2)
            inside = np.minimum if side > 0 else np.maximum
            points[..., axis] = inside(points[..., axis], side)
    after = np.roll(points, -1, axis=1)
    area: Floats = 0.5 * np.abs((points[..., 0] * after[..., 1] - points[..., 1] * after[..., 0]).sum(axis=1))
    return area


class _Cells:
    """The grid of a field, and the triangles that lie over its cells."""

    def __init__(self, field: HullField) -> None:
        self.corner = np.asarray(field.origin, np.float64)
        self.nx, self.ny = field.floors.shape[:2]

    def under(self, triangles: MeshTriangles, ids: Ints, wanted: npt.NDArray[np.bool_] | None) -> tuple[Ints, Ints]:
        """The pairs of a triangle of `ids` and a cell (flat index) that its bounds reach; only cells of `wanted`."""
        half = CELL / 2
        first = np.maximum(np.ceil((triangles.lo[ids, :2] - half - self.corner) / CELL).astype(np.int64), 0)
        last = np.floor((triangles.hi[ids, :2] + half - self.corner) / CELL).astype(np.int64)
        size = np.maximum(np.minimum(last, [self.nx - 1, self.ny - 1]) - first + 1, 0)
        count = size[:, 0] * size[:, 1]
        ends = np.cumsum(count)
        owners, cells = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
        start = 0
        while start < len(ids):
            # As many triangles as fill a block, and at least one.
            stop = max(int(np.searchsorted(ends, (ends[start - 1] if start else 0) + _BLOCK, "right")), start + 1)
            rows = np.repeat(np.arange(start, stop), count[start:stop])
            offset = np.arange(len(rows)) - np.repeat(ends[start:stop] - count[start:stop], count[start:stop])
            offset += ends[start - 1] if start else 0
            i, j = first[rows, 0] + offset // size[rows, 1], first[rows, 1] + offset % size[rows, 1]
            cell = i * self.ny + j
            keep = slice(None) if wanted is None else wanted[cell]
            owners.append(ids[rows[keep]])
            cells.append(cell[keep])
            start = stop
        return np.concatenate(owners), np.concatenate(cells)

    def middle(self, cell: Ints) -> Floats:
        return self.corner + np.stack(np.divmod(cell, self.ny), axis=1) * CELL


class _Surfaces:
    """The up- or down-facing surfaces over some cells, one row for each height of a cell: the cell, the height, the
    share of the cell that it covers and the material of its largest face. Sorted by cell, then height."""

    def __init__(self, cells: _Cells, triangles: MeshTriangles, owner: Ints, cell: Ints, *, top: bool) -> None:
        middle, tri = cells.middle(cell), triangles.tri
        area = np.zeros(len(owner))
        low, high = np.zeros(len(owner)), np.zeros(len(owner))
        for start in range(0, len(owner), _BLOCK):
            part = slice(start, start + _BLOCK)
            faces = tri[owner[part]]
            area[part] = covered(faces[:, :, :2], middle[part], CELL / 2)
            low[part], high[part] = hullfield._heights_in_cells(faces, middle[part], CELL / 2)
        share = area / CELL**2
        real = share >= _LEAST
        height = (high if top else low)[real]
        cell, share, owner = cell[real], share[real], owner[real]
        order = np.lexsort((height, cell))
        cell, height, share, owner = cell[order], height[order], share[order], owner[order]
        fresh = np.ones(len(cell), np.bool_)
        fresh[1:] = (cell[1:] != cell[:-1]) | (height[1:] > height[:-1] + _SAME)
        at = np.flatnonzero(fresh)
        self.cell, self.height, self.share = cell[at], height[at], np.zeros(len(at))
        self.code = np.full(len(at), UNKNOWN_MATERIAL, np.uint8)
        if len(at) == 0:
            return
        self.height = (np.maximum if top else np.minimum).reduceat(height, at)
        self.share = np.minimum(np.add.reduceat(share, at), 1.0)
        if triangles.material is not None:
            group = np.cumsum(fresh) - 1
            largest = np.lexsort((share, group))
            self.code = triangles.material[owner[largest[np.append(at[1:], len(cell)) - 1]]]


def round_field(triangles: MeshTriangles, box: Floats, z_span: tuple[float, float]) -> HullField:
    """The field of the solids that `triangles` bound over `box`, between the heights of `z_span`, for a round."""
    field = hullfield.fields_from_hits([hullfield.field_hits(triangles, box, z_span)])[0]
    codes = np.zeros(field.floors.shape, np.uint8) if field.materials is None else field.materials
    more = [(0, 0), (0, 0), (0, LAYERS - field.floors.shape[-1])]
    field = replace(
        field,
        floors=np.pad(field.floors, more, constant_values=-np.inf),
        free=np.pad(field.free, more),
        materials=np.pad(pack(codes, 1.0), more, constant_values=pack(UNKNOWN_MATERIAL, 1.0)),
    )
    built = _with_thin_solids(field, triangles, z_span)
    assert built.materials is not None
    # No cell reads the places that none of them fills.
    used = max(int(np.isfinite(built.floors).any(axis=(0, 1)).sum()), 1)
    return replace(
        built, floors=built.floors[..., :used], free=built.free[..., :used], materials=built.materials[..., :used]
    )


def _with_thin_solids(field: HullField, triangles: MeshTriangles, z_span: tuple[float, float]) -> HullField:
    hi = triangles.hi
    normals = np.cross(triangles.tri[:, 1] - triangles.tri[:, 0], triangles.tri[:, 2] - triangles.tri[:, 0])
    up = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
    # Faces over the window count: the top of a high wall is there.
    seen = (np.abs(up) > _FLAT) & (hi[:, 2] >= z_span[0])
    level = ~triangles.sheet & seen
    # Terrain has one side, wound either way, and is solid below.
    upward = np.where(triangles.sheet, seen, level & (up > 0))
    cells = _Cells(field)
    thin = np.flatnonzero(level & (up > 0) & (hullfield._shadow_width(triangles.tri) < THIN))
    _, reached = cells.under(triangles, thin, None)
    # The hull field keeps few solids in a cell, so one that is full may have lost some.
    full = np.isfinite(field.floors).sum(axis=-1).reshape(-1) >= hullfield.LAYERS
    wanted = full.copy()
    wanted[reached] = True
    tops = _Surfaces(cells, triangles, *cells.under(triangles, np.flatnonzero(upward), wanted), top=True)
    bottoms = _Surfaces(cells, triangles, *cells.under(triangles, np.flatnonzero(level & (up < 0)), wanted), top=False)
    # A cell that no solid covers in part keeps its line.
    wanted = full
    wanted[tops.cell[tops.share < 1.0 - _LEAST]] = True
    floors, free = field.floors.reshape(-1, LAYERS).copy(), field.free.reshape(-1, LAYERS).copy()
    assert field.materials is not None
    entries = field.materials.reshape(-1, LAYERS).copy()
    keep = wanted[tops.cell]
    cell, top, share, code = tops.cell[keep], tops.height[keep], tops.share[keep], tops.code[keep]
    if len(cell) == 0:
        return field
    # A solid reaches down to the lowest underside between it and the solid below.
    lift = float(max(np.ptp(np.concatenate([top, bottoms.height])), 1.0)) * 4
    base = float(min(top.min(), bottoms.height.min(initial=np.inf)))
    key = bottoms.cell * lift + (bottoms.height - base)
    below = np.append(-np.inf, top[:-1])
    below[np.append(True, cell[1:] != cell[:-1])] = -np.inf
    under = np.searchsorted(key, cell * lift + np.maximum(below - base, 0.0) - _SAME)
    held = under < len(key)
    at = np.minimum(under, max(len(key) - 1, 0))
    found = held & (bottoms.cell[at] == cell) & (bottoms.height[at] < top) if len(key) else held
    bottom = np.where(found, np.maximum(bottoms.height[at], below), below) if len(key) else below
    # A round cannot tell a floor from the plinth on it: solids that lie on each other and fill as much of the cell are
    # one, with the lowest underside.
    on_next = (cell[1:] == cell[:-1]) & (code[1:] == code[:-1]) & (bottom[1:] - top[:-1] <= _SAME)
    on_next &= np.abs(share[1:] - share[:-1]) <= _ALIKE
    bottom = bottom[np.append(True, ~on_next)]
    highest = np.append(~on_next, True)
    cell, top, share, code = cell[highest], top[highest], share[highest], code[highest]
    # The lowest solids of a cell fill its layers, as many as there are.
    layer = np.arange(len(cell)) - np.searchsorted(cell, cell)
    fits = layer < LAYERS
    cell, top, share, code, layer, bottom = (x[fits] for x in (cell, top, share, code, layer, bottom))
    old_top = np.where(np.isfinite(floors), floors + free, -np.inf).max(axis=1)
    floors[wanted], free[wanted], entries[wanted] = -np.inf, 0.0, pack(UNKNOWN_MATERIAL, 1.0)
    floors[cell, layer] = top
    entries[cell, layer] = pack(code, share)
    last = np.append(cell[1:] != cell[:-1], True)
    room = np.append(bottom[1:], 0.0) - top
    # Over the highest solid the room goes as far as the line of the hull field found it.
    free[cell, layer] = np.where(
        last, np.where(old_top[cell] > top, old_top[cell] - top, hullfield.OPEN), np.maximum(room, 0.0)
    )
    shape = field.floors.shape
    return replace(field, floors=floors.reshape(shape), free=free.reshape(shape), materials=entries.reshape(shape))


def round_triangles(mesh: CollisionMesh) -> MeshTriangles:
    """The faces of `mesh` that stop a round or take its power, with their materials. A round passes player clip, fences
    and grates. It also passes a pane that breaks: only the round that breaks it loses damage in the game, and nothing
    breaks here."""
    keep = ~(mesh.clip_faces | mesh.grate_faces | mesh.pane_faces)
    codes = np.where(mesh.glass_faces, mesh.face_materials | CLEAR, mesh.face_materials)
    faces = np.asarray(mesh.faces, np.int64)[keep]
    tri = np.asarray(mesh.vertices, np.float64)[faces]
    return MeshTriangles(
        tri,
        tri.min(axis=1),
        tri.max(axis=1),
        np.asarray(mesh.sheet_faces, np.bool_)[keep],
        codes[keep].astype(np.uint8),
        mesh,
        clip=False,
        width=hullfield._side_widths(faces, tri),
        own=keep,
    )


__all__ = [
    "CLEAR",
    "THIN",
    "FieldWithRounds",
    "costs",
    "covered",
    "has_clear",
    "pack",
    "round_field",
    "round_triangles",
    "solids_of",
    "with_layers",
    "with_rounds",
]
