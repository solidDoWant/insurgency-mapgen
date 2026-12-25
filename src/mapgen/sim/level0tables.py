"""The tables of the maps a level-0 configuration plays: area centres, links, sight, floors and hull fields,
padded to one shape and built once per set of maps as device arrays (`map_tables`). Compiled programs take
them as an argument, so every program shares one copy."""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import breakage, foliage, hullfield, hullroutes, hurt, lowcover, roundfield, sightfield, water
from mapgen.sim.curriculum import TERRAIN_KINDS
from mapgen.sim.doors import DoorGates, all_gates, gates_of
from mapgen.sim.mapkeys import hurts_of
from mapgen.sim.micromaps import MicroMap
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import LINK_SAMPLES, SIGHT_GRID, Region, RegionSource, floor_at
from mapgen.sim.terrain import edge_terrain

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mapgen.sim.level0env import Level0Config
    from mapgen.sim.map import SimMap
    from mapgen.sim.spawnpoints import HurtVolume

logger = logging.getLogger(__name__)

# The walkable ground is the strip along each link and the disc at each centre, this share of the median
# link length wide on each side: the same ground the replay player draws.
GROUND_HALF_WIDTH: Final = 0.275


def _half_width(m: MicroMap | Region) -> float:
    spans = sorted(
        float(np.linalg.norm(m.centers[a][:2] - m.centers[b][:2])) for a, near in enumerate(m.neighbors) for b in near
    )
    return GROUND_HALF_WIDTH * (spans[len(spans) // 2] if spans else 100.0)


def _terrain_array(maps: tuple[MicroMap | Region, ...], degree: int, areas: int) -> np.ndarray:
    """For each map, area and neighbour slot, the index in `TERRAIN_KINDS` of the edge there; -1 where no edge."""
    out = np.full((len(maps), areas, degree), -1, np.int8)
    for i, m in enumerate(maps):
        kinds = getattr(m, "edge_kinds", {})
        for a, near in enumerate(m.neighbors):
            for slot, b in enumerate(near):
                delta = np.asarray(m.centers[b], float) - np.asarray(m.centers[a], float)
                kind = edge_terrain(kinds.get((a, b), "walk"), float(delta[2]), float(np.hypot(delta[0], delta[1])))
                out[i, a, slot] = TERRAIN_KINDS.index(kind)
    return out


def _edge_table(terrain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each terrain kind, the flat indices (into `terrain`) of its edges, padded with 0, and how many there
    are: drawing an edge of a kind is then one random index, not a scan of every edge of every map."""
    kinds = len(TERRAIN_KINDS)
    flat = terrain.reshape(-1)
    counts = np.asarray([int((flat == k).sum()) for k in range(kinds)], np.int32)
    table = np.zeros((kinds, max(1, int(counts.max()))), np.int32)
    for k in range(kinds):
        table[k, : counts[k]] = np.flatnonzero(flat == k)
    return table, counts


def table_shape(config: Level0Config) -> tuple[int, int]:
    """The areas and neighbour slots each map's table of the configuration is padded to."""
    maps = config.maps()
    areas = max(*(len(m.centers) for m in maps), config.min_areas or 0)
    degree = max(*(len(n) for m in maps for n in m.neighbors), config.min_degree or 0)
    return areas, degree


def hull_cells(config: Level0Config) -> tuple[int, int]:
    """The cells along x and y each map's hull field of the configuration is padded to."""
    floors = _hull_arrays(config.maps(), config.region_sources, config.min_hull_cells, config.low_cover)[0]
    return floors.shape[1], floors.shape[2]


def _map_arrays(
    maps: tuple[MicroMap | Region, ...],
    areas: int,
    degree: int,
    sources: Mapping[str, RegionSource] | None = None,
    low_cover: bool = False,
) -> tuple[np.ndarray, ...]:
    centers = np.zeros((len(maps), areas, 3), np.float32)
    neighbors = np.full((len(maps), areas, degree), -1, np.int32)
    counts = np.zeros(len(maps), np.int32)
    # A micro-map is open ground: every area sees every other.
    visible = np.ones((len(maps), areas, areas), np.bool_)
    bounds = np.zeros((len(maps), areas, 4), np.float32)
    sight = np.ones((len(maps), areas, areas, SIGHT_GRID, SIGHT_GRID), np.bool_)
    floors = np.zeros((len(maps), areas, SIGHT_GRID, SIGHT_GRID), np.float32)
    link_floors = np.zeros((len(maps), areas, degree, LINK_SAMPLES), np.float32)
    along = np.linspace(0.0, 1.0, LINK_SAMPLES, dtype=np.float32)
    for i, m in enumerate(maps):
        centers[i, : len(m.centers)] = m.centers
        # Without a mesh the floor of a link runs straight from one centre height to the other.
        heights = np.asarray(m.centers, np.float32)[:, 2]
        for a, near in enumerate(m.neighbors):
            for j, b in enumerate(near):
                link_floors[i, a, j] = heights[a] + (heights[b] - heights[a]) * along
        floors[i, : len(m.centers)] = np.asarray(m.centers, np.float32)[:, 2, None, None]
        counts[i] = len(m.centers)
        for a, near in enumerate(m.neighbors):
            neighbors[i, a, : len(near)] = near
        if isinstance(m, Region):
            n = len(m.centers)
            region_visible, region_sight = m.visible, m.sight
            if low_cover and sources is not None and region_sight is not None and sources[m.map_name].mesh is not None:
                # The wall hides what it stands in front of, so the sight tables are cast through it too.
                region_visible, region_sight = _covered_sight(m, sources[m.map_name])
            visible[i, :n, :n] = region_visible
            if region_sight is None or m.bounds is None:
                sight[i, :n, :n] = region_visible[:, :, None, None]
            else:
                sight[i, :n, :n] = region_sight
                bounds[i, :n] = m.bounds
                if m.floors is not None:
                    floors[i, :n] = m.floors
            if m.link_floors is not None:
                for a, near in enumerate(m.neighbors):
                    link_floors[i, a, : len(near)] = m.link_floors[a, : len(near)]
    half_width = np.asarray([_half_width(m) for m in maps], np.float32)
    terrain = _terrain_array(maps, degree, areas)
    return centers, neighbors, counts, visible, bounds, sight, half_width, terrain, floors, link_floors


# The sight tables of regions cast through their cover, by region name and its areas.
_COVERED_SIGHT: dict[tuple[str, tuple[int, ...], str], tuple[np.ndarray, np.ndarray]] = {}


def _covered_sight(m: Region, source: RegionSource) -> tuple[np.ndarray, np.ndarray]:
    key = (m.name, m.area_ids, source.digest)
    if key not in _COVERED_SIGHT:
        _COVERED_SIGHT[key] = lowcover.covered_sight(m, source)
    return _COVERED_SIGHT[key]


# The hull fields built in this process, by region name: a field depends only on the region and its mesh.
_FIELDS: dict[tuple[Any, ...], hullfield.HullField] = {}
# The gathered triangles of the last mesh of each stock map, with the mesh they were gathered from.
_TRIANGLES: dict[str, tuple[object, hullfield.MeshTriangles]] = {}


def _triangles(map_name: str, mesh: CollisionMesh) -> hullfield.MeshTriangles:
    """The triangles of `mesh`, gathered once for all the regions cut from its map."""
    kept = _TRIANGLES.get(map_name)
    if kept is None or kept[0] is not mesh:
        kept = (mesh, hullfield.mesh_triangles(mesh, materials=mesh.face_materials))
        _TRIANGLES[map_name] = kept
    return kept[1]


def _field_with_doors(
    sim: SimMap,
    mesh: CollisionMesh,
    triangles: hullfield.MeshTriangles,
    *,
    box: np.ndarray,
    span: tuple[float, float],
    cover: np.ndarray | None = None,
    view: bool = False,
) -> hullfield.HullField:
    """The field of `triangles` (those of `mesh` and of `cover`) over `box`. Where a door of `sim` that a player opens
    reaches into it, it also holds the door's times and the field without the doors, which a hull moves against. Where
    something on it breaks, it holds the breakables (`breakage.breakables_in`). With `view` it also holds the grid that
    the bots of a batch look through (`sightfield.with_view`)."""
    solids = roundfield.round_triangles(mesh)
    if cover is not None:
        solids = lowcover.with_cover(solids, cover)
    built = roundfield.with_rounds(
        hullfield.build_field(triangles, box, span), roundfield.round_field(solids, box, span)
    )
    if view:
        built = sightfield.with_view(built, triangles, box, span)
    gates = gates_of(sim, (*box[:2], span[0]), (*box[2:], span[1]))
    if gates is None:
        return breakage.with_breakables(
            built, breakage.breakables_of(sim, mesh, triangles, built, span), breakage.places_of(sim)
        )
    bare = hullroutes.without_doors(sim, mesh)
    open_mesh = hullfield.mesh_triangles(bare, materials=bare.face_materials)
    if cover is not None:
        open_mesh = lowcover.with_cover(open_mesh, cover)
    passage = hullfield.build_field(open_mesh, box, span)
    # The bots walk on the field without the doors, so what is open behind a broken window is read there too.
    table = breakage.breakables_of(sim, mesh, open_mesh, passage, span)
    return breakage.with_breakables(replace(built, passage=passage, gates=gates), table, breakage.places_of(sim))


def region_hull_field(
    region: Region, source: RegionSource | None, low_cover: bool = False, *, view: bool = False
) -> hullfield.HullField | None:
    """The hull field of `region`, cut from its source's collision mesh over the region's bounds and kept for the
    next call; None when the source has no mesh or the region no bounds. Level 0's tables and level 1's ray ring
    read the same field. With `view` the kept field gets the grid that the bots of a batch look through too
    (`sightfield.with_view`), which level 0 does not read."""
    mesh = None if source is None else source.mesh
    m, bounds = region, region.bounds
    if mesh is None or bounds is None:
        return None
    assert source is not None
    plants = foliage.key_of(mesh)
    key: tuple[Any, ...] = (m.name, m.area_ids, source.digest, source.sim.doors, breakage.facts_key(mesh), plants)
    if low_cover:
        key += ("cover",)
    kept = _FIELDS.get(key)
    if kept is None or (view and (kept.sight is None or kept.sight.view is None)):
        box = np.concatenate([bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)]).astype(np.float64)
        box += np.array([-1.0, -1.0, 1.0, 1.0]) * hullfield.PAD
        span = (float(m.centers[:, 2].min()) - hullfield.PAD * 4, float(m.centers[:, 2].max()) + hullfield.PAD * 4)
        # The field depends only on the region and its mesh, so it is built on the host even when the
        # caller is being traced.
        with jax.ensure_compile_time_eval():
            triangles = _triangles(m.map_name, mesh)
            if low_cover:
                triangles = lowcover.with_cover(triangles, lowcover.cover_boxes(m))
            cover = lowcover.cover_boxes(m) if low_cover else None
            if kept is None:
                built = _field_with_doors(source.sim, mesh, triangles, box=box, span=span, cover=cover, view=view)
                field = foliage.in_field(built, mesh, box)
            else:
                field = sightfield.with_view(kept, triangles, box, span)
        _FIELDS[key] = field
    return _FIELDS[key]


def region_world(region: Region, source: RegionSource) -> SimMap:
    """The map of `source` cut to `region` as level 1 plays it: with the region, whose cast table is the coarse step
    of sight, and its hull field, which decides each eye line and stops the motor."""
    field = region_hull_field(region, source, view=True)
    return replace(region_sim_map(source.sim, region), region=region, hull_field=field)


def map_world(sim: SimMap, mesh: CollisionMesh) -> SimMap:
    """The whole map `sim` as level 2 plays it: with the hull field of `mesh` over all its areas, the ones outside
    the nav included, and its doors as the bots open them."""
    areas = (*sim.areas, *sim.climb_areas)
    corners = np.array([a.corners for a in areas], np.float64).reshape(-1, 3)
    pad = hullfield.PAD
    box = np.concatenate([corners[:, :2].min(axis=0) - pad, corners[:, :2].max(axis=0) + pad])
    span = (float(corners[:, 2].min()) - pad * 4, float(corners[:, 2].max()) + pad * 4)
    triangles = hullfield.mesh_triangles(mesh, materials=mesh.face_materials)
    field = _field_with_doors(sim, mesh, triangles, box=box, span=span, view=True)
    planted = foliage.in_field(field, mesh, box)
    return replace(breakage.with_objective_walls(sim, mesh), hull_field=planted)


# The words of a column of the shared sight field are a multiple of this (1024 units), so that the maps of two draws
# share the compiled step.
SIGHT_WORDS: Final = 8


def _hull_arrays(
    maps: tuple[MicroMap | Region, ...],
    sources: Mapping[str, RegionSource] | None,
    min_cells: tuple[int, int] | None = None,
    low_cover: bool = False,
    *,
    through_doors: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each map, its hull field padded to the largest (floors -inf past its end), its corner, and whether
    it has one: a region whose source has a collision mesh does, a micro-map does not. Then its sight field, padded
    with open space to the same cells and to a multiple of `SIGHT_WORDS` words, and that field's origin. With
    `through_doors` the fields are those without the doors that a player opens (`HullField.passage`)."""
    fields = [
        region_hull_field(m, None if sources is None else sources[m.map_name], low_cover)
        if isinstance(m, Region)
        else None
        for m in maps
    ]
    if through_doors:
        fields = [f if f is None or f.passage is None else f.passage for f in fields]
    nx = max([f.floors.shape[0] for f in fields if f is not None], default=1)
    ny = max([f.floors.shape[1] for f in fields if f is not None], default=1)
    if min_cells is not None:
        nx, ny = max(nx, min_cells[0]), max(ny, min_cells[1])
    floors = np.full((len(maps), nx, ny, hullfield.LAYERS), -np.inf, np.float32)
    free = np.zeros((len(maps), nx, ny, hullfield.LAYERS), np.float32)
    origin = np.zeros((len(maps), 2), np.float32)
    has = np.zeros(len(maps), np.bool_)
    views = [None if f is None else f.sight for f in fields]
    words = max([v.solid.shape[2] for v in views if v is not None], default=1)
    words = SIGHT_WORDS * math.ceil(words / SIGHT_WORDS) if any(v is not None for v in views) else 1
    solid = np.zeros((len(maps), nx, ny, words), np.uint32)
    sight_origin = np.zeros((len(maps), 4), np.float32)
    sight_origin[:, 3] = hullfield.CELL
    for i, (f, v) in enumerate(zip(fields, views, strict=True)):
        if f is not None and v is not None:
            solid[i, : v.solid.shape[0], : v.solid.shape[1], : v.solid.shape[2]] = v.solid
            sight_origin[i] = v.origin
            floors[i, : f.floors.shape[0], : f.floors.shape[1]] = f.floors
            free[i, : f.free.shape[0], : f.free.shape[1]] = f.free
            origin[i], has[i] = f.origin, True
    return floors, free, origin, has, solid, sight_origin


def _map_gates(maps: tuple[MicroMap | Region, ...], sources: Mapping[str, RegionSource] | None) -> DoorGates | None:
    """The doors that a player opens on each map, in a table as wide as the most of any source, so that two stages with
    the same sources have the same tables whatever regions they play."""
    if not sources:
        return None
    names = list(sources)
    # The last row has no door: it is that of the micro-maps.
    gates = all_gates([*(sources[n].sim for n in names), replace(sources[names[0]].sim, doors=())])
    if gates is None:
        return None
    rows = np.asarray([names.index(m.map_name) if isinstance(m, Region) else len(names) for m in maps])
    return DoorGates(*(leaf[rows] for leaf in gates))


def _round_arrays(
    maps: tuple[MicroMap | Region, ...], config: Level0Config, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """The fields that a round meets (`roundfield.solids_of`), padded to the cells of `shape` (that of the floors of
    `_hull_arrays`) and to the most solids in a cell: the packed heights, the corners (`hullfield.pack_fields`), the
    entry of each solid (`roundfield.pack`), of unknown material where the mesh has none, and whether a map has a solid
    that sight passes. None when no map has a field."""
    fields: dict[int, hullfield.HullField] = {}
    for i, m in enumerate(maps):
        if isinstance(m, Region) and config.region_sources is not None:
            field = region_hull_field(m, config.region_sources[m.map_name], config.low_cover)
            if field is not None:
                fields[i] = roundfield.solids_of(field)
    if not fields:
        return None
    shape = (*shape[:-1], max(field.floors.shape[-1] for field in fields.values()))
    floors, free = np.full(shape, -np.inf, np.float32), np.zeros(shape, np.float32)
    origin, clear = np.zeros((len(maps), 2), np.float32), np.zeros(len(maps), np.bool_)
    materials = np.full(shape, roundfield.pack(hullfield.UNKNOWN_MATERIAL, 1.0), np.uint16)
    for i, field in fields.items():
        x, y, z = field.floors.shape
        floors[i, :x, :y, :z], free[i, :x, :y, :z], origin[i] = field.floors, field.free, field.origin
        if field.materials is not None:
            whole = field.materials.dtype == np.uint8
            materials[i, :x, :y, :z] = roundfield.pack(field.materials, 1.0) if whole else field.materials
            clear[i] = roundfield.has_clear(field)
    return (*hullfield.pack_fields(floors, free, origin), materials, clear)


# The nav links a standing hull passes on each region's field, by region name, its areas and a digest of the field
# (area x neighbour slot). The same region on another mesh has another field, so another table.
_PASSABLE: dict[tuple[str, tuple[int, ...], bool, str], np.ndarray] = {}


def _field_digest(*field: np.ndarray) -> str:
    digest = hashlib.sha256()
    for part in field:
        array = np.ascontiguousarray(np.asarray(part))
        digest.update(f"{array.dtype}{array.shape}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def route_links(
    maps: tuple[MicroMap | Region, ...],
    neighbors: np.ndarray,
    hulls: tuple[np.ndarray, ...],
    *,
    ladders: bool = False,
    low_cover: bool = False,
) -> np.ndarray:
    """`neighbors` with the links a route may take: on a map with a hull field (`hulls`, from `_hull_arrays`),
    only the links `hullroutes.passable_links` keeps; the others become -1. A route needs the motor to follow it, and
    the motor cannot jump. With `ladders` (`Level0Config.ladder_training`) a ladder link stays: the bot climbs it
    (`level0env`), it does not walk it, so the hull walk does not judge it. Without, it goes."""
    floors, free, origin, has = hulls[:4]
    out = neighbors.copy()
    for i, m in enumerate(maps):
        if not has[i]:
            continue
        ladder = _ladder_slots(m, out.shape[2]) if ladders else None
        with jax.ensure_compile_time_eval():
            digest = _field_digest(floors[i], free[i], origin[i])
        key = (m.name, tuple(getattr(m, "area_ids", ())), low_cover, digest)
        if key not in _PASSABLE:
            # The table depends only on the region and its field, so it is computed on the host even when
            # the caller is being traced.
            with jax.ensure_compile_time_eval():
                _PASSABLE[key] = _passable(m, (floors[i], free[i], origin[i]))
            total = sum(len(near) for near in m.neighbors)
            removed = total - int(_PASSABLE[key].sum())
            logger.info("route links of %s: %d of %d removed (the hull cannot pass them)", m.name, removed, total)
        ok = _PASSABLE[key]
        if ladder is not None:
            ok = ok | ladder[: ok.shape[0], : ok.shape[1]]
        part = out[i, : ok.shape[0], : ok.shape[1]]
        out[i, : ok.shape[0], : ok.shape[1]] = np.where(ok, part, -1)
    return out


def _ladder_slots(m: MicroMap | Region, degree: int) -> np.ndarray:
    """A x D: whether each neighbour slot of `m` is a ladder link."""
    kinds = getattr(m, "edge_kinds", {})
    out = np.zeros((len(m.centers), degree), np.bool_)
    for a, near in enumerate(m.neighbors):
        for slot, b in enumerate(near):
            out[a, slot] = kinds.get((a, b)) == "ladder"
    return out


def ladder_ends(maps: tuple[MicroMap | Region, ...], areas: int, degree: int) -> np.ndarray:
    """For each map, area and neighbour slot that is a ladder link, its foot and its far end (M x A x D x 2 x 3);
    NaN elsewhere. The ends follow the batch core's rule, so a climb takes the
    same time in both: the foot is the border point of the area the bot leaves (the middle of the overlap of the
    two areas' rectangles, clipped into each), on that area's floor, and the far end is straight above or below it
    on the floor of the area it reaches. A map without rectangles uses the middle of the two centres."""
    out = np.full((len(maps), areas, degree, 2, 3), np.nan, np.float32)
    for i, m in enumerate(maps):
        ladder = _ladder_slots(m, degree)
        bounds = getattr(m, "bounds", None)
        floors = getattr(m, "floors", None)
        centers = np.asarray(m.centers, np.float64)
        for a, near in enumerate(m.neighbors):
            for slot, b in enumerate(near):
                if not ladder[a, slot]:
                    continue
                if bounds is None:
                    exit_xy = entry_xy = (centers[a, :2] + centers[b, :2]) / 2
                else:
                    src, dst = np.asarray(bounds[a], np.float64), np.asarray(bounds[b], np.float64)
                    middle = (np.maximum(src[:2], dst[:2]) + np.minimum(src[2:], dst[2:])) / 2
                    exit_xy = np.clip(middle, src[:2], src[2:])
                    entry_xy = np.clip(middle, dst[:2], dst[2:])
                foot_z = _floor_at(m, a, exit_xy, bounds, floors)
                top_z = _floor_at(m, b, entry_xy, bounds, floors)
                out[i, a, slot, 0] = (*exit_xy, foot_z)
                out[i, a, slot, 1] = (*exit_xy, top_z)
    return out


def _floor_at(m: MicroMap | Region, area: int, xy: np.ndarray, bounds: Any, floors: Any) -> float:
    """The floor height of `area` at `xy`: bilinear over its floor grid, or its centre height without one."""
    if bounds is None or floors is None:
        return float(m.centers[area][2])
    return floor_at(np.asarray(bounds[area]), floors[area], xy, float(m.centers[area][2]))


def _passable(m: MicroMap | Region, grid: tuple[np.ndarray, ...]) -> np.ndarray:
    degree = max((len(near) for near in m.neighbors), default=0)
    ok = np.zeros((len(m.centers), degree), np.bool_)
    slots = [(a, slot, b) for a, near in enumerate(m.neighbors) for slot, b in enumerate(near)]
    passes = hullroutes.passable_links(
        grid,
        np.asarray(m.centers, np.float32),
        [(a, b) for a, _, b in slots],
        None if getattr(m, "bounds", None) is None else np.asarray(getattr(m, "bounds"), np.float32),  # noqa: B009
    )
    for (a, slot, _), good in zip(slots, passes, strict=True):
        ok[a, slot] = good
    return ok


class MapTables(NamedTuple):
    """The tables of the maps a configuration plays, padded to one shape, as device arrays. `map_tables` builds
    them once for each set of maps; a compiled program takes them as an argument, so all programs share one copy
    instead of each holding its own as constants."""

    centers: Any  # M x A x 3
    links: Any  # M x A x D: the areas next to each area, -1 where none
    counts: Any  # M: the areas of each map
    visible: Any  # M x A x A
    bounds: Any  # M x A x 4
    sight: Any  # M x A x A x G x G
    half_width: Any  # M
    terrain: Any  # M x A x D: the terrain kind of each link a route may take, -1 elsewhere
    floors: Any  # M x A x G x G
    link_floors: Any  # M x A x D x LINK_SAMPLES
    hull_heights: Any  # M x X x Y x L x 2: the packed hull fields (`hullfield.pack_fields`)
    hull_origin: Any  # M x 3
    sight_solid: Any  # M x X x Y x W: what stops a view (`mapgen.sim.sightfield`)
    sight_origin: Any  # M x 4
    # The fields that a round meets (`mapgen.sim.roundfield`), every door closed: the heights, the corners, (M x X x Y x
    # L) the material code and the share of each solid, and (M) whether the map has glass that no round breaks. All None
    # without any field.
    round_heights: Any
    round_origin: Any
    round_materials: Any
    round_clear: Any
    has_hull: Any  # M
    routes: Any  # M x A x D: `links` with only the links a route may take (`route_links`)
    edge_table: Any  # the links of each terrain kind (`_edge_table`)
    edge_counts: Any
    # M x A x D x 2 x 3: the foot and the far end of each ladder link (`ladder_ends`), NaN off ladders. Without
    # `Level0Config.ladder_training` it is `NO_LADDER_ENDS`, so every table stays an array.
    ladder_ends: Any
    water: Any  # M x W x 2 x 3: the water boxes of each map (`mapgen.sim.water.boxes`)
    # The triggers that hurt on each map (`mapgen.sim.hurt.stacked`); None when no map of the sources has one.
    hurts: Any = None
    # The way through the doors that a player opens; None when no map of the sources has such a door.
    passage: Any = None
    # M x A: the share of missing light of each area (`mapgen.sim.settings.Darkness`), 0 on a map without light data.
    # None without `Level0Config.low_light` and when no area of the maps misses light.
    dark: Any = None
    # What breaks on each map (`breakage.Breakables`); None when no map of the sources has a breakable.
    breaking: Any = None


class Passage(NamedTuple):
    """The way through the doors that a player opens, of M maps: the packed hull fields without those doors, which the
    bots walk on, and the doors that hold them until they are open (`mapgen.sim.doors.walk_through`)."""

    heights: Any  # M x X x Y x L x 2
    origin: Any  # M x 3
    gates: Any  # `doors.DoorGates`, each with a leading M


# The ladder table of maps built without ladder training: one unused value, never read (the climb is gated on
# `Level0State.climb_link`).
NO_LADDER_ENDS: Final = np.full((1,), np.nan, np.float32)

# The tables built in this process, by the contents of the maps and the settings that shape them.
_TABLES: dict[tuple[Any, ...], MapTables] = {}


def map_tables(config: Level0Config) -> MapTables:
    """The tables of `config`'s maps on the device, built once for equal maps and settings even when the configs
    are new objects, and even when the caller is being traced."""
    maps = tuple(config.maps())
    shape = table_shape(config)
    dark = _dark_shares(maps, config)
    cache_key = (
        _maps_fingerprint(maps, config.region_sources),
        None if dark is None else dark.tobytes(),
        shape,
        config.region_sources is None,
        config.min_hull_cells,
        config.ladder_training,
        config.low_cover,
        # The digest of a source has no doors, and the door tables are as wide as the most of any source.
        tuple(source.sim.doors for source in (config.region_sources or {}).values()),
        tuple(
            None if source.mesh is None else breakage.facts_key(source.mesh)
            for source in (config.region_sources or {}).values()
        ),
    )
    kept = _TABLES.get(cache_key)
    if kept is not None:
        return kept
    with jax.ensure_compile_time_eval():
        arrays = _map_arrays(maps, *shape, config.region_sources, config.low_cover)
        hulls = _hull_arrays(maps, config.region_sources, config.min_hull_cells, config.low_cover)
        hull_heights, hull_origin = hullfield.pack_fields(*hulls[:3])
        rounds = _round_arrays(maps, config, hulls[0].shape)
        gates = _map_gates(maps, config.region_sources)
        passage, walked = None, hulls
        if gates is not None:
            # A route goes through a door that a player opens, so its links are judged without those doors. A closed
            # door still hides what is behind it: the sight field stays the one with the doors.
            walked = _hull_arrays(
                maps,
                config.region_sources,
                config.min_hull_cells,
                config.low_cover,
                through_doors=True,
            )
            passage = Passage(*hullfield.pack_fields(*walked[:3]), gates)
        routes = route_links(maps, arrays[1], walked, ladders=config.ladder_training, low_cover=config.low_cover)
        # A route starts on a drawn terrain kind only along a link it may take.
        terrain = np.where(routes >= 0, arrays[7], -1).astype(arrays[7].dtype)
        table, count_of = _edge_table(terrain)
        centers, neighbors, counts, visible, bounds, sight, half_width, _, floors, link_floors = arrays
        host = MapTables(
            centers=centers,
            links=neighbors,
            counts=counts,
            visible=visible,
            bounds=bounds,
            sight=sight,
            half_width=half_width,
            terrain=terrain,
            floors=floors,
            link_floors=link_floors,
            hull_heights=hull_heights,
            hull_origin=hull_origin,
            sight_solid=hulls[4],
            sight_origin=hulls[5],
            round_heights=None if rounds is None else rounds[0],
            round_origin=None if rounds is None else rounds[1],
            round_materials=None if rounds is None else rounds[2],
            round_clear=None if rounds is None else rounds[3],
            has_hull=hulls[3],
            routes=routes,
            edge_table=table,
            edge_counts=count_of,
            ladder_ends=ladder_ends(maps, *shape) if config.ladder_training else NO_LADDER_ENDS,
            passage=passage,
            breaking=_breaking(maps, config, hulls[0].shape[1:3]),
            water=water.boxes([_water_of(m, config.region_sources) for m in maps]),
            hurts=hurt.stacked(
                [_hurts_of(m, config.region_sources) for m in maps],
                [hurts_of(s.sim) for s in (config.region_sources or {}).values()],
            ),
            dark=dark,
        )
        # Only the device copy is kept: the host arrays are dropped when this returns.
        tables = jax.tree.map(lambda a: jax.device_put(np.asarray(a)), host)
        if rounds is not None and all(map(np.array_equal, rounds[:2], (hull_heights, hull_origin))):
            # No thin wall and no door on these maps: one copy serves both.
            tables = tables._replace(round_heights=tables.hull_heights, round_origin=tables.hull_origin)
    _TABLES[cache_key] = tables
    return tables


def _breaking(maps: tuple[MicroMap | Region, ...], config: Level0Config, cells: tuple[int, ...]) -> Any:
    """What breaks on each map, on the grid of `cells` that the hull fields are padded to."""
    sources = config.region_sources or {}
    size = breakage.table_size([s.sim for s in sources.values() if s.mesh is not None])
    fields = [
        region_hull_field(m, sources[m.map_name], config.low_cover) if isinstance(m, Region) and sources else None
        for m in maps
    ]
    return breakage.stacked([breakage.breakables_in(f) for f in fields], (cells[0], cells[1]), size)


def _water_of(m: MicroMap | Region, sources: Mapping[str, RegionSource] | None) -> tuple[water.Box, ...]:
    """The water of the map a region is cut from; a micro-map has none."""
    source = None if sources is None or not isinstance(m, Region) else sources.get(m.map_name)
    return () if source is None else source.sim.water


def _hurts_of(m: MicroMap | Region, sources: Mapping[str, RegionSource] | None) -> tuple[HurtVolume, ...]:
    """The triggers that hurt on the map a region is cut from; a micro-map has none."""
    source = None if sources is None or not isinstance(m, Region) else sources.get(m.map_name)
    return () if source is None else hurts_of(source.sim)


def _dark_shares(maps: tuple[MicroMap | Region, ...], config: Level0Config) -> npt.NDArray[np.float32] | None:
    """`MapTables.dark` of `maps`. A map where no area has light has no light data, and its areas miss none."""
    low, sources = config.low_light, config.region_sources
    if low is None or sources is None:
        return None
    shares = np.zeros((len(maps), table_shape(config)[0]), np.float32)
    for i, m in enumerate(maps):
        if not isinstance(m, Region):
            continue
        source = sources.get(m.map_name)
        if source is None or not any(a.light > 0.0 for a in source.sim.areas):
            continue
        light = {a.id: a.light for a in source.sim.areas}
        level = np.array([light[a] for a in m.area_ids], np.float32)
        shares[i, : len(level)] = np.clip(1.0 - level / low.full_light, 0.0, 1.0)
    return shares if shares.any() else None


def _maps_fingerprint(maps: tuple[MicroMap | Region, ...], sources: Mapping[str, RegionSource] | None = None) -> bytes:
    """A digest of the maps' contents: equal maps give equal bytes even when the objects are new."""
    digest = hashlib.sha256()
    for m in maps:
        digest.update(repr((type(m).__name__, getattr(m, "name", None), m.neighbors)).encode())
        digest.update(np.ascontiguousarray(m.centers).tobytes())
        for name in ("visible", "sight", "bounds", "floors", "link_floors"):
            table = getattr(m, name, None)
            if table is not None:
                digest.update(name.encode())
                digest.update(np.ascontiguousarray(table).tobytes())
        digest.update(repr(getattr(m, "area_ids", None)).encode())
        digest.update(repr(getattr(m, "edge_kinds", None)).encode())
        source = None if sources is None or not isinstance(m, Region) else sources.get(m.map_name)
        digest.update(b"-" if source is None else source.digest.encode())
        digest.update(repr(_water_of(m, sources)).encode())
        digest.update(repr(_hurts_of(m, sources)).encode())
    return digest.digest()
