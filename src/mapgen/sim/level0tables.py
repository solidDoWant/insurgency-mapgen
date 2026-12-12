"""The tables of the maps a level-0 configuration plays: area centres, links, sight, floors and hull fields,
padded to one shape and built once per set of maps as device arrays (`map_tables`). Compiled programs take
them as an argument, so every program shares one copy."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullfield, hullroutes, lowcover
from mapgen.sim.curriculum import TERRAIN_KINDS
from mapgen.sim.micromaps import MicroMap
from mapgen.sim.regions import LINK_SAMPLES, SIGHT_GRID, Region, RegionSource
from mapgen.sim.terrain import edge_terrain

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mapgen.sim.level0env import Level0Config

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
    floors = _hull_arrays(
        config.maps(), config.region_sources, config.honour_no_hull, config.min_hull_cells, config.low_cover
    )[0]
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
_TRIANGLES: dict[tuple[str, bool], tuple[object, hullfield.MeshTriangles]] = {}


def _triangles(map_name: str, mesh: CollisionMesh, honour_no_hull: bool = False) -> hullfield.MeshTriangles:
    """The triangles of `mesh`, gathered once for all the regions cut from its map."""
    key = (map_name, honour_no_hull)
    kept = _TRIANGLES.get(key)
    if kept is None or kept[0] is not mesh:
        kept = (mesh, hullfield.mesh_triangles(mesh, honour_no_hull=honour_no_hull))
        _TRIANGLES[key] = kept
    return kept[1]


def _hull_arrays(
    maps: tuple[MicroMap | Region, ...],
    sources: Mapping[str, RegionSource] | None,
    honour_no_hull: bool = False,
    min_cells: tuple[int, int] | None = None,
    low_cover: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each map, its hull field padded to the largest (floors -inf past its end), its corner, and whether
    it has one: a region whose source has a collision mesh does, a micro-map does not."""
    fields: list[hullfield.HullField | None] = []
    for m in maps:
        mesh = None if sources is None or not isinstance(m, Region) else sources[m.map_name].mesh
        if mesh is None or not isinstance(m, Region) or m.bounds is None:
            fields.append(None)
            continue
        key = (m.name, m.area_ids, honour_no_hull) if not low_cover else (m.name, m.area_ids, honour_no_hull, "cover")
        if key not in _FIELDS:
            box = np.concatenate([m.bounds[:, :2].min(axis=0), m.bounds[:, 2:].max(axis=0)]).astype(np.float64)
            box += np.array([-1.0, -1.0, 1.0, 1.0]) * hullfield.PAD
            span = (float(m.centers[:, 2].min()) - hullfield.PAD * 4, float(m.centers[:, 2].max()) + hullfield.PAD * 4)
            # The field depends only on the region and its mesh, so it is built on the host even when the
            # caller is being traced.
            with jax.ensure_compile_time_eval():
                triangles = _triangles(m.map_name, mesh, honour_no_hull)
                if low_cover:
                    triangles = lowcover.with_cover(triangles, lowcover.cover_boxes(m))
                _FIELDS[key] = hullfield.build_field(triangles, box, span)
        fields.append(_FIELDS[key])
    nx = max([f.floors.shape[0] for f in fields if f is not None], default=1)
    ny = max([f.floors.shape[1] for f in fields if f is not None], default=1)
    if min_cells is not None:
        nx, ny = max(nx, min_cells[0]), max(ny, min_cells[1])
    floors = np.full((len(maps), nx, ny, hullfield.LAYERS), -np.inf, np.float32)
    free = np.zeros((len(maps), nx, ny, hullfield.LAYERS), np.float32)
    origin = np.zeros((len(maps), 2), np.float32)
    has = np.zeros(len(maps), np.bool_)
    for i, f in enumerate(fields):
        if f is not None:
            floors[i, : f.floors.shape[0], : f.floors.shape[1]] = f.floors
            free[i, : f.free.shape[0], : f.free.shape[1]] = f.free
            origin[i], has[i] = f.origin, True
    return floors, free, origin, has


# The nav links a standing hull passes on each region's field, by region name and its areas (area x neighbour slot).
_PASSABLE: dict[tuple[str, tuple[int, ...], bool], np.ndarray] = {}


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
    floors, free, origin, has = hulls
    out = neighbors.copy()
    for i, m in enumerate(maps):
        if not has[i]:
            continue
        ladder = _ladder_slots(m, out.shape[2]) if ladders else None
        key = (m.name, tuple(getattr(m, "area_ids", ())), low_cover)
        if key not in _PASSABLE:
            # The table depends only on the region and its field, so it is computed on the host even when
            # the caller is being traced.
            with jax.ensure_compile_time_eval():
                grid = (floors[i], free[i], origin[i])
                _PASSABLE[key] = _passable(m, grid, _points_of(m, grid, low_cover))
            total = sum(len(near) for near in m.neighbors)
            removed = total - int(_PASSABLE[key].sum())
            logger.info("route links of %s: %d of %d removed (the hull cannot pass them)", m.name, removed, total)
        ok = _PASSABLE[key]
        if ladder is not None:
            ok = ok | ladder[: ok.shape[0], : ok.shape[1]]
        part = out[i, : ok.shape[0], : ok.shape[1]]
        out[i, : ok.shape[0], : ok.shape[1]] = np.where(ok, part, -1)
    return out


# The step between the points tried when a route point is moved to ground the hull stands on (units).
SNAP_STEP: Final = 8.0

# The route points of each region and its field: an area's centre, or where a hull stands nearest it.
_POINTS: dict[tuple[str, tuple[int, ...], bool], np.ndarray] = {}


def _snapped(m: MicroMap | Region, grid: tuple[np.ndarray, ...]) -> np.ndarray:
    """A x 3: for each area of `m`, the point a route passes: its centre when a standing hull fits there, and
    otherwise the point inside its rectangle, nearest the centre, where one does (the centre when none does,
    so the links into the area fail their walk and the area is left out of every route)."""
    centers = np.asarray(m.centers, np.float32)
    bounds = getattr(m, "bounds", None)
    points = centers.copy()
    if bounds is None or len(centers) == 0:
        return points
    stands = hullroutes._standing(grid, centers)
    floors = getattr(m, "floors", None)
    for a in np.flatnonzero(~stands):
        x0, y0, x1, y1 = (float(v) for v in bounds[a])
        xs = np.arange(x0, x1 + 1e-3, SNAP_STEP, dtype=np.float32)
        ys = np.arange(y0, y1 + 1e-3, SNAP_STEP, dtype=np.float32)
        xy = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        z = np.array(
            [_floor_at(m, int(a), p, bounds, floors) if floors is not None else centers[a, 2] for p in xy], np.float32
        )
        feet = np.concatenate([xy, z[:, None]], axis=1)
        fits = hullroutes._standing(grid, feet)
        if fits.any():
            away = np.linalg.norm(xy - centers[a, :2], axis=1)
            points[a] = feet[int(np.argmin(np.where(fits, away, np.inf)))]
    return points


def _points_of(m: MicroMap | Region, grid: tuple[np.ndarray, ...], low_cover: bool) -> np.ndarray:
    key = (m.name, tuple(getattr(m, "area_ids", ())), low_cover)
    if key not in _POINTS:
        with jax.ensure_compile_time_eval():
            _POINTS[key] = _snapped(m, grid)
    return _POINTS[key]


def route_points(
    maps: tuple[MicroMap | Region, ...], centers: np.ndarray, hulls: tuple[np.ndarray, ...], *, low_cover: bool = False
) -> np.ndarray:
    """`centers` (M x A x 3, padded) with each area's route point: where a route and a goal lie. A map with
    a hull field moves a centre the hull cannot stand at to ground it can (`_snapped`); the scripted walk and
    the learner read the same table."""
    floors, free, origin, has = hulls
    out = centers.copy()
    for i, m in enumerate(maps):
        if has[i]:
            found = _points_of(m, (floors[i], free[i], origin[i]), low_cover)
            out[i, : len(found)] = found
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
    NaN elsewhere. The ends follow the area-level simulator's rule (`mapgen.sim.core.Graph`), so a climb takes the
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
    x0, y0, x1, y1 = (float(v) for v in bounds[area])
    last = SIGHT_GRID - 1
    u = float(np.clip((xy[0] - x0) / max(x1 - x0, 1e-3), 0.0, 1.0)) * last
    v = float(np.clip((xy[1] - y0) / max(y1 - y0, 1e-3), 0.0, 1.0)) * last
    i0, j0 = min(int(u), last - 1), min(int(v), last - 1)
    fu, fv = u - i0, v - j0
    g = np.asarray(floors[area], np.float64)
    return float(
        g[i0, j0] * (1 - fu) * (1 - fv)
        + g[i0 + 1, j0] * fu * (1 - fv)
        + g[i0, j0 + 1] * (1 - fu) * fv
        + g[i0 + 1, j0 + 1] * fu * fv
    )


def _passable(m: MicroMap | Region, grid: tuple[np.ndarray, ...], points: np.ndarray) -> np.ndarray:
    degree = max((len(near) for near in m.neighbors), default=0)
    ok = np.zeros((len(m.centers), degree), np.bool_)
    slots = [(a, slot, b) for a, near in enumerate(m.neighbors) for slot, b in enumerate(near)]
    passes = hullroutes.passable_links(grid, points, [(a, b) for a, _, b in slots])
    for (a, slot, _), good in zip(slots, passes, strict=True):
        ok[a, slot] = good
    return ok


class MapTables(NamedTuple):
    """The tables of the maps a configuration plays, padded to one shape, as device arrays. `map_tables` builds
    them once for each set of maps; a compiled program takes them as an argument, so all programs share one copy
    instead of each holding its own as constants."""

    centers: Any  # M x A x 3
    points: Any  # M x A x 3: the point a route passes in each area (`route_points`)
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
    has_hull: Any  # M
    routes: Any  # M x A x D: `links` with only the links a route may take (`route_links`)
    edge_table: Any  # the links of each terrain kind (`_edge_table`)
    edge_counts: Any
    # M x A x D x 2 x 3: the foot and the far end of each ladder link (`ladder_ends`), NaN off ladders. Without
    # `Level0Config.ladder_training` it is `NO_LADDER_ENDS`, so every table stays an array.
    ladder_ends: Any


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
    cache_key = (
        _maps_fingerprint(maps),
        shape,
        config.region_sources is None,
        config.honour_no_hull,
        config.min_hull_cells,
        config.ladder_training,
        config.low_cover,
    )
    kept = _TABLES.get(cache_key)
    if kept is not None:
        return kept
    with jax.ensure_compile_time_eval():
        arrays = _map_arrays(maps, *shape, config.region_sources, config.low_cover)
        hulls = _hull_arrays(
            maps, config.region_sources, config.honour_no_hull, config.min_hull_cells, config.low_cover
        )
        hull_heights, hull_origin = hullfield.pack_fields(*hulls[:3])
        points = route_points(maps, arrays[0], hulls, low_cover=config.low_cover)
        routes = route_links(maps, arrays[1], hulls, ladders=config.ladder_training, low_cover=config.low_cover)
        # A route starts on a drawn terrain kind only along a link it may take.
        terrain = np.where(routes >= 0, arrays[7], -1).astype(arrays[7].dtype)
        table, count_of = _edge_table(terrain)
        centers, neighbors, counts, visible, bounds, sight, half_width, _, floors, link_floors = arrays
        host = MapTables(
            centers=centers,
            points=points,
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
            has_hull=hulls[3],
            routes=routes,
            edge_table=table,
            edge_counts=count_of,
            ladder_ends=ladder_ends(maps, *shape) if config.ladder_training else NO_LADDER_ENDS,
        )
        # Only the device copy is kept: the host arrays are dropped when this returns.
        tables = MapTables._make(None if a is None else jax.device_put(np.asarray(a)) for a in host)
    _TABLES[cache_key] = tables
    return tables


def _maps_fingerprint(maps: tuple[MicroMap | Region, ...]) -> bytes:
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
    return digest.digest()
