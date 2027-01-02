"""Regions of the stock maps for the level-0 curriculum: a seeded sampler over simulator maps.

A region is the nav areas within a walking distance of one anchor area, taken from a simulator map
(`mapgen.sim.map.SimMap`) as played: the heights of the area centres, the stairs, drops, jumps and
ladders as edges, and the sight between the areas. Sight comes from rays cast through the collision
mesh the caller gives, which holds the collision models of static props; without a mesh it comes from
the map's ray matrix, then its nav matrix.

The sampler is a function of its seed and its inputs. The held-out maps are the stock maps the
calibration keeps out of its fit (`mapgen.sim.calibrate.split` with its seed and count), so the
exams of the curriculum play maps the policy never trained on. A training sample never names a
held-out map; a hold-out sample names nothing else. A region has the attributes of a micro-map
(`centers`, `neighbors`, `name`) plus `visible`, a matrix of which areas see each other, so the
level-0 environment plays either.

Level 1 uses the same sampler.

`export_sources` writes what `load_sources` reads from the corpus into one folder of derived files (the
simulator map files, the collision mesh with the props applied and the links the player's hull cannot pass,
`mapgen.sim.hullroutes`), and `load_exported_sources` reads that folder alone, without the BSP, the nav or
the models, giving the same sources. The folder holds files derived from game content: it never enters git
or anything published.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import itertools
import json
import logging
import multiprocessing
import os
import re
import resource
import sys
import time
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Final, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
from srctools import Keyvalues

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.corpus.roles import STOCK_MAPS, WORKSHOP_MAPS
from mapgen.geometry.collision import CollisionMesh, Openings
from mapgen.hashing import file_sha256
from mapgen.model.mapscript import read_map_script
from mapgen.sim import foliage, hullroutes, jaxcache, setuptiming
from mapgen.sim.borderledges import border_ledges_path, without_border_ledges
from mapgen.sim.builderhash import running_builder
from mapgen.sim.climbs import ClimbFeatures, apply_climbs
from mapgen.sim.gpu_raytrace import gpu_raytrace_enabled
from mapgen.sim.hullroutes import (
    export_pool,
    hull_links_path,
    is_device_out_of_memory,
    pool_environment,
    with_hull_links_many,
)
from mapgen.sim.inferlinks import with_exported_links
from mapgen.sim.map import (
    SimArea,
    SimMap,
    SimMapError,
    build_sim_map,
    cached_sim_map,
    eye_height,
    models_folder,
    ray_visibility_path,
    read_sim_map,
    sim_cache_dir,
    source_stamp,
    source_stamp_path,
    visibility_path,
    write_sim_map,
)
from mapgen.sim.mapkeys import SUFFIX as KEYS_SUFFIX
from mapgen.sim.mapkeys import KeyedMap, read_night_lighting, script_night_lighting, with_night_lighting, write_keys
from mapgen.sim.record import write_npz
from mapgen.sim.spawnpoints import SUFFIX as SPAWNS_SUFFIX
from mapgen.sim.spawnpoints import (
    blocks_of_bsp,
    hurts_of_bsp,
    points_of_bsp,
    with_exported_points,
    with_points,
    write_points,
)
from mapgen.sim.xlaflags import EXPORT_AUTOTUNE_FLAG, default_export_xla_flags, ensure_xla_flag
from mapgen.workerpool import keep_little_heap, worker_pool

# Two held-out sets, each pinned by name so that adding a map to the corpus never changes them. Runs and fits made
# before and after an addition stay comparable. The first is the bot training regions' (the seeded split of the
# thirteen stock maps); the second is the calibration fit's and level 2's (the seeded split of the twelve stock maps
# without buhriz_coop).
REGION_HELD_OUT_MAPS: Final = frozenset({"contact_coop", "ministry_coop", "siege_coop", "sinjar_coop"})
CALIBRATION_HELD_OUT_MAPS: Final = frozenset({"heights_coop", "revolt_coop", "siege_coop", "verticality_coop"})
# The community (workshop) maps the bot training regions hold out, besides `REGION_HELD_OUT_MAPS`, pinned by name for
# the same reason. All three have ladders (18, 13 and 12), drops, stairs and open ground, so with the held-out stock
# maps every terrain kind has held-out maps. A `_night` variant counts as its day map.
COMMUNITY_HELD_OUT_MAPS: Final = frozenset({"operation_intrude_v2", "prophet_coop2021", "cementplant"})
NIGHT_SUFFIX: Final = "_night"
# Walking distance, in units, from the anchor area to the farthest area of a region.
RADIUS: Final = 600.0
# The most areas of a region, nearest to the anchor first, and the fewest a region may have.
MAX_AREAS: Final = 24
# The long-range set: regions wide enough to hold a bot and a target more than the long range's 3000 units apart.
# The area cap is `LONG_MAX_AREAS`; `sample_long_regions` draws this set and leaves the default set as it is.
LONG_RADIUS: Final = 3000.0
LONG_MAX_AREAS: Final = 256
MIN_AREAS: Final = 4
# Anchors tried for each region before the sampler gives up.
TRIES: Final = 64
# The collision mesh file of an exported map, beside its simulator map files.
MESH_SCHEMA: Final = "sim_region_mesh"
MESH_VERSION: Final = 4
# Version 3 has no openings: its fields open nothing.
_OLDER_MESH: Final = 3
MESH_SUFFIX: Final = ".simmesh.npz"
MAP_SUFFIX: Final = ".simmap.json"
# The export check's report of a map (`mapgen.sim.export_check`), beside its simulator map files.
CHECK_SUFFIX: Final = ".simcheck.json"
# The saved regions of one sample, beside the run; bump the version when the sampler's output changes.
CACHE_SCHEMA: Final = "sim_region_sample"
CACHE_VERSION: Final = 8
# Every STRATUM_PERIOD-th region is anchored at an edge of the kind in STRATA at that position of the cycle, so the
# regions hold ladders and drops (a random anchor seldom lands near one). A kind no map of the side has is skipped.
STRATUM_PERIOD: Final = 6
STRATA: Final = {2: "ladder", 5: "drop"}
# A map name that names a file inside the folder and nothing else.
_MAP_NAME: Final = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


# Points along each side of the grid that stands for the places in an area.
SIGHT_GRID: Final = 5
# How far above an area's height the downward probe for its floor starts (above a stair's rise, below a ceiling),
# and how far below it a floor still counts as the area's.
FLOOR_REACH_UP: Final = 24.0
FLOOR_REACH_DOWN: Final = 64.0
# Points along each link, ends included, where the floor of the strip between two areas is read from the mesh.
LINK_SAMPLES: Final = 17
# How many (target, area) pairs of sight rays go to the ray caster in one call (25 rays each).
GRID_SIGHT_BATCH: Final = 4096


def area_bounds(area: SimArea) -> npt.NDArray[np.float64]:
    """The rectangle of the area: min x, min y, max x, max y."""
    corners = np.array(area.corners, np.float64)
    return np.concatenate([corners[:, :2].min(axis=0), corners[:, :2].max(axis=0)])


# A ladder with less climb than this between its foot and its far end is no ladder (a step is 18 units).
MIN_LADDER_CLIMB: Final = 18.0
# The most a ladder's foot may stand from the height of its area's own surface at the foot: a step.
LADDER_FOOT_REACH: Final = 18.0
LADDER_TOO_SHORT: Final = "too_short"
LADDER_OFF_FLOOR: Final = "foot_off_floor"


def surface_at(area: SimArea, xy: npt.NDArray[np.float64]) -> float:
    """The height of the area's own surface at `xy` (bilinear between its corners, clipped to its rectangle)."""
    x0, y0, x1, y1 = area_bounds(area)
    corners = np.array(area.corners, np.float64)
    heights = [
        float(corners[np.argmin(np.hypot(corners[:, 0] - x, corners[:, 1] - y)), 2])
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ]
    u = float(np.clip((xy[0] - x0) / max(x1 - x0, 1e-6), 0.0, 1.0))
    v = float(np.clip((xy[1] - y0) / max(y1 - y0, 1e-6), 0.0, 1.0))
    return heights[0] * (1 - u) * (1 - v) + heights[1] * u * (1 - v) + heights[2] * u * v + heights[3] * (1 - u) * v


def floor_at(
    bounds: npt.NDArray[np.floating[Any]],
    grid: npt.NDArray[np.floating[Any]] | None,
    xy: npt.NDArray[np.float64],
    centre_z: float,
) -> float:
    """The floor height at `xy` of an area with rectangle `bounds`: bilinear over its SIGHT_GRID floor grid, or
    `centre_z` without a grid."""
    if grid is None:
        return float(centre_z)
    x0, y0, x1, y1 = (float(v) for v in bounds)
    last = SIGHT_GRID - 1
    u = float(np.clip((xy[0] - x0) / max(x1 - x0, 1e-3), 0.0, 1.0)) * last
    v = float(np.clip((xy[1] - y0) / max(y1 - y0, 1e-3), 0.0, 1.0)) * last
    i0, j0 = min(int(u), last - 1), min(int(v), last - 1)
    fu, fv = u - i0, v - j0
    g = np.asarray(grid, np.float64)
    return float(
        g[i0, j0] * (1 - fu) * (1 - fv)
        + g[i0 + 1, j0] * fu * (1 - fv)
        + g[i0, j0 + 1] * (1 - fu) * fv
        + g[i0 + 1, j0 + 1] * fu * fv
    )


def grid_points(area: SimArea) -> npt.NDArray[np.float64]:
    """SIGHT_GRID x SIGHT_GRID points over the area's rectangle (x outer, y inner, ends included), on its floor."""
    x0, y0, x1, y1 = area_bounds(area)
    xs, ys = np.linspace(x0, x1, SIGHT_GRID), np.linspace(y0, y1, SIGHT_GRID)
    grid = np.array([(x, y, area.center[2]) for x in xs for y in ys], np.float64)
    return grid


class RegionError(ValueError):
    """The sampler cannot give the regions asked for."""


@dataclass(frozen=True, eq=False)
class Region:
    """A region of a stock map. Like a micro-map: area centres (N x 3, Hammer units) and the neighbours of
    each area, plus `visible` (N x N, symmetric, the diagonal true)."""

    map_name: str
    anchor: int
    area_ids: tuple[int, ...]
    centers: npt.NDArray[np.float32]
    neighbors: tuple[tuple[int, ...], ...]
    visible: npt.NDArray[np.bool_]
    # The movement kind (walk, jump, drop or ladder) of each edge, by pair of local area indices, both orders.
    edge_kinds: Mapping[tuple[int, int], str] = field(default_factory=dict)
    # Where a player stands is finer than its area. `bounds` (N x 4: min x, min y, max x, max y) is each area's
    # rectangle; `sight` (N x N x G x G) says, for a target standing in area i, whether a ray from its eye
    # reaches the eye of a player at each of the G x G points spread over the rectangle of area j. None for a
    # region without a collision mesh: its areas then see each other as a whole, as `visible` says.
    bounds: npt.NDArray[np.float32] | None = None
    sight: npt.NDArray[np.bool_] | None = None
    # N x G x G: the height of the floor under each point of the area's grid (as `grid_points`), from the mesh.
    floors: npt.NDArray[np.float32] | None = None
    # N x D x LINK_SAMPLES: the floor height along the link from each area to its j-th neighbour (as `neighbors`,
    # NaN past the last neighbour), from the mesh. None without a mesh: the floor then runs straight between centres.
    link_floors: npt.NDArray[np.float32] | None = None

    @property
    def name(self) -> str:
        return f"{self.map_name}@{self.anchor}"

    @property
    def farthest_pair(self) -> float:
        """The largest straight distance between two area centres of the region, in units."""
        flat = self.centers[:, :2].astype(np.float64)
        return float(np.linalg.norm(flat[:, None] - flat[None, :], axis=-1).max())

    @property
    def height_span(self) -> float:
        """The height of the highest area centre above the lowest, in units."""
        return float(self.centers[:, 2].max() - self.centers[:, 2].min())


class RegionSource:
    """One simulator map as the sampler reads it, with the collision mesh that decides sight.

    Sight between two areas is cast once and kept, so sampling again costs no more rays."""

    def __init__(self, sim: SimMap, mesh: CollisionMesh | None = None) -> None:
        self.sim = sim
        self.mesh = mesh
        self._sight: dict[tuple[int, int], bool] = {}
        self._grid_sight: dict[tuple[int, int], npt.NDArray[np.bool_]] = {}
        self._floor_grid: dict[int, npt.NDArray[np.float64]] = {}
        self._link_floor: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
        self.ladder_defects: dict[tuple[int, int], str] = {}
        self._graph = self._without_ladder_defects(sim.graph("human"))
        self._digest: str | None = None

    def _find_ladder_defects(self, graph: nx.DiGraph[int]) -> dict[tuple[int, int], str]:
        """The ladder edges of `graph` that no player can use, by (source, target) area ids, with the reason. A
        ladder is climbed from its foot, the middle of the two areas' overlap clipped into the area it leaves, to
        the same x and y on the floor of the area it reaches (the ends `level0tables.ladder_ends` gives). It is
        no ladder when that climb is under `MIN_LADDER_CLIMB`, or when the foot is more than a step from the
        height of the area's own surface there (a bot standing on the area cannot get on it)."""
        by_id = {a.id: a for a in self.sim.areas}
        found: dict[tuple[int, int], str] = {}
        for a, b, data in sorted(graph.edges(data=True), key=lambda e: (e[0], e[1])):
            if data.get("kind") != "ladder" or a not in by_id or b not in by_id:
                continue
            src, dst = by_id[a], by_id[b]
            src_box, dst_box = area_bounds(src), area_bounds(dst)
            middle = (np.maximum(src_box[:2], dst_box[:2]) + np.minimum(src_box[2:], dst_box[2:])) / 2
            exit_xy = np.clip(middle, src_box[:2], src_box[2:])
            entry_xy = np.clip(middle, dst_box[:2], dst_box[2:])
            grid_a = self.floor_grid(a) if self.mesh is not None else None
            grid_b = self.floor_grid(b) if self.mesh is not None else None
            foot = floor_at(src_box, grid_a, exit_xy, src.center[2])
            top = floor_at(dst_box, grid_b, entry_xy, dst.center[2])
            if abs(top - foot) < MIN_LADDER_CLIMB:
                found[(a, b)] = LADDER_TOO_SHORT
            elif abs(foot - surface_at(src, exit_xy)) > LADDER_FOOT_REACH:
                found[(a, b)] = LADDER_OFF_FLOOR
        return found

    def _without_ladder_defects(self, graph: nx.DiGraph[int]) -> nx.DiGraph[int]:
        """`graph` without the ladder edges in `ladder_defects`, in both directions; the count is logged."""
        self.ladder_defects = self._find_ladder_defects(graph)
        bad = {p for edge in self.ladder_defects for p in (edge, edge[::-1])} & set(graph.edges)
        if not bad:
            return graph
        pruned = graph.copy()
        pruned.remove_edges_from(bad)
        _LOG.warning("%s: left out %d ladder edges that cannot be climbed", self.sim.map_name, len(bad))
        return pruned

    @property
    def digest(self) -> str:
        """A hash of everything a sampled region depends on: the areas, the edges and the sight data."""
        if self._digest is None:
            h = hashlib.sha256()
            for area in self.sim.areas:
                h.update(repr((area.id, [float(x) for x in area.center])).encode())
            for a, b, data in sorted(self._graph.edges(data=True), key=lambda e: (e[0], e[1])):
                h.update(repr((a, b, float(data["distance"]), data.get("kind"))).encode())
            for matrix in (self.sim.visibility, self.sim.ray_visibility):
                h.update(b"-" if matrix is None else np.ascontiguousarray(matrix).tobytes())
            if self.mesh is not None:
                h.update(np.ascontiguousarray(self.mesh.vertices).tobytes())
                h.update(np.ascontiguousarray(self.mesh.faces).tobytes())
                for clear in (self.mesh.glass_faces, self.mesh.grate_faces, self.mesh.pane_faces):
                    if clear.any():
                        h.update(np.ascontiguousarray(clear).tobytes())
            self._digest = h.hexdigest()
        return self._digest

    def sees(self, pairs: list[tuple[int, int]]) -> list[bool]:
        """Whether each pair of area ids sees each other, in either direction."""
        missing = sorted({(min(a, b), max(a, b)) for a, b in pairs} - self._sight.keys())
        if missing:
            self._sight.update(zip(missing, self._cast(missing), strict=True))
        return [self._sight[(min(a, b), max(a, b))] for a, b in pairs]

    def grid_sees(self, target: int, area: int) -> npt.NDArray[np.bool_]:
        """G x G: whether the eye of a player at the centre of area `target` sees the eye of a player standing at
        each point of the grid over area `area`. Needs a collision mesh."""
        key = (target, area)
        if key not in self._grid_sight:
            assert self.mesh is not None
            by_id = {a.id: a for a in self.sim.areas}
            eyes = np.array(by_id[target].center, np.float64) + np.array([0.0, 0.0, eye_height(by_id[target])])
            points = grid_points(by_id[area])
            segments = np.empty((len(points), 2, 3), np.float64)
            segments[:, 0] = eyes
            segments[:, 1] = points + np.array([0.0, 0.0, eye_height(by_id[area])])
            self._grid_sight[key] = self.mesh.visible_many(segments).reshape(SIGHT_GRID, SIGHT_GRID)
        return self._grid_sight[key]

    def grid_sees_many(self, keys: list[tuple[int, int]]) -> None:
        """Cast and keep `grid_sees` for every (target, area) key not kept yet, many keys in one ray call. Each
        segment is cast on its own, so the result of a key is the same as when it is cast alone."""
        missing = sorted(set(keys) - self._grid_sight.keys())
        if not missing:
            return
        assert self.mesh is not None
        by_id = {a.id: a for a in self.sim.areas}
        cells = SIGHT_GRID * SIGHT_GRID
        points = {
            a: grid_points(by_id[a]) + np.array([0.0, 0.0, eye_height(by_id[a])]) for a in {k[1] for k in missing}
        }
        for first in range(0, len(missing), GRID_SIGHT_BATCH):
            chunk = missing[first : first + GRID_SIGHT_BATCH]
            segments = np.empty((len(chunk), cells, 2, 3), np.float64)
            for row, (target, area) in enumerate(chunk):
                segments[row, :, 0] = np.array(by_id[target].center, np.float64) + np.array(
                    [0.0, 0.0, eye_height(by_id[target])]
                )
                segments[row, :, 1] = points[area]
            seen = self.mesh.visible_many(segments.reshape(-1, 2, 3)).reshape(len(chunk), SIGHT_GRID, SIGHT_GRID)
            self._grid_sight.update(zip(chunk, seen, strict=True))

    def floor_grid(self, area: int) -> npt.NDArray[np.float64]:
        """G x G: the height of the mesh floor under each point of the grid over area `area`. Each point starts
        from the height of the area's own surface there (bilinear between its corners) and takes the first mesh
        surface below a point `FLOOR_REACH_UP` above that, within `FLOOR_REACH_DOWN` of it; the area's own height
        where there is none. Needs a collision mesh."""
        assert self.mesh is not None
        if area not in self._floor_grid:
            area_ = next(a for a in self.sim.areas if a.id == area)
            points = grid_points(area_)
            x0, y0, x1, y1 = area_bounds(area_)
            corners = np.array(area_.corners, np.float64)
            # Which corner stands at each corner of the rectangle, by place, so the order of `corners` is moot.
            heights = [
                float(corners[np.argmin(np.hypot(corners[:, 0] - x, corners[:, 1] - y)), 2])
                for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
            ]
            u = (points[:, 0] - x0) / max(x1 - x0, 1e-6)
            v = (points[:, 1] - y0) / max(y1 - y0, 1e-6)
            base = (
                heights[0] * (1 - u) * (1 - v)
                + heights[1] * u * (1 - v)
                + heights[2] * u * v
                + heights[3] * (1 - u) * v
            )
            probes = points.copy()
            probes[:, 2] = base + FLOOR_REACH_UP
            found = self.mesh.floor_below(probes)
            ok = np.isfinite(found) & (found >= base - FLOOR_REACH_DOWN)
            self._floor_grid[area] = np.where(ok, found, base).reshape(SIGHT_GRID, SIGHT_GRID)
        return self._floor_grid[area]

    def link_floor(self, start: int, end: int) -> npt.NDArray[np.float64]:
        """LINK_SAMPLES: the height of the mesh floor at evenly spaced points from the centre of area `start` to the
        centre of area `end` (ends included). A straight line between the two centre heights is a floor only on a
        walk or a stair: over a drop or a jump it runs through the air. So each point reads the mesh twice, from
        `FLOOR_REACH_UP` above the straight line and from `FLOOR_REACH_UP` above the higher end (the ledge), and
        keeps the surface nearer the straight line that lies within the heights of the two ends, `FLOOR_REACH_DOWN`
        below the lower and `FLOOR_REACH_UP` above the higher. The straight line where neither does. Needs a
        collision mesh."""
        assert self.mesh is not None
        key = (start, end)
        if key not in self._link_floor:
            by_id = {a.id: a for a in self.sim.areas if a.id in key}
            a, b = np.array(by_id[start].center, np.float64), np.array(by_id[end].center, np.float64)
            t = np.linspace(0.0, 1.0, LINK_SAMPLES)[:, None]
            line = a + (b - a) * t
            low, high = min(a[2], b[2]), max(a[2], b[2])
            from_line = line.copy()
            from_line[:, 2] += FLOOR_REACH_UP
            from_ledge = line.copy()
            from_ledge[:, 2] = high + FLOOR_REACH_UP
            found = np.stack([self.mesh.floor_below(from_line), self.mesh.floor_below(from_ledge)])
            ok = np.isfinite(found) & (found >= low - FLOOR_REACH_DOWN) & (found <= high + FLOOR_REACH_UP)
            miss = np.where(ok, np.abs(found - line[:, 2]), np.inf)
            pick = np.argmin(miss, axis=0)
            nearest = found[pick, np.arange(LINK_SAMPLES)]
            self._link_floor[key] = np.where(np.isfinite(miss.min(axis=0)), nearest, line[:, 2])
        return self._link_floor[key]

    def _cast(self, pairs: list[tuple[int, int]]) -> list[bool]:
        sim = self.sim
        if self.mesh is not None:
            forward = sim.ray_sees_pairs(self.mesh, pairs)
            backward = sim.ray_sees_pairs(self.mesh, [(b, a) for a, b in pairs])
            return [bool(x) for x in forward | backward]
        matrix = sim.ray_visibility if sim.ray_visibility is not None else sim.visibility
        bits = np.unpackbits(matrix, axis=1)
        index = {a.id: i for i, a in enumerate(sim.areas)}
        return [bool(bits[index[a], index[b]] or bits[index[b], index[a]]) for a, b in pairs]


def community_map_names(folder: Path) -> tuple[str, ...]:
    """The maps a folder of exported community regions holds, sorted: one for each `<map>.simmap.json`."""
    return tuple(
        sorted(
            p.name.removesuffix(MAP_SUFFIX)
            for p in folder.glob(f"*{MAP_SUFFIX}")
            if _MAP_NAME.fullmatch(p.name.removesuffix(MAP_SUFFIX))
        )
    )


def community_held_out(names: Collection[str]) -> frozenset[str]:
    """The maps among `names` the community split holds out: the pinned maps and their `_night` variants."""
    return frozenset(n for n in names if n.removesuffix(NIGHT_SUFFIX) in COMMUNITY_HELD_OUT_MAPS)


def held_out_maps(names: Collection[str] | None = None) -> frozenset[str]:
    """The maps the bot training regions hold out: the pinned set, or, for an explicit list of `names`, the
    pinned maps among them (the seeded split of the list when it holds none of them, or only them)."""
    if names is None:
        return REGION_HELD_OUT_MAPS
    pinned = REGION_HELD_OUT_MAPS & set(names)
    if pinned and set(names) - pinned:
        return frozenset(pinned)
    from mapgen.sim.calibrate import HELD_OUT, SPLIT_SEED  # noqa: PLC0415 - heavy import, needed only here

    order = [str(n) for n in np.random.default_rng(SPLIT_SEED).permutation(sorted(names))]
    return frozenset(order[: min(HELD_OUT, max(len(order) - 1, 0))])


def _region(
    source: RegionSource,
    name: str,
    anchor: int,
    radius: float,
    max_areas: int,
    *,
    must_keep: Collection[int] = (),
) -> Region | None:
    """The region around `anchor`. The areas of `must_keep` that the anchor links to directly stay in it, even
    when a long link (a ladder) puts them past `radius` or the area cap."""
    graph = source._graph
    reached = nx.single_source_dijkstra_path_length(graph, anchor, cutoff=radius, weight="distance")
    kept = {a for a in must_keep if graph.has_edge(anchor, a)}
    for a in kept - set(reached):
        reached[a] = graph.edges[anchor, a]["distance"]
    near = sorted(reached, key=lambda a: (a not in kept, reached[a], a))[:max_areas]
    near = sorted(near, key=lambda a: (reached[a], a))
    chosen = set(near)
    # Keep the part of the ball that is joined to the anchor by edges between chosen areas.
    undirected = graph.subgraph(chosen).to_undirected()
    joined = nx.node_connected_component(undirected, anchor)
    ids = tuple(a for a in near if a in joined)
    if len(ids) < MIN_AREAS:
        return None
    by_id = {a.id: a for a in source.sim.areas}
    local = {a: i for i, a in enumerate(ids)}
    centers = np.array([by_id[a].center for a in ids], np.float32)
    neighbors = tuple(
        tuple(sorted({local[b] for b in set(undirected[a]) | set(graph.predecessors(a)) if b in local} - {local[a]}))
        for a in ids
    )
    kinds: dict[tuple[int, int], str] = {}
    for a, b, data in graph.subgraph(chosen).edges(data=True):
        if a in local and b in local:
            for pair in ((local[a], local[b]), (local[b], local[a])):
                if kinds.get(pair, "walk") == "walk":
                    kinds[pair] = data.get("kind", "walk")
    return Region(name, anchor, ids, centers, neighbors, np.eye(len(ids), dtype=np.bool_), kinds)


def _complete(source: RegionSource, shape: Region) -> Region:
    """`shape` (the areas, centres, neighbours and edges the draw decides on) with the sight data that needs the
    ray caster: the `visible` matrix and, with a collision mesh, the grids of sight, floors and links."""
    ids, neighbors = shape.area_ids, shape.neighbors
    by_id = {a.id: a for a in source.sim.areas}
    visible = shape.visible.copy()
    for (i, j), seen in zip(
        itertools.combinations(range(len(ids)), 2),
        source.sees([(ids[i], ids[j]) for i, j in itertools.combinations(range(len(ids)), 2)]),
        strict=True,
    ):
        visible[i, j] = visible[j, i] = seen
    bounds = sight = floors = link_floors = None
    if source.mesh is not None:
        floors = np.array([source.floor_grid(a) for a in ids], np.float32)
        link_floors = np.full((len(ids), max(1, *map(len, neighbors)), LINK_SAMPLES), np.nan, np.float32)
        for i, beside in enumerate(neighbors):
            for j, b in enumerate(beside):
                link_floors[i, j] = source.link_floor(ids[i], ids[b])
        bounds = np.array([area_bounds(by_id[a]) for a in ids], np.float32)
        source.grid_sees_many([(t, a) for t in ids for a in ids])
        sight = np.array([[source.grid_sees(t, a) for a in ids] for t in ids], np.bool_)
    return replace(shape, visible=visible, bounds=bounds, sight=sight, floors=floors, link_floors=link_floors)


def _edge_starts(source: RegionSource, kind: str) -> list[int]:
    """The ids, sorted, of the areas an edge of movement kind `kind` leaves."""
    return sorted({a for a, _, data in source._graph.edges(data=True) if data.get("kind") == kind})


def region_around(
    source: RegionSource, anchor: int, radius: float = RADIUS, max_areas: int = MAX_AREAS
) -> Region | None:
    """The region the sampler cuts around the area `anchor` of `source`, or None when it has too few areas.

    Raises `RegionError` for an anchor that is not an area of the map."""
    if anchor not in source._graph:
        raise RegionError(f"area {anchor} is not in map {source.sim.map_name!r}")
    shape = _region(source, source.sim.map_name, anchor, radius, max_areas)
    return None if shape is None else _complete(source, shape)


_LOG = logging.getLogger(__name__)

# The share of a split map's ladder edges that belong to the hold-out side.
SPLIT_HOLDOUT_SHARE: Final = 0.25


def ladder_edge_held_out(map_name: str, low: int, high: int) -> bool:
    """Whether the ladder edge between areas `low` and `high` of `map_name` is on the hold-out side of a by-ladder
    split: a fixed hash of the map name and the two area ids, so the split is the same in every process and run."""
    digest = hashlib.sha256(f"{map_name}:{low}-{high}".encode()).digest()
    return int.from_bytes(digest[:8], "big") < SPLIT_HOLDOUT_SHARE * 2**64


def split_anchors(source: RegionSource, name: str, radius: float, *, holdout: bool) -> list[int]:
    """The sorted anchors a map split by ladder gives to one side. Hold-out: the ends of the ladder edges the hash
    holds out. Training: every area farther than two region radii (along the map's links, either way) from those
    ends. A region has every area within `radius` of its anchor, so a training region and a hold-out region share
    no area, and a training region holds no held-out ladder."""
    graph = source._graph
    ends = sorted(
        {
            end
            for a, b, data in graph.edges(data=True)
            if data.get("kind") == "ladder" and ladder_edge_held_out(name, min(a, b), max(a, b))
            for end in (a, b)
        }
    )
    if holdout:
        return ends
    near: set[int] = set()
    undirected = graph.to_undirected(as_view=True)
    for end in ends:
        near |= set(nx.single_source_dijkstra_path_length(undirected, end, cutoff=2 * radius, weight="distance"))
    return sorted(a.id for a in source.sim.areas if a.id not in near)


def _held_out_partners(source: RegionSource, name: str) -> dict[int, set[int]]:
    """For each end of a held-out ladder edge of a split map, the areas at the other end of its held-out ladders."""
    partners: dict[int, set[int]] = {}
    for a, b, data in source._graph.edges(data=True):
        if data.get("kind") == "ladder" and ladder_edge_held_out(name, min(a, b), max(a, b)):
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
    return partners


def _usable_anchors(
    source: RegionSource,
    name: str,
    anchors: list[int],
    partners: Mapping[int, set[int]],
    *,
    radius: float,
    max_areas: int,
    min_height_span: float,
) -> list[int]:
    """The `anchors` whose region keeps a held-out ladder partner of the anchor and is tall enough. Regions follow
    links forward and stop at `max_areas`, so only some ends of a ladder keep their partner (a ladder that only
    goes down is not reached from its bottom end). Warns when none is left."""
    usable = []
    for a in anchors:
        region = _region(source, name, a, radius, max_areas, must_keep=partners.get(a, ()))
        if (
            region is not None
            and partners.get(a, set()) & set(region.area_ids)
            and region.height_span >= min_height_span
        ):
            usable.append(a)
    if not usable:
        _LOG.warning("split map %s has no held-out anchor that keeps its ladder; it is left out", name)
    return usable


def _sample(
    sources: Mapping[str, RegionSource],
    count: int,
    seed: int,
    *,
    holdout: bool,
    held_out: Collection[str] | None = None,
    radius: float = RADIUS,
    max_areas: int = MAX_AREAS,
    min_height_span: float = 0.0,
    split_maps: Collection[str] = (),
    cover_ladders: bool = False,
) -> tuple[Region, ...]:
    """`count` regions, drawn with `seed`: from the maps outside the held-out set for training, from the
    held-out maps alone when `holdout` is true. `held_out` defaults to the calibration's held-out maps.

    Each region has at least `min_height_span` units between its lowest and highest area centre.
    The maps in `split_maps` are split by ladder instead (`split_anchors`): such a map gives regions to both
    sides, and the regions of the two sides share no area.
    With `cover_ladders` on a training draw, every ladder of the training side that no drawn region holds gets one
    more region, added after the drawn ones in the order of map name and ladder; more than `MAX_LADDER_REGIONS`
    added regions is an error.
    Raises `RegionError` when no region of the side of the split can be found."""
    if count < 1:
        raise RegionError("count must be at least 1")
    held = held_out_maps() if held_out is None else frozenset(held_out)
    split = frozenset(split_maps)
    # The anchors of a split map on this side.
    side_areas = {n: split_anchors(sources[n], n, radius, holdout=holdout) for n in sorted(split & set(sources))}
    partners = {n: _held_out_partners(sources[n], n) for n in side_areas} if holdout else {}
    for n, held_partners in partners.items():
        side_areas[n] = _usable_anchors(
            sources[n],
            n,
            side_areas[n],
            held_partners,
            radius=radius,
            max_areas=max_areas,
            min_height_span=min_height_span,
        )
    for n, ids in side_areas.items():
        _LOG.info("split map %s: %d %s anchors", n, len(ids), "held-out" if holdout else "training")
    names = sorted(
        [n for n in sources if n not in split and (n in held) == holdout] + [n for n, ids in side_areas.items() if ids]
    )
    if not names:
        raise RegionError(f"no {'held-out' if holdout else 'training'} map among {sorted(sources)}")
    rng = np.random.default_rng(seed)
    regions: list[Region] = []
    for index in range(count):
        stratum = STRATA.get(index % STRATUM_PERIOD)
        starts = {n: _edge_starts(sources[n], stratum) for n in names} if stratum else {}
        starts = {n: sorted(set(ids) & set(side_areas[n])) if n in split else ids for n, ids in starts.items()}
        with_edges = [n for n in names if starts.get(n)]
        for _try in range(TRIES):
            if with_edges:
                name = with_edges[int(rng.integers(len(with_edges)))]
                anchor = starts[name][int(rng.integers(len(starts[name])))]
            else:
                name = names[int(rng.integers(len(names)))]
                if name in side_areas:
                    anchor = side_areas[name][int(rng.integers(len(side_areas[name])))]
                else:
                    anchor = sources[name].sim.areas[int(rng.integers(len(sources[name].sim.areas)))].id
            source = sources[name]
            region = _region(source, name, anchor, radius, max_areas, must_keep=partners.get(name, {}).get(anchor, ()))
            if region is not None and region.height_span >= min_height_span:
                regions.append(region)
                break
        else:
            raise RegionError(f"no region of at least {min_height_span} units of height found in {TRIES} tries")
    regions += _ladder_regions(
        sources,
        names,
        regions,
        side_areas,
        cover=cover_ladders and not holdout,
        radius=radius,
        max_areas=max_areas,
        min_height_span=min_height_span,
    )
    return _complete_all(sources, regions)


# The most regions that covering the ladders may add to a draw.
MAX_LADDER_REGIONS: Final = 64


def _training_ladders(source: RegionSource, name: str, side: Sequence[int] | None) -> list[tuple[int, int]]:
    """The ladders of one map's training side as sorted pairs of area ids. On a map split by ladder (`side` is its
    training anchors), only the ladders the split keeps for training, with both ends among the anchors."""
    found = {
        (min(a, b), max(a, b))
        for a, b, data in source._graph.edges(data=True)
        if data.get("kind") == "ladder" and (side is None or (a in side and b in side))
    }
    return sorted(found)


def _holds_ladder(region: Region, name: str, low: int, high: int) -> bool:
    if region.map_name != name or low not in region.area_ids or high not in region.area_ids:
        return False
    pair = (region.area_ids.index(low), region.area_ids.index(high))
    return region.edge_kinds.get(pair) == "ladder"


def _ladder_regions(
    sources: Mapping[str, RegionSource],
    names: Sequence[str],
    drawn: Sequence[Region],
    side_areas: Mapping[str, list[int]],
    *,
    cover: bool,
    radius: float,
    max_areas: int,
    min_height_span: float,
) -> list[Region]:
    """One region around each training ladder that no region of `drawn` holds, in the order of map name and area
    ids; none when `cover` is off. A ladder no region can hold (the cap on areas cuts it off) is left out and
    counted in the log."""
    if not cover:
        return []
    added: list[Region] = []
    available = held = 0
    for name in names:
        side = side_areas.get(name)
        for low, high in _training_ladders(sources[name], name, side):
            available += 1
            if any(_holds_ladder(r, name, low, high) for r in drawn):
                held += 1
                continue
            source = sources[name]
            for anchor, other in ((low, high), (high, low)):
                if not source._graph.has_edge(anchor, other):
                    continue
                region = _region(source, name, anchor, radius, max_areas, must_keep=(other,))
                if (
                    region is not None
                    and _holds_ladder(region, name, low, high)
                    and region.height_span >= min_height_span
                ):
                    added.append(region)
                    break
            else:
                available -= 1
    if len(added) > MAX_LADDER_REGIONS:
        raise RegionError(
            f"covering every training ladder needs {len(added)} more regions, over the limit of {MAX_LADDER_REGIONS}"
        )
    _LOG.info(
        "training ladders: %d available, %d held by the drawn regions, %d regions added", available, held, len(added)
    )
    return added


def training_ladder_total(
    sources: Mapping[str, RegionSource],
    *,
    split_maps: Collection[str] = (),
    held_out: Collection[str] | None = None,
    radius: float = RADIUS,
) -> int:
    """The number of ladders on the training side of `sources`: what `cover_ladders` can reach."""
    held = held_out_maps() if held_out is None else frozenset(held_out)
    split = frozenset(split_maps)
    side = {n: split_anchors(sources[n], n, radius, holdout=False) for n in sorted(split & set(sources))}
    names = sorted([n for n in sources if n not in split and n not in held] + [n for n, ids in side.items() if ids])
    return sum(len(_training_ladders(sources[n], n, side.get(n))) for n in names)


def ladder_counts(regions: Sequence[Region]) -> tuple[int, int]:
    """For a set of regions: the number of distinct ladders they hold and the regions that hold one."""
    keys = {
        (r.map_name, tuple(sorted((r.area_ids[i], r.area_ids[j]))))
        for r in regions
        for (i, j), kind in r.edge_kinds.items()
        if kind == "ladder"
    }
    return len(keys), sum(any(k == "ladder" for k in r.edge_kinds.values()) for r in regions)


def _complete_all(sources: Mapping[str, RegionSource], shapes: list[Region]) -> tuple[Region, ...]:
    """`_complete` of each drawn shape, in draw order, in this process. Measured on `ministry_coop` with its
    collision mesh (a fresh process each, seconds), two spawn workers never beat one process: 64 regions 3.8 against
    6.2, 128 regions 6.4 against 9.1, 256 regions 10.2 against 13.0. A fork is not an option: this process may already
    hold JAX threads, which a fork would copy."""
    return tuple(_complete(sources[r.map_name], r) for r in shapes)


_MEMO: dict[str, tuple[Region, ...]] = {}
# The sources loaded in this process, by where they came from: the stage environments of one run each ask for the
# same maps, and a source (the map, its hull links and its collision mesh) is the largest thing a run holds.
_SOURCES: dict[tuple[str, str, tuple[str, ...], bool], dict[str, RegionSource]] = {}
# How many times `_sample` ran in this process; tests read it to see that a second start did not build again.
builds = 0


def _pack_bits(array: npt.NDArray[np.bool_]) -> dict[str, Any]:
    """A boolean array as its shape and its bits (base64 of the packed bytes): about 1/16 of the size as a text list."""
    data = base64.b64encode(np.packbits(array.ravel()).tobytes()).decode()
    return {"shape": list(array.shape), "bits": data}


def _unpack_bits(packed: Mapping[str, Any]) -> npt.NDArray[np.bool_]:
    shape = tuple(int(n) for n in packed["shape"])
    count = int(np.prod(shape))
    raw = np.frombuffer(base64.b64decode(packed["bits"]), np.uint8)
    return np.unpackbits(raw, count=count).astype(np.bool_).reshape(shape)


def _pack_floats(array: npt.NDArray[np.float32]) -> dict[str, Any]:
    """A float32 array as its shape and little-endian bytes (base64), exact and NaN-preserving."""
    data = base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode()
    return {"shape": list(array.shape), "f4": data}


def _unpack_floats(packed: Mapping[str, Any]) -> npt.NDArray[np.float32]:
    shape = tuple(int(n) for n in packed["shape"])
    return np.frombuffer(base64.b64decode(packed["f4"]), "<f4").astype(np.float32).reshape(shape)


def _encode(regions: tuple[Region, ...], key: str) -> bytes:
    rows = [
        {
            "map_name": r.map_name,
            "anchor": r.anchor,
            "area_ids": list(r.area_ids),
            "centers": [[float(x) for x in c] for c in r.centers],
            "neighbors": [list(n) for n in r.neighbors],
            "visible": [[bool(x) for x in v] for v in r.visible],
            "edge_kinds": [[a, b, k] for (a, b), k in sorted(r.edge_kinds.items())],
            "bounds": None if r.bounds is None else [[float(x) for x in b] for b in r.bounds],
            "sight": None if r.sight is None else _pack_bits(r.sight),
            "floors": None if r.floors is None else _pack_floats(r.floors),
            "link_floors": None if r.link_floors is None else _pack_floats(r.link_floors),
        }
        for r in regions
    ]
    document = {"schema": CACHE_SCHEMA, "version": CACHE_VERSION, "key": key, "regions": rows}
    return json.dumps(document, sort_keys=True).encode()


def _decode(raw: bytes, key: str) -> tuple[Region, ...] | None:
    """The saved regions, or None when the file is unreadable or was made for other inputs."""
    try:
        document = json.loads(raw)
        if (document["schema"], document["version"], document["key"]) != (CACHE_SCHEMA, CACHE_VERSION, key):
            return None
        return tuple(
            Region(
                r["map_name"],
                int(r["anchor"]),
                tuple(int(a) for a in r["area_ids"]),
                np.array(r["centers"], np.float32),
                tuple(tuple(int(i) for i in n) for n in r["neighbors"]),
                np.array(r["visible"], np.bool_),
                {(int(a), int(b)): str(k) for a, b, k in r["edge_kinds"]},
                None if r["bounds"] is None else np.array(r["bounds"], np.float32),
                None if r["sight"] is None else _unpack_bits(r["sight"]),
                None if r["floors"] is None else _unpack_floats(r["floors"]),
                None if r["link_floors"] is None else _unpack_floats(r["link_floors"]),
            )
            for r in document["regions"]
        )
    except (ValueError, KeyError, TypeError):
        return None


def sample_regions(
    sources: Mapping[str, RegionSource],
    count: int,
    seed: int,
    *,
    holdout: bool,
    held_out: Collection[str] | None = None,
    radius: float = RADIUS,
    max_areas: int = MAX_AREAS,
    min_height_span: float = 0.0,
    cache: Path | None = None,
    split_maps: Collection[str] = (),
    cover_ladders: bool = False,
) -> tuple[Region, ...]:
    """`_sample` with a memory of what it drew: the same inputs return the regions already drawn in this
    process, or those saved in the `cache` folder, and a changed source, count, seed, split or limit draws
    again (the file name and the key inside it are a hash of all of them)."""
    global builds  # noqa: PLW0603 - a counter the tests read
    held = held_out_maps() if held_out is None else frozenset(held_out)
    names = sorted(sources)
    inputs = [names, [sources[n].digest for n in names], count, seed, holdout, sorted(held), radius, max_areas]
    if split_maps:
        inputs.append([sorted(split_maps), SPLIT_HOLDOUT_SHARE])
    if cover_ladders and not holdout:
        inputs.append(["cover_ladders", MAX_LADDER_REGIONS])
    key = hashlib.sha256(json.dumps([*inputs, min_height_span, CACHE_VERSION]).encode()).hexdigest()
    if key in _MEMO:
        return _MEMO[key]
    path = None if cache is None else cache / f"regions-{key[:32]}.json"
    regions = None
    if path is not None and path.is_file():
        regions = _decode(path.read_bytes(), key)
    if regions is None:
        builds += 1
        with setuptiming.timed("regions_sample"):
            regions = _sample(
                sources,
                count,
                seed,
                holdout=holdout,
                held_out=held,
                radius=radius,
                max_areas=max_areas,
                min_height_span=min_height_span,
                split_maps=split_maps,
                cover_ladders=cover_ladders,
            )
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_bytes_atomic(path, _encode(regions, key))
    _MEMO[key] = regions
    return regions


def sample_long_regions(
    sources: Mapping[str, RegionSource],
    count: int,
    seed: int,
    *,
    holdout: bool,
    held_out: Collection[str] | None = None,
    min_height_span: float = 0.0,
    cache: Path | None = None,
) -> tuple[Region, ...]:
    """`sample_regions` with the long-range set's radius and area cap."""
    return sample_regions(
        sources,
        count,
        seed,
        holdout=holdout,
        held_out=held_out,
        radius=LONG_RADIUS,
        max_areas=LONG_MAX_AREAS,
        min_height_span=min_height_span,
        cache=cache,
    )


def clear_memory() -> None:
    """Forget the regions drawn in this process (the saved files stay)."""
    _MEMO.clear()
    _SOURCES.clear()


def _map_file(folder: Path, name: str, suffix: str) -> Path:
    """`<folder>/<name><suffix>`, refusing a name that would leave the folder."""
    if not _MAP_NAME.fullmatch(name) or ".." in name:
        raise RegionError(f"not a map name: {name!r}")
    return folder / f"{name}{suffix}"


def refuse_own_counterattack_chance(bsp: Path) -> None:
    """A map's script can give an objective its own chance of a counterattack, which replaces the game's draw and the
    check for a cache: `settings` / `counterattack_chance` of its checkpoint block, under the control point's name
    (`CINSRules_Checkpoint::ShouldStartCounterWave`, static read). The simulator has no rule for it, so a map that
    does is refused. A key that names no control point is not found by the game either."""
    script = bsp.with_suffix(".txt")
    if not script.is_file():
        return
    points = {p.casefold() for p in read_map_script(script).control_points}
    blocks = [Keyvalues.parse(script.read_text(encoding="utf-8", errors="replace"), filename=script.name)]
    named: list[str] = []
    while blocks:
        block = blocks.pop()
        for child in block:
            if child.has_children():
                blocks.append(child)
        if block.name == "counterattack_chance":
            named += [c.real_name for c in block if c.name in points]
    if named:
        raise RegionError(f"{script.name}: counterattack_chance is set for {sorted(named)}, which is not played")


def _corpus_source(corpus: Path, name: str, game_dir: Path | None = None) -> tuple[SimMap, CollisionMesh]:
    bsp = _map_file(corpus / name, name, ".bsp")
    refuse_own_counterattack_chance(bsp)
    models = models_folder(bsp, corpus)
    sim, _ = cached_sim_map(
        bsp,
        sim_cache_dir(),
        lambda path: build_sim_map(path, models_root=corpus),
        mesh_models_root=corpus,
    )
    sim = with_night_lighting(sim, script_night_lighting(bsp.with_suffix(".txt")))
    # The corpus folder holds `models/`, and the props' model names start with it. Player clip is ground too.
    return sim, hullroutes.with_openings(
        sim, sim.collision_mesh(corpus, player_clip=True, game_dir=game_dir), bsp, models
    )


def _outside_source(bsp: Path, corpus: Path, game_dir: Path | None = None) -> tuple[SimMap, CollisionMesh]:
    """`_corpus_source` of a map whose BSP, nav and map script sit anywhere, with the corpus's static-prop models."""
    refuse_own_counterattack_chance(bsp)
    sim, _ = cached_sim_map(
        bsp, sim_cache_dir(), lambda path: build_sim_map(path, models_root=corpus), models_root=corpus
    )
    sim = with_night_lighting(sim, script_night_lighting(bsp.with_suffix(".txt")))
    return sim, hullroutes.with_openings(
        sim, sim.collision_mesh(corpus, player_clip=True, game_dir=game_dir), bsp, models_folder(bsp, corpus)
    )


def _without_ledges(
    swept: Mapping[str, SimMap], loaded: Mapping[str, tuple[SimMap, CollisionMesh]], cache: Path
) -> dict[str, SimMap]:
    return {name: without_border_ledges(sim, loaded[name][1], cache) for name, sim in swept.items()}


def load_sources(corpus: Path, names: Collection[str] = STOCK_MAPS) -> dict[str, RegionSource]:
    """The region sources of the corpus maps in `names`: the simulator map and the collision mesh with the
    collision models of the static props from the corpus's `models/` folder."""
    loaded = {}
    for name in sorted(names):
        with setuptiming.timed("map_read", name):
            sim, mesh = _corpus_source(corpus, name)
        loaded[name] = (apply_climbs(sim, ClimbFeatures(ladders=True, surfaces=True)), mesh)
    with setuptiming.timed("hull_links"):
        swept = _without_ledges(with_hull_links_many(loaded, sim_cache_dir()), loaded, sim_cache_dir())
    bsps = {name: _map_file(corpus / name, name, ".bsp") for name in loaded}
    facing = {
        name: with_points(swept[name], points_of_bsp(bsp), blocks_of_bsp(bsp), hurts_of_bsp(bsp))
        for name, bsp in bsps.items()
    }
    return {name: RegionSource(facing[name], loaded[name][1]) for name in sorted(loaded)}


def shared_sources(
    folder: Path,
    names: Collection[str] = STOCK_MAPS,
    *,
    exported: bool = False,
    jumps: bool = False,
    plants: bool = True,
) -> dict[str, RegionSource]:
    """`load_sources` (or, with `exported`, `load_exported_sources`) of the same folder and maps, read once per
    process: every caller gets the same sources, which nothing changes but their cache of cast sight lines.
    With `jumps` their jump links are open (`mapgen.sim.jumplinks`), for an environment whose bots jump. An export's
    plants and view brushes come with it unless `plants=False`; maps of a corpus get theirs from their caller
    (`foliage.attach_compiled`)."""
    if jumps:
        return _with_jumps(folder, names, exported=exported, plants=plants)
    key = ("exported" if exported else "corpus", str(folder.resolve()), tuple(sorted(names)), plants)
    if key not in _SOURCES:
        # Reading the maps and their collision meshes takes minutes on a big map and prints nothing else.
        print(f"loading {len(names)} map(s) from {folder} (this takes a while)", file=sys.stderr, flush=True)
        started = time.monotonic()
        if exported:
            _SOURCES[key] = load_exported_sources(folder, names, plants=plants)
        else:
            _SOURCES[key] = load_sources(folder, names)
        print(f"loaded the maps in {time.monotonic() - started:.0f} s", file=sys.stderr, flush=True)
    return dict(_SOURCES[key])


def _with_jumps(folder: Path, names: Collection[str], *, exported: bool, plants: bool) -> dict[str, RegionSource]:
    from mapgen.sim.jumplinks import with_jump_links  # noqa: PLC0415 - the jump links read the regions' hull fields

    key = ("jumps, exported" if exported else "jumps, corpus", str(folder.resolve()), tuple(sorted(names)), plants)
    if key not in _SOURCES:
        cache = folder if exported else sim_cache_dir()
        plain = shared_sources(folder, names, exported=exported, plants=plants)
        with setuptiming.timed("jump_links"):
            _SOURCES[key] = {
                name: RegionSource(with_jump_links(source.sim, source.mesh, cache), source.mesh)
                for name, source in plain.items()
            }
    return dict(_SOURCES[key])


def write_mesh(path: Path, mesh: CollisionMesh) -> None:
    """Write a collision mesh as `export_sources` does, with a mark for each face that comes from a static prop."""
    write_npz(
        path,
        {
            "schema": np.array(MESH_SCHEMA),
            "version": np.array(MESH_VERSION),
            "vertices": mesh.vertices,
            "faces": mesh.faces,
            "prop_faces": mesh.prop_faces,
            "clip_faces": mesh.clip_faces,
            "sheet_faces": mesh.sheet_faces,
            "no_floor_faces": mesh.no_floor_faces,
            "glass_faces": mesh.glass_faces,
            "grate_faces": mesh.grate_faces,
            "pane_faces": mesh.pane_faces,
            "face_materials": mesh.face_materials,
            **(
                {}
                if mesh.openings is None
                else {f"opening_{name}": getattr(mesh.openings, name) for name in _OPENING_ARRAYS}
            ),
        },
        compresslevel=1,
    )


_EXPORT_LOG = logging.getLogger("mapgen.export")
# Default concurrent map threads when GPU raytracing is active: overlaps one map's CPU parsing/writing with
# another map's serialized GPU kernels while keeping peak host RAM and VRAM strictly bounded.
DEFAULT_GPU_MAP_WORKERS: Final = 2


def _export_uses_gpu(*, hull_links: bool = True) -> bool:
    """Whether map export will use a GPU/JAX accelerator (either GPU raytracing or GPU hull-link building)."""
    if gpu_raytrace_enabled():
        return True
    if not hull_links:
        return False
    if os.environ.get("MAPGEN_SIM_DEVICE", "").strip().lower() == "cpu":
        return False
    import jax  # noqa: PLC0415

    return jax.default_backend() != "cpu"


def resolve_map_workers(
    maps: int,
    *,
    map_workers: int | None = None,
    jobs: int | None = None,
    hull_links: bool = True,
) -> int:
    """Bounded in-process map-export worker threads for `maps` maps.

    When `map_workers` is given, returns `min(map_workers, maps)` (raising `RegionError` if `< 1`).
    When `map_workers` is omitted and a GPU is active (`_export_uses_gpu`), runs `min(max(1, jobs), maps)`
    (or `min(DEFAULT_GPU_MAP_WORKERS, maps)` when `jobs` is omitted) concurrently in-process via
    `ThreadPoolExecutor` so all parallel maps share ONE CUDA/JAX context and `cuda_malloc_async` pool
    instead of spawning duplicate CUDA processes.
    On CPU-only hosts, returns 1 so `export_pool` uses `ProcessPoolExecutor` for multi-process CPU parallelism.
    """
    if map_workers is not None:
        if map_workers < 1:
            raise RegionError(f"map_workers must be at least 1, got {map_workers}")
        return min(map_workers, max(1, maps))
    if maps <= 1:
        return 1
    if _export_uses_gpu(hull_links=hull_links):
        if jobs is not None:
            return min(max(1, jobs), maps)
        return min(DEFAULT_GPU_MAP_WORKERS, maps)
    return 1


def _refuse_missing_models(corpus: Path, bsps: Mapping[str, Path]) -> None:
    """Raise `RegionError` when a solid prop of a map in `bsps` has its model neither in the corpus nor in the map. The
    mesh, the added links and the openings would be made without it, and the files would not look broken."""
    from mapgen.geometry.collision import prop_shapes  # noqa: PLC0415 - only the export reads the BSP
    from mapgen.model.bsp_file import open_bsp  # noqa: PLC0415

    reasons = [
        f"{name}: {model} ({count} solid props)"
        for name, bsp in sorted(bsps.items())
        for model, count in prop_shapes(open_bsp(bsp), corpus)["missing"].items()
    ]
    if reasons:
        raise RegionError(
            f"{corpus} lacks the models of solid props, so nothing was exported: use a complete corpus, import it "
            "again from a game install, or allow it with --allow-missing-models:\n" + "\n".join(reasons)
        )


def _export_one(
    corpus: Path,
    out: Path,
    name: str,
    bsp: Path,
    *,
    is_outside: bool,
    hull_links: bool,
    game_dir: Path | None,
    missing_models: bool = False,
    models_checked: bool = False,
) -> tuple[str, list[Path], list[str], list[tuple[str, float]], int]:
    """Export one map: the files written, the export check's failures, the seconds each part took and the most memory
    (bytes) this process has held."""
    # Only the export reads the BSP.
    from mapgen.geometry.collision import prop_shapes, unknown_brush_classes  # noqa: PLC0415
    from mapgen.model.bsp_file import open_bsp  # noqa: PLC0415
    from mapgen.sim.export_check import check_export, failures, processor_name  # noqa: PLC0415 - it imports this module

    jaxcache.configure()
    seconds: list[tuple[str, float]] = []
    began = time.monotonic()

    def lap(part: str) -> None:
        nonlocal began
        now = time.monotonic()
        seconds.append((part, now - began))
        began = now

    mesh_path = _map_file(out, name, MESH_SUFFIX)
    check_path = _map_file(out, name, CHECK_SUFFIX)
    if not missing_models and not models_checked:
        _refuse_missing_models(corpus, {name: bsp})
    sim, mesh = _outside_source(bsp, corpus, game_dir) if is_outside else _corpus_source(corpus, name, game_dir)
    lap("read map")
    if sim.map_name != name:
        raise RegionError(f"the simulator map of {name!r} is named {sim.map_name!r}")
    read = open_bsp(bsp)
    report = check_export(sim, mesh, unknown_brush_classes(read), prop_shapes(read, corpus))
    report["built_on"] = processor_name()
    lap("export check")
    out.mkdir(parents=True, exist_ok=True)
    if hull_links:
        sim = with_exported_links(sim, mesh, out)
        lap("hull links")
    map_path = write_sim_map(sim, out)
    write_mesh(mesh_path, mesh)
    check_path.write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    stamp_path = source_stamp_path(map_path)
    write_bytes_atomic(stamp_path, dumps(source_stamp(bsp)))
    spawns_path = _map_file(out, name, SPAWNS_SUFFIX)
    write_points(points_of_bsp(bsp), file_sha256(bsp), spawns_path, blocks_of_bsp(bsp), hurts_of_bsp(bsp))
    keys_path = _map_file(out, name, KEYS_SUFFIX)
    write_keys(sim, keys_path)
    written = [map_path, visibility_path(map_path), mesh_path, check_path, stamp_path, spawns_path, keys_path]
    if hull_links:
        written += [hull_links_path(out, name), border_ledges_path(out, name)]
    lap("write map files")
    if sim.ray_visibility is not None:
        written.append(ray_visibility_path(map_path))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux counts it in KiB
    return name, written, failures(report, missing_models=missing_models), seconds, peak


# A map's arguments for `_export_one`, in its order.
_ExportItem = tuple[Path, Path, str, Path, bool, bool, Path | None, bool, bool]


def _export_item(item: _ExportItem) -> tuple[str, list[Path], list[str], list[tuple[str, float]], int]:
    corpus, out, name, bsp, is_outside, hull_links, game_dir, missing_models, models_checked = item
    return _export_one(
        corpus,
        out,
        name,
        bsp,
        is_outside=is_outside,
        hull_links=hull_links,
        game_dir=game_dir,
        missing_models=missing_models,
        models_checked=models_checked,
    )


def _run_exports_threaded(
    work: Mapping[str, _ExportItem],
    map_workers: int,
    keep: Callable[[str, tuple[str, list[Path], list[str], list[tuple[str, float]], int]], None],
    broken: dict[str, BaseException],
) -> None:
    """Export maps concurrently in-process across up to `map_workers` threads."""
    with ThreadPoolExecutor(max_workers=min(map_workers, len(work))) as pool:
        futures = {pool.submit(_export_item, item): name for name, item in work.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                keep(name, future.result())
            except Exception as error:
                broken[name] = error


@contextlib.contextmanager
def _single_process_hygiene() -> Generator[None]:
    """Apply single-process threading and JAX preallocation hygiene so single-map exports do not oversubscribe CPU
    BLAS/OpenMP threads or preallocate the entire GPU."""
    settings: dict[str, str] = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ:
        settings["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if "TF_GPU_ALLOCATOR" not in os.environ:
        settings["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
    xla_flags = ensure_xla_flag(os.environ.get("XLA_FLAGS", ""), EXPORT_AUTOTUNE_FLAG)
    if xla_flags != os.environ.get("XLA_FLAGS"):
        settings["XLA_FLAGS"] = xla_flags
    saved = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run_exports(
    work: Mapping[str, _ExportItem], processes: int, device: int | None, *, map_workers: int = 1
) -> tuple[dict[str, tuple[list[Path], list[str]]], dict[str, BaseException]]:
    """Export every map in `work`, `processes` processes or `map_workers` in-process threads at a time: the files
    and check failures of each map that ended, and the error of each map that did not."""
    results: dict[str, tuple[list[Path], list[str]]] = {}
    broken: dict[str, BaseException] = {}

    def keep(name: str, result: tuple[str, list[Path], list[str], list[tuple[str, float]], int]) -> None:
        # Each map's times are logged as it finishes, so a long run shows its progress.
        results[name] = (result[1], result[2])
        for part, taken in result[3]:
            _EXPORT_LOG.info("export %s: %s %.1f s", name, part, taken)
        parts = dict(result[3])
        map_files_s = parts.get("read map", 0.0) + parts.get("export check", 0.0) + parts.get("write map files", 0.0)
        hull_links_s = parts.get("hull links", 0.0)
        total_s = sum(taken for _, taken in result[3])
        _EXPORT_LOG.info(
            "export %s: total %.1f s (map_files_s=%.2f hull_links_s=%.2f total_s=%.2f)",
            name,
            total_s,
            map_files_s,
            hull_links_s,
            total_s,
        )
        _EXPORT_LOG.info("export %s: process peak %.2f GiB", name, result[4] / 1024**3)

    if map_workers > 1:
        with _single_process_hygiene():
            _run_exports_threaded(work, map_workers, keep, broken)
    elif processes == 1:
        with _single_process_hygiene():
            for name, item in work.items():
                try:
                    keep(name, _export_item(item))
                except Exception as error:
                    raise RegionError(f"the export failed for {name} ({error})") from error
    else:
        out_of_memory: list[str] = []
        # Workers start fresh (a forked process would carry the parent's device state) and share the device.
        # A fresh worker for each map, so what one map leaves in a worker's memory never adds to the next.
        with (
            pool_environment(device, processes),
            worker_pool(
                ProcessPoolExecutor,
                processes,
                mp_context=multiprocessing.get_context("spawn"),
                max_tasks_per_child=1,
            ) as pool,
        ):
            futures = {pool.submit(_export_item, item): name for name, item in work.items()}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    keep(name, future.result())
                except Exception as error:
                    if is_device_out_of_memory(error):
                        out_of_memory.append(name)
                    else:
                        broken[name] = error
        # A map too big for its worker's share of the device is exported here, where it has the whole device.
        for name in sorted(out_of_memory):
            _EXPORT_LOG.warning("the worker for %s ran out of device memory; exporting it in this process", name)
            item = work[name]
            try:
                keep(name, _export_item(item))
            except Exception as error:
                broken[name] = error
    return results, broken


def export_sources(
    corpus: Path,
    out: Path,
    names: Collection[str] = STOCK_MAPS,
    *,
    maps: Collection[Path] = (),
    hull_links: bool = True,
    jobs: int | None = None,
    map_workers: int | None = None,
    game_dir: Path | None = None,
    missing_models: bool = False,
) -> list[Path]:
    """Write, for each corpus map in `names` and each map outside the corpus in `maps`, what
    `load_exported_sources` reads into `out`: the simulator map files
    (`<map>.simmap.json`, `<map>.simvis.npy`, `<map>.simray.npy`) and the collision mesh with the static
    props applied (`<map>.simmesh.npz`, with a mark on each face that comes from a prop), the links the hull
    cannot pass and those up a ledge (`<map>.simhull.json`, `<map>.borderledges.json`), the export check's report
    (`<map>.simcheck.json`,
    `mapgen.sim.export_check`), the spawn points of each zone (`<map>.simspawns.json`, `mapgen.sim.spawnpoints`), and
    the hashes of the BSP, the nav and the builder's code
    (`<map>.simmap.simsrc.json`). Copies no file of the corpus or of the maps. Returns the files written, sorted.

    Each path in `maps` is a BSP with its nav (`<name>.nav`) and map script (`<name>.txt`) next to it, in any
    folder; its name is the BSP's file stem, and its static props take their models from the corpus's `models/`.
    `game_dir` is the game install: each face of the mesh then holds the code of its material, read from it
    (`mapgen.geometry.materials`); without it every face is unknown. With `missing_models`, a solid prop whose model is
    neither in the corpus nor in the map is only counted in the report; otherwise the export stops before it builds or
    writes anything, and names the models of every map.
    A name given twice is refused before anything is written. With `hull_links` false, neither
    of the two files of links is written (the CPU build is slow), and `load_exported_sources` builds them when they are
    missing; the map then has no ways out (`mapgen.sim.inferlinks.with_ways_out`).
    With `jobs` above 1, that many processes export one map each (by default as many as the cores, the free
    memory and, on an accelerator, its memory allow); the files are the same as with one. A map whose worker
    runs out of device memory is exported again alone. The seconds each part took are logged per map as it ends
    (`mapgen.export`).

    Raises `RegionError`, after writing every map, when the check fails on any map, naming each reason."""
    keep_little_heap()
    bsps = {name: _map_file(corpus / name, name, ".bsp") for name in names}
    outside = {}
    for bsp in maps:
        name = bsp.stem
        _map_file(out, name, MESH_SUFFIX)
        if name in bsps or name in outside:
            raise RegionError(f"map {name!r} is given twice")
        outside[name] = bsp
    bsps.update(outside)
    names_sorted = sorted(bsps)
    checked_bsps = {name for name, bsp in bsps.items() if bsp.is_file()}
    if not missing_models:
        # A map that is not there is named by its own export.
        _refuse_missing_models(corpus, {name: bsps[name] for name in checked_bsps})
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    default_export_xla_flags()
    jaxcache.configure()
    threads = resolve_map_workers(len(names_sorted), map_workers=map_workers, jobs=jobs, hull_links=hull_links)
    if threads > 1 or (map_workers == 1 and jobs is None):
        processes, device = 1, None
    else:
        processes, device = export_pool(len(names_sorted), jobs, uses_device=hull_links)
    work = {
        name: (
            corpus,
            out,
            name,
            bsps[name],
            name in outside,
            hull_links,
            game_dir,
            missing_models,
            name in checked_bsps,
        )
        for name in names_sorted
    }
    started = time.monotonic()
    results, broken = _run_exports(work, processes, device, map_workers=threads)
    _EXPORT_LOG.info(
        "export summary: maps=%d jobs=%d wall_s=%.2f map_workers=%d",
        len(names_sorted),
        processes,
        time.monotonic() - started,
        threads,
    )
    written: list[Path] = []
    reasons: list[str] = []
    for name in sorted(results):
        written += results[name][0]
        reasons += results[name][1]
    if broken:
        first = sorted(broken)[0]
        raise RegionError(
            "the export failed for " + ", ".join(f"{name} ({error})" for name, error in sorted(broken.items()))
        ) from broken[first]
    if reasons:
        raise RegionError("the export check failed; do not train on these files:\n" + "\n".join(reasons))
    return sorted(written)


# The marks of a mesh's faces in its file, and what each marks.
_FACE_MARKS: Final = {
    "prop_faces": "prop",
    "clip_faces": "player clip",
    "sheet_faces": "displacement",
    "no_floor_faces": "no-floor",
    "glass_faces": "glass",
    "grate_faces": "grate",
    "pane_faces": "pane",
}


def read_mesh(path: Path) -> CollisionMesh:
    """The collision mesh of a file `write_mesh` wrote, checked."""
    try:
        with np.load(path, allow_pickle=False) as loaded:
            arrays = {key: loaded[key] for key in loaded.files}
    except (OSError, ValueError) as error:
        raise RegionError(f"{path}: cannot read the collision mesh ({error})") from error
    if "schema" not in arrays or str(arrays["schema"]) != MESH_SCHEMA:
        raise RegionError(f"{path} is not a {MESH_SCHEMA} file")
    if (
        "version" not in arrays
        or arrays["version"].shape != ()
        or int(arrays["version"]) not in {_OLDER_MESH, MESH_VERSION}
    ):
        raise RegionError(f"{path} is not version {MESH_VERSION} of {MESH_SCHEMA}")
    vertices, faces = arrays.get("vertices"), arrays.get("faces")
    if (
        vertices is None
        or faces is None
        or vertices.dtype != np.float64
        or faces.dtype != np.int64
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
    ):
        raise RegionError(f"{path}: the mesh arrays have the wrong shape or type")
    if len(faces) and (int(faces.min()) < 0 or int(faces.max()) >= len(vertices)):
        raise RegionError(f"{path}: a face names a vertex the mesh does not have")
    if not np.isfinite(vertices).all():
        raise RegionError(f"{path}: a vertex is not finite")
    # A mark that an older export lacks is None: no face has it.
    for name, what in _FACE_MARKS.items():
        flags = arrays.get(name)
        if flags is not None and (flags.dtype != np.bool_ or flags.shape != (len(faces),)):
            raise RegionError(f"{path}: the {what} face marks have the wrong shape or type")
    materials = arrays.get("face_materials")  # absent: every face is unknown
    if materials is not None and (materials.dtype != np.uint8 or materials.shape != (len(faces),)):
        raise RegionError(f"{path}: the face materials have the wrong shape or type")
    openings = _read_openings(path, arrays)
    try:
        mesh = CollisionMesh(
            vertices,
            faces,
            arrays.get("prop_faces"),
            arrays.get("clip_faces"),
            arrays.get("sheet_faces"),
            no_floor_faces=arrays.get("no_floor_faces"),
            glass_faces=arrays.get("glass_faces"),
            grate_faces=arrays.get("grate_faces"),
            pane_faces=arrays.get("pane_faces"),
            face_materials=materials,
        )
    except ValueError as error:
        raise RegionError(f"{path}: {error}") from error
    mesh.openings = openings
    return mesh


# The arrays of a mesh's `Openings` in its file and their types.
_OPENING_ARRAYS: Final = {
    "keys": np.int64,
    "low": np.float32,
    "high": np.float32,
    "mask": np.uint64,
    "clip": np.bool_,
}


def _read_openings(path: Path, arrays: Mapping[str, npt.NDArray[Any]]) -> Openings | None:
    found = {name: arrays.get(f"opening_{name}") for name in _OPENING_ARRAYS}
    if all(array is None for array in found.values()):
        return None
    rows = None if found["keys"] is None else found["keys"].shape
    for name, kind in _OPENING_ARRAYS.items():
        array = found[name]
        if array is None or array.dtype != kind or array.ndim != 1 or array.shape != rows:
            raise RegionError(f"{path}: the openings have the wrong shape or type")
    return Openings(**cast("dict[str, Any]", found))


def without_player_clip(mesh: CollisionMesh) -> CollisionMesh:
    """`mesh` without the faces of player clip: what a sight line, a round or a grenade meets."""
    if not mesh.clip_faces.any():
        return mesh
    kept = ~mesh.clip_faces
    out = CollisionMesh(
        mesh.vertices,
        mesh.faces[kept],
        mesh.prop_faces[kept],
        None,
        mesh.sheet_faces[kept],
        no_floor_faces=mesh.no_floor_faces[kept],
        glass_faces=mesh.glass_faces[kept],
        grate_faces=mesh.grate_faces[kept],
        pane_faces=mesh.pane_faces[kept],
        face_materials=mesh.face_materials[kept],
    )
    out.openings, out.walked = mesh.openings, mesh.walked
    return out


# A class of its own and not a field of `SimMap`: a change to `mapgen.sim.map` makes every export stale.
@dataclass(frozen=True, eq=False)
class ExportedMap(KeyedMap):
    """A map read from an export. It has no BSP and takes its collision mesh from the exported mesh file."""

    mesh_path: Path | None = None

    def collision_mesh(
        self, models_root: Path | None = None, *, player_clip: bool = False, game_dir: Path | None = None
    ) -> CollisionMesh:
        """The exported mesh, which holds the props and the materials already; `player_clip` as in `SimMap`."""
        assert self.mesh_path is not None
        mesh = read_mesh(self.mesh_path)
        return mesh if player_clip else without_player_clip(mesh)


def _read_exported_files(map_path: Path, mesh_path: Path) -> tuple[SimMap, CollisionMesh]:
    """The map and mesh of an export, the map as the exporter built it."""
    try:
        sim = read_sim_map(map_path)
    except SimMapError as error:
        raise RegionError(str(error)) from error
    parts = {f.name: getattr(sim, f.name) for f in fields(sim)}
    night = read_night_lighting(map_path.with_name(map_path.name.removesuffix(MAP_SUFFIX) + KEYS_SUFFIX))
    exported = ExportedMap(**parts, night_lighting=night, mesh_path=mesh_path.resolve())
    mesh = read_mesh(mesh_path)
    mesh.walked = hullroutes.walked_areas(exported)
    return exported, mesh


def _read_exported(map_path: Path, mesh_path: Path) -> tuple[SimMap, CollisionMesh]:
    """The map and mesh of an export, the map with its climbs: what a hull-link worker reads for itself."""
    sim, mesh = _read_exported_files(map_path, mesh_path)
    return apply_climbs(sim, ClimbFeatures(ladders=True, surfaces=True)), mesh


def refuse_stale_export(folder: Path, names: Collection[str]) -> None:
    """Raise `RegionError` when other code than this process's built a map of the export in `folder`, or when the
    export does not say which code did."""
    stale = []
    for name in sorted(names):
        try:
            stamp = json.loads(source_stamp_path(_map_file(folder, name, MAP_SUFFIX)).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stamp = None
        if not isinstance(stamp, dict) or stamp.get("builder") != running_builder():
            stale.append(name)
    if stale:
        raise RegionError(
            f"{folder}: other code built the export of {', '.join(stale)}, so it can differ from the maps of this "
            f"code. Write it again, on a machine with the maps: mapgen sim export-regions --out <new folder> "
            f"--game-dir <game install> --maps {' '.join(stale)} (--map <bsp> for a map outside the corpus)"
        )


def _exported_files(folder: Path, names: Collection[str], *, allow_stale: bool) -> dict[str, tuple[Path, Path]]:
    """The map file and the mesh file of each map in `names`; a missing file or a stale export raises."""
    files = {n: (_map_file(folder, n, MAP_SUFFIX), _map_file(folder, n, MESH_SUFFIX)) for n in sorted(names)}
    if missing := [n for n, paths in files.items() if not all(p.is_file() for p in paths)]:
        raise RegionError(
            f"{folder}: {', '.join(missing)} missing from the exported region files. To play without them, name "
            "the maps of the run: region_maps for levels 0 and 1, level2_train_maps and level2_holdout_maps for level 2"
        )
    if not allow_stale:
        refuse_stale_export(folder, names)
    return files


def _load_exported(
    files: Mapping[str, tuple[Path, Path]], load: Callable[[Path, Path], tuple[SimMap, CollisionMesh]]
) -> dict[str, tuple[SimMap, CollisionMesh]]:
    loaded = {}
    for name, (map_path, mesh_path) in files.items():
        with setuptiming.timed("map_read", name):
            loaded[name] = load(map_path, mesh_path)
        if loaded[name][0].map_name != name:
            raise RegionError(f"{map_path}: holds map {loaded[name][0].map_name!r}")
    return loaded


def load_exported_sources(
    folder: Path, names: Collection[str] = STOCK_MAPS, *, allow_stale: bool = False, plants: bool = True
) -> dict[str, RegionSource]:
    """The region sources of the maps in `names` from a folder `export_sources` wrote, with no BSP, nav or
    models: the same sources `load_sources` gives from the corpus. An export that other code wrote is refused
    (`refuse_stale_export`), unless `allow_stale` (for a measurement or a picture; training and exams never set it).
    The maps have the plants and view brushes of the export (`mapgen.sim.foliage`), unless `plants=False`."""
    files = _exported_files(folder, names, allow_stale=allow_stale)
    loaded = _load_exported(files, _read_exported)
    if plants:
        foliage.attach_exported({name: mesh for name, (_, mesh) in loaded.items()}, folder)
    with setuptiming.timed("hull_links"):
        swept = _without_ledges(with_hull_links_many(loaded, folder, files=files, load=_read_exported), loaded, folder)
    pointed = {n: with_exported_points(swept[n], folder, n, allow_missing=allow_stale) for n in sorted(loaded)}
    return {name: RegionSource(sim, loaded[name][1]) for name, sim in pointed.items()}


def load_drawn_map(folder: Path, name: str, *, allow_stale: bool = False) -> tuple[SimMap, CollisionMesh]:
    """The map `name` of an export with its climbs and its mesh, which is all a picture of it needs. The checks of
    what a hull passes are left out: they take minutes and only close links for routes."""
    return _load_exported(_exported_files(folder, [name], allow_stale=allow_stale), _read_exported)[name]


def with_checked_links(
    maps: Mapping[str, tuple[SimMap, CollisionMesh]],
    cache: Path,
    files: Mapping[str, tuple[Path, Path]] | None = None,
) -> dict[str, SimMap]:
    """Whole maps with the links left out that a hull cannot pass (`with_hull_links_many`), the climbs still aside for
    the stage to add. The links of the climbs are checked too, so a map shares its stored links with its regions."""
    climbs = ClimbFeatures(ladders=True, surfaces=True)
    climbed = {name: (apply_climbs(sim, climbs), mesh) for name, (sim, mesh) in maps.items()}
    swept = _without_ledges(with_hull_links_many(climbed, cache, files=files, load=_read_exported), climbed, cache)
    return {name: replace(maps[name][0], blocked_links=swept[name].blocked_links) for name in sorted(maps)}


def load_exported_maps(
    folder: Path, names: Collection[str], *, plants: bool = True
) -> dict[str, tuple[SimMap, CollisionMesh]]:
    """The whole maps in `names` with their meshes, from a folder `export_sources` wrote: what level 2 plays. A stale
    export is refused, as in `load_exported_sources`, and so is leaving out the plants unless `plants=False`."""
    files = _exported_files(folder, names, allow_stale=False)
    loaded = _load_exported(files, _read_exported_files)
    if plants:
        foliage.attach_exported({name: mesh for name, (_, mesh) in loaded.items()}, folder)
    linked = with_checked_links(loaded, folder, files)
    return {name: (with_exported_points(linked[name], folder, name), loaded[name][1]) for name in linked}


__all__ = [
    "CALIBRATION_HELD_OUT_MAPS",
    "CHECK_SUFFIX",
    "COMMUNITY_HELD_OUT_MAPS",
    "DEFAULT_GPU_MAP_WORKERS",
    "LONG_MAX_AREAS",
    "LONG_RADIUS",
    "MAX_AREAS",
    "MIN_AREAS",
    "RADIUS",
    "REGION_HELD_OUT_MAPS",
    "STOCK_MAPS",
    "WORKSHOP_MAPS",
    "ExportedMap",
    "Region",
    "RegionError",
    "RegionSource",
    "clear_memory",
    "community_held_out",
    "community_map_names",
    "export_sources",
    "held_out_maps",
    "ladder_edge_held_out",
    "load_drawn_map",
    "load_exported_maps",
    "load_exported_sources",
    "load_sources",
    "read_mesh",
    "refuse_stale_export",
    "resolve_map_workers",
    "sample_long_regions",
    "sample_regions",
    "shared_sources",
    "split_anchors",
    "with_checked_links",
    "without_player_clip",
    "write_mesh",
]
