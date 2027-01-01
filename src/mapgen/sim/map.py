"""The simulator map: one deterministic description of a map to play on.

It holds every nav area with its connections and walking costs, the nav's
precomputed area-to-area visibility, each area's light level and light sources
(`mapgen.sim.lighting`), and each stage's spawn zones, spawn points and
objective resolved to nav areas. It is built from a compiled map's
`.bsp` and `.nav` (and the map script next to them) with the existing readers:
the nav parser, the nav graph and the objective graph. Nothing is parsed again.

Visibility follows the Source SDK 2013 rule (`CNavArea::IsPotentiallyVisible`).
The nav stores it delta-encoded: an area that inherits visibility starts from
the list its inherit source stores, and its own entries replace those entries
one by one. An area is visible when its entry's attribute has bit 0 set
(potentially visible), so an entry with attribute 0 removes an area the source
lists. Like the game, only one level is followed: the inherit source's own list
is used as stored, never the source's own inherit source, so a chain or a cycle
cannot loop. An inherit source that is not an area of the nav (0 or an unknown
id) means the area inherits nothing, and entries naming unknown areas are
dropped.

The map is two files, both deterministic for the same inputs: JSON through the
shared serializer with areas, edges and stages, and a `.npy` side file with the
resolved visibility as `np.packbits` rows in area order. Both record the sha256
of the input `.nav`, and a pair whose hashes differ is refused. The BSP's
collision data for exact line-of-sight rays is not copied: the model keeps the
path of the BSP and builds the collision mesh from it on request.

The map also keeps what players use that the nav leaves out, apart from the
played areas and edges: the BSP ladders the nav does not join and the
surfaces a jump reaches (`mapgen.analyze.climbs`). Each ladder gives a ladder
edge each way between the area at its bottom and the area at its top; each
surface gives a new area with a jump edge up from the area it is reached from
and a drop edge back. Stock bots follow the nav only, so every one of these
edges is marked as not usable by them. `mapgen.sim.climbs` adds them to the
played map behind curriculum flags.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
from srctools.bsp import BSP
from srctools.vmf import VMF, Entity

from mapgen.analyze.climbs import MAX_JUMP_HEIGHT, match_nav_ladders, reachable_surfaces
from mapgen.analyze.doors import crossing_connections, read_items, read_ladders
from mapgen.analyze.output import dumps
from mapgen.corpus import default_corpus_dir
from mapgen.geometry.collision import (
    BrushPlanes,
    CollisionMesh,
    OutsideWorld,
    hurt_volumes,
    load_collision_mesh,
    solid_prop_count,
    water_volumes,
)
from mapgen.hashing import file_sha256
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.bsp_file import open_bsp
from mapgen.model.exposure import CROUCH_EYE_HEIGHT
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import AreaAttribute, NavArea, NavMesh, Vec3, read_nav
from mapgen.model.navgraph import (
    GRAVITY,
    JUMP_PENALTY,
    LADDER_SPEED,
    area_center,
    build_nav_graph,
    nav_ladder_edges,
)
from mapgen.model.objectives import VERTICAL_TOLERANCE, ObjectiveGraph, SpawnZone, build_objective_graph
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import walks
from mapgen.sim.breaks import bsp_brush_reader, stage_broken_areas
from mapgen.sim.builderhash import running_builder
from mapgen.sim.fog import FogController, FogVolume, area_fog_volume, read_fog
from mapgen.sim.lighting import LightSource, area_lighting
from mapgen.sim.movement import RUN_SPEED, area_speed
from mapgen.sim.water import WATER_SAMPLES, Box, touching, wet_speed

if TYPE_CHECKING:
    from mapgen.sim.hullfield import HullField
    from mapgen.sim.regions import Region

SCHEMA_NAME: Final = "sim_map"
SCHEMA_VERSION: Final = 15
# Older map files are refused: their edge times are at the old speeds, so they need a
# rebuild with `mapgen sim map`.
_READABLE_VERSIONS: Final = (SCHEMA_VERSION,)

# Where simulator files of stock maps are kept, outside the repository.
SIM_CACHE_ENV: Final = "MAPGEN_SIM_CACHE"
DEFAULT_SIM_CACHE: Final = Path("/workspace/sim-cache")

# Bit 0 of a visibility entry's attribute: the area is potentially visible.
POTENTIALLY_VISIBLE: Final = 1

# Line-of-sight rays: the standing eye height above the floor (in a crouch-only area
# the crouched one, `CROUCH_EYE_HEIGHT`), and the fixed sample of area pairs.
PAIR_SAMPLE: Final = 2000
MAX_RANGE: Final = 4096.0  # the sight range of the sight analyzers
SAMPLE_SEED: Final = 20_141_031

_MAP_SUFFIX: Final = ".simmap.json"
_VISIBILITY_SUFFIX: Final = ".simvis.npy"
_RAY_SUFFIX: Final = ".simray.npy"

# A ladder's end belongs to the area whose box, widened by this, holds it in x and y
# and whose floor is nearest its height, within `VERTICAL_TOLERANCE`.
LADDER_REACH: Final = 32.0


# Who moves on a map: a human-like player uses every edge; a stock bot follows the nav only, so it never uses
# an edge marked as not usable by stock bots.
Movement = Literal["human", "stock_bot"]
MOVEMENT_CLASSES: Final[tuple[Movement, ...]] = ("human", "stock_bot")


class SimMapError(ValueError):
    """The simulator map file or its inputs are not usable."""


@dataclass(frozen=True)
class SimArea:
    id: int
    center: Vec3
    attributes: int
    # Corners: north-west, north-east, south-east, south-west.
    corners: tuple[Vec3, Vec3, Vec3, Vec3]
    place: str | None
    # The light at the area's eye (`mapgen.sim.lighting`); 0.0 for maps built in code without one.
    light: float = 0.0
    # The strongest light sources a viewer in the area faces, strongest first.
    glare: tuple[LightSource, ...] = ()
    # The index into the map's `fog_volumes` of the first volume that holds the area's center; None when none does.
    fog_volume: int | None = None
    # The nav's hiding spots in the area, in its order: the places the game's bots pick to hold.
    hiding_spots: tuple[Vec3, ...] = ()
    # The light the nav holds for each corner, in the order of `corners` (`NavArea.light_intensity`): what the
    # game's bots read. 1.0 is full light, as in a nav that no light was baked into.
    corner_light: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    # The nav's flags of each hiding spot (`mapgen.model.nav.HidingSpotFlag` bits), in the order of `hiding_spots`.
    hiding_spot_flags: tuple[int, ...] = ()


@dataclass(frozen=True)
class SimEdge:
    """One way to walk from one area into another."""

    source: int
    target: int
    distance: float  # units
    seconds: float  # running time at the simulator's speeds (`mapgen.sim.movement`)
    kind: str  # walk, jump, drop or ladder
    # False for the ladders and surfaces outside the nav: stock bots never use them.
    stock_bots: bool = True
    # True for a walk link the export inferred between touching areas (`mapgen.sim.inferlinks`).
    inferred: bool = False
    # True for a link that is the way out of a closed part (`mapgen.sim.inferlinks.with_ways_out`): an inferred one, or
    # one of the nav down a steep face. It passed a rule of its own, so the hull tests of the other links leave it open.
    way_out: bool = False


@dataclass(frozen=True)
class SimZone:
    name: str
    team: int
    spawn_points: tuple[Vec3, ...]
    nav_areas: tuple[int, ...]


@dataclass(frozen=True)
class SimObjective:
    kind: str  # cache or capture_zone
    position: Vec3
    nav_areas: tuple[int, ...]


@dataclass(frozen=True)
class SimStage:
    index: int
    objective: SimObjective | None
    attacker_spawn: SimZone | None
    defender_spawn: SimZone | None
    problems: tuple[str, ...] = ()
    # Nav areas gone in this stage: they stand on a breakable that an earlier stage's objective broke
    # (`mapgen.sim.breaks`). Routes in this stage leave them out.
    broken_areas: tuple[int, ...] = ()
    # A cache no attacker can walk to from the spawn: the reachable area that stands in for its areas, or
    # `unreachable` when none qualifies (`mapgen.sim.reach`).
    stand_in_area: int | None = None
    unreachable: bool = False
    # Links of `SimMap.blocked_links` that this stage's routes take all the same: an earlier stage's objective took away
    # the wall or the door across them (`mapgen.sim.breakage.with_objective_walls`). Not in a map file.
    opened_links: frozenset[tuple[int, int]] = frozenset()

    @property
    def objective_areas(self) -> tuple[int, ...]:
        """The areas where attackers take the objective: its own, then the stand-in; () without an objective."""
        if self.objective is None:
            return ()
        if self.stand_in_area is None or self.stand_in_area in self.objective.nav_areas:
            return self.objective.nav_areas
        return (*self.objective.nav_areas, self.stand_in_area)


@dataclass(frozen=True)
class SimDoor:
    """A door, or a glass or thin breakable, and the nav connections it sits across.

    `mapgen.sim.doors` decides what it does to sight and movement."""

    entity: int  # the entity's index in the BSP's entity lump
    kind: str  # door or breakable
    mins: Vec3
    maxs: Vec3
    opening_mode: str  # touch, use or none (a trigger or a script opens it); none for breakables
    locked: bool
    closed: bool  # the state at round start; breakables are intact
    # Connected area pairs (lower id first) whose centre-to-centre line crosses the box.
    crossings: tuple[tuple[int, int], ...]
    # The entity's `hammerid` key, which the puppet plugin also reads; None when the entity has none.
    hammerid: int | None = None
    # A door that swings instead of sliding: it opens on touch in another time.
    rotating: bool = False
    # A pane: people see through it, and a player cannot walk through it.
    glass: bool = False


@dataclass(frozen=True)
class RayAgreement:
    """How BSP rays compare with the nav's visibility over a sample of area pairs."""

    pairs: int
    agree: int  # pairs where rays and the nav give the same answer
    nav_only: int  # the nav says visible, rays say blocked
    ray_only: int  # rays say visible, the nav says not

    @property
    def share(self) -> float:
        """The agreeing share of the pairs; 1.0 for an empty sample."""
        return self.agree / self.pairs if self.pairs else 1.0


def eye_height(area: SimArea) -> float:
    """How high above the floor a player's eye is in `area`: crouched in a crouch-only area, else standing."""
    return CROUCH_EYE_HEIGHT if area.attributes & AreaAttribute.CROUCH else EYE_HEIGHT


def crouch_only(sim: SimMap) -> npt.NDArray[np.bool_]:
    """For each area, in area order, whether it is crouch-only (attribute `CROUCH`): a player there is crouched."""
    return sim.crouch_areas


# Threads that cast the rays of a map's area pairs, for a process in a pool of workers that read maps at the same
# time: the pool sets it to the container's cores divided by its processes. The matrix is the same for any count.
RAY_THREADS_ENV: Final = "MAPGEN_RAY_THREADS"


def ray_threads() -> int:
    """The threads that cast rays: `MAPGEN_RAY_THREADS` when it is a number, else every core the container
    allows (a lone process owns them all)."""
    value = os.environ.get(RAY_THREADS_ENV, "")
    if value.isdigit():
        return max(1, int(value))
    from mapgen.sim.hullroutes import container_limits  # noqa: PLC0415 - it imports this module

    return container_limits()[0]


# Area pairs batched into one GPU ray-visibility call (~51k rays at 5x5 samples, <3 MiB host RAM).
_GPU_PAIR_BATCH: Final = 2048


def _ray_matrix_gpu(
    centers: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
    mesh: CollisionMesh,
    max_range: float,
) -> npt.NDArray[np.bool_]:
    """Compute the symmetric ray-visibility matrix in memory-bounded GPU batches."""
    count = len(centers)
    samples = points.shape[1]
    rows = np.zeros((count, count), dtype=bool)
    src_parts: list[npt.NDArray[np.intp]] = []
    dst_parts: list[npt.NDArray[np.intp]] = []
    queued = 0

    def flush() -> None:
        nonlocal queued
        if queued == 0:
            return
        src = np.concatenate(src_parts)
        dst = np.concatenate(dst_parts)
        src_parts.clear()
        dst_parts.clear()
        queued = 0
        segments = np.empty((len(src), samples, samples, 2, 3), dtype=np.float64)
        segments[:, :, :, 0] = points[src][:, :, None, :]
        segments[:, :, :, 1] = points[dst][:, None, :, :]
        clear = mesh.visible_many(segments.reshape(-1, 2, 3)).reshape(len(src), -1).any(axis=1)
        if clear.any():
            rows[src[clear], dst[clear]] = True

    for i in range(count - 1):
        near = np.flatnonzero(np.linalg.norm(centers[i + 1 :] - centers[i], axis=1) <= max_range) + i + 1
        if len(near) == 0:
            continue
        for start in range(0, len(near), _GPU_PAIR_BATCH):
            part = near[start : start + _GPU_PAIR_BATCH]
            src_parts.append(np.full(len(part), i, dtype=np.intp))
            dst_parts.append(part)
            queued += len(part)
            if queued >= _GPU_PAIR_BATCH:
                flush()
    flush()
    rows |= rows.T
    return rows


def _ray_matrix(sim: SimMap, mesh: CollisionMesh, max_range: float) -> npt.NDArray[np.uint8]:
    """Packed rows of the ray visibility of every area pair within `max_range`; cast in GPU batches when
    JAX GPU raytracing is active, otherwise on `ray_threads()` CPU threads."""
    count = len(sim.areas)
    if count == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    centers = np.array([a.center for a in sim.areas], dtype=np.float64)
    points = np.stack([_sample_points(a) for a in sim.areas])  # (areas, samples, 3)
    points[:, :, 2] += sim.eye_heights[:, None]
    samples = points.shape[1]

    from mapgen.sim.gpu_raytrace import gpu_raytrace_enabled  # noqa: PLC0415

    if gpu_raytrace_enabled():
        return np.packbits(_ray_matrix_gpu(centers, points, mesh, max_range), axis=1)

    rows = np.zeros((count, count), dtype=bool)

    def cast_from(i: int) -> tuple[int, npt.NDArray[np.intp]]:
        near = np.flatnonzero(np.linalg.norm(centers[i + 1 :] - centers[i], axis=1) <= max_range) + i + 1
        if len(near) == 0:
            return i, near
        segments = np.empty((len(near), samples, samples, 2, 3), dtype=np.float64)
        segments[:, :, :, 0] = points[i][None, :, None, :]
        segments[:, :, :, 1] = points[near][:, None, :, :]
        clear = mesh.visible_many(segments.reshape(-1, 2, 3)).reshape(len(near), -1).any(axis=1)
        return i, near[clear]

    # The ray cast leaves the interpreter lock, so source areas run on threads; each writes its own row.
    threads = max(1, min(ray_threads(), count - 1))
    if threads == 1:
        results: Iterable[tuple[int, npt.NDArray[np.intp]]] = map(cast_from, range(count - 1))
        for i, seen in results:
            rows[i, seen] = True
    else:
        with ThreadPoolExecutor(threads) as pool:
            for i, seen in pool.map(cast_from, range(count - 1)):
                rows[i, seen] = True
    rows |= rows.T
    return np.packbits(rows, axis=1)


def _sample_points(area: SimArea) -> npt.NDArray[np.float64]:
    """The area's centre and the points halfway from it to each corner, on the area's floor."""
    center = np.array(area.center, dtype=np.float64)
    corners = np.array(area.corners, dtype=np.float64)
    return np.vstack([center, (center + corners) / 2])


def eye_points(area: SimArea) -> npt.NDArray[np.float64]:
    """The area's sample points raised to its eye height."""
    points = _sample_points(area)
    points[:, 2] += eye_height(area)
    return points


@dataclass(frozen=True, eq=False)
class SimMap:
    """The simulator's map. Tests build one in code through the constructor."""

    map_name: str
    attacking_team: int | None
    areas: tuple[SimArea, ...]
    edges: tuple[SimEdge, ...]
    # Resolved nav visibility: row i, bit j (np.packbits order) is set when
    # areas[i] sees areas[j]. Build one in code with `visibility_matrix`.
    visibility: npt.NDArray[np.uint8]
    stages: tuple[SimStage, ...]
    # The compiled BSP the collision mesh comes from; None for maps built in code.
    bsp_path: Path | None = None
    # sha256 (hex) of the .nav the map was built from; None for maps built in code.
    nav_sha256: str | None = None
    # The same matrix shape from BSP rays (see `with_ray_visibility`); None until computed or read.
    ray_visibility: npt.NDArray[np.uint8] | None = None
    # Doors, glass and thin breakables of the map, by entity index.
    doors: tuple[SimDoor, ...] = ()
    # The areas of the surfaces outside the nav, and the ladder and surface edges the nav
    # leaves out; not played until `mapgen.sim.climbs.apply_climbs` adds them.
    climb_areas: tuple[SimArea, ...] = ()
    climb_edges: tuple[SimEdge, ...] = ()
    # The links (source, target area ids) the player's hull cannot pass (`mapgen.sim.hullroutes`): no route
    # of any movement class takes them. Empty for a map whose links were not checked.
    blocked_links: frozenset[tuple[int, int]] = frozenset()
    # The map's fog (`mapgen.sim.fog`): every `env_fog_controller` and `fog_volume`, in entity order. Empty for a
    # map without fog.
    fog_controllers: tuple[FogController, ...] = ()
    fog_volumes: tuple[FogVolume, ...] = ()
    # What decides sight between two players on the map (`mapgen.sim.sight`), and what the motor moves against. The
    # hull field of the map's collision mesh, and the region the map was cut to, which holds its cast sight table.
    # None for a map without them; the simulator map file stores neither (`mapgen.sim.level0tables.region_world`
    # and `map_world` add them).
    hull_field: HullField | None = None
    region: Region | None = None
    # The low and high corner of each water brush (`mapgen.sim.water`), in the order of the BSP reader.
    water: tuple[Box, ...] = ()

    @property
    def inferred_link_count(self) -> int:
        """How many of the map's links were inferred between touching areas."""
        return sum(1 for e in self.edges if e.inferred)

    @cached_property
    def _index(self) -> dict[int, int]:
        return {area.id: i for i, area in enumerate(self.areas)}

    @cached_property
    def crouch_areas(self) -> npt.NDArray[np.bool_]:
        """Read-only, in area order: whether each area is crouch-only. Built once, because every tick reads it."""
        flags = np.array([bool(a.attributes & AreaAttribute.CROUCH) for a in self.areas], dtype=np.bool_)
        flags.flags.writeable = False
        return flags

    @cached_property
    def eye_heights(self) -> npt.NDArray[np.float64]:
        """Read-only, in area order: each area's `eye_height`. Built once, because every tick reads it."""
        heights = np.array([eye_height(a) for a in self.areas], dtype=np.float64)
        heights.flags.writeable = False
        return heights

    def usable_edges(self, movement: Movement) -> list[tuple[int, SimEdge]]:
        """The edges a player of the movement class uses, with their index into `edges`: none of the
        `blocked_links`; a ladder edge is never blocked, as the hull does not walk it)."""
        if movement not in MOVEMENT_CLASSES:
            raise SimMapError(f"movement class {movement!r} is not one of {list(MOVEMENT_CLASSES)}")
        blocked = self.blocked_links
        return [
            (i, e)
            for i, e in enumerate(self.edges)
            if (movement == "human" or e.stock_bots) and (e.kind == "ladder" or (e.source, e.target) not in blocked)
        ]

    def graph(self, movement: Movement = "human", stage: int | None = None) -> nx.DiGraph[int]:
        """The walkable graph of a movement class: node = area id, edge attributes `distance`, `time` and `kind`.

        A stock bot's graph leaves out the edges stock bots do not use; it has every area. With `stage` it holds the
        `opened_links` of that stage too."""
        if stage is not None and self._stage(stage).opened_links:
            return self._opened(self._stage(stage)).graph(movement)
        graph: nx.DiGraph[int] = nx.DiGraph()
        for area in self.areas:
            graph.add_node(area.id, position=area.center, attributes=area.attributes)
        for _, edge in self.usable_edges(movement):
            graph.add_edge(edge.source, edge.target, distance=edge.distance, time=edge.seconds, kind=edge.kind)
        return graph

    def next_hops(
        self, targets: Sequence[int], movement: Movement = "human"
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        """Two T x N tables of the fastest walks (by edge `time`) from every area to each target area id, on
        the graph of the movement class (`graph`).

        The first holds the index into `edges` of the first edge from area i towards target t (-1 at the
        target or with no walk), the second the number of edges of that walk (-1 with no walk). Following the
        first table edge by edge from any area walks one shortest path, since the walks of one target come
        from one shortest-path tree. With two edges between the same areas, the later one is the graph's.
        Between walks of equal time the pick is scipy's and the same on every run (`mapgen.sim.walks`). The
        rows come from the table `load_walks` read, or are searched once per target and kept with the map,
        so later batches on the map reuse them."""
        index = self._index
        unknown = [t for t in targets if t not in index]
        if unknown:
            raise SimMapError(f"targets {unknown} are not areas of the map")
        shape = (len(targets), len(self.areas))
        if not targets:
            return np.full(shape, -1, dtype=np.int32), np.full(shape, -1, dtype=np.int32)
        columns = np.array([index[t] for t in targets], dtype=np.int64)
        loaded = self._walk_tables.get(movement)
        if loaded is not None:
            return walks.decode(loaded[0], loaded[1], columns)
        rows = self._next_hop_rows.setdefault(movement, {})
        missing = [t for t in dict.fromkeys(targets) if t not in rows]
        if missing:
            graph = walks.walk_graph(self, movement)
            first, hops = walks.shortest_walks(graph, np.array([index[t] for t in missing], dtype=np.int64))
            first.flags.writeable = hops.flags.writeable = False
            for i, target in enumerate(missing):
                rows[target] = (first[i], hops[i])
        return np.stack([rows[t][0] for t in targets]), np.stack([rows[t][1] for t in targets])

    def stage_next_hops(
        self, targets: Sequence[int], stage: int, movement: Movement = "human"
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        """`next_hops` for the walks of one stage: they never enter the stage's `broken_areas`, but an agent
        that stands on one walks off it, and they take its `opened_links`. A stage without either has the map's
        walks."""
        current = self._stage(stage)
        if not current.broken_areas and not current.opened_links:
            return self.next_hops(targets, movement)
        index = self._index
        unknown = [t for t in targets if t not in index]
        if unknown:
            raise SimMapError(f"targets {unknown} are not areas of the map")
        return walks.shortest_walks(
            self._stage_graph(current, movement), np.array([index[t] for t in targets], dtype=np.int64)
        )

    def objective_walks(
        self, stage: int, movement: Movement = "human"
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]] | None:
        """For each area (by index), the stage's walk to the area it can reach whose centre is nearest to the
        objective, the lower id on a tie: the first edge (-1 when already there), the edge count and the end
        area index. None for a stage without an objective.

        An agent with no walk to its goal takes this walk instead, as the puppet brain does: it heads for the
        objective rather than standing still. The walk never enters the stage's `broken_areas`, and it takes its
        `opened_links`."""
        current = self._stage(stage)
        if current.objective is None:
            return None
        centers = np.array([a.center for a in self.areas], dtype=np.float64).reshape(-1, 3)
        distance = np.linalg.norm(centers - np.asarray(current.objective.position, dtype=np.float64), axis=1)
        ids = np.array([a.id for a in self.areas], dtype=np.int64)
        rank = np.empty(len(ids), dtype=np.int64)
        rank[np.lexsort((ids, distance))] = np.arange(len(ids), dtype=np.int64)
        return walks.toward_nearest(self._stage_graph(current, movement), rank)

    def _stage_graph(self, stage: SimStage, movement: Movement) -> walks.WalkGraph:
        """The graph of the walks of one stage: with its `opened_links` and without entries into its `broken_areas`.
        The indexes into `edges` are the map's own."""
        index = self._index
        removed = np.array(sorted(index[a] for a in stage.broken_areas if a in index), dtype=np.int64)
        return walks.without_entries(walks.walk_graph(self._opened(stage), movement), removed)

    def _opened(self, stage: SimStage) -> SimMap:
        """The map with the `opened_links` of the stage."""
        if not stage.opened_links:
            return self
        return replace(self, blocked_links=self.blocked_links - stage.opened_links)

    def _stage(self, stage: int) -> SimStage:
        if not 0 <= stage < len(self.stages):
            raise SimMapError(f"stage {stage} is not a stage of the map")
        return self.stages[stage]

    def load_walks(self, cache: Path) -> bool:
        """Read the walk tables of every area as a target from the simulator cache `cache`, or build and write
        them there; later `next_hops` calls read rows from them. Returns whether every table came from the
        cache. A stock bot whose graph is a human's shares the human table."""
        human_graph, human_table, cached = walks.cached_walk_table(self, "human", cache)
        self._walk_tables["human"] = (human_graph, human_table)
        if all(e.stock_bots for e in self.edges):
            self._walk_tables["stock_bot"] = (human_graph, human_table)
            return cached
        stock_graph, stock_table, stock_cached = walks.cached_walk_table(self, "stock_bot", cache)
        self._walk_tables["stock_bot"] = (stock_graph, stock_table)
        return cached and stock_cached

    @cached_property
    def _walk_tables(self) -> dict[Movement, tuple[walks.WalkGraph, npt.NDArray[np.void]]]:
        """The compact walk tables `load_walks` read, by movement class."""
        return {}

    @cached_property
    def _next_hop_rows(self) -> dict[Movement, dict[int, tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]]]:
        """The `next_hops` rows of each movement class and target already computed: built once per map."""
        return {}

    def sees(self, source: int, target: int) -> bool:
        """Whether the nav says `source` can see `target`."""
        index = self._index
        if source not in index or target not in index:
            return False
        column = index[target]
        return bool(self.visibility[index[source], column >> 3] & (0x80 >> (column & 7)))

    def visible_from(self, source: int) -> tuple[int, ...]:
        """The sorted ids of the areas `source` sees."""
        if source not in self._index:
            return ()
        row = np.unpackbits(self.visibility[self._index[source]], count=len(self.areas)).astype(bool)
        return tuple(sorted(self.areas[i].id for i in np.flatnonzero(row)))

    def collision_mesh(
        self, models_root: Path | None = None, *, player_clip: bool = False, game_dir: Path | None = None
    ) -> CollisionMesh:
        """The BSP's sight-blocking geometry, for exact ray checks.

        The static props are part of it, with the models of the folder `models_folder` finds. A map with solid
        props and none in the mesh is refused: every ray would go through them. `player_clip` adds the player clip
        a player stands on (`load_collision_mesh`). `game_dir` is the game install the faces' material codes are
        read from."""
        if self.bsp_path is None:
            raise SimMapError(f"simulator map {self.map_name!r} was not built from a BSP")
        models = models_folder(self.bsp_path, models_root)
        mesh = load_collision_mesh(self.bsp_path, models, player_clip=player_clip, game_dir=game_dir)
        if not mesh.prop_faces.any() and (props := solid_prop_count(open_bsp(self.bsp_path))):
            raise SimMapError(
                f"{self.bsp_path.name}: the map has {props} solid props, but the collision mesh has none: no model "
                f"of them is in the map or in {models or 'the corpus'}"
            )
        return mesh

    def ray_sees(self, mesh: CollisionMesh, source: int, target: int) -> bool:
        """Whether a ray links the two areas: some sample eye of `source` sees a sample point of `target`."""
        return bool(self.ray_sees_pairs(mesh, [(source, target)])[0])

    def ray_sees_pairs(self, mesh: CollisionMesh, pairs: Sequence[tuple[int, int]]) -> npt.NDArray[np.bool_]:
        """`ray_sees` for each (source, target) pair, cast in one batch. An unknown area id raises `SimMapError`."""
        index = self._index
        for pair in pairs:
            for area_id in pair:
                if area_id not in index:
                    raise SimMapError(f"simulator map {self.map_name!r} has no area {area_id}")
        if not pairs:
            return np.zeros(0, dtype=np.bool_)
        points = {a: eye_points(self.areas[index[a]]) for pair in pairs for a in pair}
        count = len(next(iter(points.values())))
        segments = np.empty((len(pairs), count, count, 2, 3), dtype=np.float64)
        for k, (source, target) in enumerate(pairs):
            segments[k, :, :, 0] = points[source][:, None, :]
            segments[k, :, :, 1] = points[target][None, :, :]
        clear = mesh.visible_many(segments.reshape(-1, 2, 3)).reshape(len(pairs), -1)
        return np.asarray(clear.any(axis=1), dtype=np.bool_)

    def with_ray_visibility(self, mesh: CollisionMesh, max_range: float = MAX_RANGE) -> SimMap:
        """A copy that holds the area-to-area visibility from rays: the filter the simulator uses.

        Two areas are linked when `ray_sees` is true for them and their centres are at most `max_range` apart
        (the sight range of the sight analyzers). The matrix is symmetric: each area's eyes have that area's
        height, whichever end of the ray they are."""
        return replace(self, ray_visibility=_ray_matrix(self, mesh, max_range))

    def ray_visible(self, source: int, target: int) -> bool:
        """Whether the ray matrix links `source` and `target`. Needs `with_ray_visibility` or a read matrix."""
        matrix = self._ray_matrix_or_raise()
        index = self._index
        if source not in index or target not in index:
            return False
        column = index[target]
        return bool(matrix[index[source], column >> 3] & (0x80 >> (column & 7)))

    def ray_visible_from(self, source: int) -> tuple[int, ...]:
        """The sorted ids of the areas the ray matrix links to `source`."""
        matrix = self._ray_matrix_or_raise()
        if source not in self._index:
            return ()
        row = np.unpackbits(matrix[self._index[source]], count=len(self.areas)).astype(bool)
        return tuple(sorted(self.areas[i].id for i in np.flatnonzero(row)))

    def _ray_matrix_or_raise(self) -> npt.NDArray[np.uint8]:
        if self.ray_visibility is None:
            raise SimMapError(f"simulator map {self.map_name!r} has no ray visibility matrix")
        return self.ray_visibility

    def sample_area_pairs(self, count: int = PAIR_SAMPLE, seed: int = SAMPLE_SEED) -> tuple[tuple[int, int], ...]:
        """Up to `count` distinct ordered pairs of different areas, drawn with a fixed seed and sorted."""
        n = len(self.areas)
        total = n * (n - 1)
        if total <= 0:
            return ()
        rng = np.random.default_rng(seed)
        picks = rng.choice(total, size=min(count, total), replace=False)
        pairs = []
        for flat in sorted(int(p) for p in picks):
            i, j = divmod(flat, n - 1)
            j += j >= i
            pairs.append((self.areas[i].id, self.areas[j].id))
        return tuple(pairs)

    def ray_agreement(self, mesh: CollisionMesh, count: int = PAIR_SAMPLE, seed: int = SAMPLE_SEED) -> RayAgreement:
        """Compare rays with the nav's visibility on the seeded sample of area pairs."""
        pairs = self.sample_area_pairs(count, seed)
        ray = self.ray_sees_pairs(mesh, pairs)
        nav = np.array([self.sees(a, b) for a, b in pairs], dtype=np.bool_)
        return RayAgreement(
            pairs=len(pairs),
            agree=int(np.count_nonzero(ray == nav)),
            nav_only=int(np.count_nonzero(nav & ~ray)),
            ray_only=int(np.count_nonzero(ray & ~nav)),
        )


def models_folder(bsp_path: Path, models_root: Path | None = None) -> Path | None:
    """The folder whose `models/` tree gives a map's static props their shapes (the props' model names start with
    `models/`): `models_root`, or by default the folder above the map's own (the corpus layout), else the usual
    corpus, which has the models a generated map takes from the game. None when that folder has no `models/`."""
    roots = [bsp_path.parent.parent, default_corpus_dir()] if models_root is None else [models_root]
    return next((root for root in roots if (root / "models").is_dir()), None)


def build_sim_map(
    bsp_path: Path,
    nav_path: Path | None = None,
    script_path: Path | None = None,
    *,
    models_root: Path | None = None,
) -> SimMap:
    """Build the simulator map of the compiled map at `bsp_path`.

    The nav (`<name>.nav`) and the map script (`<name>.txt`) sit next to the BSP unless
    `nav_path` or `script_path` names them. `models_root` is the folder that holds the static props' `models/`
    tree; without it `models_folder` finds one. Walk links are added between touching areas the nav leaves
    unlinked (`mapgen.sim.inferlinks`)."""
    name = bsp_path.stem
    nav_bytes = (bsp_path.with_suffix(".nav") if nav_path is None else nav_path).read_bytes()
    nav = read_nav(nav_bytes)
    script = read_map_script(bsp_path.with_suffix(".txt") if script_path is None else script_path, name)
    from mapgen.geometry.collision import _packs_models  # noqa: PLC0415 - internal check for packed prop reuse
    from mapgen.model.bsp_file import open_bsp  # noqa: PLC0415 - reuse one opened BSP across build steps

    world = open_bsp(bsp_path)
    entities = merge_script_entities(read_bsp_entities(bsp_path, name, bsp=world), script)
    objectives = build_objective_graph(entities, script, nav)
    from mapgen.sim.ground import snap_to_ground  # noqa: PLC0415 - ground builds on this module

    # The ground, the added links and the sight of a stand-in area: players walk on props and player clip, and
    # props stop sight (player clip does not).
    models_dir = models_folder(bsp_path, models_root)
    clip_mesh = load_collision_mesh(bsp_path, models_dir, player_clip=True, bsp=world)
    grounded, _ = snap_to_ground(
        sim_map_from_parts(name, nav, objectives, bsp_path, hashlib.sha256(nav_bytes).hexdigest()), clip_mesh
    )
    sim = with_broken_areas(
        grounded,
        objectives,
        *bsp_brush_reader(bsp_path, bsp=world),
    )
    ladders = read_ladders(bsp_path)
    match_nav_ladders(ladders, nav)
    from mapgen.sim.hullroutes import serialized_map_extent, with_faces, with_openings  # noqa: PLC0415 - builds on this module
    from mapgen.sim.inferlinks import with_inferred_walk_links  # noqa: PLC0415 - builds on this module
    from mapgen.sim.reach import with_reachable_objectives  # noqa: PLC0415 - reach builds on this module

    # Light is cast without the props (see `mapgen.sim.lighting`). When the BSP packs no models of its own,
    # dropping props and clip faces from `clip_mesh` yields the exact same sight mesh without rebuilding it.
    light_mesh = (
        load_collision_mesh(bsp_path, bsp=world)
        if _packs_models(world)
        else with_faces(clip_mesh, ~clip_mesh.prop_faces & ~clip_mesh.clip_faces)
    )
    lit = with_lighting(sim, world, light_mesh)
    lit = with_fog(replace(lit, doors=read_doors(bsp_path, nav)), bsp_path)
    surfaces = reachable_surfaces(clip_mesh, nav, hurt_volumes(world), OutsideWorld(world.vis_tree()))
    climbed_preview = with_climbs(lit, (), surfaces)
    opened = with_openings(
        lit,
        clip_mesh,
        bsp_path,
        models_dir,
        bsp_obj=world,
        extent=serialized_map_extent(climbed_preview),
    )
    linked = with_inferred_walk_links(lit, opened)
    built = with_climbs(with_reachable_objectives(linked, clip_mesh), ladders, surfaces)
    return with_water(built, [(w.low, w.high) for w in water_volumes(world)])


def _finite(values: object, size: int) -> tuple[float, ...] | None:
    """`values` as `size` finite floats, or None when it is not such a list."""
    if not isinstance(values, (list, tuple)) or len(values) != size:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        return None
    return tuple(float(v) for v in values)


def _area_at(areas: Sequence[SimArea], point: Sequence[float]) -> SimArea | None:
    """The area whose box, widened by `LADDER_REACH`, holds the point in x and y and whose floor is nearest its
    height, within `VERTICAL_TOLERANCE`; the lowest id breaks ties."""
    best: tuple[float, int, SimArea] | None = None
    for area in areas:
        xs = [c[0] for c in area.corners]
        ys = [c[1] for c in area.corners]
        if not (min(xs) - LADDER_REACH <= point[0] <= max(xs) + LADDER_REACH):
            continue
        if not (min(ys) - LADDER_REACH <= point[1] <= max(ys) + LADDER_REACH):
            continue
        gap = abs(area.center[2] - point[2])
        if gap <= VERTICAL_TOLERANCE and (best is None or (gap, area.id) < best[:2]):
            best = (gap, area.id, area)
    return None if best is None else best[2]


def _entries(surface: Mapping[str, Any]) -> list[tuple[int, float]]:
    """The (nav area id, height) pairs a surface is reached from: its `entries`, or the single `nav_area`."""
    raw = surface.get("entries")
    if not isinstance(raw, list):
        raw = [{"nav_area": surface.get("nav_area"), "height": surface.get("height")}]
    found = []
    for entry in raw:
        nav_area = entry.get("nav_area") if isinstance(entry, Mapping) else None
        if not isinstance(entry, Mapping) or not isinstance(nav_area, int):
            continue
        height = _finite([entry.get("height")], 1)
        if height is not None:
            found.append((nav_area, height[0]))
    return found


def with_climbs(sim: SimMap, ladders: Sequence[Mapping[str, Any]], surfaces: Sequence[Mapping[str, Any]]) -> SimMap:
    """A copy that holds the ladders the nav does not join and the surfaces a jump reaches, as `climb_areas` and
    `climb_edges` (all marked as not usable by stock bots).

    `ladders` and `surfaces` are the lists of `mapgen.analyze.climbs`. Both come from untrusted map files: an
    entry with a missing or non-finite value, a surface whose area is not on the map or whose size or height is
    out of range, and a ladder whose ends do not reach two different areas are left out. A ladder between two
    areas the nav already links is left out as well."""
    areas = sim.areas
    by_id = {a.id: a for a in areas}
    linked = {(e.source, e.target) for e in sim.edges}
    edges: list[SimEdge] = []
    for ladder in ladders:
        if ladder.get("joined_by_nav") is not False:
            continue
        bottom_point, top_point = _finite(ladder.get("bottom"), 3), _finite(ladder.get("top"), 3)
        if bottom_point is None or top_point is None or top_point[2] <= bottom_point[2]:
            continue
        bottom, top = _area_at(areas, bottom_point), _area_at(areas, top_point)
        if bottom is None or top is None or bottom.id == top.id or (bottom.id, top.id) in linked:
            continue
        length = top_point[2] - bottom_point[2]
        approach = math.dist(bottom.center, bottom_point) + math.dist(top_point, top.center)
        seconds = approach / RUN_SPEED + length / LADDER_SPEED
        for source, target in ((bottom.id, top.id), (top.id, bottom.id)):
            edges.append(SimEdge(source, target, approach + length, seconds, "ladder", stock_bots=False))
            linked.add((source, target))
    new_areas: list[SimArea] = []
    next_id = max((a.id for a in areas), default=0) + 1
    for surface in surfaces:
        position, size = _finite(surface.get("position"), 3), _finite(surface.get("size"), 2)
        if position is None or size is None or min(size) <= 0:
            continue
        entries = [(by_id[n], h) for n, h in _entries(surface) if n in by_id and 0 < h <= MAX_JUMP_HEIGHT]
        if not entries:
            continue
        x, y, z = position
        hx, hy = size[0] / 2, size[1] / 2
        corners = ((x - hx, y - hy, z), (x + hx, y - hy, z), (x + hx, y + hy, z), (x - hx, y + hy, z))
        first = entries[0][0]
        area = SimArea(next_id, (x, y, z), 0, corners, first.place, first.light, first.glare)
        next_id += 1
        new_areas.append(area)
        for start, height in entries:
            # The hop is measured from the start area's nearest point to the surface's nearest edge point: the
            # surface's centre can be far off.
            sx = [c[0] for c in start.corners]
            sy = [c[1] for c in start.corners]
            gap_x = max(0.0, min(sx) - (x + hx), (x - hx) - max(sx))
            gap_y = max(0.0, min(sy) - (y + hy), (y - hy) - max(sy))
            distance = math.sqrt(gap_x**2 + gap_y**2 + (z - start.center[2]) ** 2)
            hop = distance / RUN_SPEED
            # The simulator places the area at the surface's centre: each link also walks half the surface's longer
            # side, the way from its edge to the middle, at run speed.
            across = max(size) / 2 / RUN_SPEED
            edges.append(SimEdge(start.id, area.id, distance, hop + across + JUMP_PENALTY, "jump", stock_bots=False))
            fall = math.sqrt(2 * height / GRAVITY)
            edges.append(SimEdge(area.id, start.id, distance, hop + across + fall, "drop", stock_bots=False))
    return replace(sim, climb_areas=tuple(new_areas), climb_edges=tuple(edges))


def with_lighting(sim: SimMap, bsp: BSP, mesh: CollisionMesh) -> SimMap:
    """A copy whose areas hold their light level and glare sources from `bsp`'s lights, shadowed by `mesh`."""
    eyes = [(a.center[0], a.center[1], a.center[2] + eye_height(a)) for a in sim.areas]
    levels, glare = area_lighting(bsp, mesh, eyes)
    areas = tuple(replace(a, light=level, glare=g) for a, level, g in zip(sim.areas, levels, glare, strict=True))
    return replace(sim, areas=areas)


def with_water(sim: SimMap, water: Sequence[Box]) -> SimMap:
    """A copy that holds the water of the map. The walks, jumps and drops through it take longer: a player goes from the
    centre of one area to the middle of the side that it shares with the next, and on to that one's centre, and is
    slowed by the depth at each of `WATER_SAMPLES` places of both ways. The time of a jump or a fall itself stays."""
    from mapgen.sim.hullroutes import _plane_height  # noqa: PLC0415 - it imports this module

    corners = {a.id: np.asarray(a.corners, np.float64) for a in sim.areas}
    near = {a.id: touching(water, corners[a.id].min(axis=0), corners[a.id].max(axis=0)) for a in sim.areas}
    areas = {a.id: a for a in sim.areas}
    parts = (np.arange(WATER_SAMPLES) + 0.5)[:, None] / WATER_SAMPLES

    def longer(area: SimArea, x: float, y: float) -> float:
        """The seconds that the water adds between the centre of `area` and the point (x, y) of its side."""
        if not near[area.id]:
            return 0.0
        centre = np.asarray(area.center)
        way = np.array([x, y, _plane_height(corners[area.id], x, y)]) - centre
        speed = area_speed(cast(NavArea, area))  # it reads the attributes, which both kinds of area have
        crouched = bool(area.attributes & AreaAttribute.CROUCH)
        speeds = wet_speed(near[area.id], centre + parts * way, speed, crouched)
        return math.hypot(way[0], way[1]) * float((1.0 / speeds - 1.0 / speed).mean())

    def wet(edge: SimEdge) -> SimEdge:
        if edge.kind == "ladder" or edge.source not in areas or edge.target not in areas:
            return edge
        a, b = corners[edge.source][:, :2], corners[edge.target][:, :2]
        x, y = (np.maximum(a.min(axis=0), b.min(axis=0)) + np.minimum(a.max(axis=0), b.max(axis=0))) / 2.0
        extra = sum(longer(areas[i], float(x), float(y)) for i in (edge.source, edge.target))
        return replace(edge, seconds=edge.seconds + extra) if extra else edge

    edges = tuple(wet(e) for e in sim.edges)
    return replace(sim, water=tuple(water), edges=edges)


def with_fog(sim: SimMap, bsp_path: Path) -> SimMap:
    """A copy that holds the fog of the BSP, and for each area the fog volume that holds its center."""
    controllers, volumes = read_fog(bsp_path)
    areas = tuple(replace(a, fog_volume=area_fog_volume(volumes, a.center)) for a in sim.areas)
    return replace(sim, areas=areas, fog_controllers=controllers, fog_volumes=volumes)


def read_doors(bsp_path: Path, nav: NavMesh) -> tuple[SimDoor, ...]:
    """The doors, glass and thin breakables of the BSP, read by the `doors` analyzer's reader.

    A door is closed unless it starts open. Breakable props are left out: they are cover, not windows."""
    found = []
    for item in read_items(bsp_path):
        if item["group"] == "breakables" and item["kind"] == "prop":
            continue
        low, high = item["_bounds"]
        is_door = item["group"] == "doors"
        found.append(
            SimDoor(
                entity=item["id"],
                kind="door" if is_door else "breakable",
                mins=low,
                maxs=high,
                opening_mode=item["opening_modes"][0] if is_door else "none",
                locked=bool(item["locked"]) if is_door else False,
                closed=not item["starts_open"] if is_door else True,
                crossings=tuple((a, b) for a, b in crossing_connections(nav, (low, high))),
                hammerid=item["_hammerid"],
                rotating=is_door and item["open_angle"] is not None,
                glass=not is_door and item["material"] in ("glass", "unbreakable_glass"),
            )
        )
    return tuple(sorted(found, key=lambda d: d.entity))


def sim_cache_dir() -> Path:
    """The directory for simulator files of stock maps: `$MAPGEN_SIM_CACHE`, else `/workspace/sim-cache`."""
    value = os.environ.get(SIM_CACHE_ENV, "")
    return Path(value) if value else DEFAULT_SIM_CACHE


def resolve_visibility(nav: NavMesh) -> npt.NDArray[np.uint8]:
    """The nav's visibility resolved by inherit-then-override, as packed rows in area id order."""
    ids = np.array(sorted(area.id for area in nav.areas), dtype=np.int64)
    by_id = {area.id: area for area in nav.areas}
    count = len(ids)
    packed = np.zeros((count, (count + 7) // 8), dtype=np.uint8)
    row = np.zeros(count, dtype=bool)
    for i, area_id in enumerate(ids.tolist()):
        row[:] = False
        area = by_id[area_id]
        inherited = by_id.get(area.inherit_visibility_from)
        if area.inherit_visibility_from != 0 and inherited is not None:
            _apply_entries(row, ids, inherited.visible_areas)
        _apply_entries(row, ids, area.visible_areas)
        packed[i] = np.packbits(row)
    return packed


def _apply_entries(row: npt.NDArray[np.bool_], ids: npt.NDArray[np.int64], entries: npt.NDArray[np.void]) -> None:
    """Set each listed area's bit from its attribute. The first entry for an area wins, as the game's lookup does."""
    if len(entries) == 0 or len(ids) == 0:
        return
    targets = entries["area_id"].astype(np.int64)[::-1]
    visible = (entries["attributes"].astype(np.int64)[::-1] & POTENTIALLY_VISIBLE) != 0
    slots = np.minimum(np.searchsorted(ids, targets), len(ids) - 1)
    known = ids[slots] == targets
    row[slots[known]] = visible[known]


def visibility_matrix(area_ids: Iterable[int], sees: Mapping[int, Iterable[int]]) -> npt.NDArray[np.uint8]:
    """Pack `sees` (area id -> the ids it sees) into the matrix `SimMap` holds, rows in `area_ids` order."""
    order = list(area_ids)
    index = {area_id: i for i, area_id in enumerate(order)}
    rows = np.zeros((len(order), len(order)), dtype=bool)
    for source, targets in sees.items():
        for target in targets:
            rows[index[source], index[target]] = True
    return np.packbits(rows, axis=1) if order else np.zeros((0, 0), dtype=np.uint8)


def _ladders_over_deadly_drops(
    edges: tuple[SimEdge, ...], areas: Sequence[SimArea], ladders: Mapping[tuple[int, int], tuple[float, float, str]]
) -> tuple[SimEdge, ...]:
    """`edges`, with the nav ladder's edge in place of a drop between the same two areas that kills a player.

    The nav graph keeps the quicker of a ladder and a connection, and a fall is quicker than the climb down; but a
    fall of `FATAL_DROP` or more is no route (the hull rule leaves it out), so the ladder is the way down."""
    from mapgen.sim.hullfield import FATAL_DROP  # noqa: PLC0415 - hullfield builds on JAX

    height = {a.id: a.center[2] for a in areas}
    out = []
    for e in edges:
        ladder = ladders.get((e.source, e.target))
        deadly = e.kind == "drop" and height[e.source] - height[e.target] >= FATAL_DROP
        out.append(SimEdge(e.source, e.target, ladder[0], ladder[1], "ladder") if ladder and deadly else e)
    return tuple(out)


def sim_map_from_parts(
    name: str, nav: NavMesh, objectives: ObjectiveGraph, bsp_path: Path | None = None, nav_sha256: str | None = None
) -> SimMap:
    """Join an already read nav mesh and objective graph."""
    graph = build_nav_graph(nav, speed=area_speed)
    areas = tuple(
        SimArea(
            a.id,
            area_center(a),
            a.attributes,
            a.corners,
            nav.place_name(a),
            hiding_spots=tuple(spot.position for spot in a.hiding_spots),
            corner_light=a.light_intensity,
            hiding_spot_flags=tuple(spot.flags for spot in a.hiding_spots),
        )
        for a in sorted(nav.areas, key=lambda a: a.id)
    )
    edges = _ladders_over_deadly_drops(
        tuple(
            SimEdge(s, t, data["distance"], data["time"], data["kind"])
            for s, t, data in sorted(graph.edges(data=True), key=lambda e: (e[0], e[1]))
        ),
        areas,
        nav_ladder_edges(nav, area_speed),
    )
    stages = tuple(
        SimStage(
            s.index,
            None
            if s.objective is None
            else SimObjective(s.objective.kind, s.objective.position, s.objective.nav_areas),
            _zone(s.attacker_spawn),
            _zone(s.defender_spawn),
            s.problems,
        )
        for s in objectives.stages
    )
    return SimMap(name, objectives.attacking_team, areas, edges, resolve_visibility(nav), stages, bsp_path, nav_sha256)


def with_broken_areas(
    sim: SimMap, objectives: ObjectiveGraph, ents: VMF, brushes_of: Callable[[Entity], Sequence[BrushPlanes]]
) -> SimMap:
    """The map with each stage's `broken_areas`: the areas on a breakable an earlier objective broke."""
    names = [
        ()
        if s.objective is None
        else (s.objective.control_point, *(e.targetname for e in s.objective.entities if e.targetname))
        for s in objectives.stages
    ]
    broken = stage_broken_areas(names, [(a.id, a.center) for a in sim.areas], ents, brushes_of)
    stages = tuple(replace(s, broken_areas=b) for s, b in zip(sim.stages, broken, strict=True))
    return replace(sim, stages=stages)


def _zone(zone: SpawnZone | None) -> SimZone | None:
    if zone is None:
        return None
    return SimZone(zone.name, zone.team, tuple(sorted(zone.spawn_points)), tuple(sorted(zone.nav_areas)))


def sim_map_document(sim: SimMap) -> dict[str, object]:
    """The map as plain JSON values, in a fixed order."""

    def zone(z: SimZone | None) -> object:
        if z is None:
            return None
        return {
            "name": z.name,
            "team": z.team,
            "spawn_points": [list(p) for p in z.spawn_points],
            "nav_areas": list(z.nav_areas),
        }

    def area(a: SimArea) -> object:
        return {
            "id": a.id,
            "center": list(a.center),
            "attributes": a.attributes,
            "corners": [list(c) for c in a.corners],
            "place": a.place,
            "light": a.light,
            "glare": [{"kind": g.kind, "position": list(g.position), "light": g.light} for g in a.glare],
            "fog_volume": a.fog_volume,
            "hiding_spots": [list(p) for p in a.hiding_spots],
            "corner_light": list(a.corner_light),
            "hiding_spot_flags": list(a.hiding_spot_flags),
        }

    def edge(e: SimEdge) -> object:
        return {
            "from": e.source,
            "to": e.target,
            "distance": e.distance,
            "seconds": e.seconds,
            "kind": e.kind,
            "stock_bots": e.stock_bots,
            **({"inferred": True} if e.inferred else {}),
            **({"way_out": True} if e.way_out else {}),
        }

    return {
        "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
        "map": sim.map_name,
        "nav_sha256": sim.nav_sha256,
        "attacking_team": sim.attacking_team,
        "areas": [area(a) for a in sim.areas],
        "edges": [edge(e) for e in sim.edges],
        "stages": [
            {
                "stage": s.index,
                "objective": None
                if s.objective is None
                else {
                    "kind": s.objective.kind,
                    "position": list(s.objective.position),
                    "nav_areas": list(s.objective.nav_areas),
                },
                "attacker_spawn": zone(s.attacker_spawn),
                "defender_spawn": zone(s.defender_spawn),
                "problems": list(s.problems),
                "broken_areas": list(s.broken_areas),
                "stand_in_area": s.stand_in_area,
                "unreachable": s.unreachable,
            }
            for s in sim.stages
        ],
        "doors": [
            {
                "entity": d.entity,
                "kind": d.kind,
                "mins": list(d.mins),
                "maxs": list(d.maxs),
                "opening_mode": d.opening_mode,
                "locked": d.locked,
                "closed": d.closed,
                "crossings": [list(c) for c in d.crossings],
                **({} if d.hammerid is None else {"hammerid": d.hammerid}),
                **({"rotating": True} if d.rotating else {}),
                **({"glass": True} if d.glass else {}),
            }
            for d in sim.doors
        ],
        "climb_areas": [area(a) for a in sim.climb_areas],
        "climb_edges": [edge(e) for e in sim.climb_edges],
        "fog": {
            "controllers": [
                {"name": c.name, "start": c.start, "end": c.end, "max_density": c.max_density}
                for c in sim.fog_controllers
            ],
            "volumes": [{"fog_name": v.fog_name, "mins": list(v.mins), "maxs": list(v.maxs)} for v in sim.fog_volumes],
        },
        "water": [{"mins": list(low), "maxs": list(high)} for low, high in sim.water],
    }


def visibility_path(map_path: Path) -> Path:
    """The `.npy` visibility file that belongs to the JSON file at `map_path`."""
    name = map_path.name.removesuffix(_MAP_SUFFIX) if map_path.name.endswith(_MAP_SUFFIX) else map_path.stem
    return map_path.with_name(name + _VISIBILITY_SUFFIX)


def ray_visibility_path(map_path: Path) -> Path:
    """The `.npy` ray visibility file that belongs to the JSON file at `map_path`."""
    return visibility_path(map_path).with_name(
        visibility_path(map_path).name.removesuffix(_VISIBILITY_SUFFIX) + _RAY_SUFFIX
    )


def _visibility_record(sim: SimMap, matrix: npt.NDArray[np.uint8]) -> npt.NDArray[np.void]:
    """One record: the nav's sha256 and the packed matrix, so the hash travels inside the `.npy` file."""
    dtype = np.dtype([("nav_sha256", "S64"), ("visible", np.uint8, matrix.shape)])
    record = np.zeros(1, dtype=dtype)
    record["nav_sha256"] = (sim.nav_sha256 or "").encode("ascii")
    record["visible"][0] = matrix
    return record


def write_sim_map(sim: SimMap, out_dir: Path) -> Path:
    """Write `<out_dir>/<map>.simmap.json`, its visibility file `<map>.simvis.npy` and, when the map holds one,
    its ray visibility file `<map>.simray.npy`; return the JSON path."""
    if sim.visibility.shape != (len(sim.areas), (len(sim.areas) + 7) // 8):
        raise SimMapError(f"simulator map {sim.map_name!r}: visibility shape {sim.visibility.shape} does not fit")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{sim.map_name}{_MAP_SUFFIX}"
    target.write_bytes(dumps(sim_map_document(sim)))
    with visibility_path(target).open("wb") as handle:
        np.save(handle, _visibility_record(sim, sim.visibility), allow_pickle=False)
    ray_file = ray_visibility_path(target)
    if sim.ray_visibility is None:
        ray_file.unlink(missing_ok=True)
    else:
        if sim.ray_visibility.shape != sim.visibility.shape:
            raise SimMapError(f"simulator map {sim.map_name!r}: ray visibility shape does not fit")
        with ray_file.open("wb") as handle:
            np.save(handle, _visibility_record(sim, sim.ray_visibility), allow_pickle=False)
    return target


def _read_visibility(path: Path, nav_sha256: str | None, area_count: int) -> npt.NDArray[np.uint8]:
    try:
        record = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise SimMapError(f"{path}: cannot read the visibility file ({error})") from error
    if record.shape != (1,) or record.dtype.names != ("nav_sha256", "visible"):
        raise SimMapError(f"{path}: not a simulator visibility file")
    stored = bytes(record["nav_sha256"][0]).decode("ascii", errors="replace") or None
    if stored != nav_sha256:
        raise SimMapError(
            f"{path}: built from a different .nav (sha256 {stored}) than its map file (sha256 {nav_sha256})"
        )
    matrix: npt.NDArray[np.uint8] = np.ascontiguousarray(record["visible"][0], dtype=np.uint8)
    if matrix.shape != (area_count, (area_count + 7) // 8):
        raise SimMapError(f"{path}: visibility shape {matrix.shape} does not fit {area_count} areas")
    return matrix


def read_sim_map(path: Path, bsp_path: Path | None = None) -> SimMap:
    """Read the files `write_sim_map` wrote; the visibility file must come from the same `.nav`."""
    try:
        doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        schema = doc["schema"]
        if (
            not isinstance(schema, dict)
            or schema.get("name") != SCHEMA_NAME
            or schema.get("version") not in _READABLE_VERSIONS
        ):
            raise SimMapError(f"{path}: unsupported schema {doc['schema']!r}")

        def vec(v: list[float]) -> Vec3:
            return (v[0], v[1], v[2])

        def corner_light(v: list[float]) -> tuple[float, float, float, float]:
            return (float(v[0]), float(v[1]), float(v[2]), float(v[3]))

        def zone(z: dict[str, Any] | None) -> SimZone | None:
            if z is None:
                return None
            return SimZone(z["name"], z["team"], tuple(vec(p) for p in z["spawn_points"]), tuple(z["nav_areas"]))

        def area(a: dict[str, Any]) -> SimArea:
            return SimArea(
                a["id"],
                vec(a["center"]),
                a["attributes"],
                (vec(a["corners"][0]), vec(a["corners"][1]), vec(a["corners"][2]), vec(a["corners"][3])),
                a["place"],
                float(a["light"]),
                tuple(LightSource(g["kind"], vec(g["position"]), float(g["light"])) for g in a["glare"]),
                None if a["fog_volume"] is None else int(a["fog_volume"]),
                tuple(vec(p) for p in a["hiding_spots"]),
                corner_light(a["corner_light"]),
                tuple(int(flags) for flags in a["hiding_spot_flags"]),
            )

        def edge(e: dict[str, Any]) -> SimEdge:
            return SimEdge(
                e["from"],
                e["to"],
                e["distance"],
                e["seconds"],
                e["kind"],
                bool(e["stock_bots"]),
                bool(e.get("inferred", False)),
                bool(e.get("way_out", False)),
            )

        areas = tuple(area(a) for a in doc["areas"])
        edges = tuple(edge(e) for e in doc["edges"])
        climb_areas = tuple(area(a) for a in doc["climb_areas"])
        climb_edges = tuple(edge(e) for e in doc["climb_edges"])
        known = {a.id for a in areas + climb_areas}
        if len(known) != len(areas) + len(climb_areas):
            raise SimMapError(f"{path}: two areas share an id")
        strays = sorted({end for e in climb_edges for end in (e.source, e.target) if end not in known})
        if strays:
            raise SimMapError(f"{path}: climb edges name areas that are not on the map: {strays}")
        played = {a.id for a in areas}
        reached = {e.target for e in climb_edges if e.kind == "jump" and e.source in played}
        unreached = sorted(a.id for a in climb_areas if a.id not in reached)
        if unreached:
            raise SimMapError(f"{path}: climb areas without a jump edge from a nav area: {unreached}")
        stages = tuple(
            SimStage(
                s["stage"],
                None
                if s["objective"] is None
                else SimObjective(
                    s["objective"]["kind"], vec(s["objective"]["position"]), tuple(s["objective"]["nav_areas"])
                ),
                zone(s["attacker_spawn"]),
                zone(s["defender_spawn"]),
                tuple(s["problems"]),
                tuple(int(a) for a in s["broken_areas"]),
                None if s["stand_in_area"] is None else int(s["stand_in_area"]),
                bool(s["unreachable"]),
            )
            for s in doc["stages"]
        )
        nav_sha256 = doc["nav_sha256"]
        visibility = _read_visibility(visibility_path(path), nav_sha256, len(areas))
        ray_file = ray_visibility_path(path)
        rays = _read_visibility(ray_file, nav_sha256, len(areas)) if ray_file.exists() else None
        doors = tuple(
            SimDoor(
                d["entity"],
                d["kind"],
                vec(d["mins"]),
                vec(d["maxs"]),
                d["opening_mode"],
                d["locked"],
                d["closed"],
                tuple((c[0], c[1]) for c in d["crossings"]),
                d.get("hammerid"),
                bool(d.get("rotating", False)),
                bool(d.get("glass", False)),
            )
            for d in doc.get("doors", [])
        )
        return SimMap(
            doc["map"],
            doc["attacking_team"],
            areas,
            edges,
            visibility,
            stages,
            bsp_path,
            nav_sha256,
            rays,
            doors,
            climb_areas,
            climb_edges,
            fog_controllers=tuple(
                FogController(c["name"], float(c["start"]), float(c["end"]), float(c["max_density"]))
                for c in doc["fog"]["controllers"]
            ),
            fog_volumes=tuple(FogVolume(v["fog_name"], vec(v["mins"]), vec(v["maxs"])) for v in doc["fog"]["volumes"]),
            water=tuple((vec(w["mins"]), vec(w["maxs"])) for w in doc["water"]),
        )
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise SimMapError(f"{path}: not a simulator map file ({error!r})") from error


def source_stamp_path(target: Path) -> Path:
    """The file beside the map file `target` that holds its `source_stamp`."""
    return target.with_suffix(".simsrc.json")


# A word for the way `build_sim_map` makes a map. The stamp also holds the hash of the builder's code
# (`mapgen.sim.builderhash`), which notices a change that leaves this word as it is.
BUILD_REVISION: Final = "inferred-links-props"


def source_stamp(bsp_path: Path, models_root: Path | None = None) -> dict[str, str]:
    """What a kept simulator map must match to be read back: the hashes of the BSP and the nav now on disk, the
    build revision and the hash of the builder's code, and the models folder when it applies."""
    sources = {
        "bsp_sha256": file_sha256(bsp_path),
        "nav_sha256": file_sha256(bsp_path.with_suffix(".nav")),
        "heights": "mesh-ground-props-clip-lod-bbox",
        "build": BUILD_REVISION,
        "builder": running_builder(),
    }
    if models_root is not None:
        sources["models_root"] = str(models_root.resolve())
    return sources


def cached_sim_map(
    bsp_path: Path,
    cache: Path,
    build: Callable[[Path], SimMap],
    *,
    models_root: Path | None = None,
    mesh_models_root: Path | None = None,
) -> tuple[SimMap, bool]:
    """The simulator map of `bsp_path` with its ray visibility, and whether it came from `cache`.

    A cached map is used only when its stamp (`source_stamp`) fits the BSP and the `.nav` now on disk and this code;
    otherwise `build` makes it, the rays are added, the files are written to `cache` and read back.
    `models_root`, when the caller's `build` uses one other than the BSP's corpus folder, goes into the stamp,
    so a map built with other models is not reused. `mesh_models_root` overrides only the models folder used to load
    the ray-visibility mesh (without changing the stamp), so callers whose `build` passes an explicit `models_root`
    reuse the same collision mesh cache entry."""
    target = cache / f"{bsp_path.stem}{_MAP_SUFFIX}"
    stamp = source_stamp_path(target)
    sources = source_stamp(bsp_path, models_root)
    try:
        if json.loads(stamp.read_text(encoding="utf-8")) == sources:
            sim = read_sim_map(target, bsp_path)
            if sim.ray_visibility is not None:
                return sim, True
    except (OSError, ValueError, SimMapError):
        pass
    sim = build(bsp_path)
    ray_models_root = models_root if mesh_models_root is None else mesh_models_root
    # `with_ray_visibility` only casts sight rays (which exclude `clip_faces`), so loading with `player_clip=True`
    # yields bit-identical ray visibility while hitting the same in-process collision mesh cache as `build_sim_map`.
    sim = sim.with_ray_visibility(sim.collision_mesh(ray_models_root, player_clip=True))
    write_sim_map(sim, cache)
    stamp.write_bytes(dumps(sources))
    # The files round every float, so the map is read back: a run that built it plays the same map, with the
    # same edge times and walk tables, as a later run that reads it.
    return read_sim_map(target, bsp_path), False
