"""The simulator map: one deterministic description of a map to play on.

It holds every nav area with its connections and walking costs, the nav's
precomputed area-to-area visibility, and each stage's spawn zones, spawn
points and objective resolved to nav areas. It is built from a compiled map's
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
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Final

import networkx as nx
import numpy as np
import numpy.typing as npt

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh, load_collision_mesh
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import NavMesh, Vec3, read_nav
from mapgen.model.navgraph import area_center, build_nav_graph
from mapgen.model.objectives import ObjectiveGraph, SpawnZone, build_objective_graph

SCHEMA_NAME: Final = "sim_map"
SCHEMA_VERSION: Final = 2

# Where simulator files of stock maps are kept, outside the repository.
SIM_CACHE_ENV: Final = "MAPGEN_SIM_CACHE"
DEFAULT_SIM_CACHE: Final = Path("/workspace/sim-cache")

# Bit 0 of a visibility entry's attribute: the area is potentially visible.
POTENTIALLY_VISIBLE: Final = 1

_MAP_SUFFIX: Final = ".simmap.json"
_VISIBILITY_SUFFIX: Final = ".simvis.npy"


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


@dataclass(frozen=True)
class SimEdge:
    """One way to walk from one area into another."""

    source: int
    target: int
    distance: float  # units
    seconds: float  # walking time at the game's speeds
    kind: str  # walk, jump, drop or ladder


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

    @cached_property
    def _index(self) -> dict[int, int]:
        return {area.id: i for i, area in enumerate(self.areas)}

    def graph(self) -> nx.DiGraph[int]:
        """The walkable graph: node = area id, edge attributes `distance`, `time` and `kind`."""
        graph: nx.DiGraph[int] = nx.DiGraph()
        for area in self.areas:
            graph.add_node(area.id, position=area.center, attributes=area.attributes)
        for edge in self.edges:
            graph.add_edge(edge.source, edge.target, distance=edge.distance, time=edge.seconds, kind=edge.kind)
        return graph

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

    def collision_mesh(self) -> CollisionMesh:
        """The BSP's sight-blocking geometry, for exact ray checks."""
        if self.bsp_path is None:
            raise SimMapError(f"simulator map {self.map_name!r} was not built from a BSP")
        return load_collision_mesh(self.bsp_path)


def build_sim_map(bsp_path: Path) -> SimMap:
    """Build the simulator map of the compiled map at `bsp_path`.

    The nav (`<name>.nav`) and the map script (`<name>.txt`) sit next to the BSP."""
    name = bsp_path.stem
    nav_bytes = bsp_path.with_suffix(".nav").read_bytes()
    nav = read_nav(nav_bytes)
    script = read_map_script(bsp_path.with_suffix(".txt"), name)
    entities = merge_script_entities(read_bsp_entities(bsp_path, name), script)
    return sim_map_from_parts(
        name, nav, build_objective_graph(entities, script, nav), bsp_path, hashlib.sha256(nav_bytes).hexdigest()
    )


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


def sim_map_from_parts(
    name: str, nav: NavMesh, objectives: ObjectiveGraph, bsp_path: Path | None = None, nav_sha256: str | None = None
) -> SimMap:
    """Join an already read nav mesh and objective graph."""
    graph = build_nav_graph(nav)
    areas = tuple(
        SimArea(a.id, area_center(a), a.attributes, a.corners, nav.place_name(a))
        for a in sorted(nav.areas, key=lambda a: a.id)
    )
    edges = tuple(
        SimEdge(s, t, data["distance"], data["time"], data["kind"])
        for s, t, data in sorted(graph.edges(data=True), key=lambda e: (e[0], e[1]))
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

    return {
        "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
        "map": sim.map_name,
        "nav_sha256": sim.nav_sha256,
        "attacking_team": sim.attacking_team,
        "areas": [
            {
                "id": a.id,
                "center": list(a.center),
                "attributes": a.attributes,
                "corners": [list(c) for c in a.corners],
                "place": a.place,
            }
            for a in sim.areas
        ],
        "edges": [
            {"from": e.source, "to": e.target, "distance": e.distance, "seconds": e.seconds, "kind": e.kind}
            for e in sim.edges
        ],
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
            }
            for s in sim.stages
        ],
    }


def visibility_path(map_path: Path) -> Path:
    """The `.npy` visibility file that belongs to the JSON file at `map_path`."""
    name = map_path.name.removesuffix(_MAP_SUFFIX) if map_path.name.endswith(_MAP_SUFFIX) else map_path.stem
    return map_path.with_name(name + _VISIBILITY_SUFFIX)


def _visibility_record(sim: SimMap) -> npt.NDArray[np.void]:
    """One record: the nav's sha256 and the packed matrix, so the hash travels inside the `.npy` file."""
    dtype = np.dtype([("nav_sha256", "S64"), ("visible", np.uint8, sim.visibility.shape)])
    record = np.zeros(1, dtype=dtype)
    record["nav_sha256"] = (sim.nav_sha256 or "").encode("ascii")
    record["visible"][0] = sim.visibility
    return record


def write_sim_map(sim: SimMap, out_dir: Path) -> Path:
    """Write `<out_dir>/<map>.simmap.json` and its visibility file `<map>.simvis.npy`; return the JSON path."""
    if sim.visibility.shape != (len(sim.areas), (len(sim.areas) + 7) // 8):
        raise SimMapError(f"simulator map {sim.map_name!r}: visibility shape {sim.visibility.shape} does not fit")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{sim.map_name}{_MAP_SUFFIX}"
    target.write_bytes(dumps(sim_map_document(sim)))
    with visibility_path(target).open("wb") as handle:
        np.save(handle, _visibility_record(sim), allow_pickle=False)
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
        if doc["schema"] != {"name": SCHEMA_NAME, "version": SCHEMA_VERSION}:
            raise SimMapError(f"{path}: unsupported schema {doc['schema']!r}")

        def vec(v: list[float]) -> Vec3:
            return (v[0], v[1], v[2])

        def zone(z: dict[str, Any] | None) -> SimZone | None:
            if z is None:
                return None
            return SimZone(z["name"], z["team"], tuple(vec(p) for p in z["spawn_points"]), tuple(z["nav_areas"]))

        areas = tuple(
            SimArea(
                a["id"],
                vec(a["center"]),
                a["attributes"],
                (vec(a["corners"][0]), vec(a["corners"][1]), vec(a["corners"][2]), vec(a["corners"][3])),
                a["place"],
            )
            for a in doc["areas"]
        )
        edges = tuple(SimEdge(e["from"], e["to"], e["distance"], e["seconds"], e["kind"]) for e in doc["edges"])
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
            )
            for s in doc["stages"]
        )
        nav_sha256 = doc["nav_sha256"]
        visibility = _read_visibility(visibility_path(path), nav_sha256, len(areas))
        return SimMap(doc["map"], doc["attacking_team"], areas, edges, visibility, stages, bsp_path, nav_sha256)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise SimMapError(f"{path}: not a simulator map file ({error!r})") from error
