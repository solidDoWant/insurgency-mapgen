"""The simulator map: one deterministic description of a map to play on.

It holds every nav area with its connections and walking costs, the nav's
precomputed area-to-area visibility, and each stage's spawn zones, spawn
points and objective resolved to nav areas. It is built from a compiled map's
`.bsp` and `.nav` (and the map script next to them) with the existing readers:
the nav parser, the nav graph and the objective graph. Nothing is parsed again.

The file is JSON written through the shared serializer, so the same inputs
give the same bytes. The BSP's collision data for exact line-of-sight rays is
not copied into the file: the model keeps the path of the BSP and builds the
collision mesh from it on request.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import networkx as nx

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh, load_collision_mesh
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import NavMesh, Vec3, load_nav
from mapgen.model.navgraph import area_center, build_nav_graph
from mapgen.model.objectives import ObjectiveGraph, SpawnZone, build_objective_graph

SCHEMA_NAME: Final = "sim_map"
SCHEMA_VERSION: Final = 1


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


@dataclass(frozen=True)
class SimMap:
    """The simulator's map. Tests build one in code through the constructor."""

    map_name: str
    attacking_team: int | None
    areas: tuple[SimArea, ...]
    edges: tuple[SimEdge, ...]
    # Area id -> the sorted ids of the areas it sees, from the nav.
    visibility: dict[int, tuple[int, ...]]
    stages: tuple[SimStage, ...]
    # The compiled BSP the collision mesh comes from; None for maps built in code.
    bsp_path: Path | None = None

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
        return target in self.visibility.get(source, ())

    def collision_mesh(self) -> CollisionMesh:
        """The BSP's sight-blocking geometry, for exact ray checks."""
        if self.bsp_path is None:
            raise SimMapError(f"simulator map {self.map_name!r} was not built from a BSP")
        return load_collision_mesh(self.bsp_path)


def build_sim_map(bsp_path: Path) -> SimMap:
    """Build the simulator map of the compiled map at `bsp_path`.

    The nav (`<name>.nav`) and the map script (`<name>.txt`) sit next to the BSP."""
    name = bsp_path.stem
    nav = load_nav(bsp_path.with_suffix(".nav"))
    script = read_map_script(bsp_path.with_suffix(".txt"), name)
    entities = merge_script_entities(read_bsp_entities(bsp_path, name), script)
    return sim_map_from_parts(name, nav, build_objective_graph(entities, script, nav), bsp_path)


def sim_map_from_parts(name: str, nav: NavMesh, objectives: ObjectiveGraph, bsp_path: Path | None = None) -> SimMap:
    """Join an already read nav mesh and objective graph."""
    graph = build_nav_graph(nav)
    by_id = {area.id: area for area in nav.areas}
    areas = tuple(
        SimArea(a.id, area_center(a), a.attributes, a.corners, nav.place_name(a))
        for a in sorted(nav.areas, key=lambda a: a.id)
    )
    edges = tuple(
        SimEdge(s, t, data["distance"], data["time"], data["kind"])
        for s, t, data in sorted(graph.edges(data=True), key=lambda e: (e[0], e[1]))
    )
    visibility = {}
    for area_id in sorted(by_id):
        # An area with no list of its own uses the list of the area it inherits from.
        source = by_id[area_id]
        if len(source.visible_areas) == 0 and source.inherit_visibility_from in by_id:
            source = by_id[source.inherit_visibility_from]
        visibility[area_id] = tuple(sorted({int(v) for v in source.visible_areas["area_id"]} & by_id.keys()))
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
    return SimMap(name, objectives.attacking_team, areas, edges, visibility, stages, bsp_path)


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
        "visibility": {str(k): list(v) for k, v in sorted(sim.visibility.items())},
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


def write_sim_map(sim: SimMap, out_dir: Path) -> Path:
    """Write `<out_dir>/<map>.simmap.json` and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{sim.map_name}.simmap.json"
    target.write_bytes(dumps(sim_map_document(sim)))
    return target


def read_sim_map(path: Path, bsp_path: Path | None = None) -> SimMap:
    """Read a file `write_sim_map` wrote."""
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
        visibility = {int(k): tuple(v) for k, v in doc["visibility"].items()}
        return SimMap(doc["map"], doc["attacking_team"], areas, edges, visibility, stages, bsp_path)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise SimMapError(f"{path}: not a simulator map file ({error!r})") from error
