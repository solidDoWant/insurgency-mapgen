"""Where the director's puppet leader stands: a nav area that the Security spawn can walk to.

SourceMod cannot read the nav mesh, so the build side picks the area for each stage from the map's nav
file and writes it to a data file that ``mapgen_director`` reads. The search starts at the objective and
goes outward by straight-line distance: the first area that the stage's Security spawn reaches on the nav
graph wins, so the escort formation around the leader can be reached.
"""

from __future__ import annotations

import logging
import math
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
from srctools.vpk import VPK

from mapgen.build.playtest import GAME
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import NavMesh, Vec3, load_nav
from mapgen.model.navgraph import build_nav_graph
from mapgen.model.objectives import TEAMS, SpawnZone, build_objective_graph

LOG = logging.getLogger(__name__)

# The plugin reads this file from SourceMod's ``data`` folder, which is fixed: no map name or file
# content goes into the path.
LEADER_SPOTS_FILE = Path("addons") / "sourcemod" / "data" / "mapgen_leader_spots.txt"


@dataclass(frozen=True)
class LeaderSpot:
    """The leader's nav area in one stage, its centre, and the walking distance from the Security spawn."""

    stage: int
    area: int
    position: Vec3
    length: float


def choose_leader_area(graph: nx.DiGraph[int], objective: Vec3, spawn_areas: Sequence[int]) -> tuple[int, float] | None:
    """The area nearest the objective that a walk from any spawn area reaches, and that walk's length.

    Ties on distance go to the lower area id. ``None`` when no spawn area is on the graph or the spawn
    reaches nothing.
    """
    sources = sorted(a for a in spawn_areas if a in graph)
    if not sources:
        return None
    walk: dict[int, float] = nx.multi_source_dijkstra_path_length(graph, sources, weight="distance")
    best = min(walk, key=lambda a: (math.dist(graph.nodes[a]["position"], objective), a))
    return best, walk[best]


def leader_spots(graph: nx.DiGraph[int], stages: Sequence[Mapping[str, object]]) -> list[LeaderSpot]:
    """One spot per stage that has an objective position and a Security spawn with nav areas.

    ``stages`` are the stages of the ``objectives`` analyzer's JSON, as ``(objective, security spawn)``.
    """
    spots = []
    for stage in stages:
        objective = stage["objective"]
        zone = stage["security_spawn"]
        index = stage["stage"]
        assert isinstance(index, int)
        if not isinstance(objective, Mapping) or not isinstance(zone, Mapping):
            LOG.warning(
                "leader spot: stage %d has no %s",
                index,
                "objective position" if objective is None else "Security spawn",
            )
            continue
        position: Vec3 = tuple(objective["position"])
        found = choose_leader_area(graph, position, zone["nav_areas"])
        if found is not None:
            area, length = found
            spots.append(LeaderSpot(index, area, graph.nodes[area]["position"], length))
        else:
            LOG.warning("leader spot: stage %d has no area that the Security spawn reaches on the nav graph", index)
    return spots


def security_stages(mesh: NavMesh, bsp: Path, script: Path, map_name: str) -> list[dict[str, object]]:
    """Each stage's objective position and the nav areas of its Security spawn zone, from the map files."""
    parsed = read_map_script(script, map_name)
    entities = merge_script_entities(read_bsp_entities(bsp, map_name), parsed)
    graph = build_objective_graph(entities, parsed, mesh)
    out: list[dict[str, object]] = []
    for stage in graph.stages:
        zones: list[SpawnZone] = [
            z for z in (stage.attacker_spawn, stage.defender_spawn) if z is not None and z.team == TEAMS["security"]
        ]
        out.append(
            {
                "stage": stage.index,
                "objective": None if stage.objective is None else {"position": stage.objective.position},
                "security_spawn": {"nav_areas": list(zones[0].nav_areas)} if zones else None,
            }
        )
    return out


def spots_text(spots: Sequence[LeaderSpot]) -> str:
    """The data file: one line per stage, ``stage area x y z length``, sorted by stage."""
    return "".join(
        f"{s.stage} {s.area} {s.position[0]:.1f} {s.position[1]:.1f} {s.position[2]:.1f} {s.length:.1f}\n"
        for s in sorted(spots, key=lambda s: s.stage)
    )


def packed_map_script(server_root: Path, map_name: str) -> bytes | None:
    """The stock map script ``maps/<map>.txt`` from the game's VPK archives, or ``None``.

    The game ships its map scripts inside ``*_dir.vpk``, not as loose files. Archives are searched in
    name order.
    """
    wanted = f"maps/{map_name}.txt".lower()
    for archive in sorted((server_root / GAME).glob("*_dir.vpk")):
        for entry in VPK(archive).fileinfos():
            if entry.filename.replace("\\", "/").lower() == wanted:
                return entry.read()
    return None


def write_leader_spots(server_root: Path, nav: Path, bsp: Path, script: Path, map_name: str) -> int:
    """Write the data file in the server clone; the number of stages it names.

    Writes an empty file (the plugin then keeps its own placement) when an input is missing or does not
    parse, so a stale file of an earlier map never stays.
    """
    target = server_root / GAME / LEADER_SPOTS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        missing = [f"{kind} {path.name}" for kind, path in (("nav", nav), ("bsp", bsp)) if not path.is_file()]
        with tempfile.TemporaryDirectory() as scratch:
            if not script.is_file():
                packed = packed_map_script(server_root, map_name)
                if packed is None:
                    missing.append(f"map script {script.name} (not a loose file, not in a VPK)")
                else:
                    script = Path(scratch) / f"{map_name}.txt"
                    script.write_bytes(packed)
            if missing:
                raise FileNotFoundError("missing input: " + ", ".join(missing))
            mesh = load_nav(nav)
            stages = security_stages(mesh, bsp, script, map_name)
            spots = leader_spots(build_nav_graph(mesh), stages)
    except Exception as exc:  # any unreadable input gives the empty file, with the reason logged
        LOG.warning("leader spots: wrote an empty file, an input did not read (%s: %s)", type(exc).__name__, exc)
        spots = []
    if not spots:
        LOG.warning("leader spots: %s names no stage, so the plugin keeps its own placement", target)
    target.write_text(spots_text(spots), encoding="utf-8")
    return len(spots)
