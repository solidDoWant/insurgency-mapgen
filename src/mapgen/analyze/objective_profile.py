"""objective-profile: footprint, entrances and defender sightlines of each objective.

It reads the `objectives` results for the stages, the nav mesh for the walkable
graph and the BSP for the sight-blocking geometry. `docs/dev/metrics.md`
defines every number.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import networkx as nx
import numpy as np

from mapgen.analyze import MapFiles, register
from mapgen.geometry.collision import CollisionMesh, load_collision_mesh
from mapgen.model.nav import NavMesh, load_nav
from mapgen.model.navgraph import build_nav_graph
from mapgen.model.spawnsafety import EYE_HEIGHT

# The cache prop's size is in a model file that the corpus does not hold, so
# its bounds are a box of this half-extent around the cache origin.
CACHE_HALF_EXTENT: Final = 16.0
# The "room" around a cache: every nav area within this walking distance (units)
# of the area the cache is on.
CACHE_ROOM_RADIUS: Final = 400.0
# A defender's eye above the nav surface (standing), and the height above a
# cache's origin that attackers have to see.
CACHE_TARGET_HEIGHT: Final = 36.0
# Besides the objective point, defenders also aim at the centres of the
# objective's own nav areas (this high above them), at most this many, nearest
# first. The point itself can sit inside a prop that a player never stands in.
AREA_TARGET_HEIGHT: Final = 36.0
MAX_AREA_TARGETS: Final = 16


@register(
    "objective-profile",
    version=3,
    physics_models=True,
    description="Per stage: objective footprint, number of entrances and the defender-side nav areas that see it.",
    inputs=["bsp", "nav"],
    uses=["objectives"],
)
def objective_profile(files: MapFiles) -> Mapping[str, object]:
    stages = files.output("objectives")["stages"]
    assert isinstance(stages, list)
    return {
        "stages": profile_stages(
            stages, load_nav(files.path("nav")), load_collision_mesh(files.path("bsp"), files.models_root)
        )
    }


def profile_stages(
    stages: Sequence[Mapping[str, Any]], mesh: NavMesh, collision: CollisionMesh
) -> list[dict[str, object]]:
    """The profile of each stage of the `objectives` results."""
    graph = build_nav_graph(mesh)
    return [_stage(stage, graph, collision) for stage in stages]


def _stage(stage: Mapping[str, Any], graph: nx.DiGraph[int], collision: CollisionMesh) -> dict[str, object]:
    objective = stage["objective"]
    result: dict[str, object] = {"stage": stage["stage"], "problems": list(stage["problems"])}
    if objective is None:
        return result
    position = tuple(float(v) for v in objective["position"])
    cache = objective["kind"] == "cache"
    result["control_point"] = objective["control_point"]
    result["kind"] = objective["kind"]
    result["footprint"] = _footprint(objective, position)
    areas = list(objective["nav_areas"])
    region = _room(graph, areas) if cache else set(areas)
    result["entrances"] = _entrances(graph, region) if region else None
    target = (position[0], position[1], position[2] + (CACHE_TARGET_HEIGHT if cache else 0.0))
    targets = _targets(graph, areas, target)
    result["defender_view"] = _defender_view(stage, graph, collision, targets)
    return result


def _footprint(objective: Mapping[str, Any], position: tuple[float, ...]) -> dict[str, object]:
    if objective["footprint"] is None:
        lo = [p - CACHE_HALF_EXTENT for p in position]
        hi = [p + CACHE_HALF_EXTENT for p in position]
    else:
        lo, hi = objective["footprint"]["mins"], objective["footprint"]["maxs"]
    return {"area": (hi[0] - lo[0]) * (hi[1] - lo[1]), "mins": list(lo), "maxs": list(hi)}


def _room(graph: nx.DiGraph[int], areas: Sequence[int]) -> set[int]:
    if not areas:
        return set()
    reached = nx.multi_source_dijkstra_path_length(graph, areas, cutoff=CACHE_ROOM_RADIUS, weight="distance")
    return set(reached)


def _entrances(graph: nx.DiGraph[int], region: set[int]) -> int:
    """Distinct nav connections that lead from an area outside the region into it."""
    return sum(1 for u, _ in graph.in_edges(region) if u not in region)


def _targets(graph: nx.DiGraph[int], areas: Sequence[int], point: tuple[float, float, float]) -> np.ndarray:
    """The objective point, then the centres (lifted) of its own nav areas nearest to it."""
    here = np.asarray(point, dtype=np.float64)
    own = sorted(
        (float(np.linalg.norm(np.asarray(graph.nodes[a]["position"], dtype=np.float64) - here)), a)
        for a in set(areas)
        if a in graph
    )[:MAX_AREA_TARGETS]
    centres = np.array([graph.nodes[a]["position"] for _, a in own], dtype=np.float64).reshape(-1, 3)
    centres[:, 2] += AREA_TARGET_HEIGHT
    return np.vstack([here[None, :], centres])


def _defender_view(
    stage: Mapping[str, Any], graph: nx.DiGraph[int], collision: CollisionMesh, targets: np.ndarray
) -> dict[str, object]:
    defender = stage["defender_spawn"]
    attacker = stage["attacker_spawn"]
    sources = sorted(a for a in (defender["nav_areas"] if defender else []) if a in graph)
    if not sources:
        return {"positions": 0, "seeing": 0, "nearest": None, "farthest": None, "areas": []}
    from_defender = nx.multi_source_dijkstra_path_length(graph, sources, weight="time")
    attack_sources = sorted(a for a in (attacker["nav_areas"] if attacker else []) if a in graph)
    from_attacker = nx.multi_source_dijkstra_path_length(graph, attack_sources, weight="time") if attack_sources else {}
    # Defender side: no farther from the defenders' spawn than from the attackers'.
    side = sorted(a for a, t in from_defender.items() if t <= from_attacker.get(a, math.inf))
    eyes = np.array([graph.nodes[a]["position"] for a in side], dtype=np.float64).reshape(-1, 3)
    eyes[:, 2] += EYE_HEIGHT
    count = len(targets)
    starts = np.repeat(eyes, count, axis=0)
    ends = np.tile(targets, (len(side), 1))
    segments = np.stack([starts, ends], axis=1)
    clear = collision.visible_many(segments).reshape(len(side), count)
    lengths = np.linalg.norm(starts - ends, axis=1).reshape(len(side), count)
    sees = clear.any(axis=1)
    seeing = [a for a, ok in zip(side, sees, strict=True) if ok]
    distances = np.where(clear, lengths, np.inf).min(axis=1)[sees].tolist()
    return {
        "positions": len(side),
        "seeing": len(seeing),
        "nearest": min(distances) if distances else None,
        "farthest": max(distances) if distances else None,
        "areas": seeing,
    }
