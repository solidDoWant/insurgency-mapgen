"""The parameters of the scripted policies and the attack routes of a stage.

A stage has up to `max_routes` routes from the attackers' spawn to the objective: paths of the walkable
graph that share no nav area (found with networkx node-disjoint paths) and are at most `detour_limit`
times as long as the shortest. Every parameter is in `ScriptedParams`; calibration fits a few of them.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx

from mapgen.sim.map import SimMap

_SOURCE, _SINK = -1, -2
# Every `_WAYPOINT_EVERY`th area of a route is a waypoint: the path between two is the quickest walk.
_WAYPOINT_EVERY = 3


@dataclass(frozen=True)
class ScriptedParams:
    """The small set of numbers calibration fits."""

    # 0 sends every group on the shortest route; 1 picks a route of the stage at random with equal chance.
    spread: float = 0.7
    # Chance that an attacker keeps walking when it is engaged; otherwise it stops and crouches.
    aggression: float = 0.6
    # Seconds an enemy must be in view before the attacker reacts to it.
    reaction: float = 0.3
    # Attackers walking together, and the seconds between two members leaving the spawn.
    group_size: int = 3
    spacing_seconds: float = 2.0
    # Seconds with no enemy in view before a stopped attacker moves on.
    calm_seconds: float = 3.0
    # Routes of a stage, and how much longer than the shortest one may be.
    max_routes: int = 4
    detour_limit: float = 2.0
    # Defenders: the radius of the hold positions around the objective, and the seconds between two moves.
    hold_radius: float = 500.0
    rotate_seconds: float = 25.0


DEFAULT_PARAMS = ScriptedParams()


def _disjoint_paths(graph: nx.DiGraph[int], starts: list[int], goals: list[int]) -> list[tuple[int, ...]]:
    """Paths from a start to a goal that share no area between their ends (ends may be shared)."""
    ends = set(starts) | set(goals)
    inner = graph.subgraph(n for n in sorted(graph.nodes) if n not in ends).copy()
    entry: dict[int, int] = {}
    leave: dict[int, int] = {}
    paths: list[tuple[int, ...]] = []
    for s in starts:
        for n in sorted(graph.successors(s)):
            if n in goals:
                paths.append((s, n))
            elif n not in ends:
                entry.setdefault(n, s)
                inner.add_edge(_SOURCE, n)
    for g in goals:
        for n in sorted(graph.predecessors(g)):
            if n not in ends:
                leave.setdefault(n, g)
                inner.add_edge(n, _SINK)
    if _SOURCE in inner and _SINK in inner and nx.has_path(inner, _SOURCE, _SINK):
        for path in nx.node_disjoint_paths(inner, _SOURCE, _SINK):
            middle = path[1:-1]
            paths.append((entry[middle[0]], *middle, leave[middle[-1]]))
    return paths


def stage_routes(
    sim_map: SimMap, stage_index: int, params: ScriptedParams = DEFAULT_PARAMS
) -> tuple[tuple[int, ...], ...]:
    """The routes of a stage, shortest first. Empty when the stage has no spawn, objective or walk."""
    stage = sim_map.stages[stage_index]
    if stage.objective is None or stage.attacker_spawn is None:
        return ()
    graph = sim_map.graph(stage=stage_index)
    starts = sorted(a for a in stage.attacker_spawn.nav_areas if a in graph)
    goals = sorted(a for a in stage.objective_areas if a in graph)
    if not starts or not goals:
        return ()
    if set(starts) & set(goals):
        return ((min(set(starts) & set(goals)),),)
    paths = _disjoint_paths(graph, starts, goals)
    if not paths:
        try:
            paths.append(tuple(nx.shortest_path(graph, min(starts), min(goals), weight="distance")))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return ()

    def length(path: tuple[int, ...]) -> float:
        return float(sum(graph[a][b]["distance"] for a, b in itertools.pairwise(path)))

    paths.sort(key=lambda p: (length(p), p))
    shortest = length(paths[0])
    kept = [p for p in paths if length(p) <= shortest * params.detour_limit]
    return tuple(kept[: params.max_routes])


def waypoints(route: Sequence[int]) -> list[int]:
    """Every few areas of a route and its last one: the walk between two is the quickest."""
    points = list(route[::_WAYPOINT_EVERY])
    if points[-1] != route[-1]:
        points.append(route[-1])
    return points


class RouteBook:
    """Routes per (map, stage), computed once and shared by every policy a factory builds."""

    def __init__(self, params: ScriptedParams) -> None:
        self.params = params
        self._routes: dict[tuple[int, int], tuple[tuple[int, ...], ...]] = {}

    def routes(self, sim_map: SimMap, stage: int) -> tuple[tuple[int, ...], ...]:
        key = (id(sim_map), stage)
        if key not in self._routes:
            self._routes[key] = stage_routes(sim_map, stage, self.params)
        return self._routes[key]


__all__ = ["DEFAULT_PARAMS", "RouteBook", "ScriptedParams", "stage_routes", "waypoints"]
