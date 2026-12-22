"""routes: per stage, the shortest walk from each team's spawn to the objective.

Reads the stages of the `objectives` analyzer and the nav graph. The route is
the shortest by walking distance from any area of the spawn zone to any area
of the objective (multi-source). Its travel time is the sum of the edge times
along that path, not the quickest possible time. The polyline joins the area
centres along the path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise

import networkx as nx

from mapgen.analyze import MapFiles, register
from mapgen.model.nav import load_nav
from mapgen.model.navgraph import build_nav_graph


def shortest_route(graph: nx.DiGraph[int], sources: Sequence[int], targets: Sequence[int]) -> dict[str, object] | None:
    """The shortest path from any source area to any target area, or None when none is reachable or a list is empty."""
    sources = [s for s in sources if s in graph]
    targets = [t for t in targets if t in graph]
    if not sources or not targets:
        return None
    distances: dict[int, float] = nx.multi_source_dijkstra_path_length(graph, sorted(sources), weight="distance")
    paths: dict[int, list[int]] = nx.multi_source_dijkstra_path(graph, sorted(sources), weight="distance")
    reachable = [t for t in targets if t in distances]
    if not reachable:
        return None
    end = min(reachable, key=lambda t: (distances[t], t))
    path = paths[end]
    seconds = sum(graph[a][b]["time"] for a, b in pairwise(path))
    return {
        "length": distances[end],
        "travel_time": seconds,
        "areas": list(path),
        "polyline": [list(graph.nodes[n]["position"]) for n in path],
    }


def route_stages(graph: nx.DiGraph[int], stages: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """The routes of every stage, and in `problems` the sides whose spawn cannot reach the objective.

    A route is None when the spawn has no way to the objective on the nav; the problem
    names the side and the spawn zone. A stage without an objective or a spawn zone has no
    problem: there is nothing to reach."""
    out = []
    for stage in stages:
        objective = stage["objective"]
        targets = objective["nav_areas"] if objective else []  # ty: ignore[not-subscriptable]
        entry: dict[str, object] = {"stage": stage["stage"]}
        problems: list[str] = []
        for team in ("attacker", "defender"):
            zone = stage[f"{team}_spawn"]
            route = shortest_route(graph, zone["nav_areas"] if zone else [], targets)  # ty: ignore[not-subscriptable]
            entry[team] = route
            if route is None and zone and targets:
                problems.append(f"{team} spawn {zone['name']} cannot reach the objective on the nav")  # ty: ignore[not-subscriptable]
        attacker, defender = entry["attacker"], entry["defender"]
        assert attacker is None or isinstance(attacker, dict)
        assert defender is None or isinstance(defender, dict)
        # Positive: the defenders reach the objective that many seconds before the attackers.
        entry["defender_lead"] = (
            None
            if attacker is None or defender is None
            else float(attacker["travel_time"]) - float(defender["travel_time"])
        )
        entry["problems"] = problems
        out.append(entry)
    return out


@register(
    "routes",
    version=2,
    description=(
        "Per stage, the shortest walk from each team's spawn to the objective: length, travel time, path. "
        "`problems` lists each spawn that cannot reach the objective on the nav, and its route is null."
    ),
    inputs=["nav"],
    uses=["objectives"],
)
def routes(files: MapFiles) -> Mapping[str, object]:
    graph = build_nav_graph(load_nav(files.path("nav")))
    stages = files.output("objectives")["stages"]
    assert isinstance(stages, list)
    return {"stages": route_stages(graph, stages)}
