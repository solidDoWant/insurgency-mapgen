"""approaches: per stage, the distinct ways to the objective and the chokepoints on them.

Nav areas are merged into regions (`mapgen.model.regions`). The attackers of
stage 0 start in their spawn zone. The attackers of a later stage start in the
previous objective and in their own spawn zone (two start sets).

An approach is one of a largest set of paths from the start regions to the
objective regions that share no region. Their count is the number of
vertex-disjoint paths (Menger), so it equals the size of the smallest set of
regions whose removal cuts the start from the objective.

A chokepoint is a region, or a connection between two regions, that lies on at
least `CHOKE_SHARE` of the shortest walks from the start to the objective. A
walk that starts or ends inside a start or objective region does not count
that region. Chokepoints are ranked by that share, then by walking distance to
the objective, then by region id. `cut` says whether removing it disconnects
the start from the objective.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Final

import networkx as nx

from mapgen.analyze import MapFiles, register
from mapgen.model.nav import load_nav
from mapgen.model.navgraph import build_nav_graph
from mapgen.model.regions import MERGE_WIDTH, build_region_graph, merge_areas

# The least share of shortest walks a region or connection carries to be a chokepoint.
CHOKE_SHARE: Final = 0.5
_TOLERANCE: Final = 1e-6
_SOURCE: Final = -1
_SINK: Final = -2


@dataclass(frozen=True)
class Chokepoint:
    kind: str  # "region" or "connection"
    regions: list[int]
    position: list[float]
    share: float
    distance_to_objective: float
    cut: bool


def _with_ends(regions: nx.DiGraph[int], starts: Collection[int], goals: Collection[int]) -> nx.DiGraph[int]:
    graph = regions.copy()
    graph.add_node(_SOURCE)
    graph.add_node(_SINK)
    for start in sorted(starts):
        graph.add_edge(_SOURCE, start, distance=0.0)
    for goal in sorted(goals):
        graph.add_edge(goal, _SINK, distance=0.0)
    return graph


def _entries_and_exits(
    regions: nx.DiGraph[int], starts: list[int], goals: list[int]
) -> tuple[dict[int, int], dict[int, int], list[int] | None]:
    """Inner regions that start a path (with their start) or end one (with their goal), and a direct start-goal hop."""
    ends = set(starts) | set(goals)
    entry: dict[int, int] = {}
    leave: dict[int, int] = {}
    direct: list[int] | None = None
    for s in starts:
        for n in sorted(regions.successors(s)):
            if n in goals:
                direct = direct or [s, n]
            elif n not in ends:
                entry.setdefault(n, s)
    for g in goals:
        for n in sorted(regions.predecessors(g)):
            if n not in ends:
                leave.setdefault(n, g)
    return entry, leave, direct


def find_approaches(regions: nx.DiGraph[int], starts: Collection[int], goals: Collection[int]) -> list[list[int]]:
    """A largest set of region paths from a start to a goal that share no region, in a fixed order.

    Start and goal regions are the path ends and may be shared; each region between them is used once."""
    starts = sorted(s for s in set(starts) if s in regions)
    goals = sorted(g for g in set(goals) if g in regions)
    if not starts or not goals:
        return []
    if set(starts) & set(goals):
        return [[min(set(starts) & set(goals))]]
    ends = set(starts) | set(goals)
    inner = regions.subgraph(n for n in sorted(regions.nodes) if n not in ends).copy()
    inner.add_node(_SOURCE)
    inner.add_node(_SINK)
    entry, leave, direct = _entries_and_exits(regions, starts, goals)
    for n in sorted(entry):
        inner.add_edge(_SOURCE, n)
    for n in sorted(leave):
        inner.add_edge(n, _SINK)
    paths: list[list[int]] = []
    if direct is not None:
        paths.append(direct)
    if nx.has_path(inner, _SOURCE, _SINK):
        for path in nx.node_disjoint_paths(inner, _SOURCE, _SINK):
            middle = path[1:-1]
            paths.append([entry[middle[0]], *middle, leave[middle[-1]]])
    return sorted(paths, key=lambda path: (len(path), path))


def _is_cut(graph: nx.DiGraph[int], node: int | None, edge: tuple[int, int] | None) -> bool:
    trimmed = graph.copy()
    if node is not None:
        trimmed.remove_node(node)
    if edge is not None:
        trimmed.remove_edge(*edge)
    return not nx.has_path(trimmed, _SOURCE, _SINK)


def _count_walks(
    graph: nx.DiGraph[int],
    ds: Mapping[int, float],
    dt: Mapping[int, float],
    on_shortest: Callable[[int, int, float], bool],
) -> tuple[dict[int, int], dict[int, int]]:
    """Shortest walks from the source to each node, and from each node to the sink."""
    order = sorted(ds, key=lambda n: (ds[n], n))
    ways_in: dict[int, int] = {_SOURCE: 1}
    for u in order:
        for v in sorted(graph.successors(u)):
            if on_shortest(u, v, graph[u][v]["distance"]):
                ways_in[v] = ways_in.get(v, 0) + ways_in.get(u, 0)
    ways_out: dict[int, int] = {_SINK: 1}
    for v in sorted(order, key=lambda n: (-ds[n], n)):
        for u in sorted(graph.predecessors(v)):
            if u in ds and on_shortest(u, v, graph[u][v]["distance"]):
                ways_out[u] = ways_out.get(u, 0) + ways_out.get(v, 0)
    return ways_in, ways_out


def find_chokepoints(
    regions: nx.DiGraph[int], starts: Collection[int], goals: Collection[int], min_share: float = CHOKE_SHARE
) -> list[Chokepoint]:
    """Regions and connections on at least `min_share` of the shortest walks, most shared first."""
    starts = sorted(s for s in set(starts) if s in regions)
    goals = sorted(g for g in set(goals) if g in regions)
    if not starts or not goals:
        return []
    graph = _with_ends(regions, starts, goals)
    if not nx.has_path(graph, _SOURCE, _SINK):
        return []
    ds: dict[int, float] = nx.single_source_dijkstra_path_length(graph, _SOURCE, weight="distance")
    dt: dict[int, float] = nx.single_source_dijkstra_path_length(graph.reverse(copy=False), _SINK, weight="distance")
    best = ds[_SINK]

    def on_shortest(u: int, v: int, w: float) -> bool:
        return u in ds and v in dt and abs(ds[u] + w + dt[v] - best) <= _TOLERANCE

    ways_in, ways_out = _count_walks(graph, ds, dt, on_shortest)
    total = ways_in[_SINK]
    ends = set(starts) | set(goals)
    found: list[Chokepoint] = []
    for node in sorted(regions.nodes):
        if node in ends or node not in ds or abs(ds[node] + dt.get(node, float("inf")) - best) > _TOLERANCE:
            continue
        share = ways_in.get(node, 0) * ways_out.get(node, 0) / total
        if share + _TOLERANCE >= min_share:
            found.append(
                Chokepoint(
                    kind="region",
                    regions=[node],
                    position=list(regions.nodes[node]["position"]),
                    share=share,
                    distance_to_objective=dt[node],
                    cut=_is_cut(graph, node, None),
                )
            )
    for u, v, data in sorted(regions.edges(data=True)):
        w = data["distance"]
        if u in ends or v in ends or not on_shortest(u, v, w):
            continue
        share = ways_in.get(u, 0) * ways_out.get(v, 0) / total
        if share + _TOLERANCE >= min_share:
            pu, pv = regions.nodes[u]["position"], regions.nodes[v]["position"]
            found.append(
                Chokepoint(
                    kind="connection",
                    regions=[u, v],
                    position=[(a + b) / 2 for a, b in zip(pu, pv, strict=True)],
                    share=share,
                    distance_to_objective=dt[v] + w / 2,
                    cut=_is_cut(graph, None, (u, v)),
                )
            )
    found.sort(key=lambda c: (-round(c.share, 6), round(c.distance_to_objective, 6), c.regions))
    return found


def _areas_to_regions(areas: object, region_of: Mapping[int, int]) -> list[int]:
    assert isinstance(areas, list)
    return sorted({region_of[a] for a in areas if a in region_of})


@register(
    "approaches",
    version=1,
    description="Per stage, the approaches to the objective (paths sharing no region) and ranked chokepoints.",
    inputs=["nav"],
    uses=["objectives"],
)
def approaches(files: MapFiles) -> Mapping[str, object]:
    mesh = load_nav(files.path("nav"))
    graph = build_nav_graph(mesh)
    region_of = merge_areas(mesh, graph)
    regions = build_region_graph(graph, region_of)
    stages = files.output("objectives")["stages"]
    assert isinstance(stages, list)
    out = []
    previous: list[int] = []
    for stage in stages:
        objective = stage["objective"]
        goals = _areas_to_regions(objective["nav_areas"] if objective else [], region_of)
        zone = stage["attacker_spawn"]
        starts = sorted(set(previous) | set(_areas_to_regions(zone["nav_areas"] if zone else [], region_of)))
        paths = find_approaches(regions, starts, goals)
        out.append(
            {
                "stage": stage["stage"],
                "approach_count": len(paths),
                "approaches": [
                    {
                        "regions": path,
                        "polyline": [list(regions.nodes[r]["position"]) for r in path],
                        "length": sum(regions[a][b]["distance"] for a, b in pairwise(path)),
                    }
                    for path in paths
                ],
                "chokepoints": [asdict(c) for c in find_chokepoints(regions, starts, goals)],
            }
        )
        previous = goals
    return {"merge_width": MERGE_WIDTH, "choke_share": CHOKE_SHARE, "stages": out}
