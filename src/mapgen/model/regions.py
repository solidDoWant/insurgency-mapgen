"""Nav areas merged into regions, and the region graph.

Open ground is cut into many small nav areas, which would make every seam look
like a chokepoint. Two areas that connect both ways merge into one region when
the stretch of border they share is wider than `MERGE_WIDTH`. What is left
between regions are the narrow openings: doors, alleys and gaps.

A region's id is the smallest nav area id it holds. The region graph keeps the
direction of the nav graph's edges.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import networkx as nx

from mapgen.model.nav import Direction, NavArea, NavMesh

# Two areas merge when they share more than this much border (Hammer units).
MERGE_WIDTH: Final = 192.0


def shared_width(area: NavArea, other: NavArea, direction: Direction) -> float:
    """Length of the border between `area` (on its side `direction`) and `other`; 0 when they only touch at a corner."""
    nw, se = area.north_west, area.south_east
    onw, ose = other.north_west, other.south_east
    if direction in (Direction.NORTH, Direction.SOUTH):
        return max(0.0, min(se[0], ose[0]) - max(nw[0], onw[0]))
    return max(0.0, min(se[1], ose[1]) - max(nw[1], onw[1]))


def merge_areas(mesh: NavMesh, graph: nx.DiGraph[int], merge_width: float = MERGE_WIDTH) -> dict[int, int]:
    """Map each nav area id to its region id."""
    areas = {area.id: area for area in mesh.areas}
    joined: nx.Graph[int] = nx.Graph()
    joined.add_nodes_from(sorted(areas))
    for area_id in sorted(areas):
        for direction in Direction:
            for other_id in sorted(set(areas[area_id].connections[direction])):
                other = areas.get(other_id)
                if other is None or not (graph.has_edge(area_id, other_id) and graph.has_edge(other_id, area_id)):
                    continue
                if shared_width(areas[area_id], other, direction) > merge_width:
                    joined.add_edge(area_id, other_id)
    region_of: dict[int, int] = {}
    for component in nx.connected_components(joined):
        region = min(component)
        for area_id in component:
            region_of[area_id] = region
    return dict(sorted(region_of.items()))


def build_region_graph(graph: nx.DiGraph[int], region_of: Mapping[int, int]) -> nx.DiGraph[int]:
    """Region graph: nodes have `position` and `areas`; edges have `distance` (the shortest crossing)."""
    members: dict[int, list[int]] = {}
    for area_id, region in region_of.items():
        members.setdefault(region, []).append(area_id)
    out: nx.DiGraph[int] = nx.DiGraph()
    for region in sorted(members):
        areas = sorted(members[region])
        positions = [graph.nodes[a]["position"] for a in areas]
        mean = tuple(sum(p[i] for p in positions) / len(positions) for i in range(3))
        out.add_node(region, position=mean, areas=areas)
    for src, dst, data in sorted(graph.edges(data=True)):
        a, b = region_of[src], region_of[dst]
        if a == b:
            continue
        if not out.has_edge(a, b) or data["distance"] < out[a][b]["distance"]:
            out.add_edge(a, b, distance=data["distance"])
    return out
