"""Per-area features for the level-1 policy input, read from the nav mesh alone.

An area id is a label with no meaning on a map the policy has not seen, so the policy never reads one. It reads
what an area is like: how far it is from the bot and from the goal, how high, how many links it has, how many
areas see it and how many it sees, and how much cover it gives. `area_features` builds the static part once per
map from a `SimMap` (its areas, links and nav visibility, which the engine's nav mesh gives at map load too, so
live bots can build the same cache). `level1areas.area_views` gives the rows one bot reads: the areas nearest it by
path length and the goal area, sorted so that the same map always gives the same bytes. The ids are returned
for the host, to turn the policy's slot choice back into an area; they are not features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import networkx as nx
import numpy as np
import numpy.typing as npt

from mapgen.sim.countedareas import counted_in
from mapgen.sim.map import SimMap

FEATURES: Final = (
    "from_bot",
    "to_goal",
    "height",
    "neighbours",
    "sees",
    "seen_by",
    "cover",
    "rel_x",
    "rel_y",
    "rel_z",
    # The columns that change each step; nothing gives `under_fire` yet, so it is 0.
    "seen_from_enemy",
    "throw_reach",
    "under_fire",
    "mate_here",
    "enemy_here",
)
UNITS: Final = 128.0  # lengths are divided by this, the spacing the level-0 trainer uses
NEIGHBOUR_SCALE: Final = 4.0
COVER_LINKS: Final = 2  # cover looks at the areas this many links away or fewer


@dataclass(frozen=True)
class AreaFeatures:
    ids: tuple[int, ...]  # ascending
    centers: npt.NDArray[np.float64]
    static: npt.NDArray[np.float32]  # areas x len(FEATURES); the columns that do not depend on a bot are set
    graph: nx.DiGraph[int]
    # By row, the row of the area that a bot counts as standing in at the centre (`mapgen.sim.countedareas`).
    counted: npt.NDArray[np.int64]
    visible: npt.NDArray[np.bool_]  # areas x areas: [a, b] when area a sees area b


def area_features(sim: SimMap) -> AreaFeatures:
    """The static features of every area of `sim`, and the link graph the views walk."""
    areas = sorted(sim.areas, key=lambda a: a.id)
    ids = tuple(a.id for a in areas)
    known = set(ids)
    centers = np.asarray([a.center for a in areas], np.float64)
    graph: nx.DiGraph[int] = nx.DiGraph()
    graph.add_nodes_from(ids)
    for e in sorted(sim.edges, key=lambda e: (e.source, e.target)):
        if e.source in known and e.target in known and (e.source, e.target) not in sim.blocked_links:
            graph.add_edge(e.source, e.target, distance=float(e.distance))
    sees = {a: set(sim.visible_from(a)) & known for a in ids}
    seen_by = {a: {b for b in ids if a in sees[b]} for a in ids}
    scale = max(len(ids) - 1, 1)
    static = np.zeros((len(ids), len(FEATURES)), np.float32)
    undirected = graph.to_undirected(as_view=True)
    for k, a in enumerate(ids):
        near = set(nx.single_source_shortest_path_length(undirected, a, cutoff=COVER_LINKS)) - {a}
        static[k, FEATURES.index("neighbours")] = len(set(undirected[a])) / NEIGHBOUR_SCALE
        static[k, FEATURES.index("sees")] = len(sees[a]) / scale
        static[k, FEATURES.index("seen_by")] = len(seen_by[a]) / scale
        static[k, FEATURES.index("cover")] = len(near - seen_by[a]) / len(near) if near else 0.0
    visible = np.asarray([[b in sees[a] for b in ids] for a in ids], np.bool_)
    # From the rows of the map to those of the sorted areas.
    order = np.argsort([a.id for a in sim.areas], kind="stable").astype(np.int64)
    counted = np.argsort(order)[counted_in(sim)[order]]
    return AreaFeatures(ids, centers, static, graph, counted, visible)


__all__ = ["FEATURES", "UNITS", "AreaFeatures", "area_features"]
