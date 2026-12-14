"""Per-area features for the level-1 policy input, read from the nav mesh alone.

An area id is a label with no meaning on a map the policy has not seen, so the policy never reads one. It reads
what an area is like: how far it is from the bot and from the goal, how high, how many links it has, how many
areas see it and how many it sees, and how much cover it gives. `area_features` builds the static part once per
map from a `SimMap` (its areas, links and nav visibility, which the engine's nav mesh gives at map load too, so
live bots can build the same cache). `AreaFeatures.view` gives the rows one bot reads: the areas nearest it by
path length and the goal area, sorted so that the same map always gives the same bytes. The ids are returned
for the host, to turn the policy's slot choice back into an area; they are not features.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import networkx as nx
import numpy as np
import numpy.typing as npt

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
    # The columns that change each step (`Situation`); 0 when the view is built without one.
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
class AreaView:
    """What one bot reads: `rows` feature rows (zero where `mask` is false) and the area id of each row."""

    ids: npt.NDArray[np.int64]  # -1 in an empty row
    features: npt.NDArray[np.float32]  # rows x len(FEATURES)
    mask: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Situation:
    """What one bot knows of the moment, as sets of area ids; each id is turned into a yes or no column.

    `enemy_last_seen` are the areas where an enemy was last seen (the bot's own sightings and its team's), `mates`
    the areas holding a teammate, `throw_reach` the areas a throw from the bot reaches. `under_fire` is an
    estimate from heard fire (0 to 1 per area); it stays empty until the suppression model gives it."""

    enemy_last_seen: frozenset[int] = frozenset()
    mates: frozenset[int] = frozenset()
    throw_reach: frozenset[int] = frozenset()
    under_fire: Mapping[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AreaFeatures:
    ids: tuple[int, ...]  # ascending
    centers: npt.NDArray[np.float64]
    static: npt.NDArray[np.float32]  # areas x len(FEATURES); the columns that do not depend on a bot are set
    graph: nx.DiGraph[int]
    visible: npt.NDArray[np.bool_]  # areas x areas: [a, b] when area a sees area b
    # Path lengths from one area to all the others, and from all the others to one area, kept once computed: a map
    # has few areas, and every learner's view at every step asks for the same few sources.
    _from: dict[int, dict[int, float]] = field(default_factory=dict, repr=False, compare=False)
    _to: dict[int, dict[int, float]] = field(default_factory=dict, repr=False, compare=False)

    def lengths_from(self, area: int) -> dict[int, float]:
        """Path length (units) from `area` to every area it reaches."""
        if area not in self._from:
            self._from[area] = nx.single_source_dijkstra_path_length(self.graph, area, weight="distance")
        return self._from[area]

    def lengths_to(self, area: int) -> dict[int, float]:
        """Path length (units) from every area that reaches `area` to it."""
        if area not in self._to:
            self._to[area] = nx.single_source_dijkstra_path_length(
                self.graph.reverse(copy=False), area, weight="distance"
            )
        return self._to[area]

    def view(
        self,
        bot_area: int,
        goal_area: int,
        rows: int,
        situation: Situation | None = None,
        waypoints: tuple[int, ...] | None = None,
    ) -> AreaView:
        """The `rows` areas nearest `bot_area` by path length (ties by id), and `goal_area` always
        (it takes the last row when it is not near). The bot's own area comes first. With a `situation`, the
        dynamic columns are filled: an area is `seen_from_enemy` when it is seen from an area where an enemy was
        last seen. With `waypoints` (the order's next waypoints), the set is the bot's own area, then the nearest areas,
        then the goal area and the waypoints, with duplicates removed: the nearest areas fill every row the goal and
        the kept waypoints leave, and with too few rows the last waypoints are dropped."""
        situation = situation or Situation()
        index = {a: i for i, a in enumerate(self.ids)}
        if bot_area not in index or goal_area not in index:
            raise KeyError("area not in the map")
        from_bot, to_goal = self.lengths_from(bot_area), self.lengths_to(goal_area)
        far = float("inf")
        order = sorted(self.ids, key=lambda a: (from_bot.get(a, far), a))
        if waypoints is None:
            chosen = order[:rows]
            if goal_area not in chosen:
                chosen = [*chosen[: rows - 1], goal_area] if rows else []
        else:
            # Only the waypoints that are kept take a row: one off the map, a repeat or the bot's own area leaves
            # its row to the next nearest area.
            wanted = [a for a in dict.fromkeys([goal_area, *waypoints]) if a in index and a != bot_area]
            wanted = wanted[: max(rows - 1, 0)]
            nearest = [a for a in order if a not in wanted and a != bot_area][: max(rows - 1 - len(wanted), 0)]
            chosen = [bot_area, *nearest, *wanted] if rows else []
        ids = np.full(rows, -1, np.int64)
        features = np.zeros((rows, len(FEATURES)), np.float32)
        mask = np.zeros(rows, np.bool_)
        origin = self.centers[index[bot_area]]
        for row, area in enumerate(chosen):
            k = index[area]
            ids[row], mask[row] = area, True
            features[row] = self.static[k]
            features[row, FEATURES.index("from_bot")] = from_bot[area] / UNITS if area in from_bot else 0.0
            features[row, FEATURES.index("to_goal")] = to_goal[area] / UNITS if area in to_goal else 0.0
            rel = (self.centers[k] - origin) / UNITS
            features[row, FEATURES.index("height")] = rel[2]
            features[row, FEATURES.index("rel_x") : FEATURES.index("rel_x") + 3] = rel
            watched = [index[a] for a in situation.enemy_last_seen if a in index]
            features[row, FEATURES.index("seen_from_enemy")] = bool(self.visible[watched, k].any()) if watched else 0
            features[row, FEATURES.index("throw_reach")] = area in situation.throw_reach
            features[row, FEATURES.index("under_fire")] = situation.under_fire.get(area, 0.0)
            features[row, FEATURES.index("mate_here")] = area in situation.mates
            features[row, FEATURES.index("enemy_here")] = area in situation.enemy_last_seen
        return AreaView(ids, features, mask)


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
    return AreaFeatures(ids, centers, static, graph, visible)


__all__ = ["FEATURES", "AreaFeatures", "AreaView", "Situation", "area_features"]
