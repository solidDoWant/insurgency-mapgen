"""The scripted attacker and defender policies, through the shared policy interface.

Attackers. A stage has up to `max_routes` routes from the attackers' spawn to
the objective: paths of the walkable graph that share no nav area (found with
networkx node-disjoint paths) and are at most `detour_limit` times as long as
the shortest. Attackers walk in loose groups of `group_size`. Each group picks
one route with the `spread` rule, and its members leave the spawn
`spacing_seconds` apart, so they keep a gap. An attacker that has seen an enemy
for `reaction` seconds either keeps walking (chance `aggression`) or stops
where it is and crouches until no enemy has been in view for `calm_seconds`.
On the objective's nav areas it stays and captures.

Defenders. Each defender picks one of the hold positions: nav areas within
`hold_radius` of the objective, spread over the ring by a seeded draw. It walks there,
holds, and every `rotate_seconds` (plus a seeded jitter) moves to another one.
When the observation carries a `counterattack` event they go to the objective.

Every parameter is in `ScriptedParams`. The values are the defaults before
calibration. Every random draw comes from the seeded generator of the policy.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np
import numpy.typing as npt

from mapgen.sim.map import SimMap
from mapgen.sim.policy import (
    STANCES,
    AimAgent,
    Command,
    Observation,
    PathToArea,
    Policy,
    StageState,
    TeamCommands,
    TeamPolicy,
    TeamStep,
    nearest_enemy,
)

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
    graph = sim_map.graph()
    starts = sorted(a for a in stage.attacker_spawn.nav_areas if a in graph)
    goals = sorted(a for a in stage.objective.nav_areas if a in graph)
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


def _waypoints(route: Sequence[int]) -> list[int]:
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


class _AttackerState:
    def __init__(self) -> None:
        self.stage = -1
        self.group = 0
        self.rank = 0
        self.pointer = 0
        self.first_seen: float | None = None
        self.last_seen = -math.inf
        self.stopped = False
        self.waypoints: list[int] = []
        self.start_time = 0.0


class ScriptedAttackers:
    """One team of scripted attackers for one round."""

    def __init__(self, sim_map: SimMap, book: RouteBook, seed: int) -> None:
        self.sim_map = sim_map
        self.book = book
        self.params = book.params
        self.rng = np.random.default_rng(seed)
        self.state: dict[int, _AttackerState] = {}
        self.group_route: dict[tuple[int, int], int] = {}
        self.chosen: dict[tuple[int, int], int] = {}
        self._previous: set[int] = set()

    def route_choice(self, player: int, stage: int) -> int | None:
        """The index (in `stage_routes` order) of the route this attacker was sent on in that stage."""
        return self.chosen.get((player, stage))

    def _pick(self, count: int) -> int:
        weights = np.full(count, self.params.spread / count)
        weights[0] += 1 - self.params.spread
        return int(self.rng.choice(count, p=weights))

    def _begin(self, o: Observation, stage: int, st: _AttackerState, ranks: dict[int, int]) -> None:
        routes = self.book.routes(self.sim_map, stage)
        st.stage = stage
        st.rank = ranks[o.player]
        st.group = st.rank // max(self.params.group_size, 1)
        st.pointer = 0
        st.stopped = False
        st.start_time = o.time + (st.rank % max(self.params.group_size, 1)) * self.params.spacing_seconds
        if routes:
            key = (stage, st.group)
            if key not in self.group_route:
                self.group_route[key] = self._pick(len(routes))
            index = self.group_route[key]
            self.chosen[(o.player, stage)] = index
            st.waypoints = _waypoints(routes[index])
        else:
            st.waypoints = []

    def act(self, observations: Sequence[Observation]) -> Sequence[Command]:
        ranks = {o.player: i for i, o in enumerate(sorted(observations, key=lambda o: o.player))}
        here = {o.player for o in observations}
        for gone in self._previous - here:
            self.state.pop(gone, None)  # it died: a respawn starts over
        self._previous = here
        out = []
        for o in observations:
            st = self.state.setdefault(o.player, _AttackerState())
            stage = o.objective.index if o.objective is not None else 0
            if st.stage != stage:
                self._begin(o, stage, st, ranks)
            out.append(self._command(o, st))
        return out

    def _command(self, o: Observation, st: _AttackerState) -> Command:
        p = self.params
        if o.enemies:
            if st.first_seen is None:
                st.first_seen = o.time
            st.last_seen = o.time
        else:
            st.first_seen = None
        engaged = st.first_seen is not None and o.time - st.first_seen >= p.reaction
        if engaged and not st.stopped and self.rng.random() >= p.aggression:
            st.stopped = True
        if st.stopped and o.time - st.last_seen >= p.calm_seconds:
            st.stopped = False
        aim = None
        if o.enemies:
            nearest = min(o.enemies, key=lambda c: (math.dist(c.position, o.position), c.id))
            aim = AimAgent(nearest.id)
        fire = engaged
        if st.stopped:
            return Command(move=PathToArea(o.nav_area), stance="crouch", aim=aim, fire=fire)
        if o.time < st.start_time or not st.waypoints:
            return Command(move=PathToArea(o.nav_area), aim=aim, fire=fire)
        while st.pointer < len(st.waypoints) - 1 and o.nav_area == st.waypoints[st.pointer]:
            st.pointer += 1
        return Command(move=PathToArea(st.waypoints[st.pointer]), aim=aim, fire=fire)


class _DefenderState:
    def __init__(self) -> None:
        self.hold = -1
        self.next_move = 0.0


class ScriptedDefenders:
    """One team of scripted defenders for one round."""

    def __init__(self, sim_map: SimMap, seed: int, params: ScriptedParams) -> None:
        self.sim_map = sim_map
        self.params = params
        self.rng = np.random.default_rng(seed)
        self.state: dict[int, _DefenderState] = {}
        self._holds: dict[int, tuple[int, ...]] = {}
        self._previous: set[int] = set()

    def holds(self, stage: int) -> tuple[int, ...]:
        """The hold positions of a stage: walkable areas within the hold radius of the objective, by distance."""
        if stage not in self._holds:
            objective = self.sim_map.stages[stage].objective
            found: tuple[int, ...] = ()
            if objective is not None:
                near = sorted(
                    (math.dist(a.center, objective.position), a.id)
                    for a in self.sim_map.areas
                    if math.dist(a.center, objective.position) <= self.params.hold_radius
                )
                found = tuple(i for _, i in near) or tuple(objective.nav_areas)
            self._holds[stage] = found
        return self._holds[stage]

    def act(self, observations: Sequence[Observation]) -> Sequence[Command]:
        here = {o.player for o in observations}
        for gone in self._previous - here:
            self.state.pop(gone, None)
        self._previous = here
        out = []
        for o in observations:
            st = self.state.setdefault(o.player, _DefenderState())
            stage = o.objective.index if o.objective is not None else 0
            holds = self.holds(stage)
            aim = None
            if o.enemies:
                nearest = min(o.enemies, key=lambda c: (math.dist(c.position, o.position), c.id))
                aim = AimAgent(nearest.id)
            if not holds:
                out.append(Command(aim=aim, fire=bool(o.enemies)))
                continue
            if any(e.kind == "counterattack" for e in o.events) and o.objective is not None:
                target = self.sim_map.stages[stage].objective
                assert target is not None
                out.append(Command(move=PathToArea(target.nav_areas[0]), aim=aim, fire=bool(o.enemies)))
                continue
            if st.hold < 0 or o.time >= st.next_move:
                st.hold = holds[int(self.rng.integers(len(holds)))]
                st.next_move = o.time + self.params.rotate_seconds * (0.5 + float(self.rng.random()))
            out.append(
                Command(
                    move=PathToArea(st.hold), stance="crouch" if o.enemies else "stand", aim=aim, fire=bool(o.enemies)
                )
            )
        return out


_CROUCH = STANCES.index("crouch")


def _pad(rows: Sequence[Sequence[int]]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Rows of area ids as one array padded with -1, and each row's length."""
    width = max((len(row) for row in rows), default=0)
    table = np.full((len(rows), max(width, 1)), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        table[i, : len(row)] = row
    return table, np.array([len(row) for row in rows], dtype=np.int64)


class BatchAttackers:
    """The scripted attackers of every round of a batch, as arrays: the same commands as `ScriptedAttackers`.

    Every round keeps its own generator and draws in the same order as the one-round form: by player, the
    group's route pick when it starts a stage, then the aggression draw when engaged and walking.
    """

    def __init__(self, sim_map: SimMap, book: RouteBook, seeds: Sequence[int]) -> None:
        self.sim_map = sim_map
        self.book = book
        self.params = book.params
        self.rngs = [np.random.default_rng(seed) for seed in seeds]
        self._stages: dict[int, tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]] = {}
        self.group_route: dict[tuple[int, int, int], int] = {}
        self.chosen: dict[tuple[int, int, int], int] = {}
        self._shape: tuple[int, int] | None = None

    def route_choice(self, r: int, player: int, stage: int) -> int | None:
        """The index (in `stage_routes` order) of the route this attacker of round `r` was sent on in that stage."""
        return self.chosen.get((r, player, stage))

    def _waypoints(self, stage: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        if stage not in self._stages:
            self._stages[stage] = _pad([_waypoints(route) for route in self.book.routes(self.sim_map, stage)])
        return self._stages[stage]

    def _reset(self, mask: npt.NDArray[np.bool_]) -> None:
        self.stage[mask] = -1
        self.route[mask] = -1
        self.pointer[mask] = 0
        self.first_seen[mask] = np.nan
        self.last_seen[mask] = -np.inf
        self.stopped[mask] = False
        self.start_time[mask] = 0.0

    def _state(self, shape: tuple[int, int]) -> None:
        if self._shape == shape:
            return
        self._shape = shape
        self.stage = np.full(shape, -1, dtype=np.int64)
        self.route = np.full(shape, -1, dtype=np.int64)
        self.pointer = np.zeros(shape, dtype=np.int64)
        self.first_seen = np.full(shape, np.nan)
        self.last_seen = np.full(shape, -np.inf)
        self.stopped = np.zeros(shape, dtype=np.bool_)
        self.start_time = np.zeros(shape, dtype=np.float64)

    def act_batch(self, step: TeamStep) -> TeamCommands:
        p = self.params
        size = max(p.group_size, 1)
        self._state(step.alive.shape)
        live = step.alive & step.active[:, None]
        # A player that died starts over when it respawns; a round without a living player is not called.
        self._reset(~step.alive & live.any(axis=1)[:, None])
        now = step.time
        stage = np.broadcast_to(np.where(step.objective_index >= 0, step.objective_index, 0)[:, None], self.stage.shape)
        rank = np.cumsum(live, axis=1) - 1
        begin = live & (self.stage != stage)
        for r, i in zip(*np.nonzero(begin), strict=True):
            self.stage[r, i] = stage[r, i]
            self.pointer[r, i] = 0
            self.stopped[r, i] = False
            self.start_time[r, i] = now + (rank[r, i] % size) * p.spacing_seconds
        seen = step.enemies.any(axis=2)
        self.first_seen = np.where(seen, np.where(np.isnan(self.first_seen), now, self.first_seen), np.nan)
        self.last_seen = np.where(seen, now, self.last_seen)
        engaged = ~np.isnan(self.first_seen) & (now - self.first_seen >= p.reaction)
        draw = live & engaged & ~self.stopped
        for r in np.flatnonzero((begin | draw).any(axis=1)):
            rng = self.rngs[r]
            for i in np.flatnonzero(live[r]):
                if begin[r, i]:
                    self._begin(int(r), int(i), step.players[i], int(rank[r, i]) // size)
                if draw[r, i] and rng.random() >= p.aggression:
                    self.stopped[r, i] = True
        calm = self.stopped & (now - self.last_seen >= p.calm_seconds)
        self.stopped &= ~calm
        table = np.zeros((*self.stage.shape, 1), dtype=np.int64) - 1
        lengths = np.zeros(self.stage.shape, dtype=np.int64)
        for s in np.unique(self.stage[live]):
            waypoints, counts = self._waypoints(int(s))
            here = live & (self.stage == s) & (self.route >= 0)
            if not here.any():
                continue
            if table.shape[2] < waypoints.shape[1]:
                table = np.pad(table, ((0, 0), (0, 0), (0, waypoints.shape[1] - table.shape[2])), constant_values=-1)
            row = waypoints[np.where(here, self.route, 0)]
            table[here, : row.shape[-1]] = row[here]
            lengths[here] = counts[self.route[here]]
        walking = live & ~self.stopped & (now >= self.start_time) & (lengths > 0)
        while True:
            current = np.take_along_axis(table, np.minimum(self.pointer, table.shape[2] - 1)[..., None], axis=2)[..., 0]
            advance = walking & (self.pointer < lengths - 1) & (step.nav_area == current)
            if not advance.any():
                break
            self.pointer += advance
        move = np.where(walking, current, step.nav_area)
        stance = np.where(live & self.stopped, _CROUCH, 0)
        aim = nearest_enemy(step)
        return TeamCommands(move_area=move, stance=stance, aim_agent=aim, fire=engaged & live)

    def _begin(self, r: int, i: int, player: int, group: int) -> None:
        stage = int(self.stage[r, i])
        routes = self.book.routes(self.sim_map, stage)
        if not routes:
            self.route[r, i] = -1
            return
        key = (r, stage, group)
        if key not in self.group_route:
            count = len(routes)
            weights = np.full(count, self.params.spread / count)
            weights[0] += 1 - self.params.spread
            self.group_route[key] = int(self.rngs[r].choice(count, p=weights))
        self.route[r, i] = self.group_route[key]
        self.chosen[(r, player, stage)] = self.group_route[key]


class BatchDefenders:
    """The scripted defenders of every round of a batch, as arrays: the same commands as `ScriptedDefenders`."""

    def __init__(self, sim_map: SimMap, seeds: Sequence[int], params: ScriptedParams) -> None:
        self.sim_map = sim_map
        self.params = params
        self.rngs = [np.random.default_rng(seed) for seed in seeds]
        self._holds = ScriptedDefenders(sim_map, 0, params)
        self._shape: tuple[int, int] | None = None

    def act_batch(self, step: TeamStep) -> TeamCommands:
        shape = step.alive.shape
        if self._shape != shape:
            self._shape = shape
            self.hold = np.full(shape, -1, dtype=np.int64)
            self.next_move = np.zeros(shape, dtype=np.float64)
        live = step.alive & step.active[:, None]
        gone = ~step.alive & live.any(axis=1)[:, None]
        self.hold[gone] = -1
        self.next_move[gone] = 0.0
        now = step.time
        stage = np.where(step.objective_index >= 0, step.objective_index, 0)
        seen = step.enemies.any(axis=2)
        move = np.full(shape, -1, dtype=np.int64)
        crouch = np.zeros(shape, dtype=np.bool_)
        for s in np.unique(stage[step.active]):
            holds = self._holds.holds(int(s))
            rows = step.active & (stage == s)
            if not holds:
                continue
            here = live & rows[:, None]
            objective = self.sim_map.stages[int(s)].objective
            counter = here & (step.counterattack & (step.objective_index >= 0))[:, None]
            if objective is not None:
                move[counter] = objective.nav_areas[0]
            holding = here & ~counter
            pick = holding & ((self.hold < 0) | (now >= self.next_move))
            for r, i in zip(*np.nonzero(pick), strict=True):
                rng = self.rngs[r]
                self.hold[r, i] = holds[int(rng.integers(len(holds)))]
                self.next_move[r, i] = now + self.params.rotate_seconds * (0.5 + float(rng.random()))
            move[holding] = self.hold[holding]
            crouch |= holding & seen
        return TeamCommands(
            move_area=move, stance=np.where(crouch, _CROUCH, 0), aim_agent=nearest_enemy(step), fire=seen & live
        )


class ScriptedAttackerFactory:
    """A `PolicyFactory` for the attackers; routes are found once for all the rounds it builds."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS) -> None:
        self.book = RouteBook(params)

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        return ScriptedAttackers(sim_map, self.book, seed)

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> TeamPolicy:
        return BatchAttackers(sim_map, self.book, seeds)


class ScriptedDefenderFactory:
    """A `PolicyFactory` for the defenders."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS) -> None:
        self.params = params

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        return ScriptedDefenders(sim_map, seed, self.params)

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> TeamPolicy:
        return BatchDefenders(sim_map, seeds, self.params)


__all__ = [
    "DEFAULT_PARAMS",
    "BatchAttackers",
    "BatchDefenders",
    "ScriptedAttackerFactory",
    "ScriptedAttackers",
    "ScriptedDefenderFactory",
    "ScriptedDefenders",
    "ScriptedParams",
    "stage_routes",
]
