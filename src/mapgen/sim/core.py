"""The simulator core: many rounds on one simulator map, stepped together.

A batch holds R rounds of the same A agents in numpy arrays and advances them
one tick (`TICK` game seconds) at a time. Each round has its own random
generator, from `np.random.SeedSequence(seed).spawn(R)[i]`. A child seed
depends only on the batch seed and the round index, so a round gives the same
bytes in a batch of 1 and in a batch of 1,000. Nothing reads the wall clock or
Python's hash order.

Movement. Agents walk the walkable graph of the simulator map. An agent
follows a route: a sequence of area ids, joined by the quickest graph path
(networkx, edge weight `time`). An edge takes `max(edge seconds, edge distance
/ gait speed)` seconds, so a running agent takes exactly the graph's time
(crouch-only areas included), and a walking or crouching agent is limited by
its own speed as well. The speeds are the stock theater's
(`mapgen.sim.movement`), not the layout analyzers'. On a
walk or jump edge the agent goes from the source centre to the shared border,
crosses it, and goes on to the target centre; it counts as inside the target
once it is past the middle of the border crossing. On a ladder or drop edge it
counts as inside the area it leaves until it arrives. The agent's x and y are
always kept inside the area it counts as inside, and z is that area's surface
height there. On a ladder edge it walks to the foot of the ladder and climbs
there; its position keeps that z, and only the height its sight starts from
(`Batch.sight_positions`) follows the climb. The ladder's mount and dismount
times and whether a climber can fire come from `mapgen.sim.ladders`.

Sight. Two agents can see each other when the map's ray matrix (areas linked
by rays on the BSP) says the area of one sees the area of the other; the nav's
visibility is not used, because it misses real sight lines. A refinement
function then gets the candidate pairs. The default casts one ray per pair
between the agents' eyes on the collision mesh and keeps the pairs it does not
hit. An agent in a crouch-only nav area (attribute `CROUCH`) has its eye at the
crouched height there, in the ray matrix and in the refinement, and the
engagement model takes it as a crouched target. A map without a ray matrix is an error.

Extension points. A batch calls its tick hooks after movement and sight on
every tick: the engagement model and the checkpoint rules plug in there, with
the per-round generators in `Batch.generators`. Fixed routes stand in for
policies, so the core can be tested before policies exist.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

import networkx as nx
import numpy as np
import numpy.typing as npt

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.navgraph import LADDER_SPEED
from mapgen.sim import ladders
from mapgen.sim.fogsight import master_fog, see_chance
from mapgen.sim.map import Movement, SimArea, SimMap
from mapgen.sim.movement import GAIT_SPEEDS, RUN_SPEED
from mapgen.sim.policy import LoadoutView

SCHEMA_NAME: Final = "sim_rounds"
SCHEMA_VERSION: Final = 1

# Game seconds per simulator tick.
TICK: Final = 0.1
# A player's full health: every spawn sets it.
FULL_HEALTH: Final = 100.0


# Edge kinds on which an agent passes into the target area halfway; on the
# others (ladder, drop) it stays in the area it leaves until it arrives.
_CROSSING_KINDS: Final = frozenset({"walk", "jump"})

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]


class SimCoreError(ValueError):
    """The agents or settings do not fit the map."""


@dataclass(frozen=True)
class AgentSpec:
    """One agent of every round in a batch.

    `routes` are the routes the agent may take; each round picks one with its
    own generator. A route is a sequence of area ids, joined by the quickest
    walkable path; it starts where the agent spawns. `loadout` is the kit the
    agent observes it carries, None when the round gives it no known kit.
    """

    team: int
    routes: tuple[tuple[int, ...], ...]
    gait: str = "run"
    loadout: LoadoutView | None = None


class TickHook(Protocol):
    """Runs after movement and sight on every tick (engagement, checkpoint rules)."""

    def __call__(self, batch: Batch, sight: Bools) -> None: ...


# (map, agent positions R x A x 3, agent area indices R x A, candidate pairs R x A x A)
# -> pairs that really see each other.
SightRefiner = Callable[[SimMap, Floats, Ints, Bools], Bools]


def ray_sight_refiner(mesh: CollisionMesh) -> SightRefiner:
    """A refinement that keeps the candidate pairs whose eye-to-eye segment crosses nothing in `mesh`.

    Each eye is at the height of the agent's area (`mapgen.sim.map.eye_height`): crouched in a crouch-only area."""

    def refine(sim_map: SimMap, positions: Floats, areas: Ints, candidates: Bools) -> Bools:
        sight = np.zeros_like(candidates)
        r, i, j = np.nonzero(candidates)
        if len(r) == 0:
            return sight
        eyes = positions.copy()
        eyes[..., 2] += sim_map.eye_heights[areas]
        segments = np.stack([eyes[r, i], eyes[r, j]], axis=1)
        sight[r, i, j] = mesh.visible_many(segments)
        return sight

    return refine


def _rect(area: SimArea) -> tuple[float, float, float, float]:
    xs = [c[0] for c in area.corners]
    ys = [c[1] for c in area.corners]
    return min(xs), min(ys), max(xs), max(ys)


def distance_travelled(xp: Any, fraction: Any, fraction_knots: Any, distance_knots: Any) -> Any:
    """The distance an agent has covered along its edge `fraction` of the way through the edge's time, between
    the knots of `_Geometry.fraction_knots` and `_Geometry.distance_knots`. `xp` is numpy or jax.numpy."""
    index = (fraction[..., None] >= fraction_knots[..., 1:5]).sum(axis=-1)[..., None]
    f0 = xp.take_along_axis(fraction_knots, index, axis=-1)[..., 0]
    f1 = xp.take_along_axis(fraction_knots, index + 1, axis=-1)[..., 0]
    d0 = xp.take_along_axis(distance_knots, index, axis=-1)[..., 0]
    d1 = xp.take_along_axis(distance_knots, index + 1, axis=-1)[..., 0]
    span = f1 - f0
    t = xp.clip(xp.where(span > 0, (fraction - f0) / xp.where(span > 0, span, 1.0), 0.0), 0.0, 1.0)
    return d0 + (d1 - d0) * t


class _Geometry:
    """Per-area and per-edge arrays of a simulator map."""

    def __init__(self, sim_map: SimMap) -> None:
        self.index = {area.id: i for i, area in enumerate(sim_map.areas)}
        self.ids = np.array([a.id for a in sim_map.areas], dtype=np.int64)
        self.centers = np.array([a.center for a in sim_map.areas], dtype=np.float64).reshape(-1, 3)
        self.rects = np.array([_rect(a) for a in sim_map.areas], dtype=np.float64).reshape(-1, 4)
        # Corner heights: north-west, north-east, south-east, south-west.
        self.heights = np.array([[c[2] for c in a.corners] for a in sim_map.areas], dtype=np.float64).reshape(-1, 4)
        self.edge_index = {(e.source, e.target): i for i, e in enumerate(sim_map.edges)}
        count = len(sim_map.edges)
        self.distance = np.array([e.distance for e in sim_map.edges], dtype=np.float64)
        self.ladder = np.array([e.kind == "ladder" for e in sim_map.edges], dtype=bool)
        seconds = np.array([e.seconds for e in sim_map.edges], dtype=np.float64)
        self.source = np.array([self.index[e.source] for e in sim_map.edges], dtype=np.int64)
        self.target = np.array([self.index[e.target] for e in sim_map.edges], dtype=np.int64)
        self.crossing = np.array([e.kind in _CROSSING_KINDS for e in sim_map.edges], dtype=bool)
        # The path an agent follows on each edge: four points, three legs. On a ladder edge the agent
        # walks to the foot of the ladder (the border point of the area it leaves) and climbs straight up
        # or down there to the height of the area it reaches; only its eye follows the climb (`eye_z`).
        points = np.zeros((count, 4, 3), dtype=np.float64)
        if count:
            src, dst = self.rects[self.source], self.rects[self.target]
            low = np.maximum(src[:, :2], dst[:, :2])
            high = np.minimum(src[:, 2:], dst[:, 2:])
            middle = (low + high) / 2
            exit_xy = np.clip(middle, src[:, :2], src[:, 2:])
            entry_xy = np.clip(middle, dst[:, :2], dst[:, 2:])
            exit_z = self.height_at(self.source, exit_xy)
            entry_z = self.height_at(self.target, entry_xy)
            points[:, 0] = self.centers[self.source]
            points[:, 1, :2], points[:, 1, 2] = exit_xy, exit_z
            stay = ~self.crossing
            points[:, 2, :2] = np.where(stay[:, None], exit_xy, entry_xy)
            points[:, 2, 2] = np.where(stay, np.where(self.ladder, entry_z, exit_z), entry_z)
            # A ladder's last leg is the walk from the top of the climb to the middle of the area it reaches.
            points[:, 3] = np.where(stay[:, None] & ~self.ladder[:, None], points[:, 2], self.centers[self.target])
        self.points, self.fall = points, self._drop_heights(sim_map)
        legs = np.sqrt(((points[:, 1:] - points[:, :-1]) ** 2).sum(axis=2)) if count else np.zeros((0, 3))
        self.legs = legs
        # Each ladder edge is timed leg by leg: walk to the foot, mount, climb at the ladder speed, dismount,
        # walk to the middle of the area. `fraction_knots` are the fractions of the edge's time at which
        # each of those phases ends, `distance_knots` the distance travelled then.
        total = legs.sum(axis=1) if count else np.zeros(0)
        self.fraction_knots = np.zeros((count, 6), dtype=np.float64)
        self.fraction_knots[:, 1:] = 1.0
        self.distance_knots = np.repeat(total[:, None], 6, axis=1)
        self.distance_knots[:, 0] = 0.0
        if count:
            up = points[:, 2, 2] > points[:, 1, 2]
            mount = np.where(up, ladders.MOUNT_UP_SECONDS, ladders.MOUNT_DOWN_SECONDS)
            dismount = np.where(up, ladders.DISMOUNT_UP_SECONDS, ladders.DISMOUNT_DOWN_SECONDS)
            phases = np.stack(
                [legs[:, 0] / RUN_SPEED, mount, legs[:, 1] / LADDER_SPEED, dismount, legs[:, 2] / RUN_SPEED], axis=1
            )
            times = np.cumsum(phases, axis=1)
            moved = np.cumsum(np.stack([legs[:, 0], 0 * mount, legs[:, 1], 0 * mount, legs[:, 2]], axis=1), axis=1)
            safe = np.where(times[:, -1] > 0, times[:, -1], 1.0)
            ladder = self.ladder
            self.fraction_knots[ladder, 1:] = (times / safe[:, None])[ladder]
            self.distance_knots[ladder, 1:] = moved[ladder]
            seconds = np.where(ladder, times[:, -1], seconds)
        self.seconds = seconds

    def _drop_heights(self, sim_map: SimMap) -> Floats:
        """How far each drop edge falls: the height of the area it leaves above the one it reaches (0 for any
        other edge)."""
        fall = [
            max(self.centers[self.index[e.source], 2] - self.centers[self.index[e.target], 2], 0.0)
            if e.kind == "drop"
            else 0.0
            for e in sim_map.edges
        ]
        return np.array(fall, dtype=np.float64)

    def height_at(self, areas: Ints, xy: Floats) -> Floats:
        """Surface height of each area at its (x, y), bilinear between the corners."""
        rect = self.rects[areas]
        width = rect[..., 2] - rect[..., 0]
        depth = rect[..., 3] - rect[..., 1]
        u = np.divide(xy[..., 0] - rect[..., 0], width, out=np.zeros_like(width), where=width > 0)
        v = np.divide(xy[..., 1] - rect[..., 1], depth, out=np.zeros_like(depth), where=depth > 0)
        u, v = np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)
        h = self.heights[areas]
        result: Floats = (
            h[..., 0] * (1 - u) * (1 - v) + h[..., 1] * u * (1 - v) + h[..., 2] * u * v + h[..., 3] * (1 - u) * v
        )
        return result


def expand_route(
    graph: nx.DiGraph[int], index: dict[int, int], spec: AgentSpec, route: tuple[int, ...]
) -> tuple[int, ...]:
    """The area path an agent walks for `route`: its areas joined by the quickest walkable paths."""
    if spec.gait not in GAIT_SPEEDS:
        raise SimCoreError(f"gait {spec.gait!r} is not one of {sorted(GAIT_SPEEDS)}")
    if not route:
        raise SimCoreError("a route needs at least one area")
    unknown = sorted({a for a in route if a not in index})
    if unknown:
        raise SimCoreError(f"route names areas that are not on the map: {unknown}")
    path = [route[0]]
    for goal in route[1:]:
        if goal == path[-1]:
            continue
        try:
            leg = nx.shortest_path(graph, path[-1], goal, weight="time")
        except nx.NetworkXNoPath as error:
            raise SimCoreError(f"no walkable path from area {path[-1]} to area {goal}") from error
        path.extend(leg[1:])
    return tuple(path)


def _round_seeds(seed: int, first: int, rounds: int) -> list[np.random.SeedSequence]:
    return np.random.SeedSequence(seed).spawn(first + rounds)[first:]


def _sight_refiner(sim_map: SimMap, refine_sight: SightRefiner | None, mesh: CollisionMesh | None) -> SightRefiner:
    """The batch's refinement: the given one, else rays on `mesh` (or on the map's BSP)."""
    if sim_map.ray_visibility is None:
        raise SimCoreError(f"simulator map {sim_map.map_name!r} has no ray visibility matrix")
    if refine_sight is not None:
        return refine_sight
    if mesh is None:
        if sim_map.bsp_path is None:
            raise SimCoreError(f"simulator map {sim_map.map_name!r} has no BSP: pass a collision mesh")
        mesh = sim_map.collision_mesh()
    return ray_sight_refiner(mesh)


def _check_settings(seed: int, rounds: int, first_round: int, time_limit: float, agents: Sequence[AgentSpec]) -> None:
    if seed < 0:
        raise SimCoreError("the seed must be zero or more")
    if rounds < 1:
        raise SimCoreError("a batch needs at least one round")
    if first_round < 0:
        raise SimCoreError("the first round must be zero or more")
    if time_limit <= 0:
        raise SimCoreError("the time limit must be positive")
    if not agents:
        raise SimCoreError("a batch needs at least one agent")


class Batch:
    """R rounds of the same agents on one map, stepped together."""

    def __init__(
        self,
        sim_map: SimMap,
        agents: Sequence[AgentSpec],
        *,
        seed: int,
        rounds: int,
        time_limit: float,
        hooks: Sequence[TickHook] = (),
        refine_sight: SightRefiner | None = None,
        mesh: CollisionMesh | None = None,
        ends_on_arrival: bool = True,
        first_round: int = 0,
    ) -> None:
        _check_settings(seed, rounds, first_round, time_limit, agents)
        self.sim_map = sim_map
        self.agents = tuple(agents)
        self.seed = seed
        # Row r of the batch is round `first_round + r` of the seed: a split of the rounds plays the same rounds.
        self.first_round = first_round
        self.time_limit = time_limit
        self.hooks = tuple(hooks)
        self.refine_sight = _sight_refiner(sim_map, refine_sight, mesh)
        # With the checkpoint rules the round ends on the objectives or the time limit, not on arrival.
        self.ends_on_arrival = ends_on_arrival
        self.geometry = _Geometry(sim_map)
        # The master fog (start, end, max density) when the map has fog; sight then needs a draw below its chance.
        self.fog = master_fog(sim_map)
        self.generators = [np.random.default_rng(s) for s in _round_seeds(seed, first_round, rounds)]
        self.tick = 0
        # Set by the explosives hook (`mapgen.sim.explosive_use`) when it is switched on: the smoke clouds (R x C
        # centres, R x C ticks they last until, and their radius), which `_sight` lets no line through; and
        # the area each launcher hit this tick (R, -1 for none), which the checkpoint rules read.
        self.smoke: tuple[Floats, Ints, float] | None = None
        self.cache_hit: Ints | None = None
        # Set by the explosives hook when flashbangs are on: each agent's blind state (`blind_peak`, `blind_from`,
        # `blind_ticks`, each R x A). A blinded agent detects an enemy with the chance `1 - strength`.
        self.blind: tuple[Floats, Ints, Ints] | None = None

        if any(not spec.routes for spec in self.agents):
            raise SimCoreError("every agent needs at least one route")
        graph = sim_map.graph()
        options = [[self._expand(graph, spec, route) for route in spec.routes] for spec in self.agents]
        # Each round picks its agents' routes in agent order with its own generator.
        chosen = [[int(rng.integers(len(o))) for o in options] for rng in self.generators]
        self.paths = [[options[a][c] for a, c in enumerate(row)] for row in chosen]

        count = len(self.agents)
        longest = max(len(p) - 1 for row in self.paths for p in row)
        self.route_edges = np.zeros((rounds, count, max(longest, 1)), dtype=np.int64)
        self.route_length = np.zeros((rounds, count), dtype=np.int64)
        self.goal = np.zeros((rounds, count), dtype=np.int64)
        speeds = np.array([GAIT_SPEEDS[spec.gait] for spec in self.agents], dtype=np.float64)
        self.speeds = speeds
        self._graphs: dict[Movement, nx.DiGraph[int]] = {"human": graph}
        self._routes: dict[tuple[int, int, Movement], Ints | None] = {}
        for r, row in enumerate(self.paths):
            for a, path in enumerate(row):
                edges = [self.geometry.edge_index[(s, t)] for s, t in itertools.pairwise(path)]
                self.route_edges[r, a, : len(edges)] = edges
                self.route_length[r, a] = len(edges)
                self.goal[r, a] = self.geometry.index[path[-1]]
        g = self.geometry
        self.route_seconds = np.maximum(
            g.seconds[self.route_edges], g.distance[self.route_edges] / speeds[None, :, None]
        )
        self.team = np.array([spec.team for spec in self.agents], dtype=np.int64)
        self.step_index = np.zeros((rounds, count), dtype=np.int64)
        self.progress = np.zeros((rounds, count), dtype=np.float64)
        self.arrived_at = np.where(self.route_length == 0, 0.0, np.nan)
        self.round_over = np.zeros(rounds, dtype=bool)
        # A dead agent does not move, see or get seen until `place` puts it back.
        self.alive = np.ones((rounds, count), dtype=bool)
        # Each agent's health, 0 to `FULL_HEALTH`: full at a spawn or a respawn (`place`), lowered by blasts,
        # 0 once the agent is dead. A bullet hit still kills outright.
        self.health = np.full((rounds, count), FULL_HEALTH)
        self.ended_at = np.full(rounds, np.nan)
        self.first_seen_time = np.full((rounds, count), np.nan)
        self.first_seen_enemy = np.full((rounds, count), -1, dtype=np.int64)
        self.positions = np.zeros((rounds, count, 3), dtype=np.float64)
        self.area_index = np.zeros((rounds, count), dtype=np.int64)
        self._place()

    def _expand(self, graph: nx.DiGraph[int], spec: AgentSpec, route: tuple[int, ...]) -> tuple[int, ...]:
        return expand_route(graph, self.geometry.index, spec, route)

    @property
    def time(self) -> float:
        """Game seconds since round start."""
        return self.tick * TICK

    @property
    def area_ids(self) -> Ints:
        """The nav area id each agent counts as inside, R x A."""
        result: Ints = self.geometry.ids[self.area_index]
        return result

    @property
    def sight_positions(self) -> Floats:
        """Where each agent's sight starts, below its eye, R x A x 3: its position, with z following the
        ladder while it climbs. Sight rays start the area's eye height above it."""
        result: Floats = np.concatenate([self.positions[..., :2], self.eye_z[..., None]], axis=-1)
        return result

    @property
    def finished(self) -> bool:
        return bool(self.round_over.all())

    def step(self) -> None:
        """Advance every round that is not over by one tick."""
        if self.finished:
            return
        self.tick += 1
        now = self.time
        live = ~self.round_over[:, None]
        active = live & self.alive & (self.step_index < self.route_length)
        self.progress = np.where(active, self.progress + TICK, self.progress)
        while True:
            slot = np.minimum(self.step_index, self.route_edges.shape[2] - 1)
            duration = np.take_along_axis(self.route_seconds, slot[..., None], axis=2)[..., 0]
            over = active & (self.progress >= duration)
            if not over.any():
                break
            self.progress = np.where(over, self.progress - duration, self.progress)
            self.step_index = np.where(over, self.step_index + 1, self.step_index)
            arrived = over & (self.step_index >= self.route_length)
            self.arrived_at = np.where(arrived, now - self.progress, self.arrived_at)
            self.progress = np.where(arrived, 0.0, self.progress)
            active = active & ~arrived
        self._place()
        sight = self._sight(now)
        for hook in self.hooks:
            hook(self, sight)
        self.health = np.where(self.alive, self.health, 0.0)
        arrived = ~np.isnan(self.arrived_at).any(axis=1) & self.ends_on_arrival
        done = ~self.round_over & (arrived | (now >= self.time_limit - TICK / 2))
        self.ended_at = np.where(done, now, self.ended_at)
        self.round_over |= done

    def place(self, mask: Bools, area_ids: Ints) -> None:
        """Stand the agents of `mask` (R x A) still, alive and at full health, in the nav areas `area_ids` (R x A).

        This is how spawns and respawns move agents; the agents keep no route.
        """
        index = self.geometry.index
        goal = np.array(
            [index[int(a)] if m else 0 for a, m in zip(area_ids.ravel(), mask.ravel(), strict=True)], dtype=np.int64
        )
        goal = goal.reshape(mask.shape)
        self.goal = np.where(mask, goal, self.goal)
        self.route_length = np.where(mask, 0, self.route_length)
        self.step_index = np.where(mask, 0, self.step_index)
        self.progress = np.where(mask, 0.0, self.progress)
        self.alive = self.alive | mask
        self.health = np.where(mask, FULL_HEALTH, self.health)
        self._place()

    def set_route(self, r: int, a: int, target: int, movement: Movement = "human") -> bool:
        """Send agent `a` of round `r` along the quickest walkable path from where it is to area `target`.

        This is how a policy's `PathToArea` command takes effect. The agent starts from the area it counts
        as inside and walks the graph of its team's movement class (`SimMap.graph`). Returns False, changing
        nothing, when the area is unknown or cannot be reached."""
        g = self.geometry
        if target not in g.index:
            return False
        start = int(g.ids[self.area_index[r, a]])
        index = self._route(start, target, movement)
        if index is None:
            return False
        n = len(index)
        if n > self.route_edges.shape[2]:
            extra = n - self.route_edges.shape[2]
            self.route_edges = np.pad(self.route_edges, ((0, 0), (0, 0), (0, extra)))
            self.route_seconds = np.pad(self.route_seconds, ((0, 0), (0, 0), (0, extra)))
        self.route_edges[r, a, :] = 0
        self.route_edges[r, a, :n] = index
        self.route_seconds[r, a, :] = 0.0
        self.route_seconds[r, a, :n] = np.maximum(g.seconds[index], g.distance[index] / self.speeds[a])
        self.route_length[r, a] = n
        self.goal[r, a] = g.index[target]
        self.step_index[r, a] = 0
        self.progress[r, a] = 0.0
        return True

    def _route(self, start: int, target: int, movement: Movement = "human") -> Ints | None:
        """The edge indices of the quickest walk from area `start` to `target` on the graph of the movement
        class, or None when there is none.

        The graphs do not change during a batch, so each (start, target, class) is searched once."""
        key = (start, target, movement)
        if key not in self._routes:
            g = self.geometry
            if movement not in self._graphs:
                self._graphs[movement] = self.sim_map.graph(movement)
            graph = self._graphs[movement]
            try:
                path = [start] if start == target else nx.shortest_path(graph, start, target, weight="time")
            except nx.NetworkXNoPath:
                self._routes[key] = None
            else:
                edges = [g.edge_index[(s, t)] for s, t in itertools.pairwise(path)]
                self._routes[key] = np.array(edges, dtype=np.int64)
        return self._routes[key]

    def _place(self) -> None:
        """Set positions and areas from each agent's edge and progress."""
        g = self.geometry
        moving = self.step_index < self.route_length
        slot = np.minimum(self.step_index, self.route_edges.shape[2] - 1)
        edge = np.take_along_axis(self.route_edges, slot[..., None], axis=2)[..., 0]
        duration = np.take_along_axis(self.route_seconds, slot[..., None], axis=2)[..., 0]
        fraction = np.clip(np.divide(self.progress, duration, out=np.zeros_like(duration), where=duration > 0), 0, 1)
        legs = g.legs[edge] if len(g.legs) else np.zeros((*edge.shape, 3))
        points = g.points[edge] if len(g.points) else np.zeros((*edge.shape, 4, 3))
        travelled = distance_travelled(np, fraction, g.fraction_knots[edge], g.distance_knots[edge])
        ends = np.cumsum(legs, axis=-1)
        starts = ends - legs
        leg = np.minimum((travelled[..., None] > ends).sum(axis=-1), 2)
        leg_start = np.take_along_axis(starts, leg[..., None], axis=-1)[..., 0]
        leg_length = np.take_along_axis(legs, leg[..., None], axis=-1)[..., 0]
        t = np.clip(
            np.divide(travelled - leg_start, leg_length, out=np.zeros_like(leg_length), where=leg_length > 0), 0, 1
        )
        a = np.take_along_axis(points, leg[..., None, None], axis=-2)[..., 0, :]
        b = np.take_along_axis(points, (leg + 1)[..., None, None], axis=-2)[..., 0, :]
        on_edge = a + (b - a) * t[..., None]
        passed = g.crossing[edge] & (travelled > legs[..., 0] + legs[..., 1] / 2)
        edge_area = np.where(passed, g.target[edge], g.source[edge])
        area = np.where(moving, edge_area, self.goal)
        xy = np.where(moving[..., None], on_edge[..., :2], g.centers[self.goal][..., :2])
        rect = g.rects[area]
        xy = np.clip(xy, rect[..., :2], rect[..., 2:])
        self.area_index = area
        surface = g.height_at(area, xy)
        self.positions = np.concatenate([xy, surface[..., None]], axis=-1)
        self.climbing = moving & g.ladder[edge] if len(g.ladder) else np.zeros_like(moving)
        self.eye_z = np.where(self.climbing, on_edge[..., 2], surface)

    def _sight(self, now: float) -> Bools:
        """Who sees whom this tick, R x A x A; records each agent's first sighting of an enemy."""
        packed = self.sim_map.ray_visibility
        assert packed is not None
        column = self.area_index[:, None, :]
        bits = packed[self.area_index[:, :, None], column >> 3] & (0x80 >> (column & 7)).astype(np.uint8)
        enemies = self.team[:, None] != self.team[None, :]
        living = self.alive[:, :, None] & self.alive[:, None, :]
        candidates = (bits != 0) & enemies[None] & living & ~self.round_over[:, None, None]
        if self.smoke is not None:
            from mapgen.sim.explosive_use import EYE_HEIGHT, smoke_blocks  # noqa: PLC0415 (it imports this module)

            centers, until, radius = self.smoke
            eyes = self.sight_positions + np.array([0.0, 0.0, EYE_HEIGHT])
            for r in range(len(candidates)):
                candidates[r] &= ~smoke_blocks(np, eyes[r], centers[r], until[r], radius=radius, tick=self.tick)
        if self.blind is not None:
            from mapgen.sim.explosive_use import blind_strength  # noqa: PLC0415 (it imports this module)

            strength = blind_strength(np, *self.blind, self.tick)
            for r in range(len(candidates)):
                # One draw for each agent and tick, from the round's own generator.
                detects = self.generators[r].random(len(self.agents)) < 1.0 - strength[r]
                candidates[r] &= detects[:, None]
        if self.fog is not None:
            gap = self.sight_positions[:, None, :, :] - self.sight_positions[:, :, None, :]
            chance = see_chance(np, np.sqrt((gap**2).sum(-1)), *self.fog)
            for r in range(len(candidates)):
                # One draw for each pair and tick, from the round's own generator.
                candidates[r] &= self.generators[r].random(chance[r].shape) < chance[r]
        sight = self.refine_sight(self.sim_map, self.sight_positions, self.area_index, candidates)
        new = sight.any(axis=2) & np.isnan(self.first_seen_time)
        self.first_seen_time = np.where(new, now, self.first_seen_time)
        self.first_seen_enemy = np.where(new, np.argmax(sight, axis=2), self.first_seen_enemy)
        return sight

    def run(self) -> None:
        """Step until every round is over."""
        while not self.finished:
            self.step()

    def document(self) -> dict[str, object]:
        """The batch's results as plain JSON values, in a fixed order."""

        def optional(value: float) -> float | None:
            return None if np.isnan(value) else float(value)

        rounds = []
        for r, row in enumerate(self.paths):
            agents = []
            for a, spec in enumerate(self.agents):
                seen = optional(self.first_seen_time[r, a])
                agents.append(
                    {
                        "agent": a,
                        "team": spec.team,
                        "gait": spec.gait,
                        "route": list(row[a]),
                        "arrived_at": optional(self.arrived_at[r, a]),
                        "first_seen": None
                        if seen is None
                        else {"time": seen, "enemy": int(self.first_seen_enemy[r, a])},
                    }
                )
            rounds.append({"round": self.first_round + r, "ended_at": optional(self.ended_at[r]), "agents": agents})
        return {
            "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
            "map": self.sim_map.map_name,
            "nav_sha256": self.sim_map.nav_sha256,
            "seed": self.seed,
            "tick": TICK,
            "time_limit": self.time_limit,
            "rounds": rounds,
        }


def run_batch(
    sim_map: SimMap,
    agents: Sequence[AgentSpec],
    *,
    seed: int,
    rounds: int,
    time_limit: float,
    hooks: Sequence[TickHook] = (),
    refine_sight: SightRefiner | None = None,
    mesh: CollisionMesh | None = None,
    ends_on_arrival: bool = True,
) -> bytes:
    """Play a batch to the end and return its results as deterministic JSON bytes."""
    batch = Batch(
        sim_map,
        agents,
        seed=seed,
        rounds=rounds,
        time_limit=time_limit,
        hooks=hooks,
        refine_sight=refine_sight,
        mesh=mesh,
        ends_on_arrival=ends_on_arrival,
    )
    batch.run()
    return dumps(batch.document())
