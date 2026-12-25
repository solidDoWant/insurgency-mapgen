"""Level 2 of the policy hierarchy, the team commander: team state in, a role and a goal per bot out.

Attackers. Bots walk in loose groups of `group_size`, in order of their ids among the living. Each group
gets one route of the stage (`mapgen.sim.routes`) by the `spread` rule, and its members leave the spawn
`spacing_seconds` apart. A bot gets a new order when its stage changes or when it respawns.

Defenders. Each defender holds one of the hold positions: nav areas within `hold_radius` of the
objective. Every `rotate_seconds` (plus a seeded jitter) it gets another one. In a counterattack every
defender goes to the objective.

The commander is asked on every decision step and changes an order only on these events. Its random
draws come from the team's seeded generator, which the skills (level 1) share: the policy asks the
commander and then the skill for one bot at a time, in the order of the observations, so the draws keep
one fixed order.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from mapgen.sim.map import SimMap
from mapgen.sim.policy import Bools, Floats, Ints, Observation, TeamStep
from mapgen.sim.routes import RouteBook, ScriptedParams, waypoints

ROLES = ("assault", "hold", "counterattack")


@dataclass(frozen=True)
class FollowRoute:
    """Walk to the stage's objective along a route, leaving at `depart_at` game seconds."""

    stage: int
    route: int | None  # index in `stage_routes` order; None when the stage has no route
    waypoints: tuple[int, ...]
    depart_at: float


@dataclass(frozen=True)
class MoveTo:
    """Walk to a nav area."""

    area: int


@dataclass(frozen=True)
class HoldArea:
    """Walk to a nav area and hold it, crouched while an enemy is in view."""

    area: int


Goal = FollowRoute | MoveTo | HoldArea


@dataclass(frozen=True)
class Order:
    """A bot's role (one of `ROLES`) and its goal; no goal when there is nothing to do."""

    role: str
    goal: Goal | None


def _stage(o: Observation) -> int:
    return o.objective.index if o.objective is not None else 0


def pick_route(rng: np.random.Generator, count: int, spread: float) -> int:
    """A route index: the shortest with an extra chance of 1 - `spread`, the rest shared equally."""
    weights = np.full(count, spread / count)
    weights[0] += 1 - spread
    return int(rng.choice(count, p=weights))


class AttackCommander:
    """The attackers' commander for one round."""

    def __init__(self, sim_map: SimMap, book: RouteBook, rng: np.random.Generator) -> None:
        self.sim_map = sim_map
        self.book = book
        self.params = book.params
        self.rng = rng
        self.group_route: dict[tuple[int, int], int] = {}
        self.chosen: dict[tuple[int, int], int] = {}
        self._orders: dict[int, Order] = {}

    def forget(self, player: int) -> None:
        """The bot died: it gets a new order when it respawns."""
        self._orders.pop(player, None)

    def order(self, o: Observation, rank: int) -> Order:
        """The bot's order; `rank` is its place among the living members of the team, by id."""
        stage = _stage(o)
        current = self._orders.get(o.player)
        if current is not None and isinstance(current.goal, FollowRoute) and current.goal.stage == stage:
            return current
        size = max(self.params.group_size, 1)
        depart = o.time + (rank % size) * self.params.spacing_seconds
        routes = self.book.routes(self.sim_map, stage)
        goal = FollowRoute(stage, None, (), depart)
        if routes:
            key = (stage, rank // size)
            if key not in self.group_route:
                self.group_route[key] = pick_route(self.rng, len(routes), self.params.spread)
            index = self.group_route[key]
            self.chosen[(o.player, stage)] = index
            goal = FollowRoute(stage, index, tuple(waypoints(self.sim_map, routes[index])), depart)
        self._orders[o.player] = Order("assault", goal)
        return self._orders[o.player]

    def orders(self, observations: Sequence[Observation]) -> dict[int, Order]:
        """Every observed bot's order."""
        ranks = {o.player: i for i, o in enumerate(sorted(observations, key=lambda o: o.player))}
        return {o.player: self.order(o, ranks[o.player]) for o in observations}


class DefendCommander:
    """The defenders' commander for one round."""

    def __init__(self, sim_map: SimMap, params: ScriptedParams, rng: np.random.Generator) -> None:
        self.sim_map = sim_map
        self.params = params
        self.rng = rng
        self._holds: dict[int, tuple[int, ...]] = {}
        self._hold: dict[int, int] = {}
        self._next_move: dict[int, float] = {}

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

    def forget(self, player: int) -> None:
        """The bot died: it picks a new hold position when it respawns."""
        self._hold.pop(player, None)
        self._next_move.pop(player, None)

    def order(self, o: Observation) -> Order:
        stage = _stage(o)
        holds = self.holds(stage)
        if not holds:
            return Order("hold", None)
        if any(e.kind == "counterattack" for e in o.events) and o.objective is not None:
            target = self.sim_map.stages[stage].objective
            assert target is not None
            return Order("counterattack", MoveTo(target.nav_areas[0]))
        # A hold position of the stage before is no hold of this one: the bot picks again at once.
        if self._hold.get(o.player) not in holds or o.time >= self._next_move[o.player]:
            self._hold[o.player] = holds[int(self.rng.integers(len(holds)))]
            self._next_move[o.player] = o.time + self.params.rotate_seconds * (0.5 + float(self.rng.random()))
        return Order("hold", HoldArea(self._hold[o.player]))

    def orders(self, observations: Sequence[Observation]) -> dict[int, Order]:
        """Every observed bot's order."""
        return {o.player: self.order(o) for o in observations}


def _pad(rows: Sequence[Sequence[int]]) -> tuple[Ints, Ints]:
    """Rows of area ids as one array padded with -1, and each row's length."""
    width = max((len(row) for row in rows), default=0)
    table = np.full((len(rows), max(width, 1)), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        table[i, : len(row)] = row
    return table, np.array([len(row) for row in rows], dtype=np.int64)


@dataclass(frozen=True)
class RouteOrders:
    """The attackers' goals in every round of a batch: each bot's route waypoints (R x P x W, padded with
    -1), their count (R x P, 0 for no route) and the time it leaves (R x P)."""

    waypoints: Ints
    lengths: Ints
    depart_at: Floats


class BatchAttackCommander:
    """The attackers' commander in every round of a batch, as arrays: the same orders as `AttackCommander`."""

    def __init__(self, sim_map: SimMap, book: RouteBook, rngs: Sequence[np.random.Generator]) -> None:
        self.sim_map = sim_map
        self.book = book
        self.params = book.params
        self.rngs = rngs
        self._tables: dict[int, tuple[Ints, Ints]] = {}
        self.group_route: dict[tuple[int, int, int], int] = {}
        self.chosen: dict[tuple[int, int, int], int] = {}
        self._shape: tuple[int, int] | None = None

    def shape(self, shape: tuple[int, int]) -> None:
        if self._shape == shape:
            return
        self._shape = shape
        self.stage = np.full(shape, -1, dtype=np.int64)
        self.route = np.full(shape, -1, dtype=np.int64)
        self.depart_at = np.zeros(shape, dtype=np.float64)

    def forget(self, mask: Bools) -> None:
        self.stage[mask] = -1
        self.route[mask] = -1
        self.depart_at[mask] = 0.0

    def due(self, step: TeamStep, live: Bools, rank: Ints) -> Bools:
        """The living bots whose stage changed; they start it now and get their route from `assign`."""
        stage = np.broadcast_to(np.where(step.objective_index >= 0, step.objective_index, 0)[:, None], self.stage.shape)
        begin: Bools = live & (self.stage != stage)
        size = max(self.params.group_size, 1)
        self.stage[begin] = stage[begin]
        self.depart_at[begin] = step.time + (rank[begin] % size) * self.params.spacing_seconds
        return begin

    def assign(self, r: int, i: int, player: int, rank: int) -> None:
        """The route of a bot that starts its stage: its group's, picked by the first member to ask."""
        stage = int(self.stage[r, i])
        routes = self.book.routes(self.sim_map, stage)
        if not routes:
            self.route[r, i] = -1
            return
        key = (r, stage, rank // max(self.params.group_size, 1))
        if key not in self.group_route:
            self.group_route[key] = pick_route(self.rngs[r], len(routes), self.params.spread)
        self.route[r, i] = self.group_route[key]
        self.chosen[(r, player, stage)] = self.group_route[key]

    def _table(self, stage: int) -> tuple[Ints, Ints]:
        if stage not in self._tables:
            self._tables[stage] = _pad(
                [waypoints(self.sim_map, route) for route in self.book.routes(self.sim_map, stage)]
            )
        return self._tables[stage]

    def orders(self, live: Bools) -> RouteOrders:
        table: npt.NDArray[np.int64] = np.zeros((*self.stage.shape, 1), dtype=np.int64) - 1
        lengths = np.zeros(self.stage.shape, dtype=np.int64)
        for s in np.unique(self.stage[live]):
            stage_table, counts = self._table(int(s))
            here = live & (self.stage == s) & (self.route >= 0)
            if not here.any():
                continue
            if table.shape[2] < stage_table.shape[1]:
                table = np.pad(table, ((0, 0), (0, 0), (0, stage_table.shape[1] - table.shape[2])), constant_values=-1)
            row = stage_table[np.where(here, self.route, 0)]
            table[here, : row.shape[-1]] = row[here]
            lengths[here] = counts[self.route[here]]
        return RouteOrders(waypoints=table, lengths=lengths, depart_at=self.depart_at)


@dataclass(frozen=True)
class HoldOrders:
    """The defenders' goals in every round of a batch, R x P: the area to go to (-1 for none) and whether
    it is a hold position (held crouched while an enemy is in view) rather than a counterattack."""

    area: Ints
    holding: Bools


class BatchDefendCommander:
    """The defenders' commander in every round of a batch, as arrays: the same orders as `DefendCommander`."""

    def __init__(self, sim_map: SimMap, params: ScriptedParams, rngs: Sequence[np.random.Generator]) -> None:
        self.sim_map = sim_map
        self.params = params
        self.rngs = rngs
        self._holds = DefendCommander(sim_map, params, np.random.default_rng(0))
        self._shape: tuple[int, int] | None = None

    def orders(self, step: TeamStep) -> HoldOrders:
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
        area = np.full(shape, -1, dtype=np.int64)
        holding_all = np.zeros(shape, dtype=np.bool_)
        for s in np.unique(stage[step.active]):
            holds = self._holds.holds(int(s))
            rows = step.active & (stage == s)
            if not holds:
                continue
            here = live & rows[:, None]
            objective = self.sim_map.stages[int(s)].objective
            counter = here & (step.counterattack & (step.objective_index >= 0))[:, None]
            if objective is not None:
                area[counter] = objective.nav_areas[0]
            holding = here & ~counter
            # A hold position of the stage before is no hold of this one: the bot picks again at once.
            pick = holding & (~np.isin(self.hold, holds) | (now >= self.next_move))
            for r, i in zip(*np.nonzero(pick), strict=True):
                rng = self.rngs[r]
                self.hold[r, i] = holds[int(rng.integers(len(holds)))]
                self.next_move[r, i] = now + self.params.rotate_seconds * (0.5 + float(rng.random()))
            area[holding] = self.hold[holding]
            holding_all |= holding
        return HoldOrders(area=area, holding=holding_all)


__all__ = [
    "ROLES",
    "AttackCommander",
    "BatchAttackCommander",
    "BatchDefendCommander",
    "DefendCommander",
    "FollowRoute",
    "Goal",
    "HoldArea",
    "HoldOrders",
    "MoveTo",
    "Order",
    "RouteOrders",
    "pick_route",
]
