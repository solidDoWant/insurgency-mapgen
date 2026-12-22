"""Level 1 of the policy hierarchy, skills: one bot's goal (from level 2, `mapgen.sim.commander`) in,
its level-0 intents (`mapgen.sim.motor`) out, on every decision step.

Follow a route. The bot waits until its departure time, then walks the route's waypoints. Once it has
seen an enemy for `reaction` seconds it either keeps walking (chance `aggression`) or stops
where it is and crouches until no enemy has been in view for `calm_seconds`. On the objective's nav
areas it stays and captures.

Hold an area or move to one. The bot walks there; on a hold it crouches while an enemy is in view.

Every bot aims at its nearest visible enemy (ties to the lower id) and orders fire while it sees one. The
engagement model holds back the first shot for its reaction time.
"""

from __future__ import annotations

import math

import numpy as np

from mapgen.sim.commander import FollowRoute, Goal, HoldArea, HoldOrders, MoveTo, RouteOrders
from mapgen.sim.motor import Intent, TeamIntents
from mapgen.sim.policy import Bools, Observation, TeamStep, nearest_enemy
from mapgen.sim.routes import ScriptedParams


def _nearest(o: Observation) -> int | None:
    if not o.enemies:
        return None
    return min(o.enemies, key=lambda c: (math.dist(c.position, o.position), c.id)).id


class _RouteState:
    def __init__(self, goal: FollowRoute) -> None:
        self.goal = goal
        self.pointer = 0
        self.first_seen: float | None = None
        self.last_seen = -math.inf
        self.stopped = False


class FollowRouteSkill:
    """Walking a route for every bot of one round's team."""

    def __init__(self, params: ScriptedParams, rng: np.random.Generator) -> None:
        self.params = params
        self.rng = rng
        self.state: dict[int, _RouteState] = {}

    def forget(self, player: int) -> None:
        self.state.pop(player, None)

    def intent(self, o: Observation, goal: FollowRoute) -> Intent:
        p = self.params
        st = self.state.get(o.player)
        if st is None:
            st = self.state[o.player] = _RouteState(goal)
        elif st.goal != goal:
            st.goal, st.pointer, st.stopped = goal, 0, False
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
        aim = _nearest(o)
        # The engagement model alone times the first shot, as for the defenders; an order that waits for `reaction` too
        # comes one decision late.
        if st.stopped:
            return Intent(move_to=o.nav_area, crouch=True, aim_at=aim, fire=bool(o.enemies))
        points = goal.waypoints
        if o.time < goal.depart_at or not points:
            return Intent(move_to=o.nav_area, aim_at=aim, fire=bool(o.enemies))
        while st.pointer < len(points) - 1 and o.nav_area == points[st.pointer]:
            st.pointer += 1
        return Intent(move_to=points[st.pointer], aim_at=aim, fire=bool(o.enemies))


def go_to(o: Observation, goal: Goal | None) -> Intent:
    """Move to an area or hold it; with no goal the bot stays where it is."""
    aim, seen = _nearest(o), bool(o.enemies)
    if isinstance(goal, MoveTo):
        return Intent(move_to=goal.area, aim_at=aim, fire=seen)
    if isinstance(goal, HoldArea):
        return Intent(move_to=goal.area, crouch=seen, aim_at=aim, fire=seen)
    return Intent(aim_at=aim, fire=seen)


class BatchFollowRouteSkill:
    """`FollowRouteSkill` in every round of a batch, as arrays."""

    def __init__(self, params: ScriptedParams) -> None:
        self.params = params
        self._shape: tuple[int, int] | None = None

    def shape(self, shape: tuple[int, int]) -> None:
        if self._shape == shape:
            return
        self._shape = shape
        self.pointer = np.zeros(shape, dtype=np.int64)
        self.first_seen = np.full(shape, np.nan)
        self.last_seen = np.full(shape, -np.inf)
        self.stopped = np.zeros(shape, dtype=np.bool_)

    def forget(self, mask: Bools) -> None:
        self.pointer[mask] = 0
        self.first_seen[mask] = np.nan
        self.last_seen[mask] = -np.inf
        self.stopped[mask] = False

    def restart(self, mask: Bools) -> None:
        """The bots with a new route start at its first waypoint, walking."""
        self.pointer[mask] = 0
        self.stopped[mask] = False

    def sense(self, step: TeamStep) -> Bools:
        """Who has seen an enemy for the reaction time."""
        now = step.time
        seen = step.enemies.any(axis=2)
        self.first_seen = np.where(seen, np.where(np.isnan(self.first_seen), now, self.first_seen), np.nan)
        self.last_seen = np.where(seen, now, self.last_seen)
        engaged: Bools = ~np.isnan(self.first_seen) & (now - self.first_seen >= self.params.reaction)
        return engaged

    def react(self, r: int, i: int, rng: np.random.Generator) -> None:
        """An engaged, walking bot stops unless the aggression draw keeps it walking."""
        if rng.random() >= self.params.aggression:
            self.stopped[r, i] = True

    def intents(self, step: TeamStep, live: Bools, orders: RouteOrders) -> TeamIntents:
        now = step.time
        self.stopped &= ~(self.stopped & (now - self.last_seen >= self.params.calm_seconds))
        table, lengths = orders.waypoints, orders.lengths
        walking = live & ~self.stopped & (now >= orders.depart_at) & (lengths > 0)
        while True:
            current = np.take_along_axis(table, np.minimum(self.pointer, table.shape[2] - 1)[..., None], axis=2)[..., 0]
            advance = walking & (self.pointer < lengths - 1) & (step.nav_area == current)
            if not advance.any():
                break
            self.pointer += advance
        return TeamIntents(
            move_to=np.where(walking, current, step.nav_area),
            crouch=live & self.stopped,
            aim_at=nearest_enemy(step),
            fire=step.enemies.any(axis=2) & live,
        )


def batch_go_to(step: TeamStep, orders: HoldOrders) -> TeamIntents:
    """`go_to` in every round of a batch."""
    seen = step.enemies.any(axis=2)
    live = step.alive & step.active[:, None]
    return TeamIntents(move_to=orders.area, crouch=orders.holding & seen, aim_at=nearest_enemy(step), fire=seen & live)


__all__ = ["BatchFollowRouteSkill", "FollowRouteSkill", "batch_go_to", "go_to"]
