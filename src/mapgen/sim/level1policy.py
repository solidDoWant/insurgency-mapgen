"""The scripted level-1 skills as a level-1 policy, with the interface of a learned one.

A level-1 policy is a function `Observation -> Action` (`mapgen.sim.level1env`): the goals of the learners now.
`ScriptedLevel1Policy` gives every learner the same standing goal, a move to one area, and the scripted skills
(`mapgen.sim.jaxskills`: the route walk, the engagement, the reaction time) play it. It adds no tactic: the goal
is the area nearest the middle of the region unless one is given. With the heads switch on, it also sends orders
that are not active (the skills keep their intents), so the play is the same with the switch on or off. With the
urgency switch on, every order carries the urgency 0.5 (level 0's scripted controllers ignore it, so the play
is unchanged).
With `Level1Config.contract` on and an order held, each learner plays the goal of its order instead, read from the
observation: move is `MOVE_TO`, take is `FOLLOW_ROUTE` on the order's waypoints, hold is `HOLD_ANGLE` at X looking at
the watch point, and leave is `FALL_BACK` to the area nearest X that is not X. A level-1 stage has no objective point,
so a hold with no watch looks at the zero point, the fallback of the stage's default look. It never plays
`CLEAR_ROOM` and ignores the urgency. A utility order is carried out once: with the heads switch on, the learner
throws the ordered kind at Y at the first decision after the order arrives (the throw head's orders replace only the
skills' throw intent). A learner with no order keeps the standing move.
It is the warm-start source and the benchmark opponent of a learned policy, and either can be passed to
`Level1Env.play` or `Level1Env.step` in place of the other.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.cacheattack import CachePlan, cache_plan, cache_reach, goes_on, resupply_areas, shelter_areas
from mapgen.sim.explosive_use import C4
from mapgen.sim.jaxskills import FALL_BACK, FOLLOW_ROUTE, HOLD_ANGLE, MOVE_TO
from mapgen.sim.kitreport import REPORTED_KINDS
from mapgen.sim.level1env import (
    ROUTE_WIDTH,
    SCRIPTED_URGENCY,
    Action,
    Level1Env,
    Level1EnvError,
    Observation,
    no_action,
)
from mapgen.sim.level1heads import orders_from_choices, scripted_choices
from mapgen.sim.level1order import GOALS
from mapgen.sim.ordercontract import GOAL_HOLD, GOAL_LEAVE, GOAL_MOVE, GOAL_NAMES, GOAL_TAKE

# The skill each goal kind of an order plays; no kind here is `CLEAR_ROOM`.
_SKILL_OF_GOAL = {GOAL_MOVE: MOVE_TO, GOAL_TAKE: FOLLOW_ROUTE, GOAL_HOLD: HOLD_ANGLE, GOAL_LEAVE: FALL_BACK}

# Seconds from an order to throw at the cache until the item has gone off, for every kind: the draw, the flight and the
# longest fuse of a frag. The next throw waits for it.
THROW_WAIT = 7.0

Level1Policy = Callable[[Observation], Action]


class IdleLevel1Policy:
    """Every bot stands where it is and does nothing. Its orders are active, so the scripted skills do not shoot for it:
    the config needs `Level1Config.heads`."""

    def __init__(self, env: Level1Env) -> None:
        if not env.config.heads:
            raise Level1EnvError("a bot that does nothing needs Level1Config.heads: only an order holds its fire")
        self._urgency = env.config.urgency

    def __call__(self, obs: Observation) -> Action:
        shape = np.asarray(obs.alive).shape
        idle = no_action(shape[1], self._urgency, heads=True)
        idle = idle._replace(orders=idle.orders._replace(active=jnp.ones(shape[1], jnp.bool_)))
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (*shape, *x.shape[1:])), idle)


def middle_area(env: Level1Env) -> int:
    """The id of the area whose center is nearest the mean of the area centers (the lowest id on a tie)."""
    areas = sorted(env.sim_map.areas, key=lambda a: a.id)
    centers = np.asarray([a.center for a in areas], np.float64)
    nearest = int(np.argmin(np.linalg.norm(centers - centers.mean(axis=0), axis=1)))
    return int(areas[nearest].id)


class CacheAttack:
    """The scripted attack on the weapon cache of a round, the one of level 2 (`mapgen.sim.cacheattack`): a bot that can
    throw at the cache from its area stops and throws, and with no explosive left in the team all go back to their
    spawn zone for new kits."""

    def __init__(self, env: Level1Env) -> None:
        tables = env.explosive_tables
        stage = env.sim_map.stages[0]
        if tables is None or stage.objective is None:
            raise Level1EnvError("an attack on a cache needs a stage with a cache and the explosive tables of the map")
        self._cache = stage.objective.nav_areas[0]
        self._home = int(resupply_areas(env.sim_map)[0, 0])
        self._shelter = int(shelter_areas(env.sim_map)[0])
        self._reach = cache_reach(env.sim_map, tables, env.explosives.enabled())[0]
        self._ids = np.asarray(sorted(a.id for a in env.sim_map.areas), np.int64)
        self._free_at: np.ndarray[Any, Any] | None = None

    def play(self, obs: Observation, kind: np.ndarray[Any, Any], area: np.ndarray[Any, Any], orders: Any) -> Any:
        """`orders` with the throws at the cache; the goals `kind` and `area` of the bots that stop or go back are
        overwritten in place."""
        alive, own = np.asarray(obs.alive), np.asarray(obs.area)
        time = np.asarray(obs.time)[:, None]
        if self._free_at is None:
            self._free_at = np.zeros(alive.shape)
        held = np.zeros((*alive.shape, len(REPORTED_KINDS)), bool)
        carried = np.asarray(obs.explosives_held) > 0
        held[..., : carried.shape[-1]] = carried
        row = np.minimum(np.searchsorted(self._ids, own), len(self._ids) - 1)
        stands = np.asarray(obs.cache_stands)[:, None]
        # Every bot knows what the others of its team have left: they start with the same kits and see each other throw.
        laid = np.zeros_like(alive) if obs.own_charge is None else np.asarray(obs.own_charge)
        waits = self._free_at > time
        plan = CachePlan(*map(np.asarray, cache_plan(held, self._reach[row], alive & stands, waits, laid=laid)))
        throws = plan.throws & stands
        stops = plan.stops & ~goes_on(held, own, self._cache)
        plants = held[..., C4] & (own == self._cache) & alive & stands
        self._free_at = np.where(throws, time + THROW_WAIT, self._free_at)
        goes = np.where(plan.leaves, self._shelter, np.where(plan.goes_back, self._home, area))
        area[:] = np.where(stands, np.where(stops, own, goes), area)
        kind[:] = np.where((stops | plan.goes_back | plan.leaves) & stands, MOVE_TO, kind)
        return orders._replace(
            throw_kind=jnp.where(throws, plan.kind, orders.throw_kind),
            throw_area=jnp.where(throws, self._cache, orders.throw_area),
            detonate=orders.detonate if obs.own_charge is None else jnp.asarray(laid),
            plant=orders.plant if obs.own_charge is None else jnp.asarray(plants),
            throw_only=jnp.where(
                throws | laid | plants, True, False if orders.throw_only is None else orders.throw_only
            ),
        )


class ScriptedLevel1Policy:
    """Every learner moves to `target` (default: `middle_area`); the scripted skills do the rest."""

    def __init__(self, env: Level1Env, target: int | None = None, *, attacks_cache: bool = False) -> None:
        ids = {int(a.id) for a in env.sim_map.areas}
        self.urgency = env.config.urgency
        self.heads = env.config.heads
        areas = sorted(env.sim_map.areas, key=lambda a: a.id)
        self._ids = np.asarray([a.id for a in areas], np.int64)
        self._centers = np.asarray([a.center for a in areas], np.float64)
        self._thrown: np.ndarray[Any, Any] | None = None
        self._last_age: np.ndarray[Any, Any] | None = None
        self.target = middle_area(env) if target is None else target
        if self.target not in ids:
            raise Level1EnvError(f"area {self.target} is not in the region")
        self._attack = CacheAttack(env) if attacks_cache else None

    def __call__(self, obs: Observation) -> Action:
        rounds, learners = np.asarray(obs.alive).shape
        orders = None
        if self.heads:
            ids = np.asarray(obs.area_ids)
            row = jnp.asarray(((ids == self.target) & np.asarray(obs.area_mask)).argmax(axis=-1), jnp.int32)
            # Not active: the scripted skills keep playing, so the benchmark is the same with the heads on or off.
            orders = orders_from_choices(obs, scripted_choices(obs), row)
            orders = orders._replace(active=jnp.zeros((rounds, learners), jnp.bool_))
        kind = np.full((rounds, learners), MOVE_TO, np.int32)
        area = np.full((rounds, learners), self.target, np.int32)
        point = np.zeros((rounds, learners, 3), np.float32)
        route = np.full((rounds, learners, ROUTE_WIDTH), -1, np.int32)
        if obs.order_kind is not None:
            self._play_orders(obs, kind, area, point, route)
            if orders is not None:
                orders = self._throw_ordered(obs, orders)
        if self._attack is not None and orders is not None:
            orders = self._attack.play(obs, kind, area, orders)
        return Action(
            jnp.asarray(kind),
            jnp.asarray(area),
            jnp.asarray(point),
            jnp.asarray(route),
            jnp.full((rounds, learners), SCRIPTED_URGENCY, jnp.float32) if self.urgency else None,
            orders,
        )

    def _area_at(self, point: np.ndarray[Any, Any]) -> int:
        """The id of the area whose center is nearest `point` (an order names its areas by their centers)."""
        return int(self._ids[int(np.argmin(np.linalg.norm(self._centers - point, axis=1)))])

    def _outside(self, x: int) -> int:
        """The area nearest X by centre that is not X (X itself on a one-area map)."""
        centre = self._centers[self._ids == x][0]
        gap = np.linalg.norm(self._centers - centre, axis=1)
        gap[self._ids == x] = np.inf
        return int(self._ids[int(np.argmin(gap))]) if np.isfinite(gap).any() else x

    def _throw_ordered(self, obs: Observation, orders: Any) -> Any:
        """`orders` with the one-shot throw of each learner whose utility order has not been thrown yet."""
        utility = np.asarray(obs.utility_kind)
        age = np.asarray(obs.utility_age)
        shape = age.shape
        if self._thrown is None or self._thrown.shape != shape or self._last_age is None:
            self._thrown = np.zeros(shape, bool)
            self._last_age = np.full(shape, np.inf)
        # An age that went back down is a new order: it gets its own throw.
        self._thrown &= age >= self._last_age
        has_order = utility.any(axis=-1)
        self._last_age = np.where(has_order, age, np.inf)
        self._thrown &= has_order
        fire = has_order & ~self._thrown
        self._thrown |= fire
        here = np.asarray(obs.position, np.float64)
        centers = np.asarray(obs.utility_center, np.float64)
        kind = np.full(shape, -1, np.int32)
        where = np.full(shape, -1, np.int32)
        for r, i in zip(*np.nonzero(fire), strict=True):
            kind[r, i] = int(utility[r, i].argmax())  # the one-hot follows `explosive_use.KINDS` (UTILITY_* - 1)
            where[r, i] = self._area_at(here[r, i] + centers[r, i])
        return orders._replace(
            throw_kind=jnp.asarray(kind),
            throw_area=jnp.asarray(where),
            throw_only=jnp.asarray(fire),
        )

    def _play_orders(
        self,
        obs: Observation,
        kind: np.ndarray[Any, Any],
        area: np.ndarray[Any, Any],
        point: np.ndarray[Any, Any],
        route: np.ndarray[Any, Any],
    ) -> None:
        """Overwrite the standing move of each learner that holds an order, in place."""
        goal = np.asarray(obs.order_kind)
        here = np.asarray(obs.position, np.float64)
        center = np.asarray(obs.order_center, np.float64)
        waypoints = np.asarray(obs.order_waypoints, np.float64)
        watch = np.asarray(obs.watch_point, np.float64)
        has_watch = np.asarray(obs.has_watch) > 0.5
        for r, i in zip(*np.nonzero(goal.any(axis=-1)), strict=True):
            goal_kind = GOAL_NAMES.index(GOALS[int(goal[r, i].argmax())])
            kind[r, i] = _SKILL_OF_GOAL[goal_kind]
            x = self._area_at(here[r, i] + center[r, i])
            area[r, i] = self._outside(x) if goal_kind == GOAL_LEAVE else x
            if goal_kind == GOAL_TAKE:
                ids = [self._area_at(here[r, i] + w) for w in waypoints[r, i]]
                ahead = [a for n, a in enumerate(ids) if n == 0 or a != ids[n - 1]][:ROUTE_WIDTH]
                route[r, i, : len(ahead)] = ahead
            elif goal_kind == GOAL_HOLD and has_watch[r, i]:
                point[r, i] = here[r, i] + watch[r, i]


__all__ = ["Level1Policy", "ScriptedLevel1Policy", "middle_area"]
