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

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.cacheattack import (
    THROWN_KINDS,
    cache_aim,
    cache_plan,
    cache_reach,
    goes_on,
    resupply_areas,
    shelter_areas,
    stands_near,
)
from mapgen.sim.chargeuse import (
    Flight,
    charge_flight_rounds,
    charge_tables,
    leave_and_trigger_rounds,
    nearest_row,
)
from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.explosive_use import C4
from mapgen.sim.jaxbatch import CACHE_HEALTH
from mapgen.sim.jaxexplosives import CACHE_MIDDLE
from mapgen.sim.jaxskills import FALL_BACK, FOLLOW_ROUTE, HOLD_ANGLE, MOVE_TO
from mapgen.sim.jaxstock import FLEE_WITHIN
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
from mapgen.sim.level1known import ROWS
from mapgen.sim.level1order import GOALS
from mapgen.sim.ordercontract import GOAL_HOLD, GOAL_LEAVE, GOAL_MOVE, GOAL_NAMES, GOAL_TAKE

# The skill each goal kind of an order plays; no kind here is `CLEAR_ROOM`.
_SKILL_OF_GOAL = {GOAL_MOVE: MOVE_TO, GOAL_TAKE: FOLLOW_ROUTE, GOAL_HOLD: HOLD_ANGLE, GOAL_LEAVE: FALL_BACK}

# Seconds from an order to throw at the cache until the item has gone off, for every kind: the draw, the flight and the
# longest fuse of a frag. The next throw waits for it.
THROW_WAIT = 7.0
# The random stream of the bots that stay beside a charge.
CHARGE_STAYS_STREAM = 0x0C41
# A charge lies some way from where its owner throws it. The scripted policy throws one for an order once the ordered
# area's centre is this much inside the distance at which the blast kills (`utilityorder`).
CHARGE_AIM_MARGIN = 200.0

Level1Policy = Callable[[Observation], Action]


@functools.partial(jax.jit, static_argnums=0)
def _decided(decide: Any, inputs: Any, state: Any, obs: Observation, call: Any) -> tuple[Action, Any, Any]:
    return decide(inputs, state, obs, call)


class CompiledPolicy:
    """A policy that plays inside a compiled play (`mapgen.sim.level1loop` says what `compiled` gives). Called with one
    observation after another it plays the same decisions step by step. `row` is what it kept of the last one."""

    row: Any = None
    _parts: Any = None
    _bots = -1
    _calls = 0

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        raise NotImplementedError

    def __call__(self, obs: Observation) -> Action:
        bots = obs.alive.shape[1]
        if bots != self._bots:
            self._parts, self._bots, self._calls = self.compiled(bots), bots, 0
        decide, inputs, state = self._parts
        action, state, self.row = _decided(decide, inputs, state, obs, jnp.int32(self._calls))
        self._parts, self._calls = (decide, inputs, state), self._calls + 1
        return action


@dataclass(frozen=True)
class _DecideIdle:
    urgency: bool

    def __call__(self, inputs: Any, state: Any, obs: Observation, call: Any) -> tuple[Action, Any, Any]:
        shape = obs.alive.shape
        bots = shape[1]
        idle = no_action(bots, self.urgency, heads=True)
        orders = idle.orders._replace(active=jnp.ones(bots, jnp.bool_))
        if obs.item_known is not None:  # the pickup head's "none"
            orders = orders._replace(
                pickup_slot=jnp.full(bots, -1, jnp.int32),
                has_pickup=jnp.zeros(bots, jnp.bool_),
                pickup_point=jnp.zeros((bots, 3), jnp.float32),
            )
        idle = idle._replace(orders=orders)
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (*shape, *x.shape[1:])), idle), state, {}


class IdleLevel1Policy(CompiledPolicy):
    """Every bot stands where it is and does nothing. Its orders are active, so the scripted skills do not shoot for it:
    the config needs `Level1Config.heads`."""

    def __init__(self, env: Level1Env) -> None:
        if not env.config.heads:
            raise Level1EnvError("a bot that does nothing needs Level1Config.heads: only an order holds its fire")
        self._urgency = env.config.urgency

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        return _DecideIdle(self._urgency), {}, {}


def _whole(action: Any, shapes: Any) -> Any:
    """`action` with every field that one of `shapes` has. An ask that it leaves out is off."""
    some = next((s for s in shapes if s is not None), None)
    if some is None:
        return None
    if hasattr(some, "_fields"):
        parts = ((getattr(action, n, None), [getattr(s, n, None) for s in shapes]) for n in some._fields)
        return type(some)(*(_whole(value, own) for value, own in parts))
    if action is None:
        if some.dtype != jnp.bool_:
            raise ValueError(f"one of the policies gives no value of a field with numbers ({some.dtype})")
        return jnp.zeros(some.shape, jnp.bool_)
    return jnp.asarray(action).astype(some.dtype)


@dataclass(frozen=True)
class _DecideEither:
    """`Either` as the part of a program, over (which of them plays, the inputs of each)."""

    decides: tuple[Any, ...]

    def __call__(self, inputs: Any, state: tuple[Any, ...], obs: Observation, call: Any) -> tuple[Any, Any, Any]:
        which, given = inputs
        parts = list(zip(self.decides, given, state, strict=True))
        shapes = [jax.eval_shape(decide, own, kept, obs, call)[0] for decide, own, kept in parts]

        def branch(at: int) -> Callable[[], tuple[Any, Any]]:
            def played() -> tuple[Any, Any]:
                decide, own, kept = parts[at]
                action, kept, _ = decide(own, kept, obs, call)
                return _whole(action, shapes), (*state[:at], kept, *state[at + 1 :])

            return played

        return (*jax.lax.switch(which, [branch(at) for at in range(len(parts))]), {})


class Either(CompiledPolicy):
    """Several compiled policies, of which `which` plays: one program, whoever it is. Policies that are one program
    already stay it."""

    def __init__(self, policies: tuple[Any, ...], which: int) -> None:
        self.policies, self.which = policies, which

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        parts = [policy.compiled(bots) for policy in self.policies]
        decides, given, state = zip(*parts, strict=True)
        if all(decide == decides[0] for decide in decides):
            return parts[self.which]
        return _DecideEither(decides), (np.int32(self.which), given), state


@dataclass(frozen=True)
class _DecideSeat:
    """`Seat` as the part of a program, over (which of them plays, the inputs of each)."""

    decides: tuple[Any, ...]

    def __call__(self, inputs: Any, state: tuple[Any, ...], obs: Observation, call: Any) -> tuple[Any, Any, Any]:
        which, given = inputs
        parts = list(zip(self.decides, given, state, strict=True))
        shapes = [jax.eval_shape(decide, own, kept, obs, call) for decide, own, kept in parts]
        actions, blank = [s[0] for s in shapes], shapes[0][2]

        def branch(at: int) -> Callable[[], tuple[Any, Any, Any]]:
            def played() -> tuple[Any, Any, Any]:
                decide, own, kept = parts[at]
                action, kept, row = decide(own, kept, obs, call)
                if at:
                    row = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), blank)
                return _whole(action, actions), (*state[:at], kept, *state[at + 1 :]), row

            return played

        return jax.lax.switch(which, [branch(at) for at in range(len(parts))])


class Seat(CompiledPolicy):
    """A seat of a training game: policy `which` of `policies` plays, in a program that holds them all, so who sits
    here compiles nothing. The first of them is the learner's; only its rows are kept, those of another are 0."""

    def __init__(self, policies: tuple[Any, ...], which: int) -> None:
        self.policies, self.which = policies, which

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        decides, given, state = zip(*(policy.compiled(bots) for policy in self.policies), strict=True)
        return _DecideSeat(decides), (np.int32(self.which), given), state


def middle_area(env: Level1Env) -> int:
    """The id of the area whose center is nearest the mean of the area centers (the lowest id on a tie)."""
    areas = sorted(env.sim_map.areas, key=lambda a: a.id)
    centers = np.asarray([a.center for a in areas], np.float64)
    nearest = int(np.argmin(np.linalg.norm(centers - centers.mean(axis=0), axis=1)))
    return int(areas[nearest].id)


@dataclass(frozen=True)
class _DecideScript:
    urgency: bool
    heads: bool
    attacks: bool
    charges: bool  # whether the stage has the C4

    def __call__(self, t: dict[str, Any], state: dict[str, Any], obs: Observation, call: Any) -> tuple[Any, Any, Any]:
        action, state = self.play(t, state, obs)
        return action, state, {}

    def play(self, t: dict[str, Any], state: dict[str, Any], obs: Observation) -> tuple[Action, dict[str, Any]]:
        shape = obs.alive.shape
        target, orders = t["target"], None
        if self.heads:
            row = ((obs.area_ids == target) & obs.area_mask).argmax(axis=-1).astype(jnp.int32)
            orders = orders_from_choices(obs, scripted_choices(obs), row)
            # Not active: the scripted skills keep playing, so the benchmark is the same with the heads on or off.
            orders = orders._replace(active=jnp.zeros(shape, bool))
        kind = jnp.full(shape, MOVE_TO, jnp.int32)
        area = jnp.full(shape, target, jnp.int32)
        point = jnp.zeros((*shape, 3), jnp.float32)
        route = jnp.full((*shape, ROUTE_WIDTH), -1, jnp.int32)
        flees_to = jnp.full(shape, -1, jnp.int32)
        if self.charges and obs.grenade_known is not None:
            flees_to, state = self._flight(t, state, obs)
        flees = flees_to >= 0
        if obs.order_kind is not None:
            kind, area, point, route = self._orders(t, obs, kind, area, point, route)
            if orders is not None:
                kind, area, orders, state = self._throw(t, state, obs, flees, kind, area, orders)
        if self.charges and not self.attacks and orders is not None and obs.own_charge is not None:
            kind, area, orders, state = self._use(t, state, obs, kind, area, orders)
        if self.attacks and orders is not None:
            kind, area, orders, state = self._attack(t, state, obs, kind, area, orders)
        if self.charges:
            kind = jnp.where(flees, MOVE_TO, kind).astype(jnp.int32)
            area = jnp.where(flees, flees_to, area).astype(jnp.int32)
            if orders is not None:
                orders = orders._replace(
                    throw_kind=jnp.where(flees, -1, orders.throw_kind).astype(jnp.int32),
                    plant=None if orders.plant is None else orders.plant & ~flees,
                    take_back=None if orders.take_back is None else orders.take_back & ~flees,
                )
        urgency = jnp.full(shape, SCRIPTED_URGENCY, jnp.float32) if self.urgency else None
        return Action(kind, area, point, route, urgency, orders), state

    @staticmethod
    def _area_at(t: dict[str, Any], points: Any) -> Any:
        """The id of the area whose center is nearest each of `points` (... x 3)."""
        gap = ((points[..., None, :] - t["centers"]) ** 2).sum(axis=-1)
        return t["ids"][jnp.argmin(gap, axis=-1)]

    def _orders(  # noqa: PLR0917 - what the standing move holds
        self, t: dict[str, Any], obs: Any, kind: Any, area: Any, point: Any, route: Any
    ) -> tuple[Any, Any, Any, Any]:
        """The standing move of each learner that holds an order."""
        has = obs.order_kind.any(axis=-1)
        goal = t["goal_of"][obs.order_kind.argmax(axis=-1)]
        x = self._area_at(t, obs.position + obs.order_center)
        rows = jnp.searchsorted(t["ids"], x)
        kind = jnp.where(has, t["skill_of"][goal], kind)
        area = jnp.where(has, jnp.where(goal == GOAL_LEAVE, t["outside"][rows], x), area)
        ids = self._area_at(t, obs.position[..., None, :] + obs.order_waypoints)
        new = jnp.concatenate([jnp.ones((*has.shape, 1), bool), ids[..., 1:] != ids[..., :-1]], axis=-1)
        at = jnp.where(new, jnp.cumsum(new, axis=-1) - 1, ROUTE_WIDTH)
        ahead = jax.vmap(jax.vmap(lambda r, a, i: r.at[a].set(i, mode="drop")))(route, at, ids.astype(jnp.int32))
        route = jnp.where((has & (goal == GOAL_TAKE))[..., None], ahead, route)
        watches = has & (goal == GOAL_HOLD) & (obs.has_watch > 0.5)
        point = jnp.where(watches[..., None], obs.position + obs.watch_point, point)
        return kind.astype(jnp.int32), area.astype(jnp.int32), point.astype(jnp.float32), route

    @staticmethod
    def _flight(t: dict[str, Any], state: dict[str, Any], obs: Any) -> tuple[Any, dict[str, Any]]:
        """The area each learner runs to from a lying charge that is not its own, -1 for one that does not run
        (`mapgen.sim.chargeuse.charge_flight`). A learner that has an ordered charge to throw, or whose own charge lies,
        does its order first and runs from no other charge: most of those that lie fell from the dead, and no look tells
        them from a live one. A team-mate's trigger waits for it, and its way out of its own blast leads out of the
        team-mate's too (`mapgen.sim.chargeuse.leave_and_trigger`)."""
        relative = obs.grenade_position.astype(jnp.float32)
        seen = obs.grenade_in_view.astype(bool) & (obs.grenade_kind == C4)
        if obs.own_charge is not None:
            # The row does not name the owner, but a bot knows where its own charge lies.
            gap = relative - obs.own_charge_position[:, :, None]
            seen &= ~(obs.own_charge[..., None] & (jnp.linalg.norm(gap, axis=-1) < 1.0))
        here = obs.position.astype(jnp.float32)
        if obs.own_charge is not None and obs.utility_kind is not None:
            busy = obs.own_charge & obs.alive
            if obs.utility_kind.shape[-1] > C4:
                busy |= (
                    (obs.utility_kind.argmax(axis=-1) == C4)
                    & obs.utility_kind.any(axis=-1)
                    & (obs.explosives_held[..., C4] > 0)
                )
            seen &= ~busy[..., None]
        time = jnp.broadcast_to(obs.time[:, None], obs.alive.shape).astype(jnp.float32)
        last = Flight(state["seen"], state["to"], state["until"])
        tables = t["charge"]
        # Each bot's own chance to stay (`TeamSkills.charge_stays`): one draw for each decision.
        key, draw = jax.random.split(jax.random.wrap_key_data(state["key"]))
        stays = jax.random.uniform(draw, obs.alive.shape) < state["stays"]
        out = charge_flight_rounds(
            tables.ids, tables.centers, t["flee_within"], last, seen, relative, here, obs.alive, time, stays
        )
        key = jax.random.key_data(key)
        return out.to, {**state, "seen": out.seen, "to": out.to, "until": out.until, "key": key}

    def _throw(  # noqa: PLR0917 - what the standing move holds
        self, t: dict[str, Any], state: dict[str, Any], obs: Any, flees: Any, kind: Any, area: Any, orders: Any
    ) -> tuple[Any, Any, Any, dict[str, Any]]:
        """The one-shot throw of each learner whose utility order has not been thrown yet. Outside an attack on a cache
        a charge is thrown only where a charge at the bot's feet would kill in the middle of the ordered area (near
        enough, and no wall between the two by the map's table of blasts): until then the bot walks there."""
        age, has = obs.utility_age, obs.utility_kind.any(axis=-1)
        thrown = state["thrown"] & (age >= state["age"]) & has
        fire = has & ~thrown & ~flees
        here = obs.position
        there = obs.position + obs.utility_center
        charge = jnp.zeros_like(fire)
        if self.charges and not self.attacks and obs.utility_kind.shape[-1] > C4:
            charge = fire & (obs.utility_kind.argmax(axis=-1) == C4) & (obs.explosives_held[..., C4] > 0)
            tables = t["charge"]
            reached = tables.reached[nearest_row(tables, here), nearest_row(tables, there)]
            aims = reached & (jnp.linalg.norm(obs.utility_center, axis=-1) < t["kills"] - CHARGE_AIM_MARGIN)
            walks = charge & ~aims
            kind = jnp.where(walks, MOVE_TO, kind).astype(jnp.int32)
            area = jnp.where(walks, self._area_at(t, there), area).astype(jnp.int32)
            fire &= ~walks
            charge &= ~walks
        state = {**state, "thrown": thrown | fire, "age": jnp.where(has, age, jnp.inf).astype(jnp.float32)}
        # A charge is thrown short: at the area that the learner stands in.
        where = self._area_at(t, jnp.where(charge[..., None], here, there))
        orders = orders._replace(
            throw_kind=jnp.where(fire, obs.utility_kind.argmax(axis=-1), -1).astype(jnp.int32),
            throw_area=jnp.where(fire, where, -1).astype(jnp.int32),
            throw_only=fire,
        )
        return kind, area, orders, state

    @staticmethod
    def _use(  # noqa: PLR0917 - what the standing move holds
        t: dict[str, Any], state: dict[str, Any], obs: Any, kind: Any, area: Any, orders: Any
    ) -> tuple[Any, Any, Any, dict[str, Any]]:
        """With its charge lying a bot gets out of the blast and sets the charge off
        (`mapgen.sim.chargeuse.leave_and_trigger`)."""
        laid = obs.own_charge & obs.alive
        here = obs.position.astype(jnp.float32)
        time = jnp.broadcast_to(obs.time[:, None], laid.shape).astype(jnp.float32)
        charges = here + obs.own_charge_position.astype(jnp.float32)
        out = leave_and_trigger_rounds(t["charge"], laid, obs.alive, here, charges, time, state["asked"])
        kind = jnp.where(out.flee >= 0, MOVE_TO, kind).astype(jnp.int32)
        area = jnp.where(out.flee >= 0, out.flee, area).astype(jnp.int32)
        throw_only = False if orders.throw_only is None else orders.throw_only
        orders = orders._replace(detonate=out.detonate, throw_only=jnp.where(laid, True, throw_only))
        return kind, area, orders, {**state, "asked": out.asked}

    @staticmethod
    def _attack(  # noqa: PLR0917 - what the standing move holds
        t: dict[str, Any], state: dict[str, Any], obs: Any, kind: Any, area: Any, orders: Any
    ) -> tuple[Any, Any, Any, dict[str, Any]]:
        """The scripted attack on the weapon cache, the one of level 2 (`mapgen.sim.cacheattack`): a bot that can throw
        at the cache from its area stops and throws, and with no explosive left in the team all go back to their
        spawn zone for new kits. Every bot knows what the others of its team have left: they start with the same kits
        and see each other throw."""
        alive, own, cache, time = obs.alive, obs.area, t["cache"], obs.time[:, None]
        carried = obs.explosives_held > 0
        held = jnp.zeros((*alive.shape, len(REPORTED_KINDS)), bool).at[..., : carried.shape[-1]].set(carried)
        row = jnp.minimum(jnp.searchsorted(t["ids"], own), t["ids"].shape[0] - 1)
        stands = obs.cache_stands[:, None]
        laid = jnp.zeros_like(alive) if obs.own_charge is None else obs.own_charge
        near = stands_near(obs.position, t["at"])
        plan = cache_plan(held, t["reach"][row], alive & stands, state["free_at"] > time, laid=laid, near=near)
        throws = plan.throws & stands
        stops = plan.stops & ~goes_on(held, own, cache)
        plants = held[..., C4] & (own == cache) & alive & stands
        free = jnp.where(throws, time + THROW_WAIT, state["free_at"]).astype(jnp.float32)
        # Its charge lies where it cannot take the cache: the motor takes it there, and it throws again.
        useless = jnp.zeros_like(alive)
        if obs.own_charge is not None:
            lies = obs.position + obs.own_charge_position
            useless = laid & alive & stands & (jnp.linalg.norm(lies - t["middle"], axis=-1) > t["cache_kills"])
        goes = jnp.where(plan.leaves & ~useless, t["shelter"], jnp.where(plan.goes_back, t["home"], area))
        area = jnp.where(stands, jnp.where(stops | useless, own, goes), area).astype(jnp.int32)
        off = plan.backs_off & ~stops & stands  # too near to throw: it walks to the middle of its area
        area = jnp.where(off, own, area).astype(jnp.int32)
        kind = jnp.where((stops | off | plan.goes_back | plan.leaves) & stands, MOVE_TO, kind).astype(jnp.int32)
        once = jnp.zeros_like(alive) if orders.throw_only is None else orders.throw_only
        orders = orders._replace(
            throw_kind=jnp.where(throws, plan.kind, orders.throw_kind),
            throw_area=jnp.where(
                throws, jnp.where(jnp.isin(plan.kind, jnp.asarray(THROWN_KINDS)), t["aim"], cache), orders.throw_area
            ),
            detonate=orders.detonate if obs.own_charge is None else laid & ~useless,
            # Only an active order takes a charge back.
            active=jnp.where(useless, True, orders.active),
            take_back=orders.take_back if obs.own_charge is None else useless,
            plant=orders.plant if obs.own_charge is None else plants,
            throw_only=throws | laid | plants | once,
        )
        return kind, area, orders, {**state, "free_at": free}


def _charge_inputs(env: Level1Env) -> dict[str, Any]:
    """What the charge rules of the scripted policy read of the map and the theater."""
    damage, radius = env.charge_blast
    out = {
        "charge": charge_tables(env.sim_map, env.explosive_tables, radius),
        "flee_within": np.float32(radius * FLEE_WITHIN),
        "kills": np.float32(radius * (1.0 - FULL_HEALTH / damage) if damage > FULL_HEALTH else 0.0),
    }
    stage = next(iter(env.sim_map.stages), None)
    if stage is not None and stage.objective is not None:
        # Farther from the middle of the cache than this, a charge does not take a whole cache (no cover counted).
        middle = np.asarray(stage.objective.position, np.float32) + np.asarray([0.0, 0.0, CACHE_MIDDLE], np.float32)
        out["middle"] = middle
        out["cache_kills"] = np.float32(radius * (1.0 - CACHE_HEALTH / damage) if damage > 0 else 0.0)
    return out


def _attack_tables(env: Level1Env) -> dict[str, Any]:
    tables, stage = env.explosive_tables, env.sim_map.stages[0]
    if tables is None or stage.objective is None:
        raise Level1EnvError("an attack on a cache needs a stage with a cache and the explosive tables of the map")
    return {
        "cache": np.int32(stage.objective.nav_areas[0]),
        "aim": np.int32(cache_aim(env.sim_map, tables)[0]),
        "at": np.asarray(stage.objective.position, np.float32),
        "home": np.int32(resupply_areas(env.sim_map)[0, 0]),
        "shelter": np.int32(shelter_areas(env.sim_map)[0]),
        "reach": np.asarray(cache_reach(env.sim_map, tables, env.explosives.enabled())[0]),
    }


class ScriptedLevel1Policy(CompiledPolicy):
    """Every learner moves to `target` (default: `middle_area`); the scripted skills do the rest."""

    def __init__(self, env: Level1Env, target: int | None = None, *, attacks_cache: bool = False) -> None:
        self._decide = _DecideScript(env.config.urgency, env.config.heads, attacks_cache, env.explosives.c4)
        self._rounds = env.config.rounds
        areas = sorted(env.sim_map.areas, key=lambda a: a.id)
        self._ids = np.asarray([a.id for a in areas], np.int64)
        self._centers = np.asarray([a.center for a in areas], np.float64)
        self.target = middle_area(env) if target is None else target
        self._seed, self._stays = env.seed, env.config.team_skills.charge_stays
        if self.target not in self._ids:
            raise Level1EnvError(f"area {self.target} is not in the region")
        skills = [_SKILL_OF_GOAL.get(g, MOVE_TO) for g in range(len(GOAL_NAMES))]
        self._inputs: dict[str, Any] = {
            "target": np.int32(self.target),
            "ids": self._ids.astype(np.int32),
            "centers": self._centers.astype(np.float32),
            "goal_of": np.asarray([GOAL_NAMES.index(name) for name in GOALS], np.int32),
            "skill_of": np.asarray(skills, np.int32),
            "outside": np.asarray([self._outside(int(x)) for x in self._ids], np.int32),
            **(_attack_tables(env) if attacks_cache else {}),
            **(_charge_inputs(env) if env.explosives.c4 else {}),
        }

    def compiled(self, bots: int) -> tuple[_DecideScript, dict[str, Any], dict[str, Any]]:
        shape = (self._rounds, bots)
        state = {
            "thrown": jnp.zeros(shape, bool),
            "age": jnp.full(shape, jnp.inf, jnp.float32),
            "free_at": jnp.zeros(shape, jnp.float32),
            # Since when it has asked for the trigger of the charge that still lies (NaN: it has not).
            "asked": jnp.full(shape, jnp.nan, jnp.float32),
            # The run from a charge (`chargeuse.Flight`).
            "seen": jnp.full((*shape, ROWS, 3), jnp.nan, jnp.float32),
            "to": jnp.full(shape, -1, jnp.int32),
            "until": jnp.zeros(shape, jnp.float32),
        }
        draws = np.random.default_rng(np.random.SeedSequence([self._seed, CHARGE_STAYS_STREAM]))
        state["stays"] = jnp.asarray(draws.uniform(0.0, 2.0 * self._stays, shape), jnp.float32)
        state["key"] = jax.random.key_data(jax.random.key(int(draws.integers(2**31))))
        return self._decide, self._inputs, state

    def _outside(self, x: int) -> int:
        """The area nearest X by centre that is not X (X itself on a one-area map)."""
        centre = self._centers[self._ids == x][0]
        gap = np.linalg.norm(self._centers - centre, axis=1)
        gap[self._ids == x] = np.inf
        return int(self._ids[int(np.argmin(gap))]) if np.isfinite(gap).any() else x


__all__ = [
    "CompiledPolicy",
    "Either",
    "IdleLevel1Policy",
    "Level1Policy",
    "ScriptedLevel1Policy",
    "Seat",
    "middle_area",
]
