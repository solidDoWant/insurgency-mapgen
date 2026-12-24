"""What level 2 keeps of the rounds from tick to tick, on the device (`mapgen.sim.jaxbatch.MemoryHook`).

The state is one flat dict of arrays with the rounds first, and every entry is there from the start with its final size
and type. The score entries count since the start of the rounds and are never set back: what a step brought is the
difference of two readings.

* ``score.taken`` and ``score.lost``: the lives that the defenders and the attackers lost, from any cause. An agent that
  a respawn put back on its feet in the tick of its death counts as dead.
* ``score.objectives``, ``score.kept`` and ``score.won``: the objectives taken, those held through their counterattack
  and the rounds won.
* ``score.member_kills``, ``score.member_lost`` and ``score.member_took``: for each agent the enemy lives that its
  gunfire took, its own lives lost, and the objectives in whose zone it stood when they fell.
* ``score.stage_tick``: the tick at which the stage of the round began.

``last.*`` holds what the score compares a tick with: the core state ahead of it.
The orders on their way are in ``queue.TEAM.*`` (`mapgen.sim.level2orders`): `before` puts those that are due in force.
What the bots report is in ``side.TEAM.*``, ``report.TEAM.*`` and ``kit.*`` (`mapgen.sim.level2reports`)."""

from __future__ import annotations

import functools
import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4
from mapgen.sim.jaxbatch import JaxCheckpointRules, JaxEngagement, device_tree, next_power_of_two
from mapgen.sim.jaxexplosives import CACHE_MIDDLE, JaxExplosives
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.level2orders import (
    Orderers,
    Orders,
    OrderTables,
    empty_queue,
    fallen_due,
    given,
    jitters,
    known_kit,
    order_fields,
    queued,
)
from mapgen.sim.level2reports import (
    Delivered,
    KitClasses,
    Reporters,
    deadline_ticks,
    delivered,
    empty_reports,
    loss_draws,
    recorded,
    ticks_back,
)
from mapgen.sim.mapshare import filled_up, room

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State

# The rules' `outcome` when the defenders took an objective back.
RETAKEN: Final = 2
# The core entries that the score compares a tick with.
LAST: Final = ("alive", "area_index", "counterattack", "respawns", "stage", "stages_done")
# What the score counts, for each round and for each agent.
ROUND_SCORES: Final = ("taken", "lost", "objectives", "kept", "won")
MEMBER_SCORES: Final = ("member_kills", "member_lost", "member_took")
# What the host reads of the score.
SCORE_READ: Final = tuple(f"score.{name}" for name in (*ROUND_SCORES, *MEMBER_SCORES, "stage_tick"))


def scored(own: State, core: State, *, attackers: Any, zones: Any, objectives: Any, retaken: Any, tick: Any) -> State:
    """The entries of `own` that the score changes in one tick of one round, with `core` as the tick left it.
    `attackers` marks the agents (A) of the attacking team, `zones` (S x N) the areas of each stage's objective,
    `objectives` is how many the map has, and `retaken` whether the defenders have retaken one."""
    alive, stage, done = own["last.alive"], own["last.stage"], own["last.stages_done"]
    died = alive & (~core["alive"] | (core["respawns"] > own["last.respawns"]))
    now = core["stages_done"]
    fell = jnp.maximum(now - done, 0)
    in_zone = zones[stage, own["last.area_index"]] & alive & attackers
    found = {
        "taken": (died & ~attackers).sum(),
        "lost": (died & attackers).sum(),
        "objectives": fell,
        "kept": own["last.counterattack"] & ~core["counterattack"] & ~retaken,
        "won": (now >= objectives) & (done < objectives) & (objectives > 0),
        "member_lost": died,
        "member_took": in_zone * fell,
    }
    score = {f"score.{name}": (own[f"score.{name}"] + value).astype(jnp.int32) for name, value in found.items()}
    began = jnp.where(core["stage"] != stage, tick, own["score.stage_tick"])
    return {**score, "score.stage_tick": began.astype(jnp.int32)}


@dataclass(frozen=True)
class Commanded:
    """What `Level2Memory` has to know of the environment: the commanded teams, the attackers first, and how their bots
    report."""

    teams: tuple[int, ...]
    seed: int
    report_delay: float
    longest_delay: float  # the longest delay of any environment that plays beside this one
    report_drop: float
    history: float  # seconds after which a commander forgets where an enemy was seen
    utility_deadline: float
    charge_deadline: float
    throws: bool  # whether the stage has a kind of explosive
    sounds: bool
    kits: KitClasses
    armour: np.ndarray[Any, Any] | None  # R x A: the armour class of each agent without drawn kits
    latency: float
    longest_latency: float  # as `longest_delay`
    sync_jitter: float
    kinds: tuple[bool, ...]  # for each kind of explosive whether the stage has it; empty without any
    tables: OrderTables
    held: (
        Mapping[str, np.ndarray[Any, Any]] | None
    )  # the orders at the start; None: a policy of the first hook has them


class KitHooks(NamedTuple):
    """Where the states are that a choice of kits reads and writes, as indices of the hooks: the memory, the hook that
    holds the standing orders, the kits, the rules and the explosives."""

    memory: int
    holder: int
    kits: int
    rules: int
    explosives: int


class Level2Memory:
    """The hook that keeps level 2's state."""

    def __init__(self, commanded: Commanded) -> None:
        self.commanded = commanded
        # The commanders that decide inside the tick (`mapgen.sim.level2commanders`); None: the host gives orders.
        self.leading: Any = None
        self.leading_inputs: dict[str, Any] = {}
        self.put_kits(commanded.kits)
        self.put_tables(commanded.tables)

    def trace_key(self) -> Hashable:
        return self._engage, self._rules, self._who, self._orderers, self.leading

    def setup(self, batch: JaxBatch) -> State:
        hooks = list(batch.hooks)
        self._engage = next(i for i, h in enumerate(hooks) if isinstance(h, JaxEngagement))
        self._rules, rules = next((i, h) for i, h in enumerate(hooks) if isinstance(h, JaxCheckpointRules))
        self._attackers = jnp.asarray(np.asarray(batch.team) == batch.sim_map.attacking_team)
        self._zones = jnp.asarray(rules.zones())
        self._objectives = jnp.asarray(sum(st.objective is not None for st in batch.sim_map.stages), jnp.int32)
        rounds, agents = batch.alive.shape
        told = self.commanded
        explosives = next((i for i, h in enumerate(hooks) if isinstance(h, JaxExplosives)), None)
        in_time, late = deadline_ticks(told.utility_deadline)
        charge_in_time, charge_late = deadline_ticks(told.charge_deadline)
        self._who = Reporters(
            teams=tuple((t, tuple(np.flatnonzero(batch.team == t).tolist())) for t in told.teams),
            agents=tuple(np.asarray(batch.team).tolist()),
            # The slot of the oldest tick that a report tells of, and at least those of the last second (`event_ticks`).
            slots=max(ticks_back(max(told.longest_delay, told.report_delay)), 10) + 1,
            explosives=explosives if told.throws else None,
            engagement=self._engage,
            sounds=told.sounds,
            utility_in_time=in_time,
            utility_late=late,
            charge_in_time=charge_in_time,
            charge_late=charge_late,
        )
        ids = np.asarray(batch.geometry.ids)
        # Beside a larger map this one has room for areas that it lacks, where no bot ever is.
        self._ids = jnp.asarray(filled_up(room(batch.hull_field, "areas", len(ids)), ids, -1, (0,)), jnp.int32)
        draws = loss_draws(
            self._who,
            rounds,
            batch.limit_ticks,
            seed=told.seed,
            delay=told.report_delay,
            drop=told.report_drop,
            memory=told.history,
        )
        reports = empty_reports(self._who, rounds, told.armour) | draws
        # `before` fills these ahead of the first tick.
        state: State = {f"last.{name}": np.zeros_like(np.asarray(batch.state[name])) for name in LAST}
        state |= {f"score.{name}": np.zeros(rounds, np.int32) for name in (*ROUND_SCORES, "stage_tick")}
        state |= {f"score.{name}": np.zeros((rounds, agents), np.int32) for name in MEMBER_SCORES}
        self._orderers = Orderers(self._who.teams, 0 if told.held is None else None, told.kinds)
        # The commander decides once a second at most, and an order can fall due in the tick of a decision.
        slots = math.ceil(max(told.latency, told.longest_latency)) + 2
        orders = empty_queue(self._orderers, rounds, slots) | dict(told.held or {})
        for team in told.teams:
            orders[f"side.{team}.latency"] = np.full(rounds, ticks_back(told.latency), np.int32)
        decisions = next_power_of_two(round(batch.limit_ticks * TICK) + 2)
        orders |= jitters(self._orderers, rounds, decisions, seed=told.seed, spread=told.sync_jitter)
        return state | reports | orders

    def lead(self, batch: JaxBatch, leading: Any, inputs: dict[str, Any]) -> None:
        """Take the commanders that decide inside the ticks from now on, or none."""
        self.leading, self.leading_inputs = leading, inputs
        batch.forget_loops()

    @property
    def choosing(self) -> bool:
        """Whether sides choose kits inside the ticks."""
        return self.leading is not None and bool(self.leading.kits)

    def kit_hooks(self, batch: JaxBatch) -> Any:
        """Where the states of a choice of kits are (`mapgen.sim.level2commanders.KitHooks`)."""
        hooks = list(batch.hooks)

        def find(kind: type) -> int:
            return next((i for i, h in enumerate(hooks) if isinstance(h, kind)), -1)

        return KitHooks(hooks.index(self), self.holder(batch), find(JaxKits), self._rules, find(JaxExplosives))

    def kit_due(self, batch: JaxBatch, core: State, owns: list[State], tick: Any) -> tuple[Any, Any, list[State]]:
        """`Leading.kit_due` with the states of all rounds, ahead of tick `tick`."""
        return self.leading.kit_due(self.leading_inputs, self.kit_hooks(batch), core, owns, tick)

    def kit_choose(
        self, batch: JaxBatch, core: State, owns: list[State], asks: Any, tick: Any
    ) -> tuple[State, list[State]]:
        return self.leading.kit_choose(self.leading_inputs, self.kit_hooks(batch), core, owns, asks, tick)

    def holder(self, batch: JaxBatch) -> int:
        """The index of the hook whose state holds the bots' orders."""
        held_by = self._orderers.held_by
        return batch.hooks.index(self) if held_by is None else held_by

    def put_tables(self, tables: OrderTables) -> None:
        """Take what the map tells of the areas that an order can name."""
        self.tables = OrderTables(*(jnp.asarray(value) for value in tables))

    def put_kits(self, kits: KitClasses) -> None:
        """Take the classes of a kit table with new kits."""
        self._kits = jax.tree.map(jnp.asarray, kits)

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        return core, own

    def before(self, batch: JaxBatch, core: State, owns: list[State], *, tick: Any) -> tuple[State, list[State]]:
        at = batch.hooks.index(self)
        mine = {**owns[at], **{f"last.{name}": core[name] for name in LAST}}
        owns = [*owns[:at], mine, *owns[at + 1 :]]
        if self.leading is not None:
            holder = at if self._orderers.held_by is None else self._orderers.held_by
            owns = self.leading.before(self.leading_inputs, holder, at, owns, core, tick)
        for side in range(len(self._orderers.teams)):
            changes = due_given(self._orderers, self.tables, side, at, owns, core, tick - 1)
            owns = [{**own, **changes.get(i, {})} for i, own in enumerate(owns)]
        thrower = self._who.explosives
        if thrower is not None and "charge_order" in owns[thrower]:
            # The explosives judge a charge's blast by the order that its owner has at that moment.
            wanted = owns[thrower]["charge_order"]
            for team, players in self._who.teams:
                kind, area = (owns[at][f"side.{team}.utility_{name}"] for name in ("kind", "area"))
                wanted = wanted.at[np.asarray(players)].set(jnp.where(kind - 1 == C4, area, -1))
            owns = [{**own, "charge_order": wanted} if i == thrower else own for i, own in enumerate(owns)]
        return core, owns

    def give(self, batch: JaxBatch, side: int, orders: Orders | None = None, decision: int = 0) -> None:
        """Put orders for the `side`-th commanded side in force now: `orders` (R x P), or without them those on their
        way that are due."""
        at, first = batch.hooks.index(self), self._orderers.held_by
        owns = {i: device_tree(batch.hook_state[i]) for i in {at, at if first is None else first}}
        core = {name: value for name, value in device_tree(batch.state).items() if name in ("stage", "area_index")}
        changes = _given_jit(self._orderers, side, at, self.tables, owns, core, batch.tick, orders, decision)
        for i, new in changes.items():
            batch.hook_state[i].update(new)

    def send(self, batch: JaxBatch, team: int, orders: Orders, decision: int) -> None:
        """The orders (R x P) of the `decision`-th decision, made now, go to the bots of `team`."""
        own = batch.hook_state[batch.hooks.index(self)]
        prefixes = (f"queue.{team}.", f"side.{team}.latency")
        mine = {name: value for name, value in device_tree(own).items() if name.startswith(prefixes)}
        own.update(_queued_jit(mine, team, orders, batch.tick, decision))

    def after(self, batch: JaxBatch, core: State, owns: list[State], *, seen: State, tick: Any) -> list[State]:
        at = batch.hooks.index(self)
        score = scored(
            owns[at],
            core,
            attackers=self._attackers,
            zones=self._zones,
            objectives=self._objectives,
            retaken=owns[self._rules]["outcome"] == RETAKEN,
            tick=tick,
        )
        cache = self._cache_hit(batch, core, owns, tick)
        reports = recorded(self._who, self._ids, self._kits, owns[at], core, owns, seen["sight"], tick, cache)
        mine = {**owns[at], **score, "score.member_kills": owns[self._engage]["kills"], **reports}
        return [*owns[:at], mine, *owns[at + 1 :]]

    def _cache_hit(self, batch: JaxBatch, core: State, owns: list[State], tick: Any) -> tuple[Any, Any] | None:
        """What `recorded` reads of the objective's cache after a tick of one round; None where no cache can lose
        health."""
        if "cache_lost" not in core:
            return None
        at = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxExplosives))
        explosives: Any = batch.hooks[at]
        stage = core["stage"]
        middle = explosives._cache_at[stage] + jnp.asarray([0.0, 0.0, CACHE_MIDDLE])
        sees = batch.point_sight(core, middle[None], explosives._cache_area[stage][None], tick)[:, 0]
        did = (jnp.arange(sees.shape[0]) == owns[at]["cache_by"][stage]) & core["alive"]
        return core["cache_lost"][stage], sees | did

    def record_now(self, batch: JaxBatch) -> None:
        """Take the reports of the tick at which `batch` stands: at the start no tick has been played yet."""
        at = batch.hooks.index(self)
        sight = np.zeros((*batch.alive.shape, batch.alive.shape[1]), bool) if batch.sight is None else batch.sight
        read = {i for i in (0, self._who.explosives, self._engage) if i is not None}
        owns = {i: device_tree(batch.hook_state[i]) for i in sorted(read)}
        own = device_tree(batch.hook_state[at])
        core = {name: value for name, value in device_tree(batch.state).items() if name in _RECORDED}
        new = _recorded_jit(self._who, self._ids, self._kits, own, core, owns, jnp.asarray(sight), batch.tick)
        batch.hook_state[at].update(new)

    def delivered(self, batch: JaxBatch, team: int, decision: int) -> Delivered:
        """What the commander of `team` gets of its bots at its `decision`-th decision, for every round."""
        own = batch.hook_state[batch.hooks.index(self)]
        prefixes = tuple(f"{name}.{team}." for name in ("report", "side", "draw2"))
        mine = {name: value for name, value in device_tree(own).items() if name.startswith(prefixes)}
        found, new = _delivered_jit(mine, team, batch.tick, decision)
        own.update(new)
        return found


def due_given(  # noqa: PLR0917 - the arguments of `given`
    who: Orderers, tables: OrderTables, side: int, at: int, owns: Any, core: Mapping[str, Any], now: Any
) -> dict[int, State]:
    """What changes in the states of the hooks, by their index, when the orders of the `side`-th commanded side that are
    due after tick `now` of one round come into force. The memory is the hook `at`."""
    ready, orders, decision, queue = fallen_due(owns[at], who.teams[side][0], now)
    changes = _in_force(who, tables, side, at, owns, core, orders, decision, now)
    before = {i: {name: owns[i][name] for name in new} for i, new in changes.items()}
    changes = jax.tree.map(lambda new, old: jnp.where(ready, new, old), changes, before)
    return {**changes, at: {**changes[at], **queue}}


def _in_force(  # noqa: PLR0917 - the arguments of `given`
    who: Orderers,
    tables: OrderTables,
    side: int,
    at: int,
    owns: Any,
    core: Mapping[str, Any],
    orders: Orders,
    decision: Any,
    now: Any,
) -> dict[int, State]:
    own, team = owns[at], who.teams[side][0]
    holder = at if who.held_by is None else who.held_by
    names = [f"state.{team}.{k}" for k in range(len(order_fields(orders)) + 2)]
    draws = own[f"draw2.{team}.jitter"]
    held = [owns[holder][name] for name in names]
    jitter = draws[decision % draws.shape[0]]
    mine, leaves = given(who, tables, side, own, held, core, orders, jitter, known_kit(own, team, now), now)
    changes = {at: mine}
    changes[holder] = {**changes.get(holder, {}), **dict(zip(names, leaves, strict=True))}
    return changes


@functools.partial(jax.jit, static_argnums=(0, 1, 2))
def _given_jit(  # noqa: PLR0917 - the arguments of `given`
    who: Orderers,
    side: int,
    at: int,
    tables: OrderTables,
    owns: Any,
    core: State,
    now: Any,
    orders: Orders | None,
    decision: Any,
) -> dict[int, State]:
    def one(owns: Any, core: State, orders: Orders | None) -> dict[int, State]:
        if orders is None:
            return due_given(who, tables, side, at, owns, core, now)
        return _in_force(who, tables, side, at, owns, core, orders, decision, now)

    new: dict[int, State] = jax.vmap(one)(owns, core, orders)
    return new


@functools.partial(jax.jit, static_argnums=1)
def _queued_jit(own: State, team: int, orders: Orders, now: Any, decision: Any) -> State:
    new: State = jax.vmap(queued, in_axes=(0, None, 0, None, None))(own, team, orders, now, decision)
    return new


# What `recorded` reads of the core state.
_RECORDED: Final = frozenset(
    (
        "alive",
        "area_index",
        "kit_armour_class",
        "kit_row",
        "night_vision_gear",
        "positions",
        "respawns",
        "resupplied",
    )
)


@functools.partial(jax.jit, static_argnums=0)
def _recorded_jit(  # noqa: PLR0917 - the arguments of `recorded`
    who: Reporters, ids: Any, kits: KitClasses, own: State, core: State, owns: Any, sight: Any, tick: Any
) -> State:
    each = jax.vmap(functools.partial(recorded, who, ids, kits), in_axes=(0, 0, 0, 0, None))
    new: State = each(own, core, owns, sight, tick)
    return new


@functools.partial(jax.jit, static_argnums=1)
def _delivered_jit(own: State, team: int, tick: Any, decision: Any) -> tuple[Delivered, State]:
    each = jax.vmap(delivered, in_axes=(0, None, None, None))
    found: tuple[Delivered, State] = each(own, team, tick, decision)
    return found


def score_reward(score: Mapping[str, Any], weights: Any) -> Any:
    """The attackers' reward for the outcomes counted in `score` (`RewardWeights`)."""
    lives = score["score.taken"] - score["score.lost"]
    return (
        weights.objective * score["score.objectives"]
        + weights.kept * score["score.kept"]
        + weights.win * score["score.won"]
        + weights.life * lives
    )


__all__ = [
    "LAST",
    "MEMBER_SCORES",
    "RETAKEN",
    "ROUND_SCORES",
    "SCORE_READ",
    "Commanded",
    "Level2Memory",
    "score_reward",
    "scored",
]
