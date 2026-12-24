"""The commanders of level 2 inside the tick (`mapgen.sim.level2memory`), and a whole play in one call.

A compiled commander has ``compiled() -> (decide, inputs)``. ``decide(inputs, obs, rounds)`` gives the orders of the
observation `obs`, whose first axis counts the rounds named by `rounds`. `decide` is hashable and part of the program,
`inputs` are device arrays. At the start of each second of play each commander whose re-plan is due gets its
observation, and its orders go into the queue (`mapgen.sim.level2orders`).

`decide(inputs, obs, rounds, call)` gives the orders and what it keeps of the decision (a dict of arrays with the rounds
of `obs` first, empty for most commanders); `call` counts the decisions that this commander has kept before. `Either`
holds several commanders and picks one by a number, so that who leads a side is no part of the program.

``commander.*`` of the memory's state holds what this needs, ``commander.log.*`` (rounds, then seconds of play) the
score and the groups of the standing orders at the end of each second and which decisions were kept, and
``commander.row.*`` what was kept. Nothing of a play goes to the host before `Whole.read_back`.

A side that chooses kits (`KitSide`) is asked before the first tick of each second of play, ahead of the rounds of the
tick and for all of them at once, since one call of its policy sees every round: `kit_asks` says which bots want a kit
and `kit_apply` puts the choices into the bots' state. `mapgen.sim.level2env.Level2Env.step` does the same between
two ticks."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as entry
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.errors import FlaxError

from mapgen.sim import kit_device, level1loop, level2held, level2kits, level2lower, supply
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import DeviceState, FramesTogether, device_tree
from mapgen.sim.jaxkits import CHOSEN, ENTRIES, where
from mapgen.sim.level2env import (
    COMMANDER_STEP,
    CommanderChannels,
    CommanderKnowledge,
    CommanderMap,
    CommanderOwn,
    Level2EnvError,
    observe,
)
from mapgen.sim.level2memory import MEMBER_SCORES, ROUND_SCORES, KitHooks
from mapgen.sim.level2orders import GOAL_LEAVE, no_orders, order_fields, queued
from mapgen.sim.level2reports import delivered, ticks_back
from mapgen.sim.policy import DECISION_STEP

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import State
    from mapgen.sim.level1env import Level1Env
    from mapgen.sim.level2env import Level2Env, Side

_SCORES: Final = (*ROUND_SCORES, *MEMBER_SCORES)
_LOOK: Final = "commander.log.look."
# The ticks of a second of play, as `Level2Env.step` plays them.
SECOND_TICKS: Final = max(1, round(COMMANDER_STEP / max(TICK, DECISION_STEP)))


@dataclass(frozen=True)
class Led:
    """A commanded side: its team, its bots, whether it defends, and how its commander decides (None: it keeps its
    standing orders)."""

    team: int
    players: tuple[int, ...]
    defends: bool
    decide: Callable[..., Any] | None
    # Whether there is room for what `decide` keeps of each decision. The input ``records`` says whether it is stored.
    room: bool = False


def _when(wanted: Any, fn: Callable[[Any], Any], value: Any) -> Any:
    """`fn(value)` where `wanted`, else `value`. A loop of at most one pass: inside `vmap` its body runs only when some
    round wants it, where a branch would run for every round at every tick."""
    return jax.lax.while_loop(lambda c: c[0], lambda c: (jnp.zeros_like(c[0]), fn(c[1])), (wanted, value))[1]


def _cast(orders: Any) -> Any:
    """The orders in the types of no orders, so that every commander gives the same."""
    types = no_orders(1)
    return type(orders)(**{n: getattr(orders, n).astype(getattr(types, n).dtype) for n in order_fields(types)})


@dataclass(frozen=True)
class _DecideEither:
    """`Either` as the part of a program, over (which of them leads, the inputs of each)."""

    decides: tuple[Callable[..., Any], ...]

    def __call__(self, inputs: tuple[Any, ...], obs: Any, rounds: Any, call: Any) -> tuple[Any, dict[str, Any]]:
        which, arrays = inputs
        shapes: dict[str, Any] = {}
        for decide, own in zip(self.decides, arrays, strict=True):
            shapes |= jax.eval_shape(decide, own, obs, rounds, call)[1]

        def branch(at: int) -> Callable[[], tuple[Any, dict[str, Any]]]:
            def led() -> tuple[Any, dict[str, Any]]:
                orders, row = self.decides[at](arrays[at], obs, rounds, call)
                # What the others keep and this one does not is zero.
                return _cast(orders), {
                    n: row[n] if n in row else jnp.zeros(s.shape, s.dtype) for n, s in shapes.items()
                }

            return led

        return jax.lax.switch(which, [branch(at) for at in range(len(self.decides))])


@dataclass(frozen=True, eq=False)
class Either:
    """Several compiled commanders of a side, of which `which` leads: one program, whoever it is."""

    commanders: tuple[Any, ...]
    which: int

    def __call__(self, obs: Any) -> Any:
        return self.commanders[self.which](obs)

    def compiled(self) -> tuple[_DecideEither, tuple[Any, ...]]:
        parts = [commander.compiled() for commander in self.commanders]
        arrays = tuple(own for _, own in parts)
        return _DecideEither(tuple(decide for decide, _ in parts)), (jnp.asarray(self.which, jnp.int32), arrays)


class Look(NamedTuple):
    """What a reader of the play wants to know of the end of each second. `rule(inputs, own, core, began)` gives arrays
    of one round, from the memory's state and the core state at the end of the second that began after tick `began`. It
    is hashable and a part of the program, `inputs` are arrays."""

    rule: Callable[..., dict[str, Any]]
    inputs: Any


@dataclass(frozen=True)
class _DecideByFunction:
    policy: Callable[[Any], Any]

    def __call__(self, inputs: Any, obs: Any, rounds: Any, call: Any) -> tuple[Any, dict[str, Any]]:
        return self.policy(obs), {}


def compiled_of(commander: Any) -> tuple[Callable[..., Any], Any]:
    """The compiled form of a commander. A plain function of the observation is its own: it must be one that JAX can
    trace, and a new function is a new program."""
    if hasattr(commander, "compiled"):
        decide, inputs = commander.compiled()
        return decide, inputs
    return _DecideByFunction(commander), ()


@dataclass(frozen=True)
class KitSide:
    """A side that chooses kits: its bots and the classes of the shop that are its team's. In a play in one call it
    also has the index of its `Led` in `Leading.sides`, its policy as a function of the loop, and the number of the
    counter of its policy's calls; two sides of one policy share it."""

    team: int
    players: tuple[int, ...]
    defends: bool
    classes: tuple[bool, ...]
    lead: int = -1
    decide: Callable[..., Any] | None = None
    counter: int = 0
    room: bool = False  # whether the play has room for training rows of the choices (`level2kits.room`)


class Asks(NamedTuple):
    """Of one side: who wants a new kit (R x P), and the free squad slots of each class for each round (R x C)."""

    ask: Any
    free: Any


# The fields of the order state that say where a bot goes (`Orders`).
_AREA: Final = order_fields(no_orders(1)).index("area")
_GOAL: Final = order_fields(no_orders(1)).index("goal_kind")


@functools.partial(jax.jit, static_argnames=("side", "hooks"))
def kit_asks(  # noqa: PLR0917
    side: KitSide, hooks: KitHooks, inputs: Mapping[str, Any], core: Any, owns: Any, on: Any
) -> tuple[Asks, State]:
    """Who of `side` wants a new kit at the start of a second of play: before the first spawn, after each death, and
    when the bot is sent to the place where its side resupplies. `core` and `owns` are those of all rounds and `on` (R)
    says which of them begin a second. Also gives what changes in the state of the kits' hook."""
    players = np.asarray(side.players)
    # A finished round is over for the choice too: a play in one call stops looking at it, so `Level2Env.step` does.
    on = on & ~core["round_over"]
    own, held = owns[hooks.kits], owns[hooks.holder]
    dead = ~core["alive"][:, players]
    stage = jnp.clip(core["stage"].astype(jnp.int32), 0, inputs["resupply"].shape[0] - 1)
    target = inputs["resupply"][stage, int(side.defends)][:, None]
    area, goal = (held[f"state.{side.team}.{k}"] for k in (_AREA, _GOAL))
    sent = (area == target) & (goal != GOAL_LEAVE) & (target >= 0) & ~dead
    chosen, was_dead, was_sent = (own[f"choice_{n}"][:, players] for n in ("class", "dead", "sent"))
    ask = (chosen < 0) | (dead & ~was_dead) | (sent & ~was_sent)
    ask &= on[:, None]
    # A bot that the round plays without never spawns, so it takes no squad slot.
    rules = owns[hooks.rules]
    if "present" in rules:
        ask &= rules["present"][:, players]
    new = {
        "choice_dead": own["choice_dead"].at[:, players].set(jnp.where(on[:, None], dead & (was_dead | ask), was_dead)),
        "choice_sent": own["choice_sent"].at[:, players].set(jnp.where(on[:, None], sent, was_sent)),
    }
    mine = np.asarray(side.classes)
    kept = jnp.where(ask, -1, chosen)
    taken = (kept[..., None] == jnp.arange(len(mine))).sum(1)
    free = jnp.maximum(jnp.where(mine, inputs["items"].seats, 0) - taken, 0).astype(jnp.int32)
    return Asks(ask, free), new


@functools.partial(jax.jit, static_argnames=("side", "hooks"))
def kit_apply(  # noqa: PLR0917
    side: KitSide,
    hooks: KitHooks,
    inputs: Mapping[str, Any],
    core: Any,
    owns: Any,
    ask: Any,
    klass: Any,
    choices: Any,
    first: Any,
) -> tuple[State, dict[int, State]]:
    """What the choices (R x P classes and R x P x `kit_items.MAX_CHOICES`) of the bots that `ask` change in the core
    state and in the hooks' states. Before the first tick of a play (`first`) the bots wear their first kit at once, so
    that nobody throws an item of the drawn one; its guns come with the resupply of the first tick."""
    players = np.asarray(side.players)
    budget = supply.budgets(inputs, core)[:, players]
    carts = jax.vmap(jax.vmap(functools.partial(kit_device.cart_of, inputs["items"])))(klass, budget, choices)
    worn = jax.vmap(jax.vmap(functools.partial(kit_device.kit_of, inputs["tables"])))(carts)

    def put(array: Any, mask: Any, value: Any) -> Any:
        return array.at[:, players].set(where(mask, value.astype(array.dtype), array[:, players]))

    at_once = ask & first
    new: State = {}
    for field, name in ENTRIES.items():
        value = getattr(worn, field)
        new[CHOSEN + name] = put(core[CHOSEN + name], ask, value)
        new[name] = put(core[name], at_once, value)
    new["kit_chosen"] = put(core["kit_chosen"], ask, ask)
    new["kit_next"] = put(core["kit_next"], ask, jnp.zeros_like(klass))
    kits = owns[hooks.kits]
    changes = {hooks.kits: {"choice_class": put(kits["choice_class"], ask, klass)}}
    if hooks.explosives >= 0:
        count = owns[hooks.explosives]["count"]
        items = worn.explosives[..., : count.shape[-1]]
        new["explosive_count"] = put(core["explosive_count"], at_once, items)
        changes[hooks.explosives] = {"count": put(count, at_once, items)}
    return new, changes


@dataclass(frozen=True)
class Leading:
    """The commanders of a play: a part of the program. `sides` in the order of the memory's commanded teams."""

    sides: tuple[Led, ...]
    every: int  # the ticks of a second of play
    kits: tuple[KitSide, ...] = ()  # the sides that choose kits, in the order of `sides`
    look: Callable[..., dict[str, Any]] | None = None  # `Look.rule`

    def before(  # noqa: PLR0917 - the pieces of one tick
        self, inputs: Mapping[str, Any], holder: int, at: int, owns: list[State], core: Mapping[str, Any], tick: Any
    ) -> list[State]:
        """The hook states of one round with what the commanders do ahead of tick `tick`."""
        own = owns[at]
        held = {side.team: owns[holder][f"state.{side.team}.0"] for side in self.sides}
        new = _when(
            tick - 1 == own["commander.next"],
            lambda mine: self._second(inputs, mine, held, core, tick - 1),
            own,
        )
        return [*owns[:at], new, *owns[at + 1 :]]

    def kit_due(
        self, inputs: Mapping[str, Any], hooks: KitHooks, core: Any, owns: list[State], tick: Any
    ) -> tuple[list[Asks], Any, list[State]]:
        """Ahead of tick `tick`, with the states of all rounds: who wants a kit (`kit_asks`), whether anybody does, and
        the hook states after that look."""
        due = tick - 1 == owns[hooks.memory]["commander.next"]
        asks, owns = [], list(owns)
        for j, side in enumerate(self.kits):
            asked, new = kit_asks(side, hooks, inputs["kit"], core, owns, due & inputs["choosing"][j])
            owns[hooks.kits] = {**owns[hooks.kits], **new}
            asks.append(asked)
        return asks, jnp.stack([a.ask.any() for a in asks]).any(), owns

    def kit_choose(  # noqa: PLR0917
        self,
        inputs: Mapping[str, Any],
        hooks: KitHooks,
        core: Any,
        owns: list[State],
        asks: Sequence[Asks],
        tick: Any,
    ) -> tuple[Any, list[State]]:
        """The states of all rounds after the policies chose for the bots of `asks` (`kit_due`). A side of which nobody
        asks changes nothing, and its policy's calls don't count."""
        now = tick - 1
        for j, (side, asked) in enumerate(zip(self.kits, asks, strict=True)):
            assert side.decide is not None
            mine = owns[hooks.memory]

            def look(own: State, core: Any, at: int = side.lead) -> tuple[Any, State]:
                return self.observed(inputs, at, own, core, now)

            obs, kept = jax.vmap(look)(mine, core)
            obs = jax.tree.map(lambda v: v[:, 0], obs)
            counter = f"commander.kit.calls{side.counter}"
            budget = supply.budgets(inputs["kit"], core)[:, np.asarray(side.players)]
            klass, choices, record = side.decide(
                inputs["choosers"][j], obs, budget, asked.ask, asked.free, mine[counter][0]
            )
            new, changes = kit_apply(side, hooks, inputs["kit"], core, owns, asked.ask, klass, choices, now == 0)
            changes[hooks.memory] = {**kept, counter: mine[counter] + 1}
            if side.room:

                def key_of(bits: Any, count: Any, r: Any) -> Any:
                    # A stream of its own beside the orders' commander's, which folds in its decisions.
                    key = jax.random.fold_in(jax.random.wrap_key_data(bits), 2**30)
                    return jax.random.fold_in(jax.random.fold_in(key, count), r)

                keys = jax.vmap(key_of)(mine["commander.key"], mine[counter], mine["commander.round"])
                head = f"commander.kitrow.{side.team}."
                room = {f"commander.{n.removeprefix(head)}": v for n, v in mine.items() if n.startswith(head)}
                chosen = asked.ask & inputs["kit_records"][j]
                kept_rows = jax.vmap(level2kits.keep)(room, chosen, record, mine["commander.seconds"], keys)
                changes[hooks.memory] |= {head + n.removeprefix("commander."): v for n, v in kept_rows.items()}
            before = {i: {n: owns[i][n] for n in found} for i, found in changes.items()}
            some = asked.ask.any()
            new, changes = jax.tree.map(
                functools.partial(jnp.where, some), (new, changes), ({n: core[n] for n in new}, before)
            )
            core = {**core, **new}
            owns = [{**own, **changes.get(i, {})} for i, own in enumerate(owns)]
        return core, owns

    def _second(self, inputs: Mapping[str, Any], own: State, held: Mapping[int, Any], core: Any, now: Any) -> State:
        """The start of a second of play, after tick `now`."""
        own = dict(own)
        count = own["commander.seconds"]
        # The second that ends here.
        last = jnp.maximum(count - 1, 0)

        def keep(name: str, value: Any) -> None:
            log = own[name]
            own[name] = jnp.where(count > 0, log.at[last].set(value.astype(log.dtype)), log)

        for name in _SCORES:
            keep(f"commander.log.score.{name}", own[f"score.{name}"])
        for side in self.sides:
            keep(f"commander.log.group.{side.team}", held[side.team])
        if self.look is not None:
            for name, value in self.look(inputs["look"], own, core, now - self.every).items():
                keep(f"{_LOOK}{name}", value)
        asked = jnp.zeros((), bool)
        for at, side in enumerate(self.sides):
            if side.decide is None:
                continue
            due = now >= own[f"commander.{side.team}.replan"]
            own = _when(due, lambda mine, at=at: self._ask(inputs, at, mine, core, now), own)
            asked |= due
        own["commander.log.asked"] = own["commander.log.asked"].at[count].set(asked)
        own["commander.decisions"] = own["commander.decisions"] + asked.astype(jnp.int32)
        own["commander.next"] = own["commander.next"] + self.every
        own["commander.seconds"] = count + 1
        return own

    def observed(self, inputs: Mapping[str, Any], at: int, own: State, core: Any, now: Any) -> tuple[Any, State]:
        """What the commander of the `at`-th side gets of one round after tick `now`, with a first axis of one round,
        and what that changes in the memory's state."""
        side = self.sides[at]
        team, players = side.team, np.asarray(side.players)
        decision = own["commander.decisions"]
        told, kept = delivered(own, team, now, decision)
        key = jax.random.fold_in(jax.random.wrap_key_data(own["commander.key"]), decision)
        if side.defends:
            key = jax.random.fold_in(key, 1)
        seconds = inputs["seconds"]
        stage = core["stage"].astype(jnp.int32)
        kit = None
        if inputs["kits"] is not None:
            # A chosen kit is no row of a table: then each bot's block is state of its own.
            kit = core["kit_block"][players] if "kit_block" in core else inputs["kits"][core["kit_row"][players]]
        elif f"commander.{team}.kit" in own:
            kit = own[f"commander.{team}.kit"]
        obs = observe(
            CommanderKnowledge(
                own=CommanderOwn(skill=own[f"commander.{team}.skill"], knobs=own["commander.knobs"], kit=kit),
                team=CommanderChannels(
                    stage=stage,
                    stage_time=seconds[now] - seconds[own["score.stage_tick"]],
                    objective_progress=core["objective_progress"].astype(jnp.float32),
                    counterattack=core["counterattack"],
                    **told._asdict(),
                ),
                map=CommanderMap(
                    time=seconds[now],
                    side=jnp.float32(side.defends),
                    settings=own["commander.settings"],
                    takes_cache=inputs["is_cache"][stage],
                    cache_place=inputs["cache_place"][stage],
                    cache_health=jnp.where(inputs["is_cache"][stage], inputs["cache_health"], 0.0).astype(jnp.float32),
                ),
                key=key,
                round_key=jax.random.wrap_key_data(own["commander.key"]),
            )
        )
        return jax.tree.map(lambda value: value[None], obs), kept

    def _ask(self, inputs: Mapping[str, Any], at: int, own: State, core: Any, now: Any) -> State:
        side = self.sides[at]
        assert side.decide is not None
        team = side.team
        decision = own["commander.decisions"]
        obs, kept = self.observed(inputs, at, own, core, now)
        orders, row = side.decide(inputs["sides"][at], obs, own["commander.round"][None], own["commander.calls"])
        orders = _cast(orders)
        orders = type(orders)(**{n: getattr(orders, n)[0] for n in order_fields(orders)})
        new = {**own, **kept, **queued(own, team, orders, now, decision)}
        new[f"commander.{team}.replan"] = now + own[f"commander.{team}.every"]
        if side.room:
            second = own["commander.seconds"]
            records = inputs["records"][at]
            for name, value in row.items():
                entry = f"commander.row.{team}.{name}"
                log = new[entry]
                new[entry] = log.at[second].set(jnp.where(records, value[0].astype(log.dtype), log[second]))
            new["commander.log.kept"] = new["commander.log.kept"].at[second].max(records)
            new["commander.calls"] = own["commander.calls"] + records.astype(jnp.int32)
        return new


class PlayLog(NamedTuple):
    """A play, second by second, on the device: the arrays have the rounds first, then the seconds. `seconds` (R) says
    how many of them were played."""

    seconds: Any
    brought: dict[str, Any]  # what each second brought of each score entry of the memory
    groups: dict[int, Any]  # by team: R x S x P, the group of each standing order at the end of the second
    asked: Any  # R x S: whether a commander was asked at the start of the second
    kept: Any  # R x S: whether the decision of the second was kept (of the side that records)
    rows: dict[str, Any]  # what was kept of those decisions, R x S x ...
    first: Any  # the tick at which the play began
    end: Any  # the tick after which it ended
    every: int  # the ticks of a second of play
    stages_done: Any  # R
    looks: Mapping[str, Any] = MappingProxyType({})  # what the `Look` saw at the end of each second, R x S x ...
    kits: Mapping[str, Any] = MappingProxyType({})


def _entries(env: Level2Env, sides: tuple[Led, ...], every: int) -> State:
    """The entries ``commander.*`` at the start of a play."""
    batch, config, knobs = env.batch, env.config, env.episode.knobs
    rounds = config.rounds
    seconds = math.ceil(batch.limit_ticks / every) + 2
    own = batch.hook_state[batch.hooks.index(env.memory)]

    def rounds_of(value: Any, dtype: Any) -> Any:
        value = np.asarray(value, dtype)
        return np.broadcast_to(value, (rounds, *value.shape)).copy()

    state: State = {
        "commander.next": rounds_of(batch.tick, np.int32),
        "commander.decisions": rounds_of(env._decisions, np.int32),
        "commander.seconds": rounds_of(0, np.int32),
        "commander.round": np.arange(rounds, dtype=np.int32),
        "commander.key": np.asarray(jax.random.key_data(env._keys)),
        "commander.knobs": rounds_of(knobs.vector(), np.float32),
        "commander.settings": rounds_of(env.settings_vector(), np.float32),
        "commander.log.asked": np.zeros((rounds, seconds), bool),
        "commander.log.kept": np.zeros((rounds, seconds), bool),
        "commander.calls": rounds_of(0, np.int32),
    }
    skill = np.asarray(env.episode.skill, np.float32)
    interval = ticks_back(max(knobs.replan_interval, COMMANDER_STEP))
    mine = {s.team: s for s in env._sides.values()}
    for side in sides:
        players = np.asarray(side.players)
        state[f"commander.{side.team}.replan"] = rounds_of(ticks_back(mine[side.team].next_replan), np.int32)
        state[f"commander.{side.team}.every"] = rounds_of(interval, np.int32)
        state[f"commander.{side.team}.skill"] = rounds_of(skill[players], np.float32)
        if env._kits is not None and env.kits is None:
            state[f"commander.{side.team}.kit"] = rounds_of(env._kits[players], env._kits.dtype)
        state[f"commander.log.group.{side.team}"] = np.zeros((rounds, seconds, len(players)), np.int32)
    for name in _SCORES:
        shape = np.shape(own[f"score.{name}"])
        state[f"commander.log.score.{name}"] = np.zeros((rounds, seconds, *shape[1:]), np.int32)
    return state


def _kit_sides(
    env: Level2Env, sides: Sequence[Led], given: Mapping[str, Any], by_team: Mapping[int, Side], *, record: bool
) -> tuple[tuple[KitSide, ...], dict[str, Any], list[Any]]:
    """The sides that choose kits, in the order of `sides`, what the loop reads for them, and the policies, one for
    each counter."""
    learner = env.config.learner
    found, inputs, choosing, records, policies = [], [], [], [], []
    for lead, led in enumerate(sides):
        name = by_team[led.team]
        mine = env._sides[name]
        policy = getattr(given[name], "kits", None)
        if env.shop is None or policy is None or not mine.commanded:
            continue
        assert env.kits is not None
        compiled = getattr(policy, "compiled_kits", None)
        if compiled is None:
            raise Level2EnvError("a play in one call needs a policy for kits that runs inside it")
        decide, arrays = compiled(supply.most_points(np.asarray(env.kits.budgets), env.settings))
        if policy not in policies:
            policies.append(policy)
        room = isinstance(policy, level2kits.NetKits)
        side = env.kit_side(name)
        found.append(replace(side, lead=lead, decide=decide, counter=policies.index(policy), room=room))
        inputs.append(jax.tree.map(jnp.asarray, arrays))
        choosing.append(jnp.asarray(getattr(given[name], "choosing", True)))
        records.append(jnp.asarray(record and name == learner))
    data = {"choosers": inputs, "choosing": choosing, "kit_records": records}
    return tuple(found), data, policies


# The shapes of what a commander keeps, by the program and the shapes it reads: working them out traces the network.
_ROW_SHAPES: dict[Any, State] = {}
_MOST_ROW_SHAPES: Final = 256


def _rows_of(env: Level2Env, leading: Leading, inputs: Mapping[str, Any], entries: State, core: State) -> State:
    """Room for what the commanders keep of their decisions: the entries ``commander.row.TEAM.*``."""
    batch = env.batch
    own = device_tree(batch.hook_state[batch.hooks.index(env.memory)])

    def one(tree: State) -> State:
        """The shapes of one round of `tree`."""
        return {
            name: jax.ShapeDtypeStruct(value.shape[1:], jax.dtypes.canonicalize_dtype(value.dtype))
            for name, value in tree.items()
        }

    shapes = one({**own, **entries})
    seconds = entries["commander.log.asked"].shape[1]
    room: State = {}
    for at, side in enumerate(leading.sides):
        if not side.room:
            continue
        assert side.decide is not None

        def kept(mine: State, core: State, at: int = at, decide: Any = side.decide) -> Any:
            obs, _ = leading.observed(inputs, at, mine, core, jnp.int32(0))
            return decide(inputs["sides"][at], obs, mine["commander.round"][None], mine["commander.calls"])[1]

        read = (shapes, one(core), inputs)
        key = leading, at, str(jax.tree.structure(read)), tuple((x.shape, str(x.dtype)) for x in jax.tree.leaves(read))
        found = _ROW_SHAPES.get(key)
        if found is None:
            if len(_ROW_SHAPES) >= _MOST_ROW_SHAPES:
                _ROW_SHAPES.clear()
            found = _ROW_SHAPES[key] = jax.eval_shape(kept, shapes, one(core))
        for name, value in found.items():
            room[f"commander.row.{side.team}.{name}"] = jnp.zeros(
                (env.config.rounds, seconds, *value.shape[1:]), value.dtype
            )
    return room


@functools.partial(jax.jit, static_argnames=("teams", "every", "look"))
def _log_of(  # noqa: PLR0917 - the states at the end, and what names the entries
    own: State, core: State, held: State, start: State, seen: Any, teams: tuple[int, ...], every: int, look: Any
) -> tuple[Any, ...]:
    """The score, the groups and the looks of a finished play, second by second: the last second ends with the play."""
    count = own["commander.seconds"]
    rows = jnp.arange(count.shape[0])
    last = jnp.maximum(count - 1, 0)

    def ended(log: Any, value: Any) -> Any:
        return jnp.where(
            (count > 0).reshape((-1,) + (1,) * (log.ndim - 1)), log.at[rows, last].set(value.astype(log.dtype)), log
        )

    brought = {}
    for name in _SCORES:
        total = ended(own[f"commander.log.score.{name}"], own[f"score.{name}"])
        change = jnp.diff(total, axis=1, prepend=start[name][:, None])
        played = jnp.arange(total.shape[1])[None, :] < count[:, None]
        brought[name] = jnp.where(played.reshape(played.shape + (1,) * (total.ndim - 2)), change, 0)
    groups = {team: ended(own[f"commander.log.group.{team}"], held[f"state.{team}.0"]) for team in teams}
    if look is None:
        return brought, groups, {}
    found = jax.vmap(look, in_axes=(None, 0, 0, 0))(seen, own, core, own["commander.next"] - every)
    return brought, groups, {name: ended(own[f"{_LOOK}{name}"], value) for name, value in found.items()}


@dataclass(frozen=True)
class _Above:
    """`Level2Env.step` ahead of a decision of the learned level 1 (`level1loop.Above`): the commanders decide, and
    level 1 gets the orders that start now. `inputs` are the route tables and the area centres."""

    starts: tuple[level2held.Starts, ...]
    charge: int | None  # `Level2Env.charge_hook`
    env: Any = entry(compare=False)

    def __call__(
        self, inputs: Any, core: State, owns: list[State], memory: State, tick: Any
    ) -> tuple[State, list[State], State]:
        batch, mine = self.env.batch, self.env.memory
        if mine.choosing:
            core, owns = batch.with_kits(mine, core, owns, tick + 1)
        core, owns = jax.vmap(lambda c, o: mine.before(batch, c, o, tick=tick + 1))(core, list(owns))
        at, routes, centers = mine.holder(batch), *inputs
        for side in self.starts:
            charge = None if self.charge is None else owns[self.charge]["charge_order"]
            new, memory, charge = level2held.start_due(side, routes, centers, owns[at], memory, core, charge, tick)
            owns = [{**own, **new} if i == at else own for i, own in enumerate(owns)]
            if self.charge is not None:
                owns[self.charge] = {**owns[self.charge], "charge_order": charge}
        return core, owns, memory


@dataclass
class Whole:
    """A play in one call that is ready to start: what goes to the device is there."""

    env: Level2Env
    leading: Leading
    at: int  # the memory among the hooks
    first: int
    count: int  # the most ticks of it
    start: State  # the score at the start
    first_tick: Any
    learner: int  # the team whose kept decisions the log gives
    seen: Any  # the inputs of the `Look`
    choosers: Sequence[Any] = ()  # the policies for kits, by the number of their counter

    @property
    def batch(self) -> Any:
        return self.env.batch

    def alone(self) -> PlayLog:
        """Play it by itself."""
        if self.env.level1 is None:
            return self.finished(_play_compiled(self.batch.prepare_play(self.count)))
        try:
            return self.finished(_play_compiled(self._over_level1(self.env.level1)))
        except FlaxError as error:
            raise level2lower.LowerLevelError(level2lower.MISFIT.format(error)) from error

    def _over_level1(self, level1: Level1Env) -> Callable[[], Any]:
        """The play over the learned level 1, ready to run."""
        env = self.env
        sides = [side for side in env._sides.values() if side.commanded]
        starts = tuple(level2held.Starts(side.team, tuple(int(p) for p in side.players)) for side in sides)
        above = level1loop.Above(_Above(starts, env.charge_hook, env), (env.route_tables(), env._centers))
        return level1loop.prepare_led(level1, {side.team: env.lower.policy for side in sides}, above, self.count)

    @property
    def joins(self) -> bool:
        """Whether it can play in one loop with others (`together`): over the scripted lower levels."""
        return self.env.config.lower is None

    def finished(self, end: Any) -> PlayLog:
        """The log of the play that ran to tick `end`: all of it stays on the device."""
        env, batch, at = self.env, self.batch, self.at
        env.memory.lead(batch, None, {})
        own = device_tree(batch.hook_state[at])
        held = device_tree(batch.hook_state[env.memory.holder(batch)])
        teams = tuple(side.team for side in self.leading.sides)
        orders = {f"state.{team}.0": held[f"state.{team}.0"] for team in teams}
        core = device_tree(batch.state)
        look = self.leading.look
        mine = {n: v for n, v in own.items() if look or n.startswith(("commander.", "score."))}
        brought, groups, looks = _log_of(
            mine, core if look else {}, orders, self.start, self.seen, teams, self.leading.every, look
        )
        log = PlayLog(
            own["commander.seconds"],
            brought,
            groups,
            own["commander.log.asked"],
            own["commander.log.kept"],
            {
                n.removeprefix(f"commander.row.{self.learner}."): v
                for n, v in own.items()
                if n.startswith(f"commander.row.{self.learner}.")
            },
            self.first_tick,
            end,
            self.leading.every,
            core["stages_done"],
            looks,
            {
                f"commander.{n.removeprefix(f'commander.kitrow.{self.learner}.')}": v
                for n, v in own.items()
                if n.startswith(f"commander.kitrow.{self.learner}.")
            },
        )
        rest = {n: v for n, v in own.items() if not n.startswith("commander.")}
        # What `read_back` gives the host: the counters of the commanders.
        self.counters = (
            {"commander.decisions": own["commander.decisions"]}
            | {
                f"commander.{side.team}.replan": own[f"commander.{side.team}.replan"]
                for side in self.leading.sides
                if side.decide is not None
            }
            | {f"commander.kit.calls{j}": own[f"commander.kit.calls{j}"] for j in range(len(self.choosers))}
        )
        batch.hook_state[at] = DeviceState(rest)
        self.end = end
        return log

    @staticmethod
    def together(wholes: Sequence[Whole], most: int = 0) -> list[PlayLog]:
        """Play several of one program in one loop (`mapgen.sim.jaxbatch.FramesTogether`) of `most` places, or of as
        many as there are plays, filled up to a power of two."""
        places = max(most, len(wholes))
        group = FramesTogether([w.batch for w in wholes], 1 << (places - 1).bit_length())
        ends = _play_compiled(group.prepare_play([w.count for w in wholes]))
        return [w.finished(end) for w, end in zip(wholes, ends, strict=True)]

    def read_back(self) -> None:
        """Give the host what it keeps of the environment, once after the play: the tick, the count of decisions and
        when each commander is due."""
        env = self.env
        end, counters = jax.device_get((self.end, self.counters))
        env.batch.tick = int(end)
        env._decisions = int(counters["commander.decisions"][0])
        for j, policy in enumerate(self.choosers):
            policy.count = int(counters[f"commander.kit.calls{j}"][0])
        for name, mine in env._sides.items():
            key = f"commander.{mine.team}.replan"
            if key in counters and env._sides[name].commanded:
                mine.next_replan = int(counters[key][0]) * TICK


def _play_compiled(run: Callable[[], Any]) -> Any:
    """Run a prepared play: from here to `Whole.read_back` nothing is copied between host and device."""
    return run()


def prepare_whole(
    env: Level2Env,
    commander: Any,
    opponent: Any = None,
    *,
    count: int | None = None,
    record: bool = False,
    look: Look | None = None,
) -> Whole:
    """Make the rounds of `env` ready to be played in one call, led by compiled commanders: `commander` leads the
    learner's side and `opponent` the other one. It plays to their end, or `count` ticks. With `record`, what the
    learner's commander keeps of its decisions is stored, with `look` what that sees at the end of each second."""
    batch, config = env.batch, env.config
    learner = config.learner
    given = {learner: commander, ("defend" if learner == "attack" else "attack"): opponent}
    by_team = {side.team: (name, side.commanded) for name, side in env._sides.items()}
    sides, inputs, records = [], [], []
    for team in env._commanded_teams():
        name, commanded = by_team[team]
        led = given[name] if commanded else None
        decide, arrays = (None, None) if led is None else compiled_of(led)
        players = tuple(int(p) for p in env._players(name))
        sides.append(Led(team, players, name == "defend", decide, decide is not None))
        records.append(record and name == learner and led is not None)
        inputs.append(None if arrays is None else jax.tree.map(jnp.asarray, arrays))
    every = SECOND_TICKS
    names = {team: name for team, (name, _) in by_team.items()}
    kit_sides, kit_data, policies = _kit_sides(env, sides, given, names, record=record)
    leading = Leading(tuple(sides), every, kit_sides, None if look is None else look.rule)
    ticks = np.arange(batch.limit_ticks + 2)
    at = batch.hooks.index(env.memory)
    before = device_tree(batch.hook_state[at])
    start = {name: jnp.asarray(before[f"score.{name}"]) for name in _SCORES}
    entries = {name: jnp.asarray(value) for name, value in _entries(env, leading.sides, every).items()}
    for j, policy in enumerate(policies):
        entries[f"commander.kit.calls{j}"] = jnp.full(config.rounds, policy.count, jnp.int32)
    for side in kit_sides:
        if side.room:
            seconds = entries["commander.log.asked"].shape[1]
            width = level2kits.seen_width(kit_stats=env.config.kit_stats)
            room = level2kits.room(config.rounds, seconds, len(side.players), width, len(side.classes))
            entries |= {f"commander.kitrow.{side.team}.{n.removeprefix('commander.')}": v for n, v in room.items()}
    given_inputs = {
        "sides": inputs,
        "records": [jnp.asarray(value) for value in records],
        "kit": env.kit_inputs() if kit_sides else None,
        **kit_data,
        "kits": None if env._kits is None or env.kits is None else jnp.asarray(env._kits),
        "seconds": jnp.asarray((ticks * TICK).astype(np.float32)),
        "is_cache": jnp.asarray(env._is_cache),
        "cache_place": jnp.asarray(env._cache_place),
        "cache_health": jnp.float32(env.settings.cache_health),
        "look": None if look is None else jax.tree.map(jnp.asarray, look.inputs),
    }
    if look is not None:
        room = config.rounds, entries["commander.log.asked"].shape[1]
        began = jnp.zeros(config.rounds, jnp.int32)
        shapes = jax.eval_shape(
            jax.vmap(look.rule, in_axes=(None, 0, 0, 0)), given_inputs["look"], before, device_tree(batch.state), began
        )
        entries |= {f"{_LOOK}{n}": jnp.zeros((*room, *x.shape[1:]), x.dtype) for n, x in shapes.items()}
    entries |= _rows_of(env, leading, given_inputs, entries, device_tree(batch.state))
    batch.hook_state[at] = DeviceState({**before, **entries})
    env.memory.lead(batch, leading, given_inputs)
    most = batch.limit_ticks if count is None else count
    mine = env._sides[learner].team
    return Whole(
        env,
        leading,
        at,
        batch.tick,
        most,
        start,
        jnp.asarray(batch.tick, jnp.int32),
        mine,
        given_inputs["look"],
        policies,
    )


def play_whole(
    env: Level2Env, commander: Any, opponent: Any = None, *, count: int | None = None, look: Look | None = None
) -> PlayLog:
    """`prepare_whole`, the play and `Whole.read_back`: it is `Level2Env.step` until the rounds are done."""
    whole = prepare_whole(env, commander, opponent, count=count, look=look)
    log = whole.alone()
    whole.read_back()
    return log


__all__ = [
    "SECOND_TICKS",
    "Asks",
    "Either",
    "KitSide",
    "Leading",
    "Led",
    "Look",
    "PlayLog",
    "Whole",
    "compiled_of",
    "kit_apply",
    "kit_asks",
    "play_whole",
    "prepare_whole",
]
