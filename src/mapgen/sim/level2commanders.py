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
``commander.row.*`` what was kept. Nothing of a play goes to the host before `Whole.read_back`."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import DeviceState, FramesTogether, device_tree
from mapgen.sim.level2env import (
    COMMANDER_STEP,
    CommanderChannels,
    CommanderKnowledge,
    CommanderMap,
    CommanderOwn,
    Level2EnvError,
    observe,
)
from mapgen.sim.level2memory import MEMBER_SCORES, ROUND_SCORES
from mapgen.sim.level2orders import no_orders, order_fields, queued
from mapgen.sim.level2reports import delivered, ticks_back
from mapgen.sim.policy import DECISION_STEP

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import State
    from mapgen.sim.level2env import Level2Env

_SCORES: Final = (*ROUND_SCORES, *MEMBER_SCORES)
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


@dataclass(frozen=True)
class Leading:
    """The commanders of a play: a part of the program. `sides` in the order of the memory's commanded teams."""

    sides: tuple[Led, ...]
    every: int  # the ticks of a second of play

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
            kit = inputs["kits"][core["kit_row"][players]]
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
                ),
                key=key,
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
        "commander.settings": rounds_of(env.episode.settings_vector(), np.float32),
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

        found = jax.eval_shape(kept, shapes, one(core))
        for name, value in found.items():
            room[f"commander.row.{side.team}.{name}"] = jnp.zeros(
                (env.config.rounds, seconds, *value.shape[1:]), value.dtype
            )
    return room


@functools.partial(jax.jit, static_argnames=("sides",))
def _log_of(own: State, held: State, start: State, sides: tuple[int, ...]) -> tuple[Any, ...]:
    """The score and the groups of a finished play, second by second: the last second ends with the play."""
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
    groups = {team: ended(own[f"commander.log.group.{team}"], held[f"state.{team}.0"]) for team in sides}
    return brought, groups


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

    @property
    def batch(self) -> Any:
        return self.env.batch

    def alone(self) -> PlayLog:
        """Play it by itself."""
        run = self.batch.prepare_play(self.count)
        return self.finished(_play_compiled(run))

    def finished(self, end: Any) -> PlayLog:
        """The log of the play that ran to tick `end`: all of it stays on the device."""
        env, batch, at = self.env, self.batch, self.at
        env.memory.lead(batch, None, {})
        own = device_tree(batch.hook_state[at])
        held = device_tree(batch.hook_state[env.memory.holder(batch)])
        teams = tuple(side.team for side in self.leading.sides)
        orders = {f"state.{team}.0": held[f"state.{team}.0"] for team in teams}
        mine = {n: v for n, v in own.items() if n.startswith(("commander.", "score."))}
        brought, groups = _log_of(mine, orders, self.start, teams)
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
            device_tree(batch.state)["stages_done"],
        )
        rest = {n: v for n, v in own.items() if not n.startswith("commander.")}
        # What `read_back` gives the host: the counters of the commanders.
        self.counters = {"commander.decisions": own["commander.decisions"]} | {
            f"commander.{side.team}.replan": own[f"commander.{side.team}.replan"]
            for side in self.leading.sides
            if side.decide is not None
        }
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
        for name, mine in env._sides.items():
            key = f"commander.{mine.team}.replan"
            if key in counters and env._sides[name].commanded:
                mine.next_replan = int(counters[key][0]) * TICK


def _play_compiled(run: Callable[[], Any]) -> Any:
    """Run a prepared play: from here to `Whole.read_back` nothing is copied between host and device."""
    return run()


def prepare_whole(
    env: Level2Env, commander: Any, opponent: Any = None, *, count: int | None = None, record: bool = False
) -> Whole:
    """Make the rounds of `env` ready to be played in one call, led by compiled commanders: `commander` leads the
    learner's side and `opponent` the other one. It plays to their end, or `count` ticks. With `record`, what the
    learner's commander keeps of its decisions is stored."""
    batch, config = env.batch, env.config
    if config.choose_kits or env.level1 is not None:
        raise Level2EnvError("a play in one call is without kit choice and over the scripted level-1 skills")
    learner = config.learner
    given = {learner: commander, ("defend" if learner == "attack" else "attack"): opponent}
    by_team = {side.team: (name, side.commanded) for name, side in env._sides.items()}
    sides, inputs, records = [], [], []
    for team in env._commanded_teams():
        name, commanded = by_team[team]
        led = given[name] if commanded else None
        decide, arrays = (None, None) if led is None else led.compiled()
        players = tuple(int(p) for p in env._players(name))
        sides.append(Led(team, players, name == "defend", decide, decide is not None))
        records.append(record and name == learner and led is not None)
        inputs.append(None if arrays is None else jax.tree.map(jnp.asarray, arrays))
    every = SECOND_TICKS
    leading = Leading(tuple(sides), every)
    ticks = np.arange(batch.limit_ticks + 2)
    at = batch.hooks.index(env.memory)
    before = device_tree(batch.hook_state[at])
    start = {name: jnp.asarray(before[f"score.{name}"]) for name in _SCORES}
    entries = {name: jnp.asarray(value) for name, value in _entries(env, leading.sides, every).items()}
    given_inputs = {
        "sides": inputs,
        "records": [jnp.asarray(value) for value in records],
        "kits": None if env._kits is None or env.kits is None else jnp.asarray(env._kits),
        "seconds": jnp.asarray((ticks * TICK).astype(np.float32)),
        "is_cache": jnp.asarray(env._is_cache),
    }
    entries |= _rows_of(env, leading, given_inputs, entries, device_tree(batch.state))
    batch.hook_state[at] = DeviceState({**before, **entries})
    env.memory.lead(batch, leading, given_inputs)
    most = batch.limit_ticks if count is None else count
    mine = env._sides[learner].team
    return Whole(env, leading, at, batch.tick, most, start, jnp.asarray(batch.tick, jnp.int32), mine)


def play_whole(env: Level2Env, commander: Any, opponent: Any = None, *, count: int | None = None) -> PlayLog:
    """`prepare_whole`, the play and `Whole.read_back`: it is `Level2Env.step` until the rounds are done, without kit
    choice and over the scripted skills."""
    whole = prepare_whole(env, commander, opponent, count=count)
    log = whole.alone()
    whole.read_back()
    return log


__all__ = ["SECOND_TICKS", "Either", "Leading", "Led", "PlayLog", "Whole", "play_whole", "prepare_whole"]
