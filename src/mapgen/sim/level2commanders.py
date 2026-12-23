"""The commanders of level 2 inside the tick (`mapgen.sim.level2memory`), and a whole play in one call.

A compiled commander has ``compiled() -> (decide, inputs)``. ``decide(inputs, obs, rounds)`` gives the orders of the
observation `obs`, whose first axis counts the rounds named by `rounds`. `decide` is hashable and part of the program,
`inputs` are device arrays. At the start of each second of play each commander whose re-plan is due gets its
observation, and its orders go into the queue (`mapgen.sim.level2orders`).

``commander.*`` of the memory's state holds what this needs, and ``commander.log.*`` (rounds, then seconds of play) the
score and the groups of the standing orders at the end of each second, and whether the learner was asked in it."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import DeviceState, device_tree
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


@dataclass(frozen=True)
class Led:
    """A commanded side: its team, its bots, whether it defends, and how its commander decides (None: it keeps its
    standing orders)."""

    team: int
    players: tuple[int, ...]
    defends: bool
    decide: Callable[..., Any] | None


def _when(wanted: Any, fn: Callable[[Any], Any], value: Any) -> Any:
    """`fn(value)` where `wanted`, else `value`. A loop of at most one pass: inside `vmap` its body runs only when some
    round wants it, where a branch would run for every round at every tick."""
    return jax.lax.while_loop(lambda c: c[0], lambda c: (jnp.zeros_like(c[0]), fn(c[1])), (wanted, value))[1]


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

    def _ask(self, inputs: Mapping[str, Any], at: int, own: State, core: Any, now: Any) -> State:
        side = self.sides[at]
        assert side.decide is not None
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
        obs = jax.tree.map(lambda value: value[None], obs)
        orders = side.decide(inputs["sides"][at], obs, own["commander.round"][None])
        types = no_orders(1)
        cast = {n: getattr(orders, n)[0].astype(getattr(types, n).dtype) for n in order_fields(types)}
        orders = type(orders)(**cast)
        new = {**own, **kept, **queued(own, team, orders, now, decision)}
        new[f"commander.{team}.replan"] = now + own[f"commander.{team}.every"]
        return new


class PlayLog(NamedTuple):
    """A play, second by second, on the device: the arrays have the rounds first, then the seconds. `seconds` (R) says
    how many of them were played."""

    seconds: Any
    brought: dict[str, Any]  # what each second brought of each score entry of the memory
    groups: dict[int, Any]  # by team: R x S x P, the group of each standing order at the end of the second
    asked: Any  # R x S: whether a commander was asked at the start of the second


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


def play_whole(env: Level2Env, commander: Any, opponent: Any = None) -> PlayLog:
    """Play the rounds of `env` to their end in one call, led by compiled commanders: `commander` leads the learner's
    side and `opponent` the other one. It is `Level2Env.step` until the rounds are done, without kit choice and over
    the scripted skills."""
    batch, config = env.batch, env.config
    if config.choose_kits or env.level1 is not None:
        raise Level2EnvError("play_whole plays without kit choice and over the scripted level-1 skills")
    learner = config.learner
    given = {learner: commander, ("defend" if learner == "attack" else "attack"): opponent}
    by_team = {side.team: (name, side.commanded) for name, side in env._sides.items()}
    sides, inputs = [], []
    for team in env._commanded_teams():
        name, commanded = by_team[team]
        led = given[name] if commanded else None
        decide, arrays = (None, None) if led is None else led.compiled()
        players = tuple(int(p) for p in env._players(name))
        sides.append(Led(team, players, name == "defend", decide))
        inputs.append(None if arrays is None else jax.tree.map(jnp.asarray, arrays))
    every = max(1, round(COMMANDER_STEP / max(TICK, DECISION_STEP)))
    leading = Leading(tuple(sides), every)
    ticks = np.arange(batch.limit_ticks + 2)
    at = batch.hooks.index(env.memory)
    before = device_tree(batch.hook_state[at])
    start = {name: before[f"score.{name}"] for name in _SCORES}
    entries = _entries(env, leading.sides, every)
    batch.hook_state[at] = DeviceState({**before, **{n: jnp.asarray(v) for n, v in entries.items()}})
    env.memory.lead(
        batch,
        leading,
        {
            "sides": inputs,
            "kits": None if env._kits is None or env.kits is None else jnp.asarray(env._kits),
            "seconds": jnp.asarray((ticks * TICK).astype(np.float32)),
            "is_cache": jnp.asarray(env._is_cache),
        },
    )
    try:
        batch.play(batch.limit_ticks)
    finally:
        env.memory.lead(batch, None, {})
    own = device_tree(batch.hook_state[at])
    holder = env.memory.holder(batch)
    held = device_tree(batch.hook_state[holder])
    count = own["commander.seconds"]
    rows = jnp.arange(config.rounds)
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
    groups = {
        side.team: ended(own[f"commander.log.group.{side.team}"], held[f"state.{side.team}.0"])
        for side in leading.sides
    }
    env._decisions = int(own["commander.decisions"][0])
    for side in leading.sides:
        if side.decide is not None:
            mine = env._sides[by_team[side.team][0]]
            mine.next_replan = int(own[f"commander.{side.team}.replan"][0]) * TICK
    log = PlayLog(count, brought, groups, own["commander.log.asked"])
    batch.hook_state[at] = DeviceState({n: v for n, v in own.items() if not n.startswith("commander.")})
    return log


__all__ = ["Leading", "Led", "PlayLog", "play_whole"]
