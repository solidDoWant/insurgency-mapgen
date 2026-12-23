"""What tests change in the memory of level 1's players (`Level1Env.remembers`), which lies on the device."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import numpy as np

from mapgen.sim import level1memory
from mapgen.sim.jaxbatch import peek
from mapgen.sim.level1env import Level1Env


def held(env: Level1Env, name: str) -> np.ndarray[Any, Any]:
    """A copy of one entry of the memory."""
    return np.array(env.remembers[name])


def put(env: Level1Env, name: str, value: Any, at: Any = ...) -> None:
    """Write `value` at the places `at` of one entry."""
    entry = held(env, name)
    entry[at] = value
    env.remembers = {**env.remembers, name: entry}


def world(env: Level1Env, **changed: Any) -> level1memory.World:
    """The world as `env` stands in it, where nobody sees anybody, with the `changed` fields."""
    state = env.batch.state
    alive = peek(state, "alive")
    pair = (*alive.shape, alive.shape[1])
    fields: dict[str, Any] = {
        "alive": alive,
        "positions": peek(state, "positions"),
        "respawns": peek(state, "respawns"),
        "deaths": env.death_counts,
        "sees": np.zeros(pair, bool),
        "sees_mate": np.zeros(pair, bool),
        "held": env._guns_in_hand(),
        "sees_grenade": np.zeros(alive.shape, bool),
        "habits": np.broadcast_to(np.asarray(env._habits, np.float32), (*alive.shape, np.shape(env._habits)[1])),
    }
    return level1memory.World(**{**fields, **changed})


def record(env: Level1Env, tick: int, *, call: Any = None, **changed: Any) -> None:
    """The players of `env` take in `world(env, **changed)` at `tick`. `call` (6 x R x A) are the draws of its
    callouts, else those of the seed."""
    team, on_map, _ = env._record_seats
    config, now = env.config, world(env, **changed)
    draws = level1memory.host_draws(env.seed, tick, *now.alive.shape)
    if call is not None:
        draws = draws._replace(call=np.moveaxis(np.asarray(call, np.float32), 0, 1))
    rules = level1memory.Rules(
        team, on_map, config.team_skills, config.position_noise, config.armour_misread, config.weapon_misread
    )
    number = level1memory.arriving_call(tick)

    def one(memory: Any, stands: Any, draw: Any) -> Any:
        return level1memory.record(
            rules, memory, stands, draw, tick=tick, arrives=number, arrives_of=level1memory.call_tick(number)
        )

    kept = {k: v for k, v in env.remembers.items() if not k.startswith("event.")}
    env.remembers = {**env.remembers, **jax.vmap(one)(kept, now, draws)}


def sees_an_enemy(env: Level1Env, who: Callable[[tuple[int, int], int], np.ndarray[Any, Any]]) -> None:
    """From now on the memory takes in that exactly the players `who(shape, tick)` (R x A) see an enemy."""
    team = np.asarray(env.batch.team)
    first = np.array([np.flatnonzero(team != t)[0] for t in team])

    def last_seen() -> np.ndarray[Any, Any]:
        tick, shape = int(env.batch.tick), peek(env.batch.state, "alive").shape
        seen = np.full((*shape, shape[1]), level1memory.NEVER, np.int32)
        seen[:, np.arange(shape[1]), first] = np.where(who(shape, tick), tick, level1memory.NEVER)
        return seen

    env._last_seen = last_seen  # type: ignore[method-assign]
