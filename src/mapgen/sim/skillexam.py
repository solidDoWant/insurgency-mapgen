"""The exams of the level-0 skills (`mapgen.sim.level0skills`).

One exam plays the learner and the skill's scripted reference on the same episodes: the same maps, starts, orders and
weapons. It gives each number for the whole exam and for each group of episodes the skill names (a terrain kind, a
height, a range), as `<number>` and `<number>_<group>`, with `episodes_<group>` counting the episodes the numbers of
the group come from. `se` holds the standard error of the difference between the two bots over the paired episodes,
which the pass rule reads (`mapgen.sim.curriculum.ExamRule`).

An episode in which the bot did not get there (no arrival, no hit, no kill) counts with the whole episode's length in
a time. So a time covers the same episodes for both bots, and a bot cannot improve it by failing the slow episodes.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0draw, level0env, level0weapons, weapon_stats
from mapgen.sim.episodetable import Table, first_time
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import LEARNER, TARGET, Level0Config, Level0State, Observation
from mapgen.sim.level0skills import Skill
from mapgen.sim.movementexam import terrain_kinds
from mapgen.sim.ranges import RANGE_BUCKETS

# The slope of the line to the ordered point (degrees) up to which it counts as level with the bot's eye.
LEVEL_SLOPE: Final = 5.0

# One compiled reset for each distinct configuration, kept for the life of the process.
_RESETS: dict[tuple[str, str], Callable[..., tuple[Level0State, Observation]]] = {}


class _SkillResetSpec:
    """Hashable static wrapper around a `(skill, config)` pair for module-level `jax.jit` reset."""

    __slots__ = ("config", "key", "skill")

    def __init__(self, skill: Skill, config: Level0Config) -> None:
        self.skill = skill
        self.config = config
        self.key = (skill.name, level0env.draw_program_key(config))

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _SkillResetSpec) and self.key == other.key


class _BoundReset:
    """Binds a static skill-reset spec to a module-level `jax.jit` reset while forwarding `lower` and `trace`."""

    __slots__ = ("_fn", "_prefix")

    def __init__(self, fn: Any, *prefix: Any) -> None:
        self._fn = fn
        self._prefix = prefix

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*self._prefix, *args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.lower(*self._prefix, *args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.trace(*self._prefix, *args, **kwargs)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_reset(
    spec: _SkillResetSpec, k: jax.Array, tables: level0env.MapTables, ranges: jax.Array
) -> tuple[Level0State, Observation]:
    state, obs, _ = level0env.reset_counted(
        k, spec.config, spec.skill.setup, spec.skill.valid, tables=tables, knob_ranges=ranges
    )
    return level0env.without_tables(state), obs


def reset(key: jax.Array, skill: Skill, config: Level0Config) -> tuple[Level0State, Observation]:
    """`config.batch` new episodes of the skill, from a compiled program that configurations which differ only in the
    knob ranges, the held-out weapon or the weapon class share."""
    tables = level0env.map_tables(config)
    name = skill.name, level0env.draw_program_key(config)
    if name not in _RESETS:
        _RESETS[name] = _BoundReset(_jit_reset, _SkillResetSpec(skill, config))
    state, obs = _RESETS[name](key, tables, level0env.knob_range_array(config))
    return level0env.with_tables(state, tables), obs


@functools.partial(jax.jit, static_argnums=(0,))
def _scan(
    act: Callable[[Any, Observation], IntentArrays], params: Any, state: Level0State, obs: Observation, count: jax.Array
) -> tuple[level0env.StepInfo, jax.Array]:
    """Every step's info and reward; `count` has one element per step."""

    def body(carry: tuple[Level0State, Observation], _: Any) -> Any:
        result = level0env.step(carry[0], act(params, carry[1]))
        return (result.state, result.observation), (result.info, result.reward)

    played: tuple[level0env.StepInfo, jax.Array] = jax.lax.scan(body, (state, obs), count)[1]
    return played


def rollout(
    skill: Skill, config: Level0Config, seed: int, act: Callable[[Any, Observation], IntentArrays], params: Any
) -> level0env.Rollout:
    """The whole record of the episodes `play` scores, for a replay."""
    state, obs = reset(jax.random.key(seed), skill, config)
    goal = state.goal if state.follow_goal is None else state.follow_goal
    observations, actions, rewards, info = _record(act, params, state, obs, jnp.zeros(config.step_bound))
    return level0env.Rollout(observations, actions, rewards, info, state.steps, goal)


@functools.partial(jax.jit, static_argnums=(0,))
def _record(
    act: Callable[[Any, Observation], IntentArrays], params: Any, state: Level0State, obs: Observation, count: jax.Array
) -> Any:
    def body(carry: tuple[Level0State, Observation], _: Any) -> Any:
        action = act(params, carry[1])
        result = level0env.step(carry[0], action)
        return (result.state, result.observation), (carry[1], action, result.reward, result.info)

    return jax.lax.scan(body, (state, obs), count)[1]


@functools.cache
def reference_act(reference: level0env.Policy) -> Callable[[Any, Observation], IntentArrays]:
    """A scripted reference as `play` takes a bot: one object for each reference, so its exams share a program."""
    return lambda _, obs: reference(obs, jax.random.key(0))


def _move(info: Any, _: Level0State, dt: float, limit: np.ndarray) -> dict[str, np.ndarray]:
    reached = np.asarray(info.reached)
    return {
        "reach_rate": reached.any(axis=0).astype(float),
        "time": first_time(reached, dt, limit),
        "fall_health": np.asarray(info.fall_health, float).sum(axis=0),
    }


def _turn(info: Any, _: Level0State, dt: float, limit: np.ndarray) -> dict[str, np.ndarray]:
    reached = np.asarray(info.reached)
    return {"on_point_rate": reached.any(axis=0).astype(float), "time_to_point": first_time(reached, dt, limit)}


def _fire(info: Any, state: Level0State, dt: float, limit: np.ndarray) -> dict[str, np.ndarray]:
    asked = np.asarray(state.order.fire, bool)
    fired = (np.asarray(info.fired, float) > 0).any(axis=0)
    shots = {
        "kill_rate": np.asarray(info.killed, bool).any(axis=0).astype(float),
        "time_to_first_hit": first_time(np.asarray(info.damage, float) > 0, dt, limit),
        "health_removed": np.asarray(info.damage, float).sum(axis=0),
    }
    return {
        **{name: np.where(asked, value, np.nan) for name, value in shots.items()},
        "fired_against_order_rate": np.where(asked, np.nan, fired.astype(float)),
    }


def _track(info: Any, _: Level0State, dt: float, limit: np.ndarray) -> dict[str, np.ndarray]:
    killed = np.asarray(info.killed, bool)
    before = np.concatenate([np.zeros_like(killed[:1]), killed[:-1]])
    seen = (np.asarray(info.in_sight, bool) & ~before).sum(axis=0) * dt
    removed = np.asarray(info.damage, float).sum(axis=0)
    return {
        "health_per_second_in_sight": np.where(seen > 0, removed / np.maximum(seen, dt), np.nan),
        "time_to_kill": first_time(killed, dt, limit),
        "kill_rate": killed.any(axis=0).astype(float),
        "health_removed": removed,
    }


def _by_terrain(state: Level0State, config: Level0Config) -> dict[str, np.ndarray]:
    kinds = np.asarray(terrain_kinds(state, config))
    return {str(kind): kinds == kind for kind in np.unique(kinds)}


def _by_height(state: Level0State, _: Level0Config) -> dict[str, np.ndarray]:
    way = np.asarray(state.order.aim_point) - np.asarray(state.motors.position)[:, LEARNER]
    slope = np.degrees(np.arctan2(way[:, 2], np.hypot(way[:, 0], way[:, 1])))
    return {
        "level": np.abs(slope) <= LEVEL_SLOPE,
        "above": slope > LEVEL_SLOPE,
        "below": slope < -LEVEL_SLOPE,
    }


def by_class(state: Level0State, config: Level0Config) -> dict[str, np.ndarray]:
    """The episodes of each weapon class the draw gives; none when every episode plays the same weapon."""
    if not config.draws_weapon:
        return {}
    doc = weapon_stats.load()
    rows = [level0draw.group_of(doc["weapons"][weapon]["class"]) for weapon in level0weapons.catalogue_weapons()]
    # A launcher's row comes after the catalogue's and has no class.
    names = np.asarray([*rows, "launcher"])
    drawn = names[np.minimum(np.asarray(state.loadout_ammo), len(rows))]
    return {name: drawn == name for name in level0draw.GROUPS}


def _by_range_and_class(state: Level0State, config: Level0Config) -> dict[str, np.ndarray]:
    at = np.asarray(state.motors.position)
    distance = np.linalg.norm(at[:, TARGET] - at[:, LEARNER], axis=-1)
    ranges = {name: (distance >= low) & (distance < high) for name, low, high in RANGE_BUCKETS}
    return ranges | by_class(state, config)


_NUMBERS: Final[dict[str, Callable[..., dict[str, np.ndarray]]]] = {
    "walk": _move,
    "ladders": _move,
    "turn": _turn,
    "static-fire": _fire,
    "track": _track,
}
_GROUPS: Final[dict[str, Callable[[Level0State, Level0Config], dict[str, np.ndarray]]]] = {
    "walk": _by_terrain,
    "ladders": _by_terrain,
    "turn": _by_height,
    "static-fire": _by_range_and_class,
    "track": _by_range_and_class,
}


def play(
    skill: Skill,
    config: Level0Config,
    seed: int,
    act: Callable[[Any, Observation], IntentArrays],
    params: Any = None,
) -> Table:
    """The table of one bot's exam episodes. `act(params, obs)` must be one object for every checkpoint (not a new
    closure per call), so that they share one compiled program."""
    state, obs = reset(jax.random.key(seed), skill, config)
    info, reward = _scan(act, params, state, obs, jnp.zeros(config.step_bound))
    limit = np.asarray(state.steps, float) * config.dt
    numbers = _NUMBERS[skill.name](jax.tree.map(np.asarray, info), state, config.dt, limit)
    # An episode earns nothing after its own last step, so the sum is its return.
    return {**numbers, "return": np.asarray(reward, float).sum(axis=0)}, _GROUPS[skill.name](state, config)


__all__ = ["LEVEL_SLOPE", "by_class", "play", "reference_act", "reset", "rollout"]
