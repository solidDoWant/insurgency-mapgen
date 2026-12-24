"""The random numbers of level 1's perception and memory, drawn on the device from keys.

Each round has its own key (`round_keys`), and a draw depends on that key, its stream and its tick only: a round has the
same draws in a batch of any size, inside a compiled play and outside it."""

from __future__ import annotations

import functools
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

# The streams of a round's key. Each kind of draw has its own.
SLOW: Final = 2
SPOKEN: Final = 3
CALL: Final = 5
TRACKER: Final = 7
SEEN: Final = 8
GLANCE: Final = 9


class Draws(NamedTuple):
    """The random numbers of one record of the team's memory (`mapgen.sim.level1memory.record`)."""

    call: Any  # 6 x A: `call_draws`
    spoken: Any  # A x A x 3, normal: the error of the places called out that arrive now
    seen: Any  # A x A x 3, normal: the error of a teammate in sight
    glance: Any  # A x A x 4, uniform


def round_keys(seed: int, rounds: int) -> Any:
    """The key of each round, as its two words: an entry of a compiled program's arguments has a NumPy data type."""
    keys = jax.vmap(functools.partial(jax.random.fold_in, jax.random.key(seed)))(jnp.arange(rounds))
    return jax.random.key_data(keys)


def _of(key: Any, parts: tuple[Any, ...]) -> Any:
    return functools.reduce(jax.random.fold_in, parts, key)


def _normal(keys: Any, parts: tuple[Any, ...], shape: tuple[int, ...]) -> Any:
    return jax.vmap(lambda key: jax.random.normal(_of(key, parts), shape, jnp.float32))(keys)


def _uniform(keys: Any, parts: tuple[Any, ...], shape: tuple[int, ...]) -> Any:
    return jax.vmap(lambda key: jax.random.uniform(_of(key, parts), shape, jnp.float32))(keys)


@functools.partial(jax.jit, static_argnames=("team", "shape", "look_ticks"))
def slow_errors(keys: Any, tick: Any, *, team: int, shape: tuple[int, ...], look_ticks: int) -> Any:
    """Standard normals (R x `shape`) that turn from one draw into the next over `look_ticks`, with the same spread at
    every tick."""
    look, into = tick // look_ticks, tick % look_ticks
    angle = 0.5 * jnp.pi * (into / look_ticks)
    before, after = (_normal(keys, (SLOW, team, look + k), shape) for k in range(2))
    return (jnp.cos(angle) * before + jnp.sin(angle) * after).astype(jnp.float32)


@functools.partial(jax.jit, static_argnames=("agents",))
def call_draws(keys: Any, tick: Any, *, agents: int) -> Any:
    """R x 6 x A: the draws of the callouts of the sightings that begin at `tick`: two uniform ones, for the chance and
    the delay, three normal ones, for the error of the called places on each axis, and a uniform one for the chance of
    a mark."""
    chance = _uniform(keys, (CALL, tick, 0), (3, agents))
    error = _normal(keys, (CALL, tick, 1), (3, agents))
    return jnp.concatenate([chance[:, :2], error, chance[:, 2:]], axis=1)


@functools.partial(jax.jit, static_argnames=("agents",))
def record_draws(keys: Any, tick: Any, call: Any, *, agents: int) -> Draws:
    """The draws of the record at `tick`, whose newest round of callouts is `call`."""
    pair = (agents, agents)
    return Draws(
        call_draws(keys, tick, agents=agents),
        _normal(keys, (SPOKEN, jnp.maximum(call, 0)), (*pair, 3)),
        _normal(keys, (SEEN, tick), (*pair, 3)),
        _uniform(keys, (GLANCE, tick), (*pair, 4)),
    )


@functools.partial(jax.jit, static_argnames=("team", "shape"))
def tracker_draws(keys: Any, tick: Any, *, team: int, shape: tuple[int, ...]) -> Any:
    """R x `shape` x 3: the uniform draws of each (observer, enemy) pair of one tick, as
    `mapgen.sim.level1device.update_tracker` takes them."""
    return _uniform(keys, (TRACKER, team, tick), (*shape, 3))


__all__ = ["Draws", "call_draws", "record_draws", "round_keys", "slow_errors", "tracker_draws"]
