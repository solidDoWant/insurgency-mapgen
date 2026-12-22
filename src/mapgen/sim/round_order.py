"""The order of the rounds that players fire at each other inside one simulator step.

In the game, players act one after another on each server tick, a bullet does its damage at once, and a dead player's
gun does not run. So two players cannot kill each other with bullets: the first round wins. A simulator step is several
server ticks long, so each level gives its rounds a server tick and asks `rounds_that_count` which of them leave.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp


def _order(tick: Any, key: Any) -> Any:
    """The order of the rounds of a step: by server tick, at random within one."""
    return jnp.lexsort((jax.random.uniform(key, tick.shape), tick))


def rounds_that_count(
    *, fired: Any, tick: Any, shooter: Any, takes: Any, health: Any, key: Any, passes: int | None = None
) -> jax.Array:
    """Which of the S rounds of a step leave their gun (S, bool): those `fired` whose shooter no earlier round killed.

    `tick` (S) is the server tick of each round, `shooter` (S) the agent that fires it, `takes` (S x A) the health it
    takes from each agent when it leaves, and `health` (A) what each agent has at the start of the step. Rounds of one
    server tick go in a random order drawn from `key`: the game has a fixed order of players, which a bot must not
    learn. Every round of a gun has a server tick of its own, except the pellets of one shot, which are one round here.

    Each pass reads who is alive at each round with the rounds that the last pass left. A pass gets at least one more
    death right, in the order of the deaths, so `passes` = A (the default) is exact. Fewer are exact when fewer agents
    than that die in one step."""
    fired = jnp.asarray(fired, jnp.bool_)
    order = _order(tick, key)
    fired, shooter, takes = fired[order], jnp.asarray(shooter)[order], jnp.asarray(takes, jnp.float32)[order]
    leaves = fired
    for _ in range(takes.shape[1] if passes is None else passes):
        each = jnp.where(leaves[:, None], takes, 0.0)
        before = jnp.cumsum(each, axis=0) - each
        left = health[shooter] - jnp.take_along_axis(before, shooter[:, None], axis=1)[:, 0]
        leaves = fired & (left > 0.0)
    result: jax.Array = jnp.zeros_like(fired).at[order].set(leaves)
    return result


def last_health_taken(*, leaves: Any, tick: Any, takes: Any, health: Any, key: Any) -> jax.Array:
    """The round that takes the last health of each agent (A, an index into the S rounds; -1 for an agent that lives).
    `leaves` (S) is what `rounds_that_count` gave for the same other arguments, so both use one order."""
    order = _order(tick, key)
    lost = jnp.cumsum(jnp.where(leaves[:, None], takes, 0.0)[order], axis=0)
    dead = lost >= health
    first = order[jnp.argmax(dead, axis=0)]
    return jnp.where(dead[-1] & (health > 0.0), first, -1)


def last_of(order: Any, hits: Any) -> jax.Array:
    """The last round of `order` (S indices) that hits each agent (`hits`, S x A), -1 for an agent that none hits."""
    found = jnp.asarray(hits, jnp.bool_)[order][::-1]
    return jnp.where(found.any(axis=0), order[::-1][jnp.argmax(found, axis=0)], -1)


def last_round_that_hits(*, leaves: Any, hits: Any, tick: Any, key: Any) -> jax.Array:
    """The last round in time that hits each agent (A, an index into the S rounds; -1: none). `hits` (S x A) says whom
    each round hits if it leaves; `leaves`, `tick` and `key` are those of `last_health_taken`, so all use one order."""
    return last_of(_order(tick, key), jnp.asarray(leaves)[:, None] & hits)


__all__ = ["last_health_taken", "last_of", "last_round_that_hits", "rounds_that_count"]
