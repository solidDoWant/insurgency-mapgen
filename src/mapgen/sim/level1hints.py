"""What a player learns of the enemy team's respawns on our servers (`bm2_respawn`), kept for level 1's observation.

Nothing on the scoreboard or the HUD shows the enemy team's size. The plugin prints a hint every `HINT_PERIOD`
seconds, "Total enemies alive: N", where N is the enemies alive plus the lives left in their pool. Deaths show in the
kill feed. While the pool is low a countdown runs, and the plugin announces "enemies reinforce in N" at
`ANNOUNCED_COUNTDOWNS`, and "enemy reinforcements arrived" when a reinforcement came to an empty pool. The sources
are the "Total enemies alive hint" and "Reinforcement waves" rows of `docs/design/game-mechanics.md` (the plugin's
`Timer_Enemies_Remaining` and `Timer_EnemyReinforce`, and the operator's in-game check of the servers).

The state `hint.*` in `Level1Env.remembers`, rounds on axis 0, holds the last hint of each round and the last
announcements, from the live values of each step (`take`). It gives them to the observation only with the age they
have (`reading`); it never shows a live value. The plugin shows the "Total enemies alive" hint to the living players
only, so a learner has its own last hint: one that was dead at a hint keeps its older one."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK

HINT_PERIOD: Final = 30.0  # seconds between two "Total enemies alive" hints
# The seconds left that the plugin announces: 140 s, 70 s, and every second from 10 s to 0.
ANNOUNCED_COUNTDOWNS: Final = (140, 70, *range(10, -1, -1))
NEVER_AGO: Final = 600.0  # the age shown for a hint or an announcement that has not come yet


def _ticks_about(value: int) -> tuple[int, int]:
    """The smallest number of ticks that is more than `value` seconds, and the largest that is at most `value`."""
    most = round(value / TICK)
    while most * TICK > value:
        most -= 1
    while (most + 1) * TICK <= value:
        most += 1
    return most + 1, most


# Each announced value, smallest first, with its two tick counts: the countdown is compared in whole ticks.
_VALUES: Final = tuple(sorted(ANNOUNCED_COUNTDOWNS))
_ABOVE: Final = tuple(_ticks_about(v)[0] for v in _VALUES)
_REACHED: Final = tuple(_ticks_about(v)[1] for v in _VALUES)
_STATE: Final = (
    "count",
    "tick",
    "feed_base",
    "index",
    "countdown",
    "running",
    "pool",
    "countdown_hint",
    "countdown_tick",
    "arrived_tick",
)


def setup(rounds: int, learners: int) -> dict[str, np.ndarray[Any, Any]]:
    """The state before the first `take`."""
    bots = (rounds, learners)
    state = {
        "count": np.zeros(bots, np.float32),
        "tick": np.full(bots, -1, np.int32),
        # The kill-feed death count of the enemy team as the feed showed it at the hint.
        "feed_base": np.zeros(bots, np.int32),
        "index": np.full(rounds, -1, np.int32),
        "countdown": np.zeros(rounds, np.int32),  # ticks, where `running`
        "running": np.zeros(rounds, bool),
        "pool": np.full(rounds, -1, np.int32),
        "countdown_hint": np.zeros(rounds, np.float32),
        "countdown_tick": np.full(rounds, -1, np.int32),
        "arrived_tick": np.full(rounds, -1, np.int32),
    }
    return {f"hint.{name}": value for name, value in state.items()}


@jax.jit
def lives(alive: Any, attacks: Any, pool: Any, countdown: Any, low_line: Any) -> tuple[Any, Any, Any, Any]:
    """The live values of the defenders that the plugin reads (`JaxCheckpointRules.respawn_state`): how many are alive
    (R), their pool, the reinforcement countdown in ticks and whether it runs. `alive` is R x A, `attacks` (A) the
    attackers, `pool` and `countdown` the rules' own, `low_line` the pool from which the countdown runs."""
    return (alive & ~attacks[None, :]).sum(axis=1), pool, countdown, pool <= low_line


@jax.jit
def _take(  # noqa: PLR0917 - the live values of one tick
    s: Mapping[str, Any], tick: Any, receives: Any, alive: Any, pool: Any, countdown: Any, running: Any, deaths: Any
) -> dict[str, Any]:
    index = tick // round(HINT_PERIOD / TICK)
    shown = (index > s["index"])[:, None] & receives
    total = (alive + pool).astype(jnp.float32)[:, None]
    arrived = (s["pool"] == 0) & (pool > 0)
    before = s["countdown"][:, None]
    after = countdown[:, None]
    # A countdown that went up ended and restarted: it passed every announced value below where it was. A refill by a
    # capture would raise it too, and be read as a passed 0 here: the simulator has no capture in a level-1 stage, so
    # that case needs its own rule if one is ever added.
    crossed = (before >= jnp.asarray(_ABOVE)) & ((after > before) | (after <= jnp.asarray(_REACHED)))
    crossed &= (s["running"] & running)[:, None]
    passed = crossed.any(axis=-1)
    lowest = jnp.asarray(_VALUES, jnp.float32)[jnp.argmax(crossed, axis=-1)]
    return {
        "count": jnp.where(shown, total, s["count"]).astype(jnp.float32),
        "tick": jnp.where(shown, tick, s["tick"]),
        "feed_base": jnp.where(shown, deaths[:, None], s["feed_base"]).astype(jnp.int32),
        "index": jnp.maximum(s["index"], index),
        "countdown": jnp.where(running, countdown, 0).astype(jnp.int32),
        "running": running,
        "pool": pool.astype(jnp.int32),
        "countdown_hint": jnp.where(passed, lowest, s["countdown_hint"]).astype(jnp.float32),
        "countdown_tick": jnp.where(passed, tick, s["countdown_tick"]),
        "arrived_tick": jnp.where(arrived, tick, s["arrived_tick"]),
    }


def take(  # noqa: PLR0917 - the live values of one tick
    memory: Mapping[str, Any],
    *,
    tick: Any,
    receives: Any,
    alive: Any,
    pool: Any,
    countdown: Any,
    running: Any,
    feed_deaths: Any,
) -> dict[str, Any]:
    """`memory` with the live values of this tick: which learners `receives` a hint (R x L, the living ones), and for
    each round the enemies `alive`, the `pool` of lives, the reinforcement `countdown` in ticks and whether it is
    `running`, and `feed_deaths`, the enemy deaths the kill feed shows now."""
    state = {name: memory[f"hint.{name}"] for name in _STATE}
    new = _take(state, jnp.asarray(tick, jnp.int32), receives, alive, pool, countdown, running, feed_deaths)
    return {**memory, **{f"hint.{name}": value for name, value in new.items()}}


@jax.jit
def _reading(s: Mapping[str, Any], tick: Any, deaths: Any) -> dict[str, Any]:
    shape = s["count"].shape

    def ago(since: Any) -> Any:
        seen = (tick - since).astype(jnp.float32) * TICK
        return jnp.where(since >= 0, jnp.minimum(seen, NEVER_AGO), NEVER_AGO).astype(jnp.float32)

    def each(value: Any) -> Any:
        return jnp.broadcast_to(value[:, None], shape)

    return {
        "enemy_alive_count": s["count"],
        "enemy_hint_age": ago(s["tick"]),
        "enemy_deaths_since_hint": jnp.maximum(deaths[:, None] - s["feed_base"], 0).astype(jnp.float32),
        "reinforce_hint": each(s["countdown_hint"]),
        "reinforce_hint_age": each(ago(s["countdown_tick"])),
        "reinforce_arrived_ago": each(ago(s["arrived_tick"])),
    }


def reading(memory: Mapping[str, Any], *, tick: Any, feed_deaths: Any) -> dict[str, Any]:
    """The inputs of the observation at `tick` (R x L), given the enemy deaths (R) the kill feed shows now."""
    return _reading({name: memory[f"hint.{name}"] for name in _STATE}, jnp.asarray(tick, jnp.int32), feed_deaths)


def silent(shape: tuple[int, ...]) -> dict[str, np.ndarray[Any, Any]]:
    """The hint fields of a seat that is shown none: a hint that never came."""
    never, zero = np.full(shape, NEVER_AGO, np.float32), np.zeros(shape, np.float32)
    return {
        "enemy_hint_age": never,
        "enemy_deaths_since_hint": zero,
        "reinforce_hint": zero,
        "reinforce_hint_age": never,
        "reinforce_arrived_ago": never,
    }


__all__ = ["ANNOUNCED_COUNTDOWNS", "HINT_PERIOD", "NEVER_AGO", "lives", "reading", "setup", "silent", "take"]
