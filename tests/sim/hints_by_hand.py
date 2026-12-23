"""The rules of `mapgen.sim.level1hints` as the host played them, the reference of its tests, and `Compiled`, the
compiled functions behind the same calls."""

from __future__ import annotations

import math
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim import level1hints
from mapgen.sim.constants import TICK
from mapgen.sim.level1hints import ANNOUNCED_COUNTDOWNS, HINT_PERIOD, NEVER_AGO


class EnemyHints:
    """The last hints of each of `rounds` rounds and `learners` learners. Call `update` once per step with the live
    values. The plugin shows the "Total enemies alive" hint to the living players only, so a learner has its own
    last hint (R x L): one that was dead at a hint keeps its older one."""

    def __init__(self, rounds: int, learners: int) -> None:
        self.count = np.zeros((rounds, learners), np.float32)
        self.tick = np.full((rounds, learners), -1, np.int64)
        # The kill-feed death count of the enemy team as the feed showed it at the hint.
        self.feed_base = np.zeros((rounds, learners), np.int64)
        self._hint_index = -1
        self._countdown = np.full(rounds, np.nan)
        self._pool = np.full(rounds, -1, np.int64)
        self.countdown_hint = np.zeros(rounds, np.float32)
        self.countdown_tick = np.full(rounds, -1, np.int64)
        self.arrived_tick = np.full(rounds, -1, np.int64)

    def update(
        self,
        tick: int,
        *,
        receives: np.ndarray[Any, Any],
        alive: np.ndarray[Any, Any],
        pool: np.ndarray[Any, Any],
        countdown: np.ndarray[Any, Any],
        running: np.ndarray[Any, Any],
        feed_deaths: np.ndarray[Any, Any],
    ) -> None:
        """Take the live values of this tick: which learners `receives` a hint (R x L, the living ones), enemies
        `alive`, the `pool` of lives, the reinforcement `countdown` in seconds and whether it `running`, and
        `feed_deaths`, the enemy deaths the kill feed shows now."""
        index = tick // round(HINT_PERIOD / TICK)
        if index > self._hint_index:
            self._hint_index = index
            self.count = np.where(receives, (alive + pool)[:, None], self.count).astype(np.float32)
            self.tick = np.where(receives, tick, self.tick)
            self.feed_base = np.where(receives, feed_deaths[:, None], self.feed_base).astype(np.int64)
        arrived = (self._pool == 0) & (pool > 0)
        self.arrived_tick = np.where(arrived, tick, self.arrived_tick)
        now = np.where(running, countdown, np.nan)
        for r in range(len(now)):
            before, after = self._countdown[r], now[r]
            if math.isnan(before) or math.isnan(after):
                continue
            # A countdown that went up ended and restarted: it passed every announced value below where it was. A
            # refill by a capture would raise it too, and be read as a passed 0 here: the simulator has no capture in
            # a level-1 stage, so that case needs its own rule if one is ever added.
            restarted = after > before
            crossed = [v for v in ANNOUNCED_COUNTDOWNS if v < before and (restarted or v >= after)]
            if crossed:
                self.countdown_hint[r], self.countdown_tick[r] = min(crossed), tick
        self._countdown, self._pool = now, pool.astype(np.int64)

    def reading(self, tick: int, feed_deaths: np.ndarray[Any, Any]) -> dict[str, np.ndarray[Any, Any]]:
        """The inputs of the observation at `tick` (R x L), given the enemy deaths the kill feed shows now."""
        shape = self.count.shape

        def ago(since: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            seen = (tick - since) * TICK
            return np.where(since >= 0, np.minimum(seen, NEVER_AGO), NEVER_AGO).astype(np.float32)

        def each(value: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            return np.broadcast_to(value[:, None], shape)

        return {
            "enemy_alive_count": self.count,
            "enemy_hint_age": ago(self.tick),
            "enemy_deaths_since_hint": np.maximum(feed_deaths[:, None] - self.feed_base, 0).astype(np.float32),
            "reinforce_hint": each(self.countdown_hint),
            "reinforce_hint_age": each(ago(self.countdown_tick)),
            "reinforce_arrived_ago": each(ago(self.arrived_tick)),
        }


class Compiled:
    """`level1hints` with the calls of `EnemyHints`."""

    def __init__(self, rounds: int, learners: int) -> None:
        self.memory: dict[str, Any] = level1hints.setup(rounds, learners)

    def update(
        self,
        tick: int,
        *,
        receives: np.ndarray[Any, Any],
        alive: np.ndarray[Any, Any],
        pool: np.ndarray[Any, Any],
        countdown: np.ndarray[Any, Any],
        running: np.ndarray[Any, Any],
        feed_deaths: np.ndarray[Any, Any],
    ) -> None:
        """`countdown` in seconds, as the plugin's: the compiled rules take whole ticks."""
        ticks = np.rint(np.where(running, countdown, 0.0) / TICK).astype(np.int32)
        self.memory = level1hints.take(
            self.memory,
            tick=tick,
            receives=jnp.asarray(receives),
            alive=jnp.asarray(alive),
            pool=jnp.asarray(pool),
            countdown=jnp.asarray(ticks),
            running=jnp.asarray(running),
            feed_deaths=jnp.asarray(feed_deaths),
        )

    def reading(self, tick: int, feed_deaths: np.ndarray[Any, Any]) -> dict[str, np.ndarray[Any, Any]]:
        got = level1hints.reading(self.memory, tick=tick, feed_deaths=jnp.asarray(feed_deaths))
        return {name: np.asarray(value) for name, value in got.items()}

    @property
    def countdown_hint(self) -> np.ndarray[Any, Any]:
        return np.asarray(self.memory["hint.countdown_hint"])
