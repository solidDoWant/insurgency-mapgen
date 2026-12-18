"""What a player learns of the enemy team's respawns on our servers (`bm2_respawn`), kept for level 1's observation.

Nothing on the scoreboard or the HUD shows the enemy team's size. The plugin prints a hint every `HINT_PERIOD`
seconds, "Total enemies alive: N", where N is the enemies alive plus the lives left in their pool. Deaths show in the
kill feed. While the pool is low a countdown runs, and the plugin announces "enemies reinforce in N" at
`ANNOUNCED_COUNTDOWNS`, and "enemy reinforcements arrived" when a reinforcement came to an empty pool. The sources
are the "Total enemies alive hint" and "Reinforcement waves" rows of `docs/design/game-mechanics.md` (the plugin's
`Timer_Enemies_Remaining` and `Timer_EnemyReinforce`, and the operator's in-game check of the servers).

`EnemyHints` holds the last hint of each round and the last announcements, from the live values the host reads at each
step. It gives them to the observation only with the age they have; it never shows a live value."""

from __future__ import annotations

import math
from typing import Any, Final

import numpy as np

from mapgen.sim.constants import TICK

HINT_PERIOD: Final = 30.0  # seconds between two "Total enemies alive" hints
# The seconds left that the plugin announces: 140 s, 70 s, and every second from 10 s to 0.
ANNOUNCED_COUNTDOWNS: Final = (140, 70, *range(10, -1, -1))
NEVER_AGO: Final = 600.0  # the age shown for a hint or an announcement that has not come yet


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

    @staticmethod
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
