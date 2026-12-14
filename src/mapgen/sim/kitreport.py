"""The `kit` report event of the level contract: what a bot tells its team about its kit.

A bot reports its kit stats (explosives by kind, engagement class, armour class) at each spawn, each resupply and
each pickup that changes its kit. A throw is not a report: the reported counts stay as they were until the next
event. Each event has one loss draw. The commander reads an event `report_delay` seconds after it, unless it was
lost; a bot whose report was lost keeps its older report in the commander's view.

The layout of the stats is the one of level 1's ally kit columns (`level1contract.ALLY_KIT_WIDTH`): the explosive
counts in `explosive_use.KINDS` order, then the engagement class one-hot, then the armour class one-hot.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.level1contract import ALLY_KIT_WIDTH
from mapgen.sim.policy import ENGAGEMENT_CLASSES

KIT_REPORT_WIDTH: Final = ALLY_KIT_WIDTH
_COUNTS: Final = len(EXPLOSIVE_KINDS)
_CLASS_AT: Final = _COUNTS
_ARMOUR_AT: Final = _COUNTS + len(ENGAGEMENT_CLASSES)
# The stream of the loss draws, apart from the other report streams of the level-2 environment.
_LOSS_STREAM: Final = 5


def kit_stats(counts: Any, engagement: Sequence[int], armour: Sequence[int]) -> np.ndarray[Any, Any]:
    """R x P x `KIT_REPORT_WIDTH` float32: the kit stats of each bot. `counts` is R x P x len(KINDS) explosives held;
    `engagement` and `armour` are one index per bot into `ENGAGEMENT_CLASSES` and `ARMOUR_CLASSES`."""
    held = np.asarray(counts)
    rounds, players = held.shape[:2]
    stats = np.zeros((rounds, players, KIT_REPORT_WIDTH), np.float32)
    stats[..., :_COUNTS] = held
    bots = np.arange(players)
    stats[:, bots, _CLASS_AT + np.asarray(engagement, np.int64)] = 1.0
    stats[:, bots, _ARMOUR_AT + np.asarray(armour, np.int64)] = 1.0
    return stats


def reported_counts(stats: Any) -> np.ndarray[Any, Any]:
    """The explosive counts of kit stats, R x P x len(KINDS)."""
    return np.asarray(stats)[..., :_COUNTS]


def kit_events(before: Any, after: Any, spawned: Any, resupplied: Any) -> np.ndarray[Any, Any]:
    """R x P: the bots that send a `kit` report now. A spawn or a resupply sends one; so does a change of the kit
    that is not only spent explosives, that is a pickup: a count that grew, or another engagement or armour class."""
    old, new = np.asarray(before), np.asarray(after)
    grew = (reported_counts(new) > reported_counts(old)).any(axis=-1)
    swapped = (new[..., _COUNTS:] != old[..., _COUNTS:]).any(axis=-1)
    events: np.ndarray[Any, Any] = np.asarray(spawned, bool) | np.asarray(resupplied, bool) | grew | swapped
    return events


@dataclass
class KitReports:
    """One side's `kit` report events and what its commander got of them.

    `seed` and `side` (0 attack, 1 defend) seed the loss draws: the draw of each event comes from the stream of its
    batch of events, which is the index of the call to `send` that queued it."""

    seed: int
    side: int
    rounds: int
    players: int
    # The kit each bot had at its last `send`, to tell a pickup from a throw; None before the first.
    kit: np.ndarray[Any, Any] | None = None
    # Events not yet delivered: (time, R x P sent and not lost, R x P x width stats), oldest first.
    queue: list[tuple[float, np.ndarray[Any, Any], np.ndarray[Any, Any]]] = field(default_factory=list)
    batches: int = 0
    delivered: np.ndarray[Any, Any] = field(init=False)

    def __post_init__(self) -> None:
        self.delivered = np.zeros((self.rounds, self.players, KIT_REPORT_WIDTH), np.float32)

    def send(self, time: float, stats: Any, spawned: Any, resupplied: Any, drop: float) -> np.ndarray[Any, Any]:
        """Queue the events of the bots whose kit report goes out at `time`; returns which bots sent one. A bot
        sends one at its first call (its spawn). Each event is lost with the chance `drop`."""
        now = np.asarray(stats, np.float32)
        sent = np.ones(now.shape[:2], bool) if self.kit is None else kit_events(self.kit, now, spawned, resupplied)
        self.kit = now.copy()
        if sent.any():
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, _LOSS_STREAM, self.side, self.batches]))
            lost = rng.random(sent.shape) < drop
            self.queue.append((time, sent & ~lost, now.copy()))
        self.batches += 1
        return sent

    def deliver(self, now: float, delay: float) -> np.ndarray[Any, Any]:
        """The commander's view at `now`: each bot's last report that was sent `delay` seconds ago or earlier and
        not lost; zeros for a bot with none yet."""
        while self.queue and self.queue[0][0] + delay <= now + 1e-6:
            _, kept, stats = self.queue.pop(0)
            self.delivered = np.where(kept[..., None], stats, self.delivered)
        return self.delivered


__all__ = ["KIT_REPORT_WIDTH", "KitReports", "kit_events", "kit_stats", "reported_counts"]
