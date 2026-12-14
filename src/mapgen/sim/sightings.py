"""Sighting events: what a commander learns of the enemy from its bots (`docs/design/level-contract.md`, "Status
up").

A bot queues one event at each tick in which it first sees an enemy, or sees it again after it lost it, with the
position of that enemy at that tick. The event reaches the commander `report_delay` seconds later, unless
`report_drop` loses it. The loss is one draw per event, made when the event is queued, so delivery reads nothing of
the reporter after the sighting: a bot that dies after it saw an enemy still gets its report through.

The commander reads the queue two ways. `sees_enemy` marks each bot with an event delivered since the last decision.
The known-enemy tokens are the newest `KNOWN_ENEMY_SLOTS` delivered events, one token per event (a player has no
enemy id, so events of one enemy are not merged), with ages up to `KNOWN_ENEMY_MAX_AGE`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final, NamedTuple

import numpy as np

# The delivered events a commander holds as tokens, newest first.
KNOWN_ENEMY_SLOTS: Final = 16
# Seconds after the sighting at which an event leaves the tokens. A starting value.
KNOWN_ENEMY_MAX_AGE: Final = 30.0
# The stream of the loss draws, apart from the other draws of the level-2 environment (2 to 6).
_DROP_STREAM: Final = 7


class KnownEnemies(NamedTuple):
    """The known-enemy tokens of one side, R x `KNOWN_ENEMY_SLOTS` (position R x slots x 3), newest first. A
    padded slot has `known` 0 and zeros elsewhere."""

    known: np.ndarray[Any, Any]  # bool
    reporter: np.ndarray[Any, Any]  # int32: the index of the reporting bot among the side's players
    position: np.ndarray[Any, Any]  # float32: where the reporter saw the enemy
    age: np.ndarray[Any, Any]  # float32: seconds since the sighting


@dataclass
class SightingQueue:
    """The sighting events of one side's bots, for each of `rounds` rounds, oldest first."""

    rounds: int
    players: int
    seed: int
    side: int  # 0 for the attackers, 1 for the defenders: part of the loss draws' seed
    # Each round's events that survived the loss draw: (time, reporter, x, y, z).
    events: list[list[tuple[float, int, float, float, float]]] = field(default_factory=list)
    # How many events each round has queued, lost ones included: the index of the next event's draw.
    counts: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0, np.int64))
    # R x P x E: the enemies each bot saw on the last tick.
    last_sight: np.ndarray[Any, Any] | None = None

    def __post_init__(self) -> None:
        if not self.events:
            self.events = [[] for _ in range(self.rounds)]
        if len(self.counts) != self.rounds:
            self.counts = np.zeros(self.rounds, np.int64)

    def record(
        self, time: float, sight: np.ndarray[Any, Any], enemy_positions: np.ndarray[Any, Any], drop: float
    ) -> None:
        """Queue this tick's events. `sight` (R x P x E) is the enemies each bot sees now and `enemy_positions`
        (R x E x 3) where they are; each new pair is one event, in round, reporter and enemy order."""
        sight = np.asarray(sight, bool)
        last = np.zeros_like(sight) if self.last_sight is None else self.last_sight
        self.last_sight = sight.copy()
        for r, p, e in np.argwhere(sight & ~last):
            index = int(self.counts[r])
            self.counts[r] += 1
            if drop > 0.0:
                entropy = [self.seed, _DROP_STREAM, self.side, int(r), index]
                rng = np.random.default_rng(np.random.SeedSequence(entropy))
                if rng.random() < drop:
                    continue
            x, y, z = (float(v) for v in enemy_positions[r, e])
            self.events[r].append((time, int(p), x, y, z))

    def prune(self, now: float, delay: float, after: float) -> None:
        """Forget the events that no reader needs again: older than `KNOWN_ENEMY_MAX_AGE` plus `delay`, so out of
        the tokens, and delivered by `after` (the side's last decision), so out of `sees_enemy` too."""
        for r, events in enumerate(self.events):
            self.events[r] = [
                event
                for event in events
                if now - event[0] <= KNOWN_ENEMY_MAX_AGE + delay + 1e-6 or event[0] + delay > after + 1e-6
            ]

    def sees_enemy(self, after: float, now: float, delay: float) -> np.ndarray[Any, Any]:
        """R x P: whether an event of each bot was delivered after `after` and by `now`."""
        out = np.zeros((self.rounds, self.players), bool)
        for r, events in enumerate(self.events):
            for time, reporter, *_ in events:
                if after + 1e-6 < time + delay <= now + 1e-6:
                    out[r, reporter] = True
        return out

    def known_enemies(self, now: float, delay: float) -> KnownEnemies:
        """The tokens at `now`: the newest delivered events no older than `KNOWN_ENEMY_MAX_AGE`."""
        shape = (self.rounds, KNOWN_ENEMY_SLOTS)
        known, reporter = np.zeros(shape, bool), np.zeros(shape, np.int32)
        position, age = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
        for r, events in enumerate(self.events):
            slot = 0
            # The events are queued in time order, so the newest come last.
            for time, who, x, y, z in reversed(events):
                if slot == KNOWN_ENEMY_SLOTS:
                    break
                if now - time > KNOWN_ENEMY_MAX_AGE + 1e-6:
                    break
                if time + delay > now + 1e-6:
                    continue
                known[r, slot], reporter[r, slot] = True, who
                position[r, slot], age[r, slot] = (x, y, z), now - time
                slot += 1
        return KnownEnemies(known, reporter, position, age)

    def to_arrays(self, prefix: str) -> dict[str, np.ndarray[Any, Any]]:
        """The queue as arrays, for a saved round state."""
        rows = [(r, *event) for r, events in enumerate(self.events) for event in events]
        table = np.asarray(rows, np.float64).reshape(len(rows), 6)
        arrays = {f"{prefix}.events": table, f"{prefix}.counts": self.counts.copy()}
        if self.last_sight is not None:
            arrays[f"{prefix}.last_sight"] = self.last_sight.copy()
        return arrays

    def load_arrays(self, arrays: dict[str, np.ndarray[Any, Any]], prefix: str) -> None:
        """Go on from `to_arrays`."""
        self.events = [[] for _ in range(self.rounds)]
        for r, time, who, x, y, z in arrays[f"{prefix}.events"]:
            self.events[int(r)].append((float(time), int(who), float(x), float(y), float(z)))
        self.counts = arrays[f"{prefix}.counts"].astype(np.int64).copy()
        last = arrays.get(f"{prefix}.last_sight")
        self.last_sight = None if last is None else last.astype(bool).copy()
