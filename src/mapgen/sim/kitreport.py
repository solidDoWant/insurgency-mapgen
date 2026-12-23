"""The `kit` report event of the level contract: what a bot tells its team about its kit.

A bot reports its kit stats (explosives by kind, engagement class, armour class) at each spawn, each resupply and
each pickup that changes its kit. A throw is not a report: the reported counts stay as they were until the next
event. Each event has one loss draw. Each reader (such as level 2's commander) reads an event its own delay after
it, unless it was lost; a bot whose report was lost keeps its older report in that reader's view.

The layout of the stats: the explosive
counts in `explosive_use.ALL_KINDS` order, then the engagement class one-hot, a flag for night vision goggles and the
armour class one-hot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.policy import ENGAGEMENT_CLASSES

# The kinds a report counts, in the order of the explosives hook's counts with fire on.
REPORTED_KINDS: Final = ALL_KINDS
KIT_REPORT_WIDTH: Final = len(REPORTED_KINDS) + len(ENGAGEMENT_CLASSES) + 1 + len(ARMOUR_CLASSES)
_COUNTS: Final = len(REPORTED_KINDS)
_CLASS_AT: Final = _COUNTS
NIGHT_VISION_AT: Final = _COUNTS + len(ENGAGEMENT_CLASSES)
_ARMOUR_AT: Final = NIGHT_VISION_AT + 1
# The stream of the loss draws, apart from the other seeded streams of the level-2 environment and its exam.
_LOSS_STREAM: Final = 6
# The reader of the events that level 2's commander is.
COMMANDER: Final = "commander"
# The reader of the events that level 1's ally known flag and report age are, after the share delay of the team channel.
ALLIES: Final = "allies"


def loss_draw(seed: int, side: int, batch: int, shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """The uniform draws of the events that the call `batch` of `KitReports.send` queues."""
    # The last element is never zero: `SeedSequence` drops trailing zeros, which would merge streams.
    entropy = [seed, _LOSS_STREAM, side + 1, batch + 1]
    return np.random.default_rng(np.random.SeedSequence(entropy)).random(shape)


def kit_stats(counts: Any, engagement: Any, armour: Any, night_vision: Any = False) -> np.ndarray[Any, Any]:
    """R x P x `KIT_REPORT_WIDTH` float32: the kit stats of each bot. `counts` is R x P x K explosives held, by
    the first K of `REPORTED_KINDS` (a batch without fire counts no fire kinds, which then read 0);
    `engagement` is one index per bot into `ENGAGEMENT_CLASSES`, -1 for a gun with no class, `armour` one into
    `ARMOUR_CLASSES`, and `night_vision` says whether the bot has goggles; each can be R x P for a kit that changes."""
    held = np.asarray(counts)
    rounds, players = held.shape[:2]
    stats = np.zeros((rounds, players, KIT_REPORT_WIDTH), np.float32)
    stats[..., : held.shape[-1]] = held
    bots = np.arange(players)
    guns = np.broadcast_to(np.asarray(engagement, np.int64), (rounds, players))
    stats[..., _CLASS_AT:NIGHT_VISION_AT] = guns[..., None] == np.arange(len(ENGAGEMENT_CLASSES))
    stats[..., NIGHT_VISION_AT] = night_vision
    worn = np.broadcast_to(np.asarray(armour, np.int64), (rounds, players))
    stats[np.arange(rounds)[:, None], bots[None, :], _ARMOUR_AT + worn] = 1.0
    return stats


def kit_stats_of(counts: Any, engagement: Any, armour: Any, night_vision: Any) -> Any:
    """`kit_stats` for one round on the device: P x `KIT_REPORT_WIDTH`, every argument without its axis of rounds."""
    held = counts.astype(jnp.float32)
    guns = jax.nn.one_hot(engagement, len(ENGAGEMENT_CLASSES), dtype=jnp.float32)
    worn = jax.nn.one_hot(armour, len(ARMOUR_CLASSES), dtype=jnp.float32)
    room = jnp.zeros((held.shape[0], _COUNTS - held.shape[1]), jnp.float32)
    return jnp.concatenate([held, room, guns, night_vision.astype(jnp.float32)[:, None], worn], axis=1)


def reported_counts(stats: Any) -> np.ndarray[Any, Any]:
    """The explosive counts of kit stats, R x P x len(REPORTED_KINDS)."""
    return np.asarray(stats)[..., :_COUNTS]


def kit_events(before: Any, after: Any, spawned: Any, resupplied: Any) -> np.ndarray[Any, Any]:
    """R x P: the bots that send a `kit` report now. A spawn or a resupply sends one; so does a change of the kit
    that is not only spent explosives, that is a pickup: a count that grew, another engagement or armour class, or
    goggles."""
    old, new = np.asarray(before), np.asarray(after)
    grew = (reported_counts(new) > reported_counts(old)).any(axis=-1)
    swapped = (new[..., _COUNTS:] != old[..., _COUNTS:]).any(axis=-1)
    events: np.ndarray[Any, Any] = np.asarray(spawned, bool) | np.asarray(resupplied, bool) | grew | swapped
    return events


@dataclass
class _Reader:
    """How far one reader of the events got: the index of its next event (counted from the first ever queued) and
    each bot's last report it got, zeros for a bot with none yet. `sent_at` is when that report was sent, -1 for a bot
    with none yet."""

    cursor: int
    delivered: np.ndarray[Any, Any]
    sent_at: np.ndarray[Any, Any]


@dataclass
class KitReports:
    """One side's `kit` report events and what each of its readers got of them.

    Each event has one loss draw, made when it is sent; every reader sees the same events with the same losses,
    each after its own delay and from its own cursor. An event leaves the queue once every reader is past it.
    `seed` and `side` (0 attack, 1 defend) seed the loss draws: the draw of each event comes from the stream of its
    batch of events, which is the index of the call to `send` that queued it."""

    seed: int
    side: int
    rounds: int
    players: int
    readers: tuple[str, ...] = (COMMANDER,)
    # The kit each bot had at its last `send`, to tell a pickup from a throw; None before the first.
    kit: np.ndarray[Any, Any] | None = None
    # Events not every reader got yet: (time, R x P sent and not lost, R x P x width stats), oldest first.
    queue: list[tuple[float, np.ndarray[Any, Any], np.ndarray[Any, Any]]] = field(default_factory=list)
    # The index of `queue[0]`, counted from the first event ever queued.
    first: int = 0
    batches: int = 0
    views: dict[str, _Reader] = field(init=False)

    def __post_init__(self) -> None:
        shape = (self.rounds, self.players, KIT_REPORT_WIDTH)
        self.views = {name: _Reader(0, np.zeros(shape, np.float32), np.full(shape[:2], -1.0)) for name in self.readers}

    def send(self, time: float, stats: Any, spawned: Any, resupplied: Any, drop: float) -> np.ndarray[Any, Any]:
        """Queue the events of the bots whose kit report goes out at `time`; returns which bots sent one. A bot
        sends one at its first call (its spawn). Each event is lost with the chance `drop`."""
        now = np.asarray(stats, np.float32)
        sent = np.ones(now.shape[:2], bool) if self.kit is None else kit_events(self.kit, now, spawned, resupplied)
        self.kit = now.copy()
        if sent.any():
            lost = loss_draw(self.seed, self.side, self.batches, sent.shape) < drop
            self.queue.append((time, sent & ~lost, now.copy()))
        self.batches += 1
        return sent

    def deliver(self, reader: str, now: float, delay: float) -> np.ndarray[Any, Any]:
        """`reader`'s view at `now`: each bot's last report that was sent `delay` seconds ago or earlier and not
        lost; zeros for a bot with none yet."""
        view = self.views[reader]
        while view.cursor < self.first + len(self.queue):
            time, kept, stats = self.queue[view.cursor - self.first]
            if time + delay > now + 1e-6:
                break
            view.delivered = np.where(kept[..., None], stats, view.delivered)
            view.sent_at = np.where(kept, time, view.sent_at)
            view.cursor += 1
        done = min(v.cursor for v in self.views.values()) - self.first
        if done > 0:
            del self.queue[:done]
            self.first += done
        return view.delivered

    def known(self, reader: str) -> np.ndarray[Any, Any]:
        """R x P: whether `reader` got a report of the bot yet, as of its last `deliver`."""
        known: np.ndarray[Any, Any] = self.views[reader].sent_at >= 0.0
        return known

    def report_age(self, reader: str, now: float) -> np.ndarray[Any, Any]:
        """R x P: the seconds since the report in `reader`'s view was sent; 0 for a bot with none yet."""
        sent = self.views[reader].sent_at
        age: np.ndarray[Any, Any] = np.where(sent >= 0.0, now - sent, 0.0)
        return age

    def save(self, arrays: dict[str, np.ndarray[Any, Any]], prefix: str) -> dict[str, Any]:
        """Put the arrays of this state into `arrays` under `prefix`; returns the rest, JSON-ready."""
        if self.kit is not None:
            arrays[f"{prefix}.kit"] = self.kit.copy()
        for i, (_, kept, stats) in enumerate(self.queue):
            arrays[f"{prefix}.queue.{i}.kept"], arrays[f"{prefix}.queue.{i}.stats"] = kept.copy(), stats.copy()
        cursors = {}
        for name in self.readers:
            arrays[f"{prefix}.reader.{name}.delivered"] = self.views[name].delivered.copy()
            arrays[f"{prefix}.reader.{name}.sent_at"] = self.views[name].sent_at.copy()
            cursors[name] = self.views[name].cursor
        return {
            "batches": self.batches,
            "first": self.first,
            "times": [t for t, _, _ in self.queue],
            "kit": self.kit is not None,
            "cursors": cursors,
        }

    def load(self, arrays: dict[str, np.ndarray[Any, Any]], prefix: str, info: dict[str, Any]) -> None:
        """Restore the state `save` wrote."""
        self.kit = arrays[f"{prefix}.kit"].copy() if info["kit"] else None
        self.batches, self.first = int(info["batches"]), int(info["first"])
        self.queue = [
            (float(t), arrays[f"{prefix}.queue.{i}.kept"].copy(), arrays[f"{prefix}.queue.{i}.stats"].copy())
            for i, t in enumerate(info["times"])
        ]
        for name in self.readers:
            delivered = arrays[f"{prefix}.reader.{name}.delivered"].copy()
            sent_at = arrays[f"{prefix}.reader.{name}.sent_at"].copy()
            self.views[name] = _Reader(int(info["cursors"][name]), delivered, sent_at)


__all__ = [
    "ALLIES",
    "COMMANDER",
    "KIT_REPORT_WIDTH",
    "NIGHT_VISION_AT",
    "REPORTED_KINDS",
    "KitReports",
    "kit_events",
    "kit_stats",
    "kit_stats_of",
    "loss_draw",
    "reported_counts",
]
