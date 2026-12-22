"""The dropped items each level-1 bot knows of: up to `SLOTS` slots made only from what the bot itself saw.

With `Level1Config.contract` on, each team has one `KnownItems` memory that holds R x L slot lists: one list for each
bot of each round, and no list is shared between bots. A slot is made only when the bot sees an
item (`KnownItems.see_items`), or sees an agent die or swap a weapon (`KnownItems.see_drop`). Teammates do not share
item sightings: no game channel carries them, so each bot's memory is fed by its own sight alone.

What a slot holds is what the bot saw, never the world's item:

- the position where the bot last saw the item. For an item it saw fall, that is where it saw the owner die or swap,
  not where the item came to rest; the position moves only when the bot sees the item itself;
- the kind (firearm or grenade), the firearm's class row (engagement class and kit numbers, never an item id) and
  the grenade kind (one-hot over the order schema's utility kinds; a firearm and a free row show none);
- the firearm's fill: exact for the bot's own drop, else `fill_prior` less the rounds the bot saw the owner fire
  since its last seen reload, over the gun's magazine, clipped to [0, 1]. An item seen lying with no drop seen
  gets the prior;
- the grenade count: exact for its own drop, else 1;
- the `not found` mark that level 0's pickup sets. A marked slot is removed at the next decision
  (`KnownItems.decide`) unless the bot saw the item again before it, which clears the mark. Slots re-sort on every
  sighting, so a pickup names its item by the handle of the slot it chose (`KnownItems.ordered_item`, from the slot
  order the decision saw), and the mark goes to that item wherever its slot is by then.

A world index that a later item reuses is not the same item: when the bot sees the index of a slot farther than
`REUSE_DISTANCE` from where it remembered it, or holding another kind or gun, the slot's fill and count start again
from what a fresh sighting gives. Each slot carries a generation, new whenever a slot is made or starts again, and
the handle is the world index with that generation: a `not found` for a handle whose generation is gone (the index
now holds another item) marks nothing.

The slots in the observation are newest sighting first, then nearest, padded with empty slots. With more than
`SLOTS` items known, the oldest (then the farthest) is forgotten. The world's item index is the host's handle to
match a new sighting of the same item; it never reaches the observation.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from mapgen.sim.jaxdrops import FIREARM, FREE, GRENADE, PICKUP_RANGE
from mapgen.sim.ordercontract import UTILITY_FRAG, UTILITY_NAMES
from mapgen.sim.policy import ENGAGEMENT_CLASSES
from mapgen.sim.weapon_stats import LAYOUT as GUN_STATS

SLOTS: Final = 4
# Positions in the observation are relative to the bot and divided by this, in units.
POSITION_SCALE: Final = 128.0
# The item kinds a slot can show, one-hot in this order.
ITEM_KINDS: Final = ("firearm", "grenade")
# The grenade kinds a slot can show: the utility kinds of the shared order schema that are thrown, not fired.
GRENADE_KINDS: Final = tuple(k for k in UTILITY_NAMES[UTILITY_FRAG:] if k != "launcher")
# A firearm's class row: its engagement class (one-hot over `policy.ENGAGEMENT_CLASSES`), then its played stats
# (`weapon_stats.LAYOUT`).
CLASS_WIDTH: Final = len(ENGAGEMENT_CLASSES) + len(GUN_STATS)
# Units between the remembered and the seen place of a world index beyond which it is taken for another item. An item
# moves only when an agent swaps a gun into its index at the swapper's place, within the pickup range of the old one.
REUSE_DISTANCE: Final = PICKUP_RANGE
# The share of its magazine a gun dropped by another agent is believed to hold before any shot is counted. A starting
# value, not measured: the mean fill at death is to come from played rounds.
FILL_PRIOR: Final = 0.5

# The observation fields of the item slots, in order.
FIELDS: Final = (
    "item_known",
    "item_position",
    "item_seen_ago",
    "item_in_sight",
    "item_kind",
    "item_class",
    "item_fill",
    "item_grenade_kind",
    "item_count",
    "item_not_found",
)

# What a checkpoint trained with the contract on learned the item slots from: a change means retrain.
LAYOUT: Final = {
    "fields": list(FIELDS),
    "slots": SLOTS,
    "position_scale": POSITION_SCALE,
    "class_width": CLASS_WIDTH,
    "fill_prior": FILL_PRIOR,
    "item_kinds": list(ITEM_KINDS),
    "grenade_kinds": list(GRENADE_KINDS),
}


@dataclass(eq=False)
class _Slot:
    item: int  # the world item index: the host's handle, never observed
    position: tuple[float, ...]
    seen_at: float
    kind: int  # `jaxdrops.FIREARM` or `jaxdrops.GRENADE`
    gun: int
    fill: float
    grenade_kind: int  # an index into `GRENADE_KINDS`, -1 for none
    count: int
    gen: int  # new each time the slot is made or its belief starts again; part of the handle
    not_found: bool = False


class _Near:
    """The order of one bot's slots, as seen from `here`: newest sighting first, then nearest, then the world index so
    a tie has one order. The distances are kept, because every item in sight is seen again at every tick."""

    def __init__(self, here: np.ndarray[Any, Any]) -> None:
        self._here = here.tolist()
        self._gaps: dict[tuple[float, ...], float] = {}

    def rank(self, seen_at: float, position: tuple[float, ...], item: int) -> tuple[float, float, int]:
        gap = self._gaps.get(position)
        if gap is None:
            gap = self._gaps[position] = math.dist(position, self._here)
        return (-seen_at, gap, item)

    def key(self, slot: _Slot) -> tuple[float, float, int]:
        return self.rank(slot.seen_at, slot.position, slot.item)


@dataclass
class KnownItems:
    """The item memory of one team's bots: R rounds x L bots, each with its own slots.

    `class_rows` is G x width, the class row of each gun of the catalogue (`jaxdrops.ItemTables.gun` indexes it);
    `magazines` is G, each gun's magazine in rounds. `grenade_columns` names, for each column of the agents'
    grenade counts, its kind in `GRENADE_KINDS` (None: a kind the slot cannot show). `fill_prior` is the share of
    the magazine a dropped gun is believed to hold before any shot is counted."""

    rounds: int
    learners: int
    class_rows: np.ndarray[Any, Any]
    magazines: np.ndarray[Any, Any]
    grenade_columns: tuple[str | None, ...]
    fill_prior: float
    slots: list[list[list[_Slot]]] = field(init=False)
    # The item handle (world index, generation) in each observation slot when the last decision was made, R x L lists.
    decided: list[list[list[tuple[int, int]]]] = field(init=False)
    # The kind (`jaxdrops.FIREARM` or `GRENADE`) of each item in `decided`, in the same order.
    decided_kinds: list[list[list[int]]] = field(init=False)
    _gens: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if not 0.0 <= self.fill_prior <= 1.0:
            raise ValueError(f"fill_prior {self.fill_prior} is outside [0, 1]")
        if any(k is not None and k not in GRENADE_KINDS for k in self.grenade_columns):
            raise ValueError(f"grenade columns {self.grenade_columns} name a kind not in {GRENADE_KINDS}")
        self.slots = [[[] for _ in range(self.learners)] for _ in range(self.rounds)]
        self.decided = [[[] for _ in range(self.learners)] for _ in range(self.rounds)]
        self.decided_kinds = [[[] for _ in range(self.learners)] for _ in range(self.rounds)]

    def _new_gen(self) -> int:
        self._gens += 1
        return self._gens

    @property
    def class_width(self) -> int:
        return int(self.class_rows.shape[1])

    def _grenade_kind(self, column: int) -> int:
        if not 0 <= column < len(self.grenade_columns):
            return -1
        kind = self.grenade_columns[column]
        return -1 if kind is None else GRENADE_KINDS.index(kind)

    def _find(self, r: int, i: int, item: int) -> _Slot | None:
        return next((s for s in self.slots[r][i] if s.item == item), None)

    def _keep(self, r: int, i: int, slot: _Slot, near: _Near) -> None:
        """Add `slot`; when the bot then holds too many, its last one in the order of `near` goes."""
        mine = self.slots[r][i]
        mine.append(slot)
        if len(mine) > SLOTS:
            mine.remove(max(mine, key=near.key))

    def see_items(self, items: Any, visible: np.ndarray[Any, Any], positions: np.ndarray[Any, Any], now: float) -> None:
        """Each bot sees the items marked in `visible` (R x L x capacity, the sight test from its eye) of the world
        `items` (`jaxdrops.ItemTables` with R x capacity rows); `positions` is R x L x 3. A seen item updates its
        slot (position, kind, class and grenade kind; fill and count stay what the bot believed) and clears the
        `not found` mark, or makes a slot. Items not seen change nothing."""
        kinds, guns, grenades = (np.asarray(x).tolist() for x in (items.kind, items.gun, items.grenade_kind))
        spots = [[tuple(spot) for spot in row] for row in np.asarray(items.pos, np.float64).tolist()]
        hits = np.argwhere(np.asarray(visible, bool) & (np.asarray(items.kind)[:, None, :] != FREE)).tolist()
        for (r, i), group in itertools.groupby(hits, key=lambda hit: (hit[0], hit[1])):
            near = _Near(np.asarray(positions[r, i], np.float64))
            last: tuple[float, float, int] | None = None  # the rank of the full list's last slot, None when not known
            mine = self.slots[r][i]
            for _, _, n in group:
                where = spots[r][n]
                # Looked up each time: an item seen earlier in this loop can have pushed the slot out.
                slot = self._find(r, i, n)
                if slot is None and len(mine) == SLOTS:
                    last = last or max(map(near.key, mine))
                    if last < near.rank(now, where, n):
                        self._new_gen()  # it would go again at once: only its generation is used up
                        continue
                last = None
                k = kinds[r][n]
                g = guns[r][n] if k == FIREARM else 0
                nade = self._grenade_kind(grenades[r][n]) if k == GRENADE else -1
                fill = self.fill_prior if k == FIREARM else 0.0
                if slot is None:
                    self._keep(r, i, _Slot(n, where, now, k, g, fill, nade, 1, self._new_gen()), near)
                    continue
                moved = where != slot.position and math.dist(where, slot.position) > REUSE_DISTANCE
                if slot.kind != k or slot.gun != g or moved:
                    # The index holds another item than the one remembered: the belief starts again.
                    slot.fill, slot.count = fill, 1
                    slot.gen = self._new_gen()
                slot.position, slot.seen_at, slot.kind, slot.gun, slot.grenade_kind = where, now, k, g, nade
                slot.not_found = False
            mine.sort(key=near.key)

    def see_drop(
        self,
        r: int,
        i: int,
        dropped: list[int],
        *,
        items: Any,
        where: np.ndarray[Any, Any],
        now: float,
        here: np.ndarray[Any, Any],
        own: bool = False,
        rounds_seen_fired: int = 0,
    ) -> None:
        """Bot `i` of round `r` saw an agent die or swap a weapon at `where`, which dropped the world items
        `dropped`. Each gets a slot at `where` (not where the item rests). With `own`, the bot dropped them itself
        and knows the fill and count exactly; else the fill is the prior less `rounds_seen_fired` (the rounds it saw
        the owner fire since its last seen reload) over the gun's magazine, and the count is 1."""
        kind = np.asarray(items.kind)[r]
        near = _Near(np.asarray(here, np.float64))
        for n in dropped:
            k = int(kind[n])
            if k == FREE:
                continue
            g = int(np.asarray(items.gun)[r, n]) if k == FIREARM else 0
            fill, count = 0.0, 1
            if k == FIREARM:
                magazine = max(int(self.magazines[g]), 1)
                if own:
                    fill = float(np.asarray(items.rounds)[r, n]) / magazine
                else:
                    fill = self.fill_prior - rounds_seen_fired / magazine
                fill = float(np.clip(fill, 0.0, 1.0))
            elif own:
                count = int(np.asarray(items.count)[r, n])
            nade = self._grenade_kind(int(np.asarray(items.grenade_kind)[r, n])) if k == GRENADE else -1
            old = self._find(r, i, n)
            if old is not None:
                self.slots[r][i].remove(old)
            spot = tuple(np.asarray(where, np.float64).tolist())
            self._keep(r, i, _Slot(n, spot, now, k, g, fill, nade, count, self._new_gen()), near)
        self.slots[r][i].sort(key=near.key)

    def ordered_item(self, r: int, i: int, slot: int) -> tuple[int, int] | None:
        """The handle `(item, gen)` of the item in observation slot `slot` of bot `i` in round `r` as the last
        decision saw it (None: an empty slot). A pickup order keeps this handle, not the slot number."""
        handles = self.decided[r][i]
        return handles[slot] if 0 <= slot < len(handles) else None

    def ordered_kind(self, r: int, i: int, slot: int) -> int | None:
        """The kind (`jaxdrops.FIREARM` or `GRENADE`) of the item in observation slot `slot`, as `ordered_item` sees
        it (None: an empty slot)."""
        kinds = self.decided_kinds[r][i]
        return kinds[slot] if 0 <= slot < len(kinds) else None

    def mark_not_found(self, r: int, i: int, handle: tuple[int, int] | None) -> None:
        """Level 0 reports "not found" for the item with `handle` (from `ordered_item`) of bot `i` in round `r`. An
        item the bot no longer remembers, or whose world index now holds another item (another generation), is not
        marked."""
        slot = None if handle is None else self._find(r, i, handle[0])
        if slot is not None and handle is not None and slot.gen == handle[1]:
            slot.not_found = True

    def decide(self) -> None:
        """A decision: the slot order that the decision saw is kept for `ordered_item`, then every slot still marked
        `not found` (the item was not seen again since the mark) is removed."""
        for r, row in enumerate(self.slots):
            for i, mine in enumerate(row):
                self.decided[r][i] = [(s.item, s.gen) for s in mine]
                self.decided_kinds[r][i] = [s.kind for s in mine]
                row[i] = [s for s in mine if not s.not_found]

    def pickup_mask(self) -> np.ndarray[Any, Any]:
        """R x L x `SLOTS`: the slots a pickup may name (the used ones)."""
        out = np.zeros((self.rounds, self.learners, SLOTS), bool)
        for r, row in enumerate(self.slots):
            for i, mine in enumerate(row):
                out[r, i, : len(mine)] = True
        return out

    def seen_since(self, moment: float) -> np.ndarray[Any, Any]:
        """R x L x `SLOTS`: the items the bot saw at `moment` or later."""
        out = np.zeros((self.rounds, self.learners, SLOTS), bool)
        for r, row in enumerate(self.slots):
            for i, mine in enumerate(row):
                out[r, i, : len(mine)] = [s.seen_at >= moment for s in mine]
        return out

    def rows(
        self, positions: np.ndarray[Any, Any], now: float, in_sight: np.ndarray[Any, Any] | None = None
    ) -> dict[str, np.ndarray[Any, Any]]:
        """The observation fields (`FIELDS`) for bots at `positions` (R x L x 3) at game second `now`. `in_sight`
        (R x L x `SLOTS`, the sight test from each eye to each slot's item now) fills `item_in_sight`; None is
        none in sight."""
        rounds, learners = self.rounds, self.learners
        f = np.float32
        out = {
            "item_known": np.zeros((rounds, learners, SLOTS), f),
            "item_position": np.zeros((rounds, learners, SLOTS, 3), f),
            "item_seen_ago": np.zeros((rounds, learners, SLOTS), f),
            "item_in_sight": np.zeros((rounds, learners, SLOTS), f),
            "item_kind": np.zeros((rounds, learners, SLOTS, len(ITEM_KINDS)), f),
            "item_class": np.zeros((rounds, learners, SLOTS, self.class_width), f),
            "item_fill": np.zeros((rounds, learners, SLOTS), f),
            "item_grenade_kind": np.zeros((rounds, learners, SLOTS, len(GRENADE_KINDS)), f),
            "item_count": np.zeros((rounds, learners, SLOTS), f),
            "item_not_found": np.zeros((rounds, learners, SLOTS), f),
        }
        sight = np.zeros((rounds, learners, SLOTS), bool) if in_sight is None else np.asarray(in_sight, bool)
        for r, row in enumerate(self.slots):
            for i, mine in enumerate(row):
                if not mine:
                    continue
                here = np.asarray(positions[r, i], np.float64)
                spots = np.array([slot.position for slot in mine])
                out["item_position"][r, i, : len(mine)] = (spots - here) / POSITION_SCALE
                for s, slot in enumerate(mine):
                    out["item_known"][r, i, s] = 1.0
                    out["item_seen_ago"][r, i, s] = max(now - slot.seen_at, 0.0)
                    out["item_in_sight"][r, i, s] = float(sight[r, i, s])
                    out["item_not_found"][r, i, s] = float(slot.not_found)
                    if slot.kind == FIREARM:
                        out["item_kind"][r, i, s, 0] = 1.0
                        out["item_class"][r, i, s] = self.class_rows[slot.gun]
                        out["item_fill"][r, i, s] = slot.fill
                    else:
                        out["item_kind"][r, i, s, 1] = 1.0
                        out["item_count"][r, i, s] = slot.count
                        if slot.grenade_kind >= 0:
                            out["item_grenade_kind"][r, i, s, slot.grenade_kind] = 1.0
        return out


__all__ = [
    "CLASS_WIDTH",
    "FIELDS",
    "FILL_PRIOR",
    "GRENADE_KINDS",
    "ITEM_KINDS",
    "LAYOUT",
    "POSITION_SCALE",
    "REUSE_DISTANCE",
    "SLOTS",
    "KnownItems",
    "RepeatedPickups",
]


class RepeatedPickups:
    """Counts the pickup orders given at a spot where the same bot's pickup just ended `not found`.

    A `not found` marks a spot. A later pickup order of the same bot (a new order, not the held one given again
    at the next decision) within `radius` of the spot, at most `window` seconds after the `not found`, with no
    sighting of an item near the spot since, is a repeated pickup. Information only: no pass rule reads the count.
    Keys are `(team, round, bot)`.
    """

    def __init__(self, radius: float = PICKUP_RANGE, window: float = 30.0) -> None:
        self.radius, self.window = radius, window
        self.orders = 0
        self.repeated = 0
        self._held: dict[tuple[int, int, int], tuple[int, int]] = {}
        self._spots: dict[tuple[int, int, int], list[tuple[np.ndarray[Any, Any], float]]] = {}

    def order(self, key: tuple[int, int, int], handle: tuple[int, int], point: Any, now: float) -> None:
        """The bot holds the pickup order `handle` going to `point` at time `now`; counted when it is a new one."""
        if self._held.get(key) == handle:
            return
        self._held[key] = handle
        self.orders += 1
        point = np.asarray(point, np.float64)
        spots = [(s, t) for s, t in self._spots.get(key, []) if now - t <= self.window]
        self._spots[key] = spots
        if any(float(np.linalg.norm(point - s)) <= self.radius for s, _ in spots):
            self.repeated += 1

    def not_found(self, key: tuple[int, int, int], spot: Any, now: float) -> None:
        """The bot's pickup order ended `not found` at `spot`."""
        self._held.pop(key, None)
        self._spots.setdefault(key, []).append((np.asarray(spot, np.float64), now))

    def done(self, key: tuple[int, int, int]) -> None:
        """The bot's pickup order ended with the pickup done."""
        self._held.pop(key, None)

    def saw_items(self, team: int, visible: Any, item_pos: Any) -> None:
        """Every bot of `team` saw the items `visible` (R x L x capacity) at `item_pos` (R x capacity x 3). Only the
        bots that hold a `not found` spot are looked at, so a tick with none costs nothing."""
        for key in [k for k, v in self._spots.items() if k[0] == team and v]:
            _, r, i = key
            self.saw(key, item_pos[r][np.asarray(visible)[r, i]])

    def saw(self, key: tuple[int, int, int], item_points: Any) -> None:
        """The bot saw items at `item_points` (K x 3): an unmatched spot near one is no longer an empty spot."""
        points = np.asarray(item_points, np.float64).reshape(-1, 3)
        if points.size and key in self._spots:
            spots = self._spots[key]
            gap = np.linalg.norm(points[None, :, :] - np.stack([s for s, _ in spots])[:, None, :], axis=-1)
            self._spots[key] = [
                spot for spot, near in zip(spots, (gap <= self.radius).any(axis=1), strict=True) if not near
            ]
