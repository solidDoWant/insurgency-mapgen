"""The rules of buying a kit as arrays: what each class may buy, what fits, and what the points left pay for.

`mapgen.sim.kit_head.KitChoice` builds one kit on the host. This module has the same rules as arrays, so that a network
can choose the kits of a whole team, and the loss can go over every choice again, inside one compiled step. The test
compares the two on random kits.

`Items` is the shop: one row for each gear item, gun and explosive of any class, one row for each upgrade, and the
stats of each gun with each upgrade. The names stay on the host (`Shop`). A `Cart` is a kit while it is built. A choice
is an index into the fixed items, then into the upgrades of each gun place (`Shop.choices` in all): 0 is "done". The
first "done" settles the gear that changes weapon slots, the second one ends the kit.

Every function takes one cart; use `jax.vmap` for more.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np

from mapgen.build.theater import WEAPON_SLOTS
from mapgen.sim import kit_draw, live_classes, thrown, weapon_slots, weapon_stats
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.kit_draw import DrawnGun, DrawnKit, Pool
from mapgen.sim.weapon_slots import MAX_GUNS

DONE: Final = 0
KINDS: Final = ("done", "gear", "gun", "explosive", "upgrade")
# More places than a weapon slot of the theater can have with its best gear.
PLACES: Final = 8
# The most choices of one kit. A cart that reaches it is a legal kit and is worn as it is.
MAX_CHOICES: Final = 48
POINTS: Final = float(kit_draw.BUDGET_RANGE[1])
_COUNT: Final = 4.0
# What the network reads of an item. No field names a weapon slot: `Items.slot` and `Items.change` point at slot rows.
FIELDS: Final = (
    *(f"kind_{k}" for k in KINDS),
    "cost",
    "extra_ammo",
    "night_vision",
    *weapon_stats.ARMOUR_LAYOUT,
    *(f"explosive_{k}" for k in ALL_KINDS),
    # Of a gun; of an upgrade, those of its gun with it.
    *weapon_stats.LAYOUT,
)


class Items(NamedTuple):
    """The shop's arrays. N fixed items (row 0 is "done"), G guns, U upgrades, C classes, S weapon slots."""

    features: Any  # N x `FIELDS`
    cost: Any  # N, supply points
    slot: Any  # N, the weapon slot that a weapon fills; 0 for the others, whose `windows` are 0
    change: Any  # N x S, what a gear item adds to each capacity
    worn_at: Any  # N x gear slots, the place of a gear item on the body
    most: Any  # N, how many of it a kit holds
    gun: Any  # N, the gun's row in the tables of the upgrades, -1 for no gun
    from_place: Any  # N x S x PLACES + 1: a weapon that needs a place of its slot from this one on
    inside: Any  # N x S x PLACES x PLACES: a weapon whose places all lie from the first to the second one
    legal: Any  # C x N
    upgrade_features: Any  # G x U x `FIELDS`
    upgrade_cost: Any  # U
    upgrade_fits: Any  # G x U
    upgrade_legal: Any  # C x U
    upgrade_clash: Any  # U x U, true for two upgrades that cannot be on one gun
    upgrade_launcher: Any  # U, true for a launcher under a gun: a kit holds at most one
    tool_cost: Any  # C, the points of the tools that every kit of the class has
    tool_from_place: Any  # C x S x PLACES + 1
    tool_inside: Any  # C x S x PLACES x PLACES
    seats: Any  # C, the squad slots of the class in one team


class Cart(NamedTuple):
    """A kit while it is built."""

    klass: Any
    budget: Any
    counts: Any  # N
    guns: Any  # MAX_GUNS rows of the upgrade tables, -1 for an empty place
    upgrades: Any  # MAX_GUNS x U
    filling: Any  # the gear that changes slots is settled
    finished: Any


@dataclass(frozen=True)
class Shop:
    """The arrays with the names of their rows."""

    pool: Pool
    items: Items
    names: tuple[str, ...]
    kinds: tuple[str, ...]
    upgrades: tuple[str, ...]
    classes: tuple[tuple[str, str], ...]  # team and template

    @property
    def choices(self) -> int:
        return len(self.names) + MAX_GUNS * len(self.upgrades)

    def class_of(self, kit: DrawnKit) -> int:
        """The row of a kit's class; -1 for a class that no player can take."""
        key = (kit.team, kit.template)
        return self.classes.index(key) if key in self.classes else -1

    def kit(self, klass: int, choices: Sequence[int]) -> DrawnKit:
        """The kit of a list of choices, as `mapgen.sim.kit_table` takes it."""
        team, template = self.classes[klass]
        gear: list[str] = []
        guns: list[DrawnGun] = []
        explosives: Counter[str] = Counter()
        done = 0
        for choice in choices:
            if choice == DONE:
                done += 1
                if done == 2:
                    break
            elif choice >= len(self.names):
                place, upgrade = divmod(choice - len(self.names), len(self.upgrades))
                guns[place] = DrawnGun(guns[place].weapon, (*guns[place].upgrades, self.upgrades[upgrade]))
            elif self.kinds[choice] == "gear":
                gear.append(self.names[choice])
            elif self.kinds[choice] == "gun":
                guns.append(DrawnGun(self.names[choice]))
            else:
                explosives[self.names[choice]] += 1
        order = {name: i for i, name in enumerate(WEAPON_SLOTS)}
        guns.sort(key=lambda g: order[weapon_slots.slot_of(self.pool.slots, g.weapon)])
        kit = DrawnKit(
            template=template,
            team=team,
            guns=tuple(guns),
            explosives=tuple(sorted(explosives.items())),
            gear=tuple(sorted(gear)),
            class_tools=self.pool.legal(team, template).tools,
        )
        return replace(kit, cost=kit_draw.kit_cost(self.pool, kit))


def _windows(pool: Pool, weapon: str) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """`Items.from_place` and `Items.inside` of one weapon."""
    row = pool.slots["weapons"][weapon]
    s = WEAPON_SLOTS.index(row["slot"])
    low, high = max(int(row["min_position"]), 0), int(row["max_position"])
    start, inside = np.zeros((len(WEAPON_SLOTS), PLACES + 1), np.int32), np.zeros((len(WEAPON_SLOTS), PLACES, PLACES))
    start[s, : low + 1] = 1
    if high >= 0:
        inside[s, : low + 1, min(high, PLACES) :] = 1
    return start, inside.astype(np.int32)


def _upgrade_tables(pool: Pool, guns: Sequence[str], upgrades: Sequence[str]) -> tuple[Any, Any, Any, Any]:
    """`Items.upgrade_cost`, `upgrade_fits`, `upgrade_features` and `upgrade_clash`."""
    at = {name: i for i, name in enumerate(FIELDS)}
    stats = slice(at[weapon_stats.LAYOUT[0]], None)
    up = [pool.stats["upgrades"][u] for u in upgrades]
    up_cost = np.asarray([pool.cost("weapon_upgrade", u) for u in upgrades], np.int32)
    fits = np.asarray([[g in u["allowed_weapons"] for u in up] for g in guns], bool)
    pair = np.zeros((len(guns), len(upgrades), len(FIELDS)), np.float32)
    pair[..., at["kind_upgrade"]] = 1
    pair[..., at["cost"]] = up_cost / POINTS
    for g, u in np.argwhere(fits).tolist():
        pair[g, u, stats] = weapon_stats.vector(pool.stats, guns[g], (upgrades[u],))
        pair[g, u, at["explosive_launcher"]] = upgrades[u] in kit_draw.UNDER_LAUNCHERS
    clash = np.asarray(
        [
            [
                a == b
                or p["upgrade_slot"] == q["upgrade_slot"]
                or b in p["excluded_upgrades"]
                or a in q["excluded_upgrades"]
                or (p["lock_slot"] is not None and p["lock_slot"] == q["upgrade_slot"])
                or (q["lock_slot"] is not None and q["lock_slot"] == p["upgrade_slot"])
                for b, q in zip(upgrades, up, strict=True)
            ]
            for a, p in zip(upgrades, up, strict=True)
        ],
        bool,
    )
    return up_cost, fits, pair, clash


def _most_places(pool: Pool, gear: Sequence[str]) -> int:
    """The most places that one weapon slot has with one item in each gear slot."""
    rows = [pool.slots["gear"][g] for g in gear]
    body = {row["gear_slot"] for row in rows}

    def best(slot: str, on: str) -> int:
        return max(0, *(int(row["weapon_slots"].get(slot, 0)) for row in rows if row["gear_slot"] == on))

    return weapon_slots.BASE_CAPACITY + max(sum(best(slot, on) for on in body) for slot in WEAPON_SLOTS)


def _legal_tables(
    legal: Sequence[Any], names: Sequence[str], upgrades: Sequence[str]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """`Items.legal` and `Items.upgrade_legal`."""
    may, may_upgrade = [], []
    for row in legal:
        bought = {n for by in (row.gear, row.guns) for v in by.values() for n in v} | {*row.launchers, *row.grenades}
        may.append([name in bought for name in names])
        fitted = {u for by in row.upgrades.values() for v in by.values() for u in v}
        may_upgrade.append([u in fitted for u in upgrades])
    return np.asarray(may, bool), np.asarray(may_upgrade, bool)


def build(pool: Pool, kinds: Sequence[str] = ALL_KINDS) -> Shop:
    """The shop of a theater. `kinds` are the explosives that the stage plays: a kit pays for no other one."""
    classes = tuple((team, c) for team in kit_draw.TEAMS for c in sorted({*live_classes.slots(pool.classes, team)}))
    legal = [pool.legal(*c) for c in classes]
    gear = sorted({n for row in legal for names in row.gear.values() for n in names})
    guns = sorted({n for row in legal for names in row.guns.values() for n in names})
    sold = sorted({n for row in legal for n in (*row.launchers, *row.grenades) if thrown.kind_of(n) in kinds})
    names = ("done", *gear, *guns, *sold)
    of_kind = ("done", *("gear" for _ in gear), *("gun" for _ in guns), *("explosive" for _ in sold))
    upgrades = sorted({n for r in legal for by in r.upgrades.values() for names_ in by.values() for n in names_})
    if "launcher" not in kinds:
        upgrades = [u for u in upgrades if u not in kit_draw.UNDER_LAUNCHERS]
    body = sorted({pool.slots["gear"][n]["gear_slot"] for n in gear})
    n, s = len(names), len(WEAPON_SLOTS)
    if _most_places(pool, gear) > PLACES:
        raise kit_draw.KitDrawError(f"the theater's gear gives a slot more than {PLACES} places")
    x = np.zeros((n, len(FIELDS)), np.float32)
    at = {name: i for i, name in enumerate(FIELDS)}
    cost, slot = np.zeros(n, np.int32), np.zeros(n, np.int32)
    change, worn = np.zeros((n, s), np.int32), np.zeros((n, len(body)), np.int32)
    most, gun = np.ones(n, np.int32), np.full(n, -1, np.int32)
    start, inside = np.zeros((n, s, PLACES + 1), np.int32), np.zeros((n, s, PLACES, PLACES), np.int32)
    stats = slice(at[weapon_stats.LAYOUT[0]], None)
    armour = slice(at[weapon_stats.ARMOUR_LAYOUT[0]], at[weapon_stats.ARMOUR_LAYOUT[-1]] + 1)
    for i, (name, kind) in enumerate(zip(names, of_kind, strict=True)):
        x[i, at[f"kind_{kind}"]] = 1
        if kind == "done":
            continue
        cost[i] = pool.cost("gear" if kind == "gear" else "weapon", name)
        if kind == "gear":
            row = pool.slots["gear"][name]
            change[i] = [row["weapon_slots"].get(k, 0) for k in WEAPON_SLOTS]
            worn[i, body.index(row["gear_slot"])] = 1
            x[i, at["extra_ammo"]] = sum(row["extra_ammo"].values()) / _COUNT
            x[i, at["night_vision"]] = name in pool.stats["night_vision"]
            if name in pool.stats["gear"]:
                x[i, armour] = weapon_stats.armour_vector(pool.stats, name)
            continue
        slot[i] = WEAPON_SLOTS.index(weapon_slots.slot_of(pool.slots, name))
        start[i], inside[i] = _windows(pool, name)
        if kind == "gun":
            gun[i] = guns.index(name)
            x[i, stats] = weapon_stats.vector(pool.stats, name)
        else:
            most[i] = kit_draw.most_of(pool, name)
            x[i, at[f"explosive_{thrown.kind_of(name)}"]] = 1
    x[:, at["cost"]] = cost / POINTS
    up_cost, fits, pair, clash = _upgrade_tables(pool, guns, upgrades)
    may, may_upgrade = _legal_tables(legal, names, upgrades)
    tools = [[_windows(pool, t) for t in row.tools] for row in legal]
    f, b = jnp.float32, jnp.bool_
    items = Items(
        features=jnp.asarray(x, f),
        cost=jnp.asarray(cost),
        slot=jnp.asarray(slot),
        change=jnp.asarray(change),
        worn_at=jnp.asarray(worn),
        most=jnp.asarray(most),
        gun=jnp.asarray(gun),
        from_place=jnp.asarray(start),
        inside=jnp.asarray(inside),
        legal=jnp.asarray(may, b),
        upgrade_features=jnp.asarray(pair, f),
        upgrade_cost=jnp.asarray(up_cost),
        upgrade_fits=jnp.asarray(fits, b),
        upgrade_legal=jnp.asarray(may_upgrade, b),
        upgrade_clash=jnp.asarray(clash, b),
        upgrade_launcher=jnp.asarray([u in kit_draw.UNDER_LAUNCHERS for u in upgrades], b),
        tool_cost=jnp.asarray([sum(pool.cost("weapon", t) for t in row.tools) for row in legal], jnp.int32),
        tool_from_place=jnp.asarray([sum((w[0] for w in t), np.zeros_like(start[0])) for t in tools], jnp.int32),
        tool_inside=jnp.asarray([sum((w[1] for w in t), np.zeros_like(inside[0])) for t in tools], jnp.int32),
        seats=jnp.asarray([live_classes.slots(pool.classes, team).count(c) for team, c in classes], jnp.int32),
    )
    return Shop(pool, items, names, of_kind, tuple(upgrades), classes)


@cache
def live(kinds: tuple[str, ...] = ALL_KINDS) -> Shop:
    """The shop of the live server's theater."""
    return build(Pool.live(), kinds)


# --- one cart ------------------------------------------------------------------------------------------------


def start(items: Items, klass: Any, budget: Any) -> Cart:
    """The empty kit of a class."""
    no = jnp.asarray(False)
    return Cart(
        klass=jnp.asarray(klass, jnp.int32),
        budget=jnp.asarray(budget, jnp.int32),
        counts=jnp.zeros(items.cost.shape[0], jnp.int32),
        guns=jnp.full(MAX_GUNS, -1, jnp.int32),
        upgrades=jnp.zeros((MAX_GUNS, items.upgrade_cost.shape[0]), bool),
        filling=no,
        finished=no,
    )


def points_left(items: Items, cart: Cart) -> Any:
    spent = (cart.counts * items.cost).sum() + (cart.upgrades * items.upgrade_cost).sum() + items.tool_cost[cart.klass]
    return cart.budget - spent


def capacity(items: Items, cart: Cart) -> Any:
    """S: the places of each weapon slot with the worn gear."""
    return weapon_slots.BASE_CAPACITY + cart.counts @ items.change


def filled(items: Items, cart: Cart) -> Any:
    """S: the weapons in each slot, the tools of the class with them."""
    return items.tool_from_place[cart.klass, :, 0] + cart.counts @ items.from_place[..., 0]


def _room(items: Items, cart: Cart, places: Any) -> tuple[Any, Any]:
    """How many more weapons find a place, for the weapons that need a place from each one on, and for those whose
    places all lie in a window. A set of weapons has a place for each when neither is below 0: the places of a weapon
    are an interval, so Hall's condition on the intervals is enough. `places` is S or more axes and then S."""
    first, last = jnp.arange(PLACES)[:, None], jnp.arange(PLACES)[None, :]
    start = items.tool_from_place[cart.klass] + jnp.tensordot(cart.counts, items.from_place, 1)
    inside = items.tool_inside[cart.klass] + jnp.tensordot(cart.counts, items.inside, 1)
    after = jnp.maximum(places[..., None] - jnp.arange(PLACES + 1), 0) - start
    size = jnp.maximum(last - first + 1, 0)
    # A window that reaches the last place holds no weapon back that `after` does not hold back already.
    within = jnp.where(last < places[..., None, None] - 1, size - inside, PLACES)
    return after, within


def mask(items: Items, cart: Cart) -> Any:
    """The legal choices: N + MAX_GUNS x U."""
    left, places = points_left(items, cart), capacity(items, cart)
    after, within = _room(items, cart, places)
    pays = items.cost <= left
    legal = items.legal[cart.klass] & pays & (cart.counts < items.most)
    # Weapons, once the gear that changes the slots is settled.
    fits = ((after[None] >= items.from_place).all((1, 2))) & ((within[None] >= items.inside).all((1, 2, 3)))
    weapon = cart.filling & items.from_place[..., 0].any(1) & fits
    # Gear: the kind that changes slots first, the rest after it, one item for each place on the body.
    body = cart.counts @ items.worn_at
    is_gear = items.worn_at.any(1)
    changes = (items.change != 0).any(1)
    after, within = _room(items, cart, places + items.change)
    holds = (after >= 0).all((1, 2)) & (within >= 0).all((1, 2, 3))
    gear = is_gear & ((items.worn_at * body).sum(1) == 0) & (changes != cart.filling) & holds
    fixed = (legal & (weapon | gear)).at[DONE].set(True)
    held = cart.guns >= 0
    ups = (
        (cart.filling & held)[:, None]
        & items.upgrade_fits[jnp.maximum(cart.guns, 0)]
        & items.upgrade_legal[cart.klass]
        & (items.upgrade_cost <= left)
        & ~(cart.upgrades[:, :, None] & items.upgrade_clash[None]).any(1)
        & ~(items.upgrade_launcher & (cart.upgrades & items.upgrade_launcher).any())
    )
    return jnp.concatenate([fixed, ups.reshape(-1)]) & ~cart.finished


def take(items: Items, cart: Cart, choice: Any) -> Cart:
    """The cart after a legal choice. A finished cart stays as it is."""
    n, u = items.cost.shape[0], items.upgrade_cost.shape[0]
    fixed = choice < n
    bought = jnp.where(fixed & (choice != DONE), choice, n)
    counts = cart.counts.at[bought].add(1, mode="drop")
    gun = jnp.where(fixed, items.gun[jnp.minimum(choice, n - 1)], -1)
    place = jnp.where(gun >= 0, (cart.guns >= 0).sum(), MAX_GUNS)
    at = jnp.where(fixed, MAX_GUNS * u, choice - n)
    done = choice == DONE
    after = Cart(
        klass=cart.klass,
        budget=cart.budget,
        counts=counts,
        guns=cart.guns.at[place].set(gun, mode="drop"),
        upgrades=cart.upgrades.reshape(-1).at[at].set(True, mode="drop").reshape(cart.upgrades.shape),
        filling=cart.filling | done,
        finished=cart.finished | (done & cart.filling),
    )
    return Cart(*(jnp.where(cart.finished, old, new) for old, new in zip(cart, after, strict=True)))


__all__ = [
    "DONE",
    "FIELDS",
    "KINDS",
    "MAX_CHOICES",
    "PLACES",
    "Cart",
    "Items",
    "Shop",
    "build",
    "capacity",
    "filled",
    "live",
    "mask",
    "points_left",
    "start",
    "take",
]
