"""The gun catalogue of chosen kits as tables on the device, and the kit that a cart is.

The catalogue of the engagement is every row of `mapgen.sim.kit_catalogue`, so its guns are fixed for every choice and
the same for every batch of a process. `kit_of` then gives what `mapgen.sim.kit_table.table` gives for `Shop.kit`: a
`Worn`, the kit of one bot as values of its own, without a row of a kit table.
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.build.theater import WEAPON_SLOTS
from mapgen.sim import (
    bullet_damage,
    kit_catalogue,
    kit_draw,
    kit_items,
    kit_table,
    kit_values,
    live_classes,
    thrown,
    weapon_slots,
    weapon_stats,
    weightmotion,
)
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.jaxbullets import once, share
from mapgen.sim.jaxdrops import GUN_SLOTS
from mapgen.sim.kit_draw import DrawnGun
from mapgen.sim.kit_items import Cart, Items, Shop
from mapgen.sim.kit_table import KitTable
from mapgen.sim.launcher_flight import KIT_LAUNCHERS, under_launchers
from mapgen.sim.weapon_slots import LIST_PLACES, MAX_GUNS, MELEE_PLACE

_HELD_SLOTS: Final = (*GUN_SLOTS, "explosive")


class Worn(NamedTuple):
    """The kit of one bot. The fields of `mapgen.sim.jaxkits.JaxKits`, the armour class that its kit report tells and
    the block that its commander reads."""

    guns: Any  # LIST_PLACES catalogue rows, -1 for none
    explosives: Any  # len(ALL_KINDS)
    launcher: Any
    under: Any  # 3: `kit_table.KitTable.under`
    items: Any  # len(ALL_KINDS) x ITEM_PLACES: `kit_table.KitTable.items`
    armour: Any  # G damage factors
    armour_class: Any
    weight: Any
    motion: Any  # `weightmotion.curves_at` of the weight
    night_vision: Any
    klass: Any  # an index into `live_classes.names`
    capacity: Any  # `_HELD_SLOTS`
    block: Any  # `weapon_stats.KIT_WIDTH`


class KitTables(NamedTuple):
    """What `kit_of` reads. G guns of the shop, U upgrades, N fixed items, C shop classes."""

    row_weight: Any  # G x U: an upgrade's digit in the index of its gun's set, over `kit_catalogue.Guns.row_part`
    recoil_weight: Any  # G x U, over `RECOIL_SLOTS`
    optics_weight: Any  # G x U, over `OPTICS_SLOTS`
    row_at: Any  # G: where the gun's sets begin in `rows`
    recoil_at: Any  # G
    optics_at: Any  # G
    extras: Any  # G: how many counts of extra magazines the gun has
    rows: Any  # catalogue rows of the engagement, by set and extra count
    vest: Any  # N: 1 and up for the items that give extra ammunition
    extra_of: Any  # V x G x MAX_GUNS: which count of extra magazines, for the gun at a place of its slot
    gun_slot: Any  # G: the weapon slot, an index into `WEAPON_SLOTS`
    vector_at: Any  # G: where the gun's sets begin in `vectors`
    vectors: Any  # sets x len(LAYOUT): the stats of each set over `ROW_SLOTS`, all columns
    recoil: Any  # sets x recoil columns
    zoom: Any  # sets x 1
    recoil_columns: Any
    zoom_columns: Any
    played: Any  # len(LAYOUT): the columns that the commander reads
    knife: Any  # C: the row of the class's knife, -1 for none
    class_index: Any  # C: `Worn.klass`
    explosive: Any  # N x len(ALL_KINDS)
    launcher: Any  # N: which of `KIT_LAUNCHERS`
    thrown_of: Any  # F: the shop's items that are thrown, in the order in which a kit lists those of one kind
    thrown_item: Any  # F: the row of each in `thrown.thrown_names`; -1 in the one entry of a shop without any
    thrown_kind: Any  # F: the kind of each, an index into `ALL_KINDS`
    under_row: Any  # G x U: the row of `KIT_LAUNCHERS` that an upgrade puts under a gun, -1 for none
    under_stats: Any  # G x U x len(LAYOUT): the launcher under the gun, 0 for none
    under_rounds: Any  # V x len(KIT_LAUNCHERS): its rounds with each vest
    launcher_rank: Any  # N: of two launchers the one with the higher rank counts; 0 for no launcher
    armour_of: Any  # N: 1 and up for the items that have damage factors
    armour: Any  # A x G, float32
    armour_class: Any  # A
    night: Any  # N
    gun_weight: Any  # G
    carried_weight: Any  # N: of a gear item, for each one bought
    held_weight: Any  # N: of an explosive, once
    upgrade_weight: Any  # U
    motion: Any  # by weight
    change: Any  # N x len(_HELD_SLOTS)


@dataclass(frozen=True)
class DeviceCatalogue:
    table: KitTable  # the drawn table with every catalogue row behind it
    tables: KitTables


def _whole(value: float, what: str) -> int:
    """Weights are whole numbers, so that their sum is the same in any order and type."""
    if value != int(value):
        raise ValueError(f"the weight of {what} is {value}, not a whole number")
    return int(value)


def _empty_table(pool: Any) -> KitTable:
    """A kit table with no kit and the empty hand as its only gun."""
    ammo = kit_table._no_ammo(pool)
    none = np.zeros(0, np.int32)
    return KitTable(
        guns=(kit_table.EMPTY_HAND,),
        names=(DrawnGun(kit_values.NO_WEAPON),),
        ammo=(ammo,),
        bullets=kit_table.bullet_rows(pool.stats, [ammo], [kit_table.EMPTY_HAND.cutoff]),
        kits=(),
        kit_guns=np.zeros((0, LIST_PLACES), np.int32),
        explosives=np.zeros((0, len(ALL_KINDS)), np.int32),
        launchers=none,
        under=np.zeros((0, 3), np.int32),
        items=np.zeros((0, len(ALL_KINDS), kit_table.ITEM_PLACES), np.int32),
        armour=np.zeros((0, len(bullet_damage.HIT_GROUPS)), np.float32),
        weights=np.zeros(0, np.float32),
        night_vision=np.zeros(0, bool),
        kit_class=none,
        slots=np.full(1, -1, np.int32),
        capacity=np.zeros((0, len(_HELD_SLOTS)), np.int32),
        lives=np.zeros((0, 0, 0), np.int32),
        budgets=np.zeros((0, 0), np.int32),
    )


def _catalogue_table(shop: Shop, catalogue: kit_catalogue.Catalogue) -> tuple[KitTable, dict[str, int]]:
    """A kit table without kits whose catalogue is the empty hand, a row for each of `catalogue`, one for each knife and
    the filler that `kit_table.padded` puts first. Returns it and the knives' rows by name."""
    pool = shop.pool
    knives = sorted(
        {
            name
            for team, template in shop.classes
            for name in pool.legal(team, template).tools
            if pool.slots["weapons"].get(name, {}).get("slot") == weapon_slots.MELEE_SLOT
        }
    )
    empty = _empty_table(pool)
    more = [*catalogue.rows]
    at = {}
    for name in knives:
        gun, ammo = kit_table._played(pool, DrawnGun(name), 0)
        at[name] = 1 + len(more)
        more.append((gun, ammo, DrawnGun(name)))
    carried = max((g.spares or 0 for g, _, _ in more if not g.round_by_round), default=0)
    pellets = max(weapon_stats.pellets_of(pool.stats, name) for name in pool.stats["ammo"])
    if carried > kit_table.MOST_MAGAZINES or max(g.pellets for g, _, _ in more) > pellets:
        raise ValueError(f"a catalogue gun has {carried} magazines or more pellets than any ammunition")
    # What `kit_table.padded` adds: the largest counts and the shortest cycle of any gun.
    largest = replace(
        kit_table.EMPTY_HAND,
        magazine=1,
        spares=kit_table.MOST_MAGAZINES,
        pellets=pellets,
        cycle=kit_table.fastest_cycle(),
    )
    more.append((largest, empty.ammo[0], empty.names[0]))
    guns = (*empty.guns, *(gun for gun, _, _ in more))
    ammo = (*empty.ammo, *(a for _, a, _ in more))
    names = (*empty.names, *(d for _, _, d in more))
    slots = [
        -1
        if d.weapon == kit_values.NO_WEAPON
        else kit_table._LIST_SLOTS.index(weapon_slots.slot_of(pool.slots, d.weapon))
        for d in names
    ]
    return (
        replace(
            empty,
            guns=guns,
            names=names,
            ammo=ammo,
            bullets=kit_table.bullet_rows(pool.stats, ammo, [g.cutoff for g in guns]),
            slots=np.asarray(slots, np.int32),
            padded=True,
        ),
        at,
    )


@dataclass(frozen=True)
class _Shared:
    """What no kit table changes: built once in a process."""

    table: KitTable
    tables: KitTables
    at: dict[tuple[str, str, str], int]  # the row of a gun, by its weapon, its values and its ammunition
    catalogue: kit_catalogue.Catalogue


_shared: dict[tuple[object, ...], _Shared] = {}


def _kept_gun_tables(guns: kit_catalogue.Guns, catalogue: kit_catalogue.Catalogue) -> dict[str, np.ndarray[Any, Any]]:
    """`_gun_tables` of the theater's own catalogue, kept beside it: minutes of work for each process without it."""
    shop = guns.shop
    stored = kit_catalogue.stored_at(shop)
    made_by = stored.name + inspect.getsource(_Sets) + inspect.getsource(_gun_tables)
    key = hashlib.sha256((made_by + repr((shop.names, shop.upgrades))).encode()).hexdigest()[:24]
    return kit_catalogue.kept(stored.with_name(f"kit-gun-tables-{key}.pickle"), lambda: _gun_tables(guns, catalogue, 1))


def _gun_stats(
    table: KitTable, by_gun: Mapping[str, np.ndarray[Any, Any]], played: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any]:
    """`kit_table.gun_stats` of the catalogue, read from the stats of the sets: working out a row takes milliseconds,
    and there are tens of thousands of them."""
    out = np.zeros((len(table.names), len(weapon_stats.LAYOUT)), np.float32)
    ends = np.append(by_gun["row_at"][1:], len(by_gun["rows"]))
    for begin, end, extras, vector in zip(by_gun["row_at"], ends, by_gun["extras"], by_gun["vector_at"], strict=True):
        rows = by_gun["rows"][begin:end].reshape(-1, extras)
        out[rows] = np.where(played, by_gun["vectors"][vector : vector + len(rows)], 0.0)[:, None]
    done = np.zeros(len(out), bool)
    done[by_gun["rows"]] = True
    # A set that no class may buy names the empty hand, which has no stats. The knives are in no set.
    done[0] = False
    rest = np.flatnonzero(~done)
    out[rest] = [kit_table._stats_of(table.names[row]) for row in rest]
    return out


def _build_shared(shop: Shop, catalogue: kit_catalogue.Catalogue, *, live: bool) -> _Shared:
    pool = shop.pool
    guns = kit_catalogue.Guns(shop)
    table, knives = _catalogue_table(shop, catalogue)
    by_gun = _kept_gun_tables(guns, catalogue) if live else _gun_tables(guns, catalogue, 1)
    fields = by_gun | _item_tables(shop, guns.names) | _under_tables(shop, guns.names)
    order = live_classes.names(pool.classes)
    knife = np.full(len(shop.classes), -1, np.int32)
    for c, (team, template) in enumerate(shop.classes):
        tools = pool.legal(team, template).tools
        knife[c] = next((knives[t] for t in tools if t in knives), -1)
    fields["knife"] = knife
    fields["class_index"] = np.asarray([order.index(template) for _, template in shop.classes], np.int32)
    fields["played"] = np.isin(np.asarray(weapon_stats.LAYOUT), weapon_stats.played_columns(bullet_damage=True))
    at: dict[tuple[str, str, str], int] = {}
    # All but the filler at the end.
    for row in range(len(table.guns) - 1):
        at.setdefault((table.names[row].weapon, repr(table.guns[row]), table.ammo[row]), row)
    share(table.names)
    share(table.bullets)
    once(table.names, "gun stats", lambda: _gun_stats(table, by_gun, fields["played"]))
    return _Shared(table, KitTables(**{name: jnp.asarray(value) for name, value in fields.items()}), at, catalogue)


def build(shop: Shop, drawn: KitTable, catalogue: kit_catalogue.Catalogue | None = None) -> DeviceCatalogue:
    """The engagement table and the kit tables for `drawn` kits and every chosen one. The catalogue of the theater, its
    device tables and its rows are the same objects for every `drawn`; only the kits of the returned table are those of
    `drawn`, with their guns as rows of the catalogue."""
    pool = shop.pool
    live = catalogue is None
    catalogue = kit_catalogue.live() if catalogue is None else catalogue
    key = (catalogue.theater, id(catalogue), shop.names, shop.upgrades, shop.classes)
    shared = _shared.get(key)
    if shared is None:
        if catalogue.theater != kit_catalogue.theater_hash(pool):
            raise ValueError("the gun catalogue is of another theater")
        shared = _shared[key] = _build_shared(shop, catalogue, live=live)
    own = {f: getattr(drawn, f) for f in (*kit_table._KIT_FIELDS, "lives", "budgets")}
    if any(drawn.names is other.table.names and other.catalogue is shared.catalogue for other in _shared.values()):
        # Kits of the same catalogue: shops that sell other explosives have the same gun rows.
        return DeviceCatalogue(replace(shared.table, **own), shared.tables)
    rows = np.empty(len(drawn.guns), np.int32)
    held = np.unique(drawn.kit_guns[drawn.kit_guns >= 0])
    rows.fill(-1)
    for row in held:
        name, gun, ammo = drawn.names[row].weapon, repr(drawn.guns[row]), drawn.ammo[row]
        if (name, gun, ammo) not in shared.at:
            raise ValueError(f"the gun catalogue has no row for the drawn gun {drawn.names[row]}")
        rows[row] = shared.at[name, gun, ammo]
    kit_guns = np.where(drawn.kit_guns >= 0, rows[np.maximum(drawn.kit_guns, 0)], -1).astype(np.int32)
    return DeviceCatalogue(replace(shared.table, **own | {"kit_guns": kit_guns}), shared.tables)


class _Sets:
    """The sets of one gun over some upgrade slots as a mixed radix: a digit for each slot, 0 for no upgrade. An upgrade
    of `alike` has no digit of its own: it counts as what stands for it (`kit_catalogue.Guns.alike`)."""

    def __init__(
        self,
        guns: kit_catalogue.Guns,
        g: int,
        slots: tuple[str, ...],
        alike: Mapping[int, tuple[int, ...]] | None = None,
    ) -> None:
        alike = alike or {}
        self.weight = np.zeros(len(guns.shop.upgrades), np.int32)
        usable = sorted({u for c in guns.candidates[g] for u in c})
        self.size = 1
        for slot in slots:
            of_slot = [u for u in usable if guns.slot[u] == slot and alike.get(u, (u,)) == (u,)]
            for digit, u in enumerate(of_slot, start=1):
                self.weight[u] = digit * self.size
            self.size *= len(of_slot) + 1
        for u, stands in alike.items():
            self.weight[u] = self.weight[list(stands)].sum()
        # One set for each code.
        self.legal = list({int(self.weight[list(s)].sum()): s for s in guns.sets(g, slots)}.items())


def _gun_tables(
    guns: kit_catalogue.Guns, catalogue: kit_catalogue.Catalogue, offset: int
) -> dict[str, np.ndarray[Any, Any]]:
    """The fields of `KitTables` that are by gun. `offset` is the engagement row of the catalogue's first one."""
    shop, pool = guns.shop, guns.pool
    u_count, n = len(shop.upgrades), len(shop.names)
    weights = np.zeros((3, len(guns.names), u_count), np.int32)
    begins = np.zeros((3, len(guns.names)), np.int32)
    extras_count = np.zeros(len(guns.names), np.int32)
    rows: list[np.ndarray[Any, Any]] = []
    recoil_columns = [i for i, c in enumerate(weapon_stats.LAYOUT) if c.startswith("recoil_")]
    zoom_columns = [i for i, c in enumerate(weapon_stats.LAYOUT) if c == "aimed_zoom"]
    recoil: list[np.ndarray[Any, Any]] = []
    zoom: list[np.ndarray[Any, Any]] = []
    vectors: list[np.ndarray[Any, Any]] = []
    vector_at = np.zeros(len(guns.names), np.int32)
    ends = [0, 0, 0]
    gear = [i for i, kind in enumerate(shop.kinds) if kind == "gear"]
    vests = [i for i in gear if pool.slots["gear"][shop.names[i]]["gear_slot"] == weapon_slots.VEST_SLOT]
    vest = np.zeros(n, np.int32)
    vest[vests] = np.arange(1, len(vests) + 1)
    extra_of = np.zeros((len(vests) + 1, len(guns.names), MAX_GUNS), np.int32)
    gun_slot = np.zeros(len(guns.names), np.int32)
    for g, name in enumerate(guns.names):
        sets = [
            _Sets(guns, g, kit_catalogue.ROW_SLOTS, guns.alike(g)),
            _Sets(guns, g, kit_catalogue.RECOIL_SLOTS),
            _Sets(guns, g, kit_catalogue.OPTICS_SLOTS),
        ]
        for k, s in enumerate(sets):
            weights[k, g], begins[k, g] = s.weight, ends[k]
        extras = guns.extras(g)
        extras_count[g] = len(extras)
        gun_slot[g] = WEAPON_SLOTS.index(weapon_slots.slot_of(pool.slots, name))
        for v, worn in enumerate([(), *((shop.names[i],) for i in vests)]):
            for place in range(MAX_GUNS):
                extra_of[v, g, place] = extras.index(weapon_slots.extra_ammo(pool.slots, worn, name, place))
        of_set = np.zeros((sets[0].size, len(extras)), np.int32)
        stats = np.zeros((sets[0].size, len(weapon_stats.LAYOUT)), np.float32)
        for code, s in sets[0].legal:
            part = guns.row_part(g, s)
            of_set[code] = [offset + catalogue.at[name, part, extra] for extra in extras]
            stats[code] = weapon_stats.vector(pool.stats, name, part)
        vector_at[g] = sum(len(v) for v in vectors)
        vectors.append(stats)
        rows.append(of_set.reshape(-1))
        ends[0] += of_set.size
        for k, out, columns, slots in (
            (1, recoil, recoil_columns, kit_catalogue.RECOIL_SLOTS),
            (2, zoom, zoom_columns, kit_catalogue.OPTICS_SLOTS),
        ):
            values = np.zeros((sets[k].size, len(columns)), np.float32)
            for code, s in sets[k].legal:
                values[code] = weapon_stats.vector(pool.stats, name, guns.part(s, slots))[columns]
            out.append(values)
            ends[k] += sets[k].size
    names = ("row_weight", "recoil_weight", "optics_weight", "row_at", "recoil_at", "optics_at")
    return dict(zip(names, (*weights, *begins), strict=True)) | {
        "extras": extras_count,
        "rows": np.concatenate(rows),
        "vest": vest,
        "extra_of": extra_of,
        "gun_slot": gun_slot,
        "vector_at": vector_at,
        "vectors": np.concatenate(vectors),
        "recoil": np.concatenate(recoil),
        "zoom": np.concatenate(zoom),
        "recoil_columns": np.asarray(recoil_columns, np.int32),
        "zoom_columns": np.asarray(zoom_columns, np.int32),
    }


def _under_tables(shop: Shop, guns: Sequence[str]) -> dict[str, np.ndarray[Any, Any]]:
    """The fields of `KitTables` for the launchers under the `guns` of the shop."""
    pool, u_count = shop.pool, len(shop.upgrades)
    gear = [i for i, kind in enumerate(shop.kinds) if kind == "gear"]
    under_row = np.full((len(guns), u_count), -1, np.int32)
    under_stats = np.zeros((len(guns), u_count, len(weapon_stats.LAYOUT)), np.float32)
    for (gun, upgrade), row in under_launchers().items():
        if gun in guns and upgrade in shop.upgrades:
            at = list(guns).index(gun), shop.upgrades.index(upgrade)
            under_row[at] = row
            under_stats[at] = kit_table.launcher_stats(gun, row)
            under_stats[at][weapon_stats.LAYOUT.index("carriage_underbarrel")] = 1.0
    vests = [i for i in gear if pool.slots["gear"][shop.names[i]]["gear_slot"] == weapon_slots.VEST_SLOT]
    under_rounds = np.asarray(
        [
            [kit_table.under_rounds(pool, row, worn) for row in KIT_LAUNCHERS]
            for worn in [(), *((shop.names[i],) for i in vests)]
        ],
        np.int32,
    )
    return {"under_row": under_row, "under_stats": under_stats, "under_rounds": under_rounds}


def _item_tables(shop: Shop, guns: Sequence[str]) -> dict[str, np.ndarray[Any, Any]]:
    """The fields of `KitTables` that are by fixed item, and the weights. `guns` names the guns of the shop."""
    pool = shop.pool
    u_count, n = len(shop.upgrades), len(shop.names)
    gear = [i for i, kind in enumerate(shop.kinds) if kind == "gear"]
    # The fixed items.
    explosive = np.zeros((n, len(ALL_KINDS)), np.int32)
    launcher, rank = np.zeros(n, np.int32), np.zeros(n, np.int32)
    night = np.zeros(n, bool)
    listed: list[tuple[bool, str, int, int, int]] = []  # not on contact, name, shop item, item row, kind
    items = thrown.thrown_names()
    buyable = np.asarray(shop.items.legal).any(0)
    carried, held = np.zeros(n, np.int32), np.zeros(n, np.int32)
    gun_weight = np.asarray(
        [_whole(kit_values.WEAPON_WEIGHT_COUNT * kit_values.weapon_weight(name), name) for name in guns], np.int32
    )
    reads = kit_table.theater_reads.load()

    def read(section: str, name: str) -> int:
        cells = reads[section]
        return _whole(float(cells[name]["value"]), name) if name in cells else 0

    for i, (name, kind) in enumerate(zip(shop.names, shop.kinds, strict=True)):
        if kind == "gear":
            carried[i] = read("gear_weights", name)
            night[i] = name in pool.stats["night_vision"]
        elif kind == "explosive":
            held[i] = _whole(kit_values.WEAPON_WEIGHT_COUNT * kit_values.weapon_weight(name), name)
            # `Shop` sells only items with a kind.
            item_kind = thrown.kind_of(name)
            assert item_kind is not None
            rounds = kit_table.rounds_of(name) if name in KIT_LAUNCHERS else 1
            explosive[i, ALL_KINDS.index(item_kind)] = rounds
            if buyable[i]:
                # Any bot can buy it, so an item that cannot be played stops the build.
                held_of = kit_table._held(name, item_kind, 1, items)
                listed += [(not contact, name, i, row, ALL_KINDS.index(item_kind)) for contact, row in held_of]
            if name in KIT_LAUNCHERS:
                if buyable[i] and pool.slots["weapons"][name]["max_position"] != 0:
                    raise kit_draw.KitDrawError(f"no rule for {name!r} beside another launcher in a kit")
                launcher[i] = KIT_LAUNCHERS.index(name)
                rank[i] = 1 + sorted(shop.names).index(name)
    # The frags that go off at their first contact go first in the list, so they are thrown last (`kit_table.table`).
    listed.sort()
    most = _most_places(shop, "explosive")
    if listed and most > kit_table.ITEM_PLACES:
        raise kit_draw.KitDrawError(f"a kit can hold {most} thrown items, more than {kit_table.ITEM_PLACES}")
    upgrade_weight = np.asarray([read("upgrade_weights", u) for u in shop.upgrades], np.int32)
    # Armour: the items that change a damage factor share one place on the body, so a kit wears one of them.
    plated = [i for i in gear if any(f != 1.0 for f in kit_table.armour_factors(pool, [shop.names[i]]))]
    if len({pool.slots["gear"][shop.names[i]]["gear_slot"] for i in plated}) > 1:
        raise ValueError("armour is worn at two places: the armour of a chosen kit needs a row for each pair")
    armour_of = np.zeros(n, np.int32)
    armour_of[plated] = np.arange(1, len(plated) + 1)
    armour = np.asarray(
        [kit_table.armour_factors(pool, g) for g in ([], *([shop.names[i]] for i in plated))], np.float32
    )
    armour_class = kit_table.armour_classes(replace(_empty_table(pool), armour=armour))
    change = np.asarray(shop.items.change)[:, [WEAPON_SLOTS.index(s) for s in _HELD_SLOTS]]
    # No kit weighs more than every place filled with the heaviest thing.
    heaviest = (
        MAX_GUNS * (int(gun_weight.max()) + u_count * int(upgrade_weight.max(initial=0)))
        + int(held.sum())
        + len(gear) * int(carried.max(initial=0))
    )
    motion = np.asarray([weightmotion.curves_at(float(w)) for w in range(heaviest + 1)], np.float32)
    return {
        "explosive": explosive,
        "launcher": launcher,
        "thrown_of": np.asarray([f[2] for f in listed] or [0], np.int32),
        "thrown_item": np.asarray([f[3] for f in listed] or [-1], np.int32),
        "thrown_kind": np.asarray([f[4] for f in listed] or [0], np.int32),
        "launcher_rank": rank,
        "armour_of": armour_of,
        "armour": armour,
        "armour_class": armour_class,
        "night": night,
        "gun_weight": gun_weight,
        "carried_weight": carried,
        "held_weight": held,
        "upgrade_weight": upgrade_weight,
        "motion": motion,
        "change": change,
    }


def _most_places(shop: Shop, slot: str) -> int:
    """The most places of `slot` that any choice of gear gives."""
    change = np.asarray(shop.items.change)[:, WEAPON_SLOTS.index(slot)]
    worn = np.asarray(shop.items.worn_at)
    return weapon_slots.BASE_CAPACITY + sum(int(change[worn[:, s] > 0].max(initial=0)) for s in range(worn.shape[1]))


def cart_of(items: Items, klass: Any, budget: Any, choices: Any) -> Cart:
    """The cart after all `choices` of one bot."""

    def step(cart: Cart, choice: Any) -> tuple[Cart, None]:
        return kit_items.take(items, cart, choice), None

    return jax.lax.scan(step, kit_items.start(items, klass, budget), choices)[0]


def _block(host: Any, under: Any, has_under: Any, second: Any, has_second: Any) -> Any:
    """`weapon_stats.kit_block`; `under` is 0 without a launcher under the gun."""
    one = jnp.ones(1, jnp.float32)
    alone = jnp.where(has_under, -1.0, 1.0).astype(jnp.float32)[None]
    none = jnp.where(has_second, -1.0, 1.0).astype(jnp.float32)[None]
    return jnp.concatenate([one, host, alone, under, none, jnp.where(has_second, second, 0.0)])


def kit_of(t: KitTables, cart: Cart) -> Worn:
    """The kit that a finished cart is. Use `jax.vmap` for more."""
    held = cart.guns >= 0
    g = jnp.maximum(cart.guns, 0)
    slot = jnp.where(held, t.gun_slot[g], len(WEAPON_SLOTS))
    # The guns in the order of their slots, and of their purchase within a slot (`Shop.kit`).
    order = jnp.argsort(slot * MAX_GUNS + jnp.arange(MAX_GUNS))
    g, held, slot, fitted = g[order], held[order], slot[order], cart.upgrades[order]
    earlier = jnp.arange(MAX_GUNS)[None] < jnp.arange(MAX_GUNS)[:, None]
    place = (earlier & (slot[None] == slot[:, None])).sum(1)
    bought = cart.counts > 0
    extra = t.extra_of[(t.vest * bought).sum(), g, place]
    code = (fitted * t.row_weight[g]).sum(1)
    row = jnp.where(held, t.rows[t.row_at[g] + code * t.extras[g] + extra], -1)
    guns = jnp.full(LIST_PLACES, -1, jnp.int32).at[:MAX_GUNS].set(row)
    guns = guns.at[MELEE_PLACE].set(t.knife[cart.klass])
    guns = guns.at[0].set(jnp.where(held[0], guns[0], 0))

    def stats(i: int) -> Any:
        out = t.vectors[t.vector_at[g[i]] + code[i]]
        out = out.at[t.recoil_columns].set(t.recoil[t.recoil_at[g[i]] + (fitted[i] * t.recoil_weight[g[i]]).sum()])
        out = out.at[t.zoom_columns].set(t.zoom[t.optics_at[g[i]] + (fitted[i] * t.optics_weight[g[i]]).sum()])
        return jnp.where(held[i] & t.played, out, 0.0)

    weight = (
        (held * t.gun_weight[g]).sum()
        + (fitted * held[:, None] * t.upgrade_weight).sum()
        + (cart.counts * t.carried_weight).sum()
        + (bought * t.held_weight).sum()
    )
    plate = (t.armour_of * bought).sum()
    rank = jnp.where(bought, t.launcher_rank, 0)
    # At most one gun has a launcher under it (`kit_items.mask`).
    under_of = jnp.where(held[:, None] & fitted, t.under_row[g], -1).max(1)
    under_at, under_row = under_of.argmax(), under_of.max()
    rounds = jnp.where(under_row >= 0, t.under_rounds[(t.vest * bought).sum(), jnp.maximum(under_row, 0)], 0)
    under = jnp.stack([under_row, rounds, jnp.where(under_row >= 0, under_at, 0)]).astype(jnp.int32)
    of_item = cart.counts[t.thrown_of] * (t.thrown_item >= 0)
    places = jnp.arange(kit_table.ITEM_PLACES)

    def of_kind(kind: Any) -> Any:
        upto = jnp.cumsum(of_item * (t.thrown_kind == kind))
        which = jnp.minimum(jnp.searchsorted(upto, places, side="right"), of_item.shape[0] - 1)
        return jnp.where(places < upto[-1], t.thrown_item[which], -1)

    return Worn(
        guns=guns,
        explosives=(cart.counts @ t.explosive).at[ALL_KINDS.index("launcher")].add(rounds),
        launcher=jnp.where(rank.max() > 0, t.launcher[rank.argmax()], 0),
        under=under,
        items=jax.vmap(of_kind)(jnp.arange(len(ALL_KINDS))),
        armour=t.armour[plate],
        armour_class=t.armour_class[plate],
        weight=weight.astype(jnp.float32),
        motion=t.motion[weight],
        night_vision=(bought & t.night).any(),
        klass=t.class_index[cart.klass],
        capacity=weapon_slots.BASE_CAPACITY + cart.counts @ t.change,
        block=_block(
            stats(0),
            (fitted[0][:, None] * t.under_stats[g[0]]).sum(0) * held[0],
            (under_row >= 0) & (under_at == 0),
            stats(1),
            held[1],
        ),
    )


__all__ = ["DeviceCatalogue", "KitTables", "Worn", "build", "cart_of", "kit_of"]
