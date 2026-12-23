"""Drawn kits as arrays: which gun rows, explosives and armour each bot has in each of its lives.

`plan` draws the kits of a batch on the host, before the simulator is compiled, and `KitTable` holds them:

* a catalogue with one row for each different gun: a weapon, its theater upgrades and the extra magazines of the vest.
  Its values come from `mapgen.sim.weapon_stats` only, so an upgrade has the effects that module gives it;
* a table with one row for each kit: its gun rows, its count of each explosive kind, its armour, its weight and whether
  it has night vision goggles;
* for each round, bot and life the kit's row. A bot that lives more often than the table has lives starts again at the
  first one.

A model that chooses kits needs kits that `plan` did not draw. `with_room` adds empty rows to a table, and `write` puts
chosen kits into them. The compiled step takes the table as an input, so new rows need no new compile.

A class keeps its squad slot for the whole round, and each life gets a new kit of that class. The kits come from cells,
one for each pair of supply points and class, with `CELL_KITS` draws each, so that a batch of thousands of rounds does
not draw millions of kits. A round takes any kit of its cell, and no kit costs more than the round's points.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import cache
from typing import Any, Final

import numpy as np

from mapgen.sim import (
    bullet_damage,
    guns,
    kit_draw,
    kit_values,
    live_classes,
    theater_reads,
    thrown,
    weapon_slots,
    weapon_stats,
)
from mapgen.sim.bullet_hits import DamageTable
from mapgen.sim.bullet_pierce import PierceTable
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.guns import MELEE_CLASS, Gun
from mapgen.sim.jaxbullets import BulletRows
from mapgen.sim.jaxdrops import GUN_SLOTS, NO_LIMIT
from mapgen.sim.kit_draw import DrawnGun, DrawnKit, DrawSettings, Pool
from mapgen.sim.kits import with_extra
from mapgen.sim.launcher_flight import KIT_LAUNCHERS
from mapgen.sim.level0loadout import ARMOUR_ITEMS

# The simulator's kind of each explosive. The grenades of one kind play alike.
KIND_OF: Final[Mapping[str, str]] = {
    "weapon_m67": "frag",
    "weapon_f1": "frag",
    "weapon_m26a2": "frag",
    "weapon_geballteladung": "bundle",
    "weapon_m18": "smoke",
    "weapon_m18_us": "smoke",
    "weapon_m18_ins": "smoke",
    "weapon_m84": "flash",
    "weapon_molotov": "fire",
    "weapon_anm14": "incendiary",
    "weapon_rpg7": "launcher",
    "weapon_at4": "launcher",
    "weapon_law": "launcher",
    "weapon_c4_clicker": "c4",
    "weapon_c4_ied": "c4",
}
# The most frags of a kit that play the values of their own items (`KitTable.frags`).
FRAG_PLACES: Final = 8


def most_carried() -> tuple[int, ...]:
    """The most grenades of each of `ALL_KINDS` that a player can hold: the largest ``carry`` of the theater among those
    of the kind. A launcher's rounds are in the launcher, so it has no limit here."""
    carry = live_classes.load()["carry"]
    most = dict.fromkeys(ALL_KINDS, 0)
    for name, kind in KIND_OF.items():
        most[kind] = max(most[kind], int(carry[name]["value"]))
    return tuple(NO_LIMIT if kind == "launcher" else count for kind, count in most.items())


EMPTY_HAND: Final = Gun(cycle=1.0, magazine=0, spares=0, chamber=False, tactical=1.0, empty=1.0, rack=0.0, draw=0.0)
_ANY_GUN: Final = "weapon_m4a1"
# The most magazines a drawn gun carries, with the largest vest. A filler row holds as many, so every padded table has
# arrays of the same shape.
MOST_MAGAZINES: Final = 24
# The stats of a knife that the simulator plays.
KNIFE_STATS: Final = ("class_melee", "fire_cycle", "melee_range", "melee_damage")
# The slot numbers of the catalogue: those of `mapgen.sim.jaxdrops`, which drops and takes guns only, then the knife's.
_LIST_SLOTS: Final = (*GUN_SLOTS, weapon_slots.MELEE_SLOT)
LIVES: Final = 8
CELL_KITS: Final = 8


@dataclass(frozen=True)
class KitTable:
    """The kits of a batch (see the module docstring). K kits, G hit groups, R rounds, A bots, L lives."""

    guns: tuple[Gun, ...]
    names: tuple[DrawnGun, ...]  # the weapon and the upgrades of each catalogue row
    ammo: tuple[str, ...]  # the theater ammunition each row fires
    bullets: BulletRows  # what the rounds of each row do
    kits: tuple[DrawnKit, ...]
    kit_guns: np.ndarray[
        Any, Any
    ]  # K x LIST_PLACES catalogue rows, -1 for none; the first is the gun in hand, the last the knife
    explosives: np.ndarray[Any, Any]  # K x len(ALL_KINDS)
    launchers: np.ndarray[Any, Any]  # K: which of `launcher_flight.KIT_LAUNCHERS` it holds, 0 with none
    # K x FRAG_PLACES rows of `thrown.frag_names`, -1 for none: the item at place n - 1 is thrown when n frags are left,
    # so the last to go are first. The frags that go off at their first contact go last.
    frags: np.ndarray[Any, Any]
    armour: np.ndarray[Any, Any]  # K x G damage factors
    weights: np.ndarray[Any, Any]  # K: what the kit weighs, for how its bearer speeds up and stops
    night_vision: np.ndarray[Any, Any]  # K: whether the kit has night vision goggles
    kit_class: np.ndarray[Any, Any]  # K: the class of the kit, an index into `live_classes.names`; -1 for a filler row
    slots: np.ndarray[
        Any, Any
    ]  # C: the slot of each catalogue row (`jaxdrops.GUN_SLOTS`, then the knife), -1 for the empty hand
    capacity: np.ndarray[Any, Any]  # K x (`jaxdrops.GUN_SLOTS` and the explosive slot): what the worn gear lets it hold
    lives: np.ndarray[Any, Any]  # R x A x L kit rows
    budgets: np.ndarray[Any, Any]  # R x A supply points; 0 for a bot of the server
    padded: bool = False

    def pellet_slots(self) -> tuple[int, ...]:
        """For each bot, the most bullets that one shot of any gun it can get fires. A gun it picks up counts too, so
        with drops every bot needs `most_pellets`. In a padded table every bot has `most_pellets`, so that the kits of
        another seed need no new compile."""
        if self.padded:
            return (self.most_pellets(),) * self.lives.shape[1]
        pellets = np.asarray([g.pellets for g in self.guns])
        rows = self.kit_guns[self.lives]  # R x A x L x LIST_PLACES
        most = np.where(rows >= 0, pellets[np.maximum(rows, 0)], 1).max(axis=(0, 2, 3))
        return tuple(int(n) for n in most)

    def most_pellets(self) -> int:
        return max(g.pellets for g in self.guns)


def padded(t: KitTable, pellets: int, least: tuple[int, int] = (1, 1)) -> KitTable:
    """`t` with its catalogue and its kits filled up to a power of two. No life has a filler row. A step compiles for
    the shapes of its inputs, so the tables of most seeds then share one compiled step. `pellets` is the most bullets of
    one shot in the theater. `least` is the fewest guns and kits of the filled tables: with enough of them, the tables
    of all seeds have the same shape."""
    guns, kits = _filler(len(t.guns) + 1, least[0]), _filler(len(t.kit_guns), least[1])
    carried = max((g.spares or 0 for g in t.guns if not g.round_by_round), default=0)
    if carried > MOST_MAGAZINES or t.most_pellets() > pellets:
        raise kit_draw.KitDrawError(f"a drawn gun has {carried} magazines and up to {t.most_pellets()} pellets")
    # The first filler gun has the largest counts and the shortest cycle, so a kit that a model
    # chooses later fits the compiled step; the others are empty hands.
    largest = replace(EMPTY_HAND, magazine=1, spares=MOST_MAGAZINES, pellets=pellets, cycle=fastest_cycle())
    more = (largest, *([EMPTY_HAND] * guns))

    def rows(values: Any, count: int) -> np.ndarray[Any, Any]:
        table = np.asarray(values)
        return np.concatenate([table, np.repeat(table[:1], count, axis=0)])

    bullets = t.bullets
    return replace(
        t,
        guns=(*t.guns, *more),
        names=(*t.names, *([DrawnGun(kit_values.NO_WEAPON)] * len(more))),
        ammo=(*t.ammo, *([t.ammo[0]] * len(more))),
        bullets=replace(
            bullets,
            damage=DamageTable(*(rows(getattr(bullets.damage, f.name), len(more)) for f in fields(DamageTable))),
            pierce=PierceTable(*(rows(getattr(bullets.pierce, f.name), len(more)) for f in fields(PierceTable))),
            suppression=(*bullets.suppression, *([bullets.suppression[0]] * len(more))),
        ),
        slots=rows(t.slots, len(more)),
        kit_guns=rows(t.kit_guns, kits),
        explosives=rows(t.explosives, kits),
        launchers=rows(t.launchers, kits),
        frags=rows(t.frags, kits),
        armour=rows(t.armour, kits),
        capacity=rows(t.capacity, kits),
        kit_class=np.concatenate([t.kit_class, np.full(kits, -1, np.int32)]),
        weights=rows(t.weights, kits),
        night_vision=rows(t.night_vision, kits),
        padded=True,
    )


# The fields of `KitTable` by what one row of them is. A field that is in none of the three stops `write`.
_GUN_FIELDS: Final = ("guns", "names", "ammo", "bullets", "slots")
_KIT_FIELDS: Final = (
    "kits",
    "kit_guns",
    "explosives",
    "launchers",
    "frags",
    "armour",
    "weights",
    "night_vision",
    "kit_class",
    "capacity",
)
_OTHER_FIELDS: Final = ("lives", "budgets", "padded")


def _bullet_leaves(rows: BulletRows) -> tuple[BulletRows, list[str], list[str]]:
    return rows, [f.name for f in fields(DamageTable)], [f.name for f in fields(PierceTable)]


def _gun_rows(t: KitTable, at: Any) -> dict[str, Any]:
    """The values of `_GUN_FIELDS` at the catalogue rows `at`."""
    rows = [int(i) for i in at]
    bullets, damage, pierce = _bullet_leaves(t.bullets)
    return {
        "guns": tuple(t.guns[i] for i in rows),
        "names": tuple(t.names[i] for i in rows),
        "ammo": tuple(t.ammo[i] for i in rows),
        "slots": t.slots[rows],
        "bullets": BulletRows(
            damage=DamageTable(**{k: getattr(bullets.damage, k)[rows] for k in damage}),
            pierce=PierceTable(**{k: getattr(bullets.pierce, k)[rows] for k in pierce}),
            suppression=tuple(bullets.suppression[i] for i in rows),
        ),
    }


def of_guns(t: KitTable, at: Any) -> KitTable:
    """`t` with the catalogue rows `at` only. Its kits still name the rows of `t`."""
    return replace(t, **_gun_rows(t, at))


def of_kits(t: KitTable, at: Any) -> KitTable:
    """`t` with the kits `at` only."""
    rows = [int(i) for i in at]
    return replace(
        t, kits=tuple(t.kits[i] for i in rows), **{k: getattr(t, k)[rows] for k in _KIT_FIELDS if k != "kits"}
    )


def with_room(t: KitTable, kits: int, guns: int) -> KitTable:
    """`t` with at least that many more rows for kits and for guns, each filled up to a power of two. The new rows
    repeat row 0 until `write` fills them, and no life has one."""
    # `padded` leaves the lists without a row on the device as they were.
    k_have, g_have = len(t.kits), len(t.guns)
    k_size, g_size = len(t.kit_guns) + kits, g_have + guns
    k_size, g_size = k_size + _filler(k_size), g_size + _filler(g_size)
    rows = {k: _fill(getattr(t, k), k_size) for k in _KIT_FIELDS if k != "kits"}
    whole = replace(t, **rows, kits=(*t.kits, *[t.kits[0]] * (k_size - k_have)))
    return of_guns(whole, [*range(g_have), *[0] * (g_size - g_have)])


def _fill(rows: np.ndarray[Any, Any], size: int) -> np.ndarray[Any, Any]:
    return np.concatenate([rows, np.repeat(rows[:1], size - len(rows), axis=0)])


def write(t: KitTable, new: KitTable, kit_at: Sequence[int], gun_at: Sequence[int]) -> KitTable:
    """`t` with the kits of `new` (the output of `table`) in its rows `kit_at` and the guns of `new` in its catalogue
    rows `gun_at`, one row for each row of `new`."""
    known = {*_GUN_FIELDS, *_KIT_FIELDS, *_OTHER_FIELDS}
    if unknown := {f.name for f in fields(KitTable)} - known:
        raise kit_draw.KitDrawError(f"no rule to write the kit table's {min(unknown)!r}")
    k_rows, g_rows = np.asarray(kit_at, np.int64), np.asarray(gun_at, np.int64)
    out: dict[str, Any] = {}
    for name in ("kits", "guns", "names", "ammo"):
        values = list(getattr(t, name))
        for i, value in zip(k_rows if name == "kits" else g_rows, getattr(new, name), strict=True):
            values[int(i)] = value
        out[name] = tuple(values)

    def put(old: Any, rows: np.ndarray[Any, Any], values: Any) -> np.ndarray[Any, Any]:
        array = np.array(old)
        array[rows] = values
        return array

    for name in _KIT_FIELDS:
        if name not in ("kits", "kit_guns"):
            out[name] = put(getattr(t, name), k_rows, getattr(new, name))
    out["kit_guns"] = put(t.kit_guns, k_rows, np.where(new.kit_guns >= 0, g_rows[np.maximum(new.kit_guns, 0)], -1))
    out["slots"] = put(t.slots, g_rows, new.slots)
    bullets, damage, pierce = _bullet_leaves(t.bullets)
    rise = list(bullets.suppression)
    for i, value in zip(g_rows, new.bullets.suppression, strict=True):
        rise[int(i)] = value

    def merged(old: Any, values: Any, names: Sequence[str]) -> dict[str, Any]:
        return {k: put(getattr(old, k), g_rows, getattr(values, k)) for k in names}

    out["bullets"] = BulletRows(
        damage=DamageTable(**merged(bullets.damage, new.bullets.damage, damage)),
        pierce=PierceTable(**merged(bullets.pierce, new.bullets.pierce, pierce)),
        suppression=tuple(rise),
    )
    return replace(t, **out)


class Wardrobe:
    """A kit table that takes chosen kits while the batch runs. Rows are only added: a dropped gun on the ground still
    names the row it had. Without room left the table doubles, which costs one compile."""

    def __init__(self, pool: Pool, t: KitTable, *, room: int) -> None:
        self.pool = pool
        self._kits, self._guns = len(t.kit_guns), len(t.guns)
        self._gun_at = {key: i for i, key in reversed(list(enumerate(zip(t.names, t.guns, strict=True))))}
        self._kit_at: dict[DrawnKit, int] = {}
        # A gun and its upgrades take about two and a half rows for each kit.
        self.table = with_room(t, room, 5 * room // 2)

    def add(self, kits: Sequence[DrawnKit]) -> tuple[list[int], list[int], list[int]]:
        """Writes the kits that have no row yet. Returns the row of each kit, then the rows of kits and the catalogue
        rows that are new."""
        more = [kit for kit in dict.fromkeys(kits) if kit not in self._kit_at]
        fresh: list[int] = []
        if more:
            none = np.zeros((1, 1, 1), np.int32)
            new, g_at = table(self.pool, more, none, none[0]), []
            for key in zip(new.names, new.guns, strict=True):
                if key not in self._gun_at:
                    self._gun_at[key] = self._guns + len(fresh)
                    fresh.append(self._gun_at[key])
                g_at.append(self._gun_at[key])
            self._kit_at.update({kit: self._kits + i for i, kit in enumerate(more)})
            self._kits, self._guns = self._kits + len(more), self._guns + len(fresh)
            if self._kits > len(self.table.kits) or self._guns > len(self.table.guns):
                self.table = with_room(self.table, len(self.table.kits), len(self.table.guns))
            self.table = write(self.table, new, [self._kit_at[kit] for kit in more], g_at)
        return [self._kit_at[kit] for kit in kits], [self._kit_at[kit] for kit in more], fresh


@cache
def fastest_cycle() -> float:
    """The seconds between two rounds of the fastest gun of the theater, with the upgrades that make a gun faster."""
    doc = Pool.live().stats
    key = "rounds_per_minute"
    values = [w["values"] for w in doc["weapons"].values()]
    values += [m["values"] for u in doc["upgrades"].values() for m in u["mods"].values()]
    return 60.0 / max(float(v[key]) for v in values if key in v)


def _filler(count: int, least: int = 1) -> int:
    """How many rows take `count` to the next power of two, and to at least `least`."""
    return max(int(2 ** math.ceil(math.log2(max(count, 1)))), least) - count


@cache
def _stat_table() -> Mapping[str, Any]:
    """The weapon stat table of the live theater, read from its file once."""
    return weapon_stats.load()


@cache
def _stats_of(gun: DrawnGun) -> np.ndarray[Any, Any]:
    doc = _stat_table()
    if gun.weapon not in doc["weapons"]:
        return np.zeros(len(weapon_stats.LAYOUT), np.float32)
    # A knife has the values of its swing only.
    knife = doc["weapons"][gun.weapon]["class"] == MELEE_CLASS
    played = KNIFE_STATS if knife else weapon_stats.played_columns(bullet_damage=True)
    values = weapon_stats.vector(doc, gun.weapon, gun.upgrades)
    return np.where(np.isin(np.asarray(weapon_stats.LAYOUT), played), values, 0.0).astype(np.float32)


def gun_stats(t: KitTable) -> np.ndarray[Any, Any]:
    """C x len(`weapon_stats.LAYOUT`): the played stats of each catalogue row, with the upgrades of the gun; all 0 for
    the empty hand."""
    return np.stack([_stats_of(gun) for gun in t.names])


def kit_blocks(t: KitTable) -> np.ndarray[Any, Any]:
    """K x `weapon_stats.KIT_WIDTH`: the kit block of each kit, with its first gun as the host weapon and its second one
    in the last part. An empty hand is a known kit with no stats."""
    stats = gun_stats(t)
    return np.stack(
        [weapon_stats.kit_block(stats[row[0]], None, stats[row[1]] if row[1] >= 0 else None) for row in t.kit_guns]
    )


def armour_classes(t: KitTable) -> np.ndarray[Any, Any]:
    """The armour class of each kit, an index into `level0loadout.ARMOUR_CLASSES`: the class whose factor on the chest
    is the nearest to that of the worn gear."""
    chest = bullet_damage.HIT_GROUPS.index("chest")
    stats = weapon_stats.load()["gear"]
    factors = [
        1.0 if item == "none" else float(stats[item].get("damagehitgroups/hitgroup_chest", 1.0))
        for item in ARMOUR_ITEMS
    ]
    return np.abs(t.armour[:, chest, None] - np.asarray(factors)).argmin(axis=1).astype(np.int32)


def holders(t: KitTable, kind: str, players: Sequence[int]) -> list[int]:
    """For each round, the first of `players` whose first life holds an explosive of `kind`; the first player when none
    does, and that one has nothing to throw."""
    held = t.explosives[t.lives[:, list(players), 0], ALL_KINDS.index(kind)] > 0  # R x P
    return [int(players[i]) for i in held.argmax(axis=1)]


def _knife(pool: Pool, kit: DrawnKit) -> str | None:
    """The melee weapon among the tools of the class; None without one."""
    slots = pool.slots["weapons"]
    return next((n for n in kit.class_tools if slots.get(n, {}).get("slot") == weapon_slots.MELEE_SLOT), None)


def _played(pool: Pool, gun: DrawnGun, extra: int) -> tuple[Gun, str]:
    """The gun that the simulator plays for a drawn one, with the `extra` magazines of the worn vest. A knife has no
    ammunition; its row names that of the empty hand, and no round of it is ever fired."""
    if pool.stats["weapons"][gun.weapon]["class"] == MELEE_CLASS:
        return guns.table_row(pool.stats, gun.weapon), _no_ammo(pool)
    configured = weapon_stats.configure(pool.stats, gun.weapon, gun.upgrades)
    played = with_extra(weapon_stats.gun(pool.stats, configured, kit_gear=False), extra)
    if configured.ammo is None:
        raise kit_draw.KitDrawError(f"{gun.weapon} has no ammunition in the stat table")
    # The cone's edge, as `mapgen.sim.guns.theater_spread` reads it, with the spread factor of the upgrades (a choke),
    # and the pellets of the ammunition it loads.
    cone = weapon_stats.fitted_values(pool.stats, configured).get("ballistics/spread", [0.0, 0.0])
    spread = math.radians(max(float(cone[0]), float(cone[1])))
    pellets = weapon_stats.pellets_of(pool.stats, configured.ammo)
    # The magazines hold the ammunition that the upgrades load, so a gun with another one cannot take them.
    return replace(played, spread=spread, pellets=pellets, ammo=configured.ammo), configured.ammo


def _no_ammo(pool: Pool) -> str:
    """The ammunition named by a row that fires none."""
    return weapon_stats.configure(pool.stats, _ANY_GUN).ammo or ""


def _curve(cells: Mapping[str, Any], prefix: str) -> list[tuple[float, float]]:
    points = {k.removeprefix(prefix): float(v) for k, v in cells.items() if k.startswith(prefix)}
    return sorted((float(k), v) for k, v in points.items() if k.isdigit())


def _padded(
    curves: Sequence[list[tuple[float, float]]], longest: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The curves as arrays of `longest` points: the last point repeats, which keeps a curve flat after it."""
    padded = np.asarray([c + [c[-1]] * (longest - len(c)) for c in curves], float)
    return padded[..., 0], padded[..., 1]


def bullet_rows(stats: Mapping[str, Any], ammo: Sequence[str], cutoffs: Sequence[float | None]) -> BulletRows:
    """What a round of each ammunition of `ammo` does, from the stat table of the live theater. `cutoffs` are the
    distances after which a round of each gun does nothing (None: never)."""
    damage, power, scale, factors, rise = [], [], [], [], []
    for name in ammo:
        cells = stats["ammo"][name]
        damage.append(_curve(cells, "damage/"))
        if not damage[-1]:
            raise kit_draw.KitDrawError(f"the stat table has no damage curve for {name}")
        power.append(_curve(cells, "penetrationpower/") or [(0.0, 0.0)])
        scale.append(_curve(cells, "penetrationdamage/") or [(0.0, 1.0)])
        groups = bullet_damage.HIT_GROUPS
        player = [float(stats["player"][f"damage/damagehitgroups/hitgroup_{g}"]) for g in groups]
        own = [float(cells.get(f"damagehitgroups/hitgroup_{g}", 1.0)) for g in groups]
        factors.append([a * b for a, b in zip(own, player, strict=True)])
        rise.append(float(cells.get("suppressionincrement", 0.0)))
    # The longest curves of the whole theater, so that the arrays of all kits have one width.
    points = {
        kind: max(1, *(len(_curve(cells, kind)) for cells in stats["ammo"].values()))
        for kind in ("damage/", "penetrationpower/", "penetrationdamage/")
    }
    far = np.asarray([np.inf if c is None else c for c in cutoffs], float)
    return BulletRows(
        damage=DamageTable(*_padded(damage, points["damage/"]), np.asarray(factors), far),
        pierce=PierceTable(*_padded(power, points["penetrationpower/"]), *_padded(scale, points["penetrationdamage/"])),
        suppression=tuple(rise),
    )


def armour_factors(pool: Pool, gear: Sequence[str]) -> list[float]:
    """The damage factor of worn gear for each hit group."""
    worn = [pool.stats["gear"].get(name, {}) for name in gear]
    out = []
    for group in bullet_damage.HIT_GROUPS:
        factor = 1.0
        for cells in worn:
            factor *= float(cells.get(f"damagehitgroups/hitgroup_{group}", 1.0))
        out.append(factor)
    return out


def kit_weight(kit: DrawnKit) -> float:
    """What a kit weighs in the checkpoint theater, counted as `mapgen.sim.kit_values.kit_weight` counts it: each weapon
    and explosive `WEAPON_WEIGHT_COUNT` times, each upgrade and each gear item once. An upgrade or a gear
    item with no weight has 0; a weapon with none is an error."""
    reads = theater_reads.load()

    def of(cells: Mapping[str, Any], name: str) -> float:
        return float(cells[name]["value"]) if name in cells else 0.0

    held = [*(g.weapon for g in kit.guns), *(name for name, _ in kit.explosives)]
    weapons = sum(kit_values.weapon_weight(name) for name in held)
    upgrades = sum(of(reads["upgrade_weights"], u) for g in kit.guns for u in g.upgrades)
    return kit_values.WEAPON_WEIGHT_COUNT * weapons + upgrades + sum(of(reads["gear_weights"], g) for g in kit.gear)


def table(pool: Pool, kits: Sequence[DrawnKit], lives: np.ndarray[Any, Any], budgets: np.ndarray[Any, Any]) -> KitTable:
    """The arrays of `kits`; `lives` (R x A x L) names each life's kit by its index."""
    rows: dict[tuple[DrawnGun, int], int] = {}
    # Row 0 is the empty hand of a kit with no gun: a gun with no round and no magazine.
    catalogue: list[Gun] = [EMPTY_HAND]
    ammo: list[str] = [_no_ammo(pool)]
    kit_guns = np.full((len(kits), weapon_slots.LIST_PLACES), -1, np.int32)

    def row_of(gun: DrawnGun, extra: int) -> int:
        key = (gun, extra)
        if key not in rows:
            played, fired = _played(pool, *key)
            rows[key] = len(catalogue)
            catalogue.append(played)
            ammo.append(fired)
        return rows[key]

    explosives = np.zeros((len(kits), len(ALL_KINDS)), np.int32)
    launchers = np.zeros(len(kits), np.int32)
    frags = np.full((len(kits), FRAG_PLACES), -1, np.int32)
    items = thrown.frag_names()
    for k, kit in enumerate(kits):
        places: dict[str, int] = {}
        for i, gun in enumerate(kit.guns):
            slot = weapon_slots.slot_of(pool.slots, gun.weapon)
            position = places.get(slot, 0)
            places[slot] = position + 1
            kit_guns[k, i] = row_of(gun, weapon_slots.extra_ammo(pool.slots, kit.gear, gun.weapon, position))
        knife = _knife(pool, kit)
        if knife is not None:
            kit_guns[k, weapon_slots.MELEE_PLACE] = row_of(DrawnGun(knife), 0)
        if not kit.guns:
            kit_guns[k, 0] = 0
        held: list[tuple[bool, int]] = []  # each frag: whether it goes off on contact, and its item
        for name, count in kit.explosives:
            if name in KIND_OF:
                explosives[k, ALL_KINDS.index(KIND_OF[name])] += count
                if KIND_OF[name] == "frag":
                    try:
                        contact = thrown.frag(name).contact
                        held += [(contact, items.index(name))] * count
                    except (thrown.ThrownError, ValueError) as error:
                        raise kit_draw.KitDrawError(str(error)) from error
                if KIND_OF[name] == "launcher":
                    # A launcher that is not listed is an error: index 0 would fly it as an RPG-7.
                    launchers[k] = KIT_LAUNCHERS.index(name)
            elif name not in kit_draw.NOT_PLAYED:
                raise kit_draw.KitDrawError(f"no rule for the explosive {name!r}")
        if len(held) > FRAG_PLACES:
            raise kit_draw.KitDrawError(f"a kit holds more than {FRAG_PLACES} frags")
        for place, (_, item) in enumerate(sorted(held, key=lambda h: not h[0])):
            frags[k, place] = item
    return KitTable(
        guns=tuple(catalogue),
        names=(DrawnGun(kit_values.NO_WEAPON), *(gun for gun, _ in rows)),
        ammo=tuple(ammo),
        bullets=bullet_rows(pool.stats, ammo, [g.cutoff for g in catalogue]),
        kits=tuple(kits),
        kit_guns=kit_guns,
        explosives=explosives,
        launchers=launchers,
        frags=frags,
        slots=np.asarray(
            [-1, *(_LIST_SLOTS.index(weapon_slots.slot_of(pool.slots, gun.weapon)) for gun, _ in rows)], np.int32
        ),
        capacity=np.asarray(
            [[weapon_slots.capacities(pool.slots, k.gear)[s] for s in (*GUN_SLOTS, "explosive")] for k in kits],
            np.int32,
        ).reshape(len(kits), -1),
        armour=np.asarray([armour_factors(pool, k.gear) for k in kits], np.float32),
        weights=np.asarray([kit_weight(k) for k in kits], np.float32),
        night_vision=np.asarray([not set(pool.stats["night_vision"]).isdisjoint(k.gear) for k in kits], bool),
        kit_class=np.asarray([live_classes.names(pool.classes).index(k.template) for k in kits], np.int32),
        lives=np.asarray(lives, np.int32),
        budgets=np.asarray(budgets, np.int32),
    )


class _Needs:
    """The explosives that a side must have in every round: by side, their names and the points for which each class
    holds one. `floor` is the fewest points for which every such side can have one."""

    def __init__(self, pool: Pool, needs: Mapping[int, Collection[str]]) -> None:
        self.names = {side: [n for n, kind in KIND_OF.items() if kind in kinds] for side, kinds in needs.items()}
        self.prices = {
            side: {
                (team, template): price
                for team in kit_draw.TEAMS
                for template in dict.fromkeys(live_classes.slots(pool.classes, team))
                if (price := kit_draw.holding_cost(pool, team, template, names)) is not None
            }
            for side, names in self.names.items()
        }
        if not all(self.prices.values()):
            raise kit_draw.KitDrawError(f"no class may carry an explosive of {needs}")
        self.floor = max((min(p.values()) for p in self.prices.values()), default=0)

    def able(self, side: int, classes: Sequence[tuple[str, str]], points: int) -> list[int]:
        """The players of a side whose class holds such an explosive for `points`."""
        prices = self.prices[side]
        return [b for b, who in enumerate(classes) if who in prices and prices[who] <= points]


class _DrawnKits:
    """The kits of a plan, `CELL_KITS` for each budget and class, drawn when they are first asked for."""

    def __init__(self, pool: Pool, seed: int, settings: DrawSettings) -> None:
        self.pool, self.seed, self.settings = pool, seed, settings
        self.kits: list[DrawnKit] = []
        self._cells: dict[tuple[int, str, str], range] = {}
        self._holding: dict[tuple[int, str, str, tuple[str, ...]], int] = {}
        self._most = kit_draw.most_expensive(pool)
        self._classes = sorted(pool.classes["classes"])

    def _rng(self, use: int, points: int, team: str, template: str) -> np.random.Generator:
        entropy = [self.seed, use, points, kit_draw.TEAMS.index(team), self._classes.index(template)]
        return np.random.default_rng(np.random.SeedSequence(entropy))

    def _draw(
        self, points: int, team: str, template: str, rng: np.random.Generator, needs: Collection[str] = ()
    ) -> None:
        measured = bool(rng.random() < self.settings.measured_share)
        self.kits.append(kit_draw.draw_kit(self.pool, team, template, points, rng, measured=measured, needs=needs))

    def cell(self, points: int, team: str, template: str) -> range:
        # No kit costs more than `_most`, so all larger budgets draw the same kits.
        key = (min(points, self._most), team, template)
        if key not in self._cells:
            rng = self._rng(1, *key)
            start = len(self.kits)
            for _ in range(CELL_KITS):
                self._draw(*key, rng)
            self._cells[key] = range(start, start + CELL_KITS)
        return self._cells[key]

    def holds(self, row: int, names: Collection[str]) -> bool:
        return any(name in names for name, _ in self.kits[row].explosives)

    def holding(self, points: int, team: str, template: str, names: Sequence[str]) -> list[int]:
        """The kits of a cell that hold an explosive of `names`; with none, one more kit that does."""
        found = [k for k in self.cell(points, team, template) if self.holds(k, names)]
        if found:
            return found
        at = (min(points, self._most), team, template)
        key = (*at, tuple(names))
        if key not in self._holding:
            self._holding[key] = len(self.kits)
            self._draw(*at, self._rng(2, *at), names)
        return [self._holding[key]]


def plan(
    pool: Pool,
    seed: int,
    rounds: int,
    sides: Sequence[int],
    *,
    settings: DrawSettings | None = None,
    budget: int | None = None,
    stock_sides: Sequence[int] = (),
    needs: Mapping[int, Collection[str]] | None = None,
    lives: int = LIVES,
    least: tuple[int, int] = (1, 1),
) -> KitTable:
    """The kits of every life in `rounds` rounds. `sides` is the side (0 or 1) of each bot. `budget` fixes the supply
    points of both sides, as an exam does. The bots of `stock_sides` are the server's: each has the measured kit of a
    class, drawn with the share of our server's bots that have it, and the same one in each life. `needs` gives a side
    the kinds of explosives (`KIND_OF`) of which it always has one: in each round one of its bots holds one in all its
    lives. A round with fewer points than such a kit costs gives both sides that many. The other kits stay as they are
    drawn. `least` is that of `padded`."""
    settings = settings or DrawSettings()
    must = _Needs(pool, needs or {})
    if set(must.names) & set(stock_sides):
        raise kit_draw.KitDrawError("the kits of the server's bots are not drawn, so they cannot be made to hold one")
    if budget is not None and budget < must.floor:
        raise kit_draw.KitDrawError(
            f"{budget} points pay for no explosive that a side needs; the lowest is {must.floor}"
        )
    drawn = _DrawnKits(pool, seed, settings)
    out = np.zeros((rounds, len(sides), lives), np.int32)
    budgets = np.zeros((rounds, len(sides)), np.int32)
    at = {side: [i for i, s in enumerate(sides) if s == side] for side in (0, 1)}
    stock = {}
    if stock_sides:
        for name in kit_draw.stock_classes(pool):
            stock[name] = len(drawn.kits)
            drawn.kits.append(kit_draw.stock_kit(pool, name))
    for r in range(rounds):
        round_rng, *side_rngs = (np.random.default_rng(s) for s in np.random.SeedSequence([seed, 0, r]).spawn(3))
        points = kit_draw.draw_budgets(round_rng, settings) if budget is None else (budget, budget)
        points = (max(points[0], must.floor), max(points[1], must.floor))
        for side, rng in enumerate(side_rngs):
            if side in stock_sides:
                share = np.asarray([pool.shares["stock_bots"][name]["share"] for name in stock], float)
                rows = rng.choice(list(stock.values()), size=len(at[side]), p=share / share.sum())
                out[r, at[side]] = rows[:, None]
                continue
            classes = kit_draw.draw_classes(pool, len(at[side]), rng, settings)
            # A generator of its own, so the kits of the other bots do not depend on what the side needs.
            pick = np.random.default_rng(np.random.SeedSequence([seed, 3, r, side]))
            bound = side in must.names and bool(at[side])
            while bound and not must.able(side, classes, points[side]):  # a team of medics with few points
                classes = kit_draw.draw_classes(pool, len(at[side]), pick, settings)
            for i, who in zip(at[side], classes, strict=True):
                cell = drawn.cell(points[side], *who)
                out[r, i] = cell.start + rng.integers(len(cell), size=lives)
                budgets[r, i] = points[side]
            if bound:
                names = must.names[side]
                holds = np.array([[drawn.holds(k, names) for k in out[r, i]] for i in at[side]])
                if not holds.all(axis=1).any():
                    b = int(pick.choice(must.able(side, classes, points[side])))
                    rows = np.asarray(drawn.holding(points[side], *classes[b], names))
                    i = at[side][b]
                    out[r, i] = np.where(holds[b], out[r, i], rows[pick.integers(len(rows), size=lives)])
    most_pellets = max(weapon_stats.pellets_of(pool.stats, name) for name in pool.stats["ammo"])
    return padded(table(pool, drawn.kits, out, budgets), most_pellets, least)


__all__ = [
    "CELL_KITS",
    "KIND_OF",
    "LIVES",
    "KitTable",
    "Wardrobe",
    "armour_classes",
    "armour_factors",
    "fastest_cycle",
    "gun_stats",
    "holders",
    "kit_blocks",
    "kit_weight",
    "most_carried",
    "of_guns",
    "of_kits",
    "padded",
    "plan",
    "table",
    "with_room",
    "write",
]
