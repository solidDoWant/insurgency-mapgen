"""The weapons each side carries in played rounds: the stock kits of the engine baselines.

Calibration plays with the same weapons as the engine baselines, so the fit compares like with like.

* Attackers (the measurement puppets) carry one fixed weapon per slot. Every baseline run gives the six
  puppets the same kits in the same order (`ATTACKER_KITS`); a seventh attacker starts the list again.
* Defenders (the stock bots) pick a kit each life, so a bot has no fixed weapon. The baselines show only
  which weapon made each kill. `DEFENDER_KILLS` holds those counts (gun kills only: explosives are not in
  the simulator), and `defender_weapons` spreads the defenders over the weapons in proportion to them, by
  largest remainder, with ties to the weapon listed first.

`kit_guns` turns the weapon names into `mapgen.sim.guns.Gun` rows. A weapon whose reload times are not
measured yet takes them from a measured weapon of the same class (`STAND_INS`); `stand_ins` lists the
weapons that did, and `report_block` marks them ``stand-in`` in the calibration report. It also lists the
stock class kit primaries too (`loadout.kit_primaries`). A weapon with no measured rack time takes the rack time of
the same stand-in (`rack_stand_ins`), also marked ``stand-in`` in the report. A weapon with no measured draw time
takes the stand-in's in `kit_guns`; so does a weapon with no holster time (`holster_stand_ins`, marked
``stand-in`` in ``kits.holsters``), and one with neither holsters for its own draw time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final

from mapgen.sim import guns, kit_values, theater_values, weapon_slots
from mapgen.sim.guns import Gun

# The puppets' weapons by slot, the same in every baseline run.
ATTACKER_KITS: Final = (
    "weapon_mp5",
    "weapon_mk18",
    "weapon_m16a4",
    "weapon_m590",
    "weapon_m16a4",
    "weapon_m14",
)
# Kills by the stock bots' guns over all baseline runs, by weapon.
DEFENDER_KILLS: Final = (
    ("weapon_rpk", 854),
    ("weapon_akm", 367),
    ("weapon_sterling", 250),
)
# How the report describes the defenders' split, with its caveat.
DEFENDER_SPLIT: Final = (
    "defenders are spread over the weapons in proportion to their gun kills in the baselines; a kill share is"
    " not a carry share, because a better gun kills more often"
)
# A weapon with no measured reload times or rack time takes them from this measured weapon of the same class.
STAND_INS: Final[Mapping[str, str]] = {
    "weapon_m16a4": "weapon_m4a1",
    "weapon_mk18": "weapon_m4a1",
    "weapon_m14": "weapon_m4a1",
    "weapon_akm": "weapon_m4a1",
    "weapon_mp5": "weapon_ump45",
    "weapon_sterling": "weapon_ump45",
    "weapon_rpk": "weapon_m249",
    "weapon_aks74u": "weapon_m4a1",
    "weapon_fal": "weapon_m4a1",
    "weapon_galil_sar": "weapon_m4a1",
    "weapon_l1a1": "weapon_m4a1",
    "weapon_mini14": "weapon_m4a1",
    "weapon_sks": "weapon_m4a1",
    "weapon_m1a1": "weapon_ump45",
    "weapon_mp40": "weapon_ump45",
}
# The vests of the live server's kits, from the classes' buy orders. Each security class but the medic, whose own vest
# holds as much, can wear the tactical carrier. The insurgent machine gunner, sharpshooter and submachine gunner buy the
# chest rig and the other armed classes the chest carrier.
SECURITY_VEST: Final = "sec_tactical_carrier"
INSURGENT_VEST: Final = "ins_chest_carrier"
INSURGENT_RIG: Final = "ins_chest_rig"
_RIG_CLASSES: Final = frozenset({"lmg", "smg", "sniper_rifle"})

_RELOAD_FIELDS: Final = ("chamber", "tactical", "empty")
_ROUND_FIELDS: Final = ("first_round", "per_round", "chamber_time", "interrupt", "finish")


def _reload_fields(gun: Gun) -> tuple[str, ...]:
    """The reload fields a stand-in fills: the loading times of a round-by-round gun, else the magazine reloads."""
    return _ROUND_FIELDS if gun.round_by_round else _RELOAD_FIELDS


def kit_primaries() -> list[str]:
    """The primaries of the stock class kits, sorted."""
    classes = kit_values.load()["classes"]
    assert isinstance(classes, dict)
    return sorted({str(c["primary"]) for c in classes.values()})


def secondary_of(weapon: str, doc: Mapping[str, object] | None = None) -> str | None:
    """The secondary that a class kit with `weapon` as its primary names in its buy order: the first such class by
    template name that names one. ``None`` when no class with this primary has a secondary."""
    doc = kit_values.load() if doc is None else doc
    classes = doc["classes"]
    assert isinstance(classes, Mapping)
    for name in sorted(classes):
        if classes[name]["primary"] == weapon and classes[name]["secondary"]:
            return str(classes[name]["secondary"])
    return None


def grips_of(weapon: str, doc: Mapping[str, object] | None = None) -> tuple[str, ...]:
    """The upgrades that change the kick of `weapon` in the buy order of the class kit that carries it as its primary:
    the first such class by template name, as in `secondary_of`."""
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    doc = kit_values.load() if doc is None else doc
    classes = doc["classes"]
    assert isinstance(classes, Mapping)
    upgrades = weapon_stats.load()["upgrades"]
    kick = (weapon_stats.VERTICAL_KICK_KEY, weapon_stats.LATERAL_KICK_KEY)
    for name in sorted(classes):
        if classes[name]["primary"] == weapon:
            bought = [str(e["name"]) for e in classes[name]["buy_order"] if e["kind"] == "weapon_upgrade"]
            return tuple(n for n in bought if any(upgrades.get(n, {}).get("values", {}).get(k, 1) != 1 for k in kick))
    return ()


def attacker_weapons(count: int) -> list[str]:
    """The weapons of `count` attackers, slot by slot."""
    return [ATTACKER_KITS[i % len(ATTACKER_KITS)] for i in range(count)]


def defender_weapons(count: int, kills: Sequence[tuple[str, int]] = DEFENDER_KILLS) -> list[str]:
    """The weapons of `count` defenders, in proportion to `kills` by largest remainder, grouped by weapon in
    the order of `kills`."""
    total = sum(k for _, k in kills)
    if count < 0 or total <= 0:
        raise ValueError("need a non-negative count and some kills")
    whole = [count * k // total for _, k in kills]
    left = count - sum(whole)
    # Largest remainder first; ties go to the weapon listed first.
    order = sorted(range(len(kills)), key=lambda i: (-(count * kills[i][1] % total), i))
    for i in order[:left]:
        whole[i] += 1
    return [name for (name, _), n in zip(kills, whole, strict=True) for _ in range(n)]


def stand_ins(
    weapons: Sequence[str], table: Mapping[str, Gun] | None = None, sources: Mapping[str, str] = STAND_INS
) -> dict[str, str]:
    """The weapons among `weapons` that take their reload times from a stand-in (`sources`), with that stand-in."""
    table = guns.GUNS if table is None else table
    out: dict[str, str] = {}
    for weapon in sorted(set(weapons)):
        gun = table[weapon]
        if weapon in sources and any(getattr(gun, name) is None for name in _reload_fields(gun)):
            out[weapon] = sources[weapon]
    return out


def rack_stand_ins(
    weapons: Sequence[str], table: Mapping[str, Gun] | None = None, sources: Mapping[str, str] = STAND_INS
) -> dict[str, str]:
    """The weapons among `weapons` that take their rack time from a stand-in (`sources`), with that stand-in."""
    table = guns.GUNS if table is None else table
    return {
        weapon: sources[weapon]
        for weapon in sorted(set(weapons))
        if table[weapon].rack is None and weapon in sources and table[sources[weapon]].rack is not None
    }


def holster_stand_ins(
    weapons: Sequence[str], table: Mapping[str, Gun] | None = None, sources: Mapping[str, str] = STAND_INS
) -> dict[str, str]:
    """The weapons among `weapons` with no holster time whose stand-in (`sources`) has one, with that stand-in. A
    weapon with neither keeps its draw time as the holster (`mapgen.sim.jaxguns.switch_seconds`)."""
    table = guns.GUNS if table is None else table
    return {
        weapon: sources[weapon]
        for weapon in sorted(set(weapons))
        if table[weapon].holster is None and weapon in sources and table[sources[weapon]].holster is not None
    }


def insurgent_vest(weapon: str) -> str:
    """The vest of the insurgent class that carries a weapon of the class of `weapon`."""
    return INSURGENT_RIG if guns.weapon_class(weapon) in _RIG_CLASSES else INSURGENT_VEST


def with_vest(gun: Gun, weapon: str, vest: str | None, slots: Mapping[str, Any] | None = None) -> Gun:
    """`gun` with the spares that a kit gives it: the weapon's own, plus the ``extra_ammo`` of the worn `vest` for the
    weapon's slot, up to the carry limit of its ammunition (static read of ``CPlayerWeaponPurchase::GiveWeapon``). The
    extra count is in magazines, and in tubes for a gun with loose rounds. `slots` is the slot table to read
    (`mapgen.sim.weapon_slots`); a vest that is not in it adds nothing."""
    slots = weapon_slots.load() if slots is None else slots
    if vest is None or vest not in slots["gear"]:
        return gun
    return with_extra(gun, weapon, weapon_slots.extra_ammo(slots, [vest], weapon))


def with_extra(gun: Gun, weapon: str, count: int) -> Gun:
    """`gun` with `count` more magazines, or tubes for a gun with loose rounds, up to the carry limit of `weapon`."""
    if gun.spares is None or not count:
        return gun
    extra = count * (max(gun.magazine or 1, 1) if gun.round_by_round else 1)
    limit = guns.carry_limit(weapon)
    spares = gun.spares + extra
    return replace(gun, spares=spares if limit is None else min(spares, max(limit, gun.spares)))


def kit_guns(
    weapons: Sequence[str],
    table: Mapping[str, Gun] | None = None,
    sources: Mapping[str, str] = STAND_INS,
    vests: Sequence[str | None] | None = None,
) -> list[Gun]:
    """One `Gun` per weapon name: the table's row, with a stand-in's (`sources`) reload times and rack time where
    its own are missing, field by field. `vests` is the vest each weapon's owner wears (`with_vest`)."""
    table = guns.GUNS if table is None else table
    swaps = stand_ins(weapons, table, sources)
    racks = rack_stand_ins(weapons, table, sources)
    holsters = holster_stand_ins(weapons, table, sources)
    rows = []
    for weapon in weapons:
        gun = table[weapon]
        if weapon in swaps:
            source = table[swaps[weapon]]
            gun = replace(
                gun,
                **{name: getattr(source, name) for name in _reload_fields(gun) if getattr(gun, name) is None},
            )
        if weapon in racks:
            gun = replace(gun, rack=table[racks[weapon]].rack)
        if gun.draw is None and weapon in sources and table[sources[weapon]].draw is not None:
            gun = replace(gun, draw=table[sources[weapon]].draw)
        if weapon in holsters:
            gun = replace(gun, holster=table[holsters[weapon]].holster)
        rows.append(gun)
    if vests is not None:
        rows = [with_vest(gun, weapon, vest) for gun, weapon, vest in zip(rows, weapons, vests, strict=True)]
    return rows


def secondary_guns(weapons: Sequence[str], vests: Sequence[str | None] | None = None) -> list[Gun | None]:
    """The secondary gun of each primary in `weapons` (`secondary_of`): the pistol's theater row with the stand-in's
    reload, rack and draw times, and the spares of the owner's vest (`vests`, one per primary); ``None`` where the class
    kit has no secondary."""
    names = [secondary_of(w) for w in weapons]
    table = {name: guns.stat_row(name) for name in sorted({n for n in names if n is not None})}
    rows = dict(zip(table, kit_guns(list(table), {**guns.GUNS, **table}), strict=True))
    worn = [None] * len(names) if vests is None else vests
    return [None if name is None else with_vest(rows[name], name, vest) for name, vest in zip(names, worn, strict=True)]


def missing_racks(weapons: Sequence[str], table: Mapping[str, Gun] | None = None) -> list[str]:
    """The weapons among `weapons` with no rack time, measured or from a stand-in, sorted."""
    table = guns.GUNS if table is None else table
    racks = rack_stand_ins(weapons, table)
    return sorted({weapon for weapon in weapons if table[weapon].rack is None and weapon not in racks})


def spares_differences(
    weapons: Sequence[str], table: Mapping[str, Gun] | None = None, values: Mapping[str, object] | None = None
) -> dict[str, dict[str, int]]:
    """The weapons among `weapons` whose spares in `table` differ from the stock theater's ``clip_default``,
    which the engine baselines (puppet kits and stock bots) played with: ``{"baseline": n, "simulator": m}``."""
    table = guns.GUNS if table is None else table
    values = theater_values.load() if values is None else values
    out: dict[str, dict[str, int]] = {}
    for weapon in sorted(set(weapons)):
        stock = theater_values.stock_value(values, "weapons", weapon, "ammo_clip/clip_default")
        mine = table[weapon].spares
        if isinstance(stock, float | int) and mine is not None and int(stock) != mine:
            out[weapon] = {"baseline": int(stock), "simulator": mine}
    return out


def report_block(table: Mapping[str, Gun] | None = None) -> dict[str, object]:
    """The kits for a calibration report: the attackers' weapons by slot, the defenders' kill counts, and each
    weapon that plays with a stand-in's reload times, marked ``stand-in``, with the fields taken from it, and
    each weapon that plays with a stand-in's rack time, marked ``stand-in`` with the weapon it comes from, and
    each weapon whose spare magazines in the simulator differ from the stock theater's the baselines played with."""
    table = guns.GUNS if table is None else table
    weapons = [*ATTACKER_KITS, *(name for name, _ in DEFENDER_KILLS), *(w for w in kit_primaries() if w in table)]
    return {
        "attackers": list(ATTACKER_KITS),
        "defender_kills": dict(DEFENDER_KILLS),
        "defender_split": DEFENDER_SPLIT,
        "reloads": {
            weapon: {
                "fields": [name for name in _reload_fields(table[weapon]) if getattr(table[weapon], name) is None],
                "from": source,
                "status": "stand-in",
            }
            for weapon, source in stand_ins(weapons, table).items()
        },
        "racks": {
            weapon: {"from": source, "status": "stand-in"} for weapon, source in rack_stand_ins(weapons, table).items()
        },
        "holsters": {
            weapon: {"from": source, "status": "stand-in"}
            for weapon, source in holster_stand_ins(weapons, table).items()
        },
        "spares": spares_differences(weapons, table),
    }


__all__ = [
    "ATTACKER_KITS",
    "DEFENDER_KILLS",
    "DEFENDER_SPLIT",
    "INSURGENT_RIG",
    "INSURGENT_VEST",
    "SECURITY_VEST",
    "STAND_INS",
    "attacker_weapons",
    "defender_weapons",
    "holster_stand_ins",
    "insurgent_vest",
    "kit_guns",
    "kit_primaries",
    "missing_racks",
    "rack_stand_ins",
    "report_block",
    "secondary_guns",
    "spares_differences",
    "stand_ins",
    "with_extra",
    "with_vest",
]
