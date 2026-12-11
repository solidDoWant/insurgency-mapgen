"""Per-weapon fire cycle, magazines and reload times for the engagement model.

`Gun` holds one weapon's numbers. `GUNS` is the table of the game's weapons. Each value comes from the
stock theater, read from `mapgen.sim.theater_values` (its key path under ``theater/weapons/<weapon>/``), from
the measurement puppet's ``measure.json`` (``mapgen.build.measure``), or is ``None`` where neither holds it
yet. Theater values are fixed inputs and win over measured ones; measured values fill what the theater does
not hold, mainly the reload times. A weapon whose row has a ``None`` in a field the engagement model needs
cannot be used yet (`Gun.missing`); tests build their own `Gun` values in code.

Sources of the filled values:

* ``cycle``: 60 / ``rounds_per_minute`` from the theater; for the pump and bolt weapons, which have no
  ``rounds_per_minute``, the measured time between two shots (``fire[].cycle_seconds``).
* ``magazine``: ``ammo_clip/clip_max_rounds``. ``spares``: ``ammo_clip/clip_default``, the magazines
  carried for a magazine weapon and the loose rounds for a round-by-round weapon.
* ``chamber``: ``magazines[].chambered_round`` (a tactical reload gives magazine + 1 when true).
* ``tactical`` and ``empty``: ``reload[].seconds`` by kind.
* ``first_round``, ``per_round``, ``chamber_time`` and ``interrupt``: ``round_by_round[]``.
* ``choice``: ``next_magazine.rule`` (one rule for every weapon in the measurement).
* ``rack``: ``rack[]`` with variant ``wait``, source ``give``: the ready time of the weapon's first draw after
  the game gives it. A resupply gives the same time for every measured weapon. The five measured weapons
  take it from ``tests/fixtures/engine_golden.json`` (``rack.<weapon>.give.wait.ready``);
  ``weapon_m14``, ``weapon_m16a4``, ``weapon_mk18`` and ``weapon_mp5`` from the operator's measurement run
  ``/workspace/ops-logs/1452/run1/measure.json`` (builder ``sha-b031433df843``), which the regular engine
  check does not repeat. A weapon with no measured rack keeps ``None`` and plays with a stand-in's
  (`mapgen.sim.kits.rack_stand_ins`); with racking on, a weapon with neither refuses the run
  (`mapgen.sim.kits.missing_racks`).

Spread, pellets, the range cutoff and the friendly-fire factor (`Gun.spread`, `Gun.pellets`, `Gun.cutoff`,
`Gun.friendly`) shape where a round goes besides the target (`mapgen.sim.jaxguns.stray_chances`). The table
keeps them at their defaults; `measured_spreads` gives the table with the spread and pellet count of the
weapons the operator measured (a run's ``weapon_spread`` setting, off by default, selects it). For those
weapons the spread is the theater ``ballistics/spread`` in degrees, as radians, with a spread factor of 1:
the wall test showed the same cone in every stance, speed and sights state, and a per-axis standard deviation
of about 0.41 times the theater value, which is two uniform draws on a range of one, times the value. The
theater value is the cone's edge. Weapons with no measurement (every weapon not in `MEASURED_SPREAD_WEAPONS`)
keep 0. The pellet count is the ammunition's ``bulletcount``, which the values file does not hold: the
``weapon_m590`` fires 12 pellets for each round, counted from its wall-test log (12 ``aim_range_fire`` lines
for each ``fire_tick`` in 1,490 of 1,640 rounds; the other rounds lost pellets).
Whether ``ballistics/maxrange`` stops a bullet is not measured, and the friendly-fire factor has no theater key.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any, Final, Literal

from mapgen.sim import theater_values

Choice = Literal["fullest", "next"]


@dataclass(frozen=True)
class Gun:
    """One weapon's fire cycle, ammunition and reloads. Times are seconds; `None` is not measured yet.

    A magazine weapon carries `spares` magazines of `magazine` rounds besides the one in the gun. A
    round-by-round weapon (`round_by_round`) carries `spares` loose rounds and loads them one at a time:
    `first_round` seconds to the first, `per_round` for each next one, plus `chamber_time` when the gun was
    empty; firing interrupts the loading, and the shot comes `interrupt` seconds after.

    `rack` is the seconds from the first draw after a spawn or a resupply until the weapon can fire: the
    draw racks it. Only a run with racking on reads it.

    Each round fires `pellets` pellets in a cone of half-angle `spread` (radians). A round reaches no
    target beyond `cutoff` units (`None`: no cutoff). `friendly` scales the chance that a round hits a
    teammate near the line of fire.

    `drop_partial`: a magazine reload throws the old magazine away with its rounds instead of keeping it
    (the ``weapon_mod_speed_reload`` upgrade, `with_upgrade`).
    """

    cycle: float | None
    magazine: int | None
    spares: int | None
    chamber: bool | None = None
    tactical: float | None = None
    empty: float | None = None
    round_by_round: bool = False
    first_round: float | None = None
    per_round: float | None = None
    chamber_time: float | None = None
    interrupt: float | None = None
    choice: Choice = "fullest"
    spread: float = 0.0
    pellets: int = 1
    cutoff: float | None = None
    friendly: float = 0.0
    rack: float | None = None
    drop_partial: bool = False

    def missing(self) -> tuple[str, ...]:
        """The fields the engagement model needs that are not measured yet."""
        needed: tuple[str, ...]
        if self.round_by_round:
            needed = ("cycle", "magazine", "spares", "first_round", "per_round", "chamber_time", "interrupt")
        else:
            needed = ("cycle", "magazine", "spares", "chamber", "tactical", "empty")
        return tuple(f.name for f in fields(self) if f.name in needed and getattr(self, f.name) is None)


# The weapon upgrades that change a magazine reload: the theater ``reload_speed`` (the reload time is divided
# by it) and whether the reload drops the old magazine. The engine check of the TUG 3.9 theater measured
# both: quick reload keeps the partial magazine, speed reload drops it. Nothing in either theater refills one.
RELOAD_UPGRADES: Final[Mapping[str, tuple[float, bool]]] = {
    "perk_quick_reload": (1.5, False),
    "weapon_mod_speed_reload": (2.0, True),
}


def with_upgrade(gun: Gun, upgrade: str) -> Gun:
    """`gun` with a reload upgrade: its magazine reloads are `reload_speed` times faster, and speed reload
    drops the partial magazine. Raises KeyError for an upgrade that does not change reloads."""
    speed, drop = RELOAD_UPGRADES[upgrade]
    return replace(
        gun,
        tactical=None if gun.tactical is None else gun.tactical / speed,
        empty=None if gun.empty is None else gun.empty / speed,
        drop_partial=gun.drop_partial or drop,
    )


_VALUES: Final = theater_values.load()


def _stock(weapon: str, key: str) -> object:
    return theater_values.stock_value(_VALUES, "weapons", weapon, key)


def theater_cycle(weapon: str, values: Mapping[str, object] = _VALUES) -> float | None:
    """The stock theater's time between two shots in a values document (`mapgen.sim.theater_values`):
    60 / ``rounds_per_minute``, or `None` when the theater leaves it unset or 0 (the engine then reads
    ``fire_cycle``, which the values file does not hold)."""
    rpm = theater_values.stock_value(values, "weapons", weapon, "rounds_per_minute")
    return 60 / rpm if isinstance(rpm, int | float) and rpm > 0 else None


def _count(weapon: str, key: str) -> int | None:
    value = _stock(weapon, key)
    return int(value) if isinstance(value, int | float) else None


def _gun(weapon: str, measured_cycle: float | None = None, **measured: Any) -> Gun:
    """One weapon's row: the fire cycle, magazine and spares from the stock theater values, the measured
    cycle only where the theater holds none, and the measured reloads."""
    cycle = theater_cycle(weapon)
    theater = Gun(
        cycle=measured_cycle if cycle is None else cycle,
        magazine=_count(weapon, "ammo_clip/clip_max_rounds"),
        spares=_count(weapon, "ammo_clip/clip_default"),
    )
    return replace(theater, **measured)


GUNS: Final[dict[str, Gun]] = {
    "weapon_m4a1": _gun("weapon_m4a1", rack=2.25, chamber=False, tactical=2.843, empty=2.843),
    "weapon_m249": _gun("weapon_m249", rack=2.6093, chamber=False, tactical=7.187, empty=9.281),
    "weapon_ump45": _gun("weapon_ump45", rack=1.1718, chamber=False, tactical=2.546, empty=2.546),
    "weapon_m590": _gun(
        "weapon_m590",
        measured_cycle=0.9201,
        round_by_round=True,
        first_round=1.125,
        per_round=0.7343,
        chamber_time=0.0,
        interrupt=0.953,
        rack=2.1718,
    ),
    "weapon_m40a1": _gun(
        "weapon_m40a1",
        measured_cycle=1.7677,
        round_by_round=True,
        first_round=1.25,
        per_round=0.8125,
        chamber_time=0.0,
        interrupt=1.515,
        rack=2.9687,
    ),
    # The theater holds the magazines; the puppet has not measured these two yet.
    "weapon_toz": _gun("weapon_toz", round_by_round=True),
    "weapon_mosin": _gun("weapon_mosin", round_by_round=True),
    # The stock kit weapons of the engine baselines. The puppet measured the empty reloads of these four; their
    # tactical reloads failed (no loaded magazine), so those stay unmeasured. Their rack times come from the
    # operator's measurement run (see the module docstring).
    "weapon_m16a4": _gun("weapon_m16a4", empty=2.843, rack=2.25),
    "weapon_mk18": _gun("weapon_mk18", empty=2.843, rack=2.25),
    "weapon_m14": _gun("weapon_m14", empty=3.015, rack=1.5),
    "weapon_mp5": _gun("weapon_mp5", empty=2.343, rack=1.1718),
    # The puppet has not measured the reloads of these three yet.
    "weapon_akm": _gun("weapon_akm"),
    "weapon_rpk": _gun("weapon_rpk"),
    "weapon_sterling": _gun("weapon_sterling"),
    # The other stock class kit primaries; reloads come from `mapgen.sim.kits.STAND_INS`.
    "weapon_aks74u": _gun("weapon_aks74u"),
    "weapon_fal": _gun("weapon_fal"),
    "weapon_galil_sar": _gun("weapon_galil_sar"),
    "weapon_l1a1": _gun("weapon_l1a1"),
    "weapon_m1a1": _gun("weapon_m1a1"),
    "weapon_mini14": _gun("weapon_mini14"),
    "weapon_mp40": _gun("weapon_mp40"),
    "weapon_sks": _gun("weapon_sks"),
}


# The weapons whose spread cone the wall test measured, and the pellets for each round of those that fire
# several (counted from the weapon's wall-test log).
MEASURED_SPREAD_WEAPONS: Final = frozenset(
    {"weapon_m4a1", "weapon_akm", "weapon_m249", "weapon_ump45", "weapon_m40a1", "weapon_m590"}
)
MEASURED_PELLETS: Final[Mapping[str, int]] = {"weapon_m590": 12}


def theater_spread(weapon: str, values: Mapping[str, object] = _VALUES) -> float:
    """The cone edge of a weapon in radians: the stock theater ``ballistics/spread`` (degrees, the larger of its
    two angles), with a spread factor of 1."""
    value = theater_values.stock_value(values, "weapons", weapon, "ballistics/spread")
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"{weapon!r} has no theater ballistics/spread")
    return math.radians(max(float(value[0]), float(value[1])))


def measured_spreads(table: Mapping[str, Gun] = GUNS) -> dict[str, Gun]:
    """`table` with the measured spread (and pellet count) on each weapon of `MEASURED_SPREAD_WEAPONS`."""
    return {
        weapon: replace(gun, spread=theater_spread(weapon), pellets=MEASURED_PELLETS.get(weapon, gun.pellets))
        if weapon in MEASURED_SPREAD_WEAPONS
        else gun
        for weapon, gun in table.items()
    }


__all__ = [
    "GUNS",
    "MEASURED_PELLETS",
    "MEASURED_SPREAD_WEAPONS",
    "Choice",
    "Gun",
    "measured_spreads",
    "theater_cycle",
    "theater_spread",
]
