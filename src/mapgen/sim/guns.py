"""Per-weapon fire cycle, magazines and reload times for the engagement model.

`Gun` holds one weapon's numbers. `GUNS` is the table of the game's weapons. Each value comes from the
theater (its key path under ``theater/weapons/<weapon>/``), from the measurement puppet's ``measure.json``
(``mapgen.build.measure``), or is ``None`` where neither holds it yet. Theater values win over measured
ones; measured values fill what the theater does not hold, mainly the reload times. A weapon whose row has
a ``None`` in a field the engagement model needs cannot be used yet (`Gun.missing`); tests build their own
`Gun` values in code.

Sources of the filled values:

* ``cycle``: 60 / ``rounds_per_minute`` from the theater; for the pump and bolt weapons, which have no
  ``rounds_per_minute``, the measured time between two shots (``fire[].cycle_seconds``).
* ``magazine``: ``ammo_clip/clip_max_rounds``. ``spares``: ``ammo_clip/clip_default``, the magazines
  carried for a magazine weapon and the loose rounds for a round-by-round weapon.
* ``chamber``: ``magazines[].chambered_round`` (a tactical reload gives magazine + 1 when true).
* ``tactical`` and ``empty``: ``reload[].seconds`` by kind.
* ``first_round``, ``per_round``, ``chamber_time`` and ``interrupt``: ``round_by_round[]``.
* ``choice``: ``next_magazine.rule`` (one rule for every weapon in the measurement).

Spread, pellets, the range cutoff and the friendly-fire factor (`Gun.spread`, `Gun.pellets`, `Gun.cutoff`,
`Gun.friendly`) shape where a round goes besides the target (`mapgen.sim.jaxguns.stray_chances`). Spread
and the friendly-fire factor are fitted in calibration; until then they are 0 (no stray hits) in the table.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Final, Literal

Choice = Literal["fullest", "next"]


@dataclass(frozen=True)
class Gun:
    """One weapon's fire cycle, ammunition and reloads. Times are seconds; `None` is not measured yet.

    A magazine weapon carries `spares` magazines of `magazine` rounds besides the one in the gun. A
    round-by-round weapon (`round_by_round`) carries `spares` loose rounds and loads them one at a time:
    `first_round` seconds to the first, `per_round` for each next one, plus `chamber_time` when the gun was
    empty; firing interrupts the loading, and the shot comes `interrupt` seconds after.

    Each round fires `pellets` pellets in a cone of half-angle `spread` (radians). A round reaches no
    target beyond `cutoff` units (`None`: no cutoff). `friendly` scales the chance that a round hits a
    teammate near the line of fire.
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

    def missing(self) -> tuple[str, ...]:
        """The fields the engagement model needs that are not measured yet."""
        needed: tuple[str, ...]
        if self.round_by_round:
            needed = ("cycle", "magazine", "spares", "first_round", "per_round", "chamber_time", "interrupt")
        else:
            needed = ("cycle", "magazine", "spares", "chamber", "tactical", "empty")
        return tuple(f.name for f in fields(self) if f.name in needed and getattr(self, f.name) is None)


GUNS: Final[dict[str, Gun]] = {
    "weapon_m4a1": Gun(cycle=60 / 740, magazine=30, spares=3, chamber=False, tactical=2.843, empty=2.843),
    "weapon_m249": Gun(cycle=60 / 775, magazine=200, spares=1, chamber=False, tactical=7.187, empty=9.281),
    "weapon_ump45": Gun(cycle=60 / 600, magazine=25, spares=3, chamber=False, tactical=2.546, empty=2.546),
    "weapon_m590": Gun(
        cycle=0.9201,
        magazine=8,
        spares=24,
        round_by_round=True,
        first_round=1.125,
        per_round=0.7343,
        chamber_time=0.0,
        interrupt=0.953,
    ),
    "weapon_m40a1": Gun(
        cycle=1.7677,
        magazine=5,
        spares=15,
        round_by_round=True,
        first_round=1.25,
        per_round=0.8125,
        chamber_time=0.0,
        interrupt=1.515,
    ),
    # The theater holds the magazines; the puppet has not measured these two yet.
    "weapon_toz": Gun(cycle=None, magazine=6, spares=18, round_by_round=True),
    "weapon_mosin": Gun(cycle=None, magazine=5, spares=15, round_by_round=True),
}


__all__ = ["GUNS", "Choice", "Gun"]
