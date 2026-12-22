"""The raised sights (aim down sights): how long a weapon takes to raise and to lower them, and what they change.

The rule is a static read of the game's server library (`CINSPlayer::SetIronsights`, `CINSWeapon::ShouldBeInIronsight`,
`CINSGameMovement::CheckParameters`, `CINSWeapon::CreateRecoil`) with the values of the theater
(`mapgen.sim.theater_reads`). The sights leave the spread, the turn speed and the fire rate as they are. Their zoom and
their sway are parts of a person's own screen and are not modelled.
"""

from __future__ import annotations

from functools import cache
from typing import Final, NamedTuple

import numpy as np

from mapgen.sim import theater_reads


class Sights(NamedTuple):
    """One weapon's sights. A weapon without any has no times and a factor of 1."""

    has: bool
    raise_seconds: float
    lower_seconds: float
    kick: float  # what a round's kick is multiplied by with the sights up


NO_SIGHTS: Final = Sights(False, 0.0, 0.0, 1.0)


@cache
def of(weapon: str, weight: float = 0.0) -> Sights:
    """The sights of `weapon` for a player who carries `weight`."""
    row = theater_reads.load()["weapons"].get(weapon, {}).get("sights")
    if row is None:
        return NO_SIGHTS
    points = row["recoil_by_weight"]
    curve = float(np.interp(weight, [p["x"] for p in points], [p["y"] for p in points])) if points else 1.0
    return Sights(
        True, row["in_time"]["value"], row["out_time"]["value"], row["recoil_ironsight_frac"]["value"] * curve
    )


def kick(weapon: str, weight: float = 0.0) -> float:
    """What the raised sights leave of a round's kick."""
    return of(weapon, weight).kick


__all__ = ["NO_SIGHTS", "Sights", "kick", "of"]
