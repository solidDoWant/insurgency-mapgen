"""Cases of the parity guard about what is fitted to a gun and about suppression (see `test_parity_guard.py`)."""

from __future__ import annotations

import functools
from collections.abc import Callable

import numpy as np

from tests.sim import parity_squads as squads
from tests.sim import parity_world as world

RIFLE, GRIP = "weapon_m4a1", "underbarrel_foregrip_sec1"
SHOTGUN, CHOKE = "weapon_toz", "shotgun_choke_full"
# Near the end of the gun's range of 1500 units, where its cone is much wider than a body.
CHOKE_CASE = world.RoundCase(SHOTGUN, 1400.0, 0.0, True, upgrades=(CHOKE,))


def grip_shares(level: str) -> np.ndarray:
    """The sideways and the vertical kick of a round from a gun with a foregrip, as shares of the same round's from the
    bare gun. Both runs have the same random key, so a step in which both fire has the same draws."""
    views = {"level0": world.views_level0, "level1": world.views_level1}[level]
    bare, gripped = (np.diff(views("stand", (RIFLE, parts)), axis=0).reshape(-1, 2) for parts in ((), (GRIP,)))
    fired = (bare[:, 1] > 0.0) & (gripped[:, 1] > 0.0)
    assert fired.sum() >= 5
    return np.median(gripped[fired] / bare[fired], axis=0)


def shell_damage(case: world.RoundCase, level: str) -> np.ndarray:
    """The health that each of many seeded shells takes: it grows with the pellets that hit."""
    return world.rounds_level0(case) if level == "level0" else world.rounds_level1(case)


RULES: dict[str, tuple[Callable[[str], float | np.ndarray], float | None]] = {
    "fitted_grip_kick": (grip_shares, 0.002),
    "fitted_choke_spread": (functools.partial(shell_damage, CHOKE_CASE), None),
    "suppression_of_a_round": (squads.suppression_of_a_round, 0.01),
    "suppression_of_a_blast": (squads.suppression_of_a_blast, 0.01),
}
FITTED = ("fitted_grip_kick", "fitted_choke_spread")
SUPPRESSION = ("suppression_of_a_round", "suppression_of_a_blast")
# A bot of level 0 has no suppression.
NO_LEVEL_0: tuple[str, ...] = SUPPRESSION
NO_LEVEL_2: dict[str, str] = dict.fromkeys(
    FITTED,
    "level 2 deals its guns by the kit table and the engagement of level 1, so a case would play that code again",
)
