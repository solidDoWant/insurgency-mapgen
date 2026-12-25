"""The throw of a Geballte Ladung. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from mapgen.model.spawnsafety import EYE_HEIGHT
from tests.sim import parity_squads as squads

# The most of a blast that what is on the way to a player in the open takes from it.
A_BODY = 0.25


def bundle(level: str) -> np.ndarray[Any, Any]:
    """The steps from the press to the blast, then the health that the blast takes from the thrower and its teammate.

    The two enemies are not compared between the levels yet, because they differ: they lose 151.33 and 180.90 at level
    1, and 151.96 and 181.85 at level 2. They are level 1's "passive" opponents, who stand,
    and level 2's scripted defenders (not the stock bots). Such a defender crouches when it holds its place and sees an
    enemy, and its eyes are then nearer to the blast. Here they only have to take the damage of their distance."""
    played = squads.of(level)["bundle"]
    assert played.began < squads.STEPS, f"{level}: nobody threw"
    thrower, mate, *enemies = played.lost()
    # From the eyes of a player that lies to those of one that stands, and the bundle rolls a few units.
    away = np.hypot(squads.SAFE + np.asarray([-10.0, 10.0]), np.asarray([0.0, EYE_HEIGHT]))
    least, most = np.sort(240.0 * (1.0 - away / 1200.0)) * np.asarray([1.0 - A_BODY, 1.0])
    assert all(least < lost < most for lost in enemies), f"{level}: the enemies lose {enemies}"
    return np.asarray([played.went_off(), thrower, mate])


def bundle_set_off(level: str) -> np.ndarray[Any, Any]:
    """The step of a frag's blast beside a lying Geballte Ladung of the enemy, then the health that the two blasts take
    from the thrower and its teammate. The time between them is drawn (0.2 to 0.3 s), so here it only has to fit."""
    played = squads.of(level)["frag_at_bundle"]
    blasts = np.flatnonzero(np.diff(played.health[:, squads.FOE]) < 0.0)
    assert len(blasts) == 2, f"{level}: {len(blasts)} blasts"
    assert blasts[1] - blasts[0] in {2, 3}
    thrower, mate, *_ = played.lost()
    return np.asarray([blasts[0], thrower, mate])


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "bundle": (bundle, 0.01),
    "bundle_set_off": (bundle_set_off, 0.01),
}
# Level 0's grenade stage throws it at a point, and nobody stands there to be hurt.
NO_LEVEL_0: tuple[str, ...] = ("bundle", "bundle_set_off")
NO_LEVEL_2: dict[str, str] = {}
