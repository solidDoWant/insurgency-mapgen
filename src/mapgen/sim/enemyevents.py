"""What a player notices of one enemy, and keeps: its own hits on that enemy, that enemy's shots, a reload and a death.

A player never sees an enemy's health or ammo, so a level-1 policy gets these events and infers the rest. Each event
is noticed with a probability (`notice_chance`), drawn from a seeded stream, so runs repeat byte for byte. The tracker
here keeps only when each event last happened (and how many rounds the latest burst had); it never keeps a health or
an ammunition value.

* **Hit landed.** A round of the observer's reached that enemy while it was in
  sight and the enemy lost health or died that tick.
  The shooter learns when, never which body part.
* **Shots seen.** The enemy fired while the observer saw it, noticed on its own, higher curve. Heard shots stay in the
  heard-fire fields
  (`mapgen.sim.fireperception`), which never name the shooter, so they are not attached to an enemy here.
* **Reload seen.** The enemy started a reload while the observer saw it, noticed like a hit.
* **Death seen.** The enemy died while the observer saw it: always noticed.

The chances are interim values in `mapgen.sim.teamchannels.CHANNELS`; a later in-game measurement replaces them.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from mapgen.sim.teamchannels import CHANNELS

# The first entry of the random stream of every tracker's draws; no other stream of the simulator starts with it.
TRACKER_STREAM: Final = 8

# Event kinds, the last axis of `EnemyEvents.ago`.
HIT, SHOT, RELOAD, DEATH = 0, 1, 2, 3
KINDS: Final = 4

# Hammer units to metres (16 units are one foot).
METRES_PER_UNIT: Final = 0.01905
# Shots of one enemy more than this many game seconds apart are different bursts.
BURST_GAP: Final = 1.0
# The most rounds of a burst reported, and the step above which the count is rounded to a multiple of it.
SHOT_COUNT_CAP: Final = 30
SHOT_COUNT_STEP: Final = 5


def notice_chance(distance: Any, covered: Any, *, shot: bool = False) -> Any:
    """The chance that a player notices a hit or a reload (a seen `shot` has its own, higher curve) at `distance`
    (Hammer units); `covered` (bool) halves it."""
    c = CHANNELS
    near, far = (
        (c.notice_shot_near_chance, c.notice_shot_far_chance) if shot else (c.notice_near_chance, c.notice_far_chance)
    )
    metres = np.asarray(distance, np.float64) * METRES_PER_UNIT
    ramp = (metres - c.notice_near_metres) / (c.notice_far_metres - c.notice_near_metres)
    chance = near + (far - near) * np.clip(ramp, 0.0, 1.0)
    return np.where(covered, chance * c.notice_cover_factor, chance)


def roughly(count: Any) -> Any:
    """`count` rounds as a player estimates it: exact up to `SHOT_COUNT_STEP`, then to the nearest multiple of it."""
    count = np.minimum(np.asarray(count), SHOT_COUNT_CAP)
    rounded = np.rint(count / SHOT_COUNT_STEP) * SHOT_COUNT_STEP
    return np.where(count <= SHOT_COUNT_STEP, count, rounded)
