"""What a player notices of one enemy, and keeps: its own hits on that enemy, that enemy's shots, a reload and a death.

A player never sees an enemy's health or ammo, so a level-1 policy gets these events and infers the rest. Each event
is noticed with a probability (`notice_chance`), drawn from a seeded stream, so runs repeat byte for byte. The tracker
here keeps only when each event last happened (and how many rounds the latest burst had); it never keeps a health or
an ammunition value.

* **Hit landed.** The observer fired while that enemy was in its sight and the enemy lost health or died that tick.
  The shooter learns when, never which body part.
* **Shots seen.** The enemy fired while the observer saw it. Heard shots stay in the heard-fire fields
  (`mapgen.sim.fireperception`), which never name the shooter, so they are not attached to an enemy here.
* **Reload seen.** The enemy started a reload while the observer saw it, noticed like a hit.
* **Death seen.** The enemy died while the observer saw it: always noticed.

The chances are interim values from the operator's decision; a later in-game measurement replaces them.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from mapgen.sim.core import TICK

# Event kinds, the last axis of `EnemyEvents.ago`.
HIT, SHOT, RELOAD, DEATH = 0, 1, 2, 3
KINDS: Final = 4

# Hammer units to metres (16 units are one foot).
METRES_PER_UNIT: Final = 0.01905
# Interim: a hit is noticed with 0.9 up to 10 m, falling linearly to 0.3 at 60 m and held at 0.3 beyond; partial
# cover halves it. A reload is noticed like a hit; a death in sight is always noticed.
NEAR_METRES, FAR_METRES = 10.0, 60.0
NEAR_CHANCE, FAR_CHANCE = 0.9, 0.3
COVER_FACTOR: Final = 0.5
# Shots of one enemy more than this many game seconds apart are different bursts.
BURST_GAP: Final = 1.0
# The most rounds of a burst reported, and the step above which the count is rounded to a multiple of it.
SHOT_COUNT_CAP: Final = 30
SHOT_COUNT_STEP: Final = 5


def notice_chance(distance: Any, covered: Any) -> Any:
    """The chance that a player notices a hit or a reload at `distance` (Hammer units); `covered` (bool) halves it."""
    metres = np.asarray(distance, np.float64) * METRES_PER_UNIT
    ramp = (metres - NEAR_METRES) / (FAR_METRES - NEAR_METRES)
    chance = NEAR_CHANCE + (FAR_CHANCE - NEAR_CHANCE) * np.clip(ramp, 0.0, 1.0)
    return np.where(covered, chance * COVER_FACTOR, chance)


def roughly(count: Any) -> Any:
    """`count` rounds as a player estimates it: exact up to `SHOT_COUNT_STEP`, then to the nearest multiple of it."""
    count = np.minimum(np.asarray(count), SHOT_COUNT_CAP)
    rounded = np.rint(count / SHOT_COUNT_STEP) * SHOT_COUNT_STEP
    return np.where(count <= SHOT_COUNT_STEP, count, rounded)


class EnemyEvents:
    """The events each of `observers` has noticed of each of `targets` (agent numbers), for every round."""

    def __init__(self, rounds: int, observers: Any, targets: Any, seed: int) -> None:
        self.observers, self.targets = np.asarray(observers), np.asarray(targets)
        self.seed = seed
        shape = (rounds, len(self.observers), len(self.targets))
        # The tick of each event, -1 for none.
        self.at = np.full((*shape, KINDS), -1, np.int64)
        self.rounds_in_burst = np.zeros(shape, np.int64)
        self._was_reloading = np.zeros((rounds, len(self.targets)), bool)

    def update(
        self,
        tick: int,
        *,
        shots: Any,
        reloading: Any,
        hurt: Any,
        died: Any,
        sight: Any,
        positions: Any,
        covered: Any,
    ) -> None:
        """Take in one tick. `shots` (R x A) are the rounds each agent fired, `reloading` (R x A) who is reloading,
        `hurt` and `died` (R x A) who lost health and who died, `sight` (R x P x E) who sees whom, `positions`
        (R x A x 3) and `covered` (R x P x E, or None) whether cover is between the pair."""
        own, foes = self.observers, self.targets
        distance = np.linalg.norm(positions[:, own][:, :, None, :] - positions[:, foes][:, None, :, :], axis=-1)
        chance = notice_chance(distance, False if covered is None else covered)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 3, tick]))
        draws = rng.random((*sight.shape, 2))
        fired = (np.asarray(shots)[:, own] > 0)[:, :, None]
        landed = fired & sight & np.asarray(hurt)[:, foes][:, None, :] & (draws[..., 0] < chance)
        self.at[..., HIT] = np.where(landed, tick, self.at[..., HIT])
        theirs = np.asarray(shots)[:, foes][:, None, :]
        seen_fire = sight & (theirs > 0)
        fresh = (tick - self.at[..., SHOT]) * TICK > BURST_GAP
        self.rounds_in_burst = np.where(
            seen_fire, np.where(fresh, 0, self.rounds_in_burst) + theirs, self.rounds_in_burst
        )
        self.at[..., SHOT] = np.where(seen_fire, tick, self.at[..., SHOT])
        now = np.asarray(reloading)[:, foes]
        started = (now & ~self._was_reloading)[:, None, :]
        self._was_reloading = now
        noticed = started & sight & (draws[..., 1] < chance)
        self.at[..., RELOAD] = np.where(noticed, tick, self.at[..., RELOAD])
        gone = sight & np.asarray(died)[:, foes][:, None, :]
        self.at[..., DEATH] = np.where(gone, tick, self.at[..., DEATH])

    def reading(self, tick: int) -> tuple[Any, Any, Any]:
        """(ago, known, shot_count): the seconds since each event (R x P x E x KINDS, 0 for none), whether it
        happened, and the rounds of the latest seen burst of each enemy (R x P x E, 0 for none)."""
        known = self.at >= 0
        ago = np.where(known, (tick - self.at) * TICK, 0.0).astype(np.float32)
        count = np.where(known[..., SHOT], roughly(self.rounds_in_burst), 0).astype(np.float32)
        return ago, known, count
