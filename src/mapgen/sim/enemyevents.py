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

from mapgen.sim.constants import TICK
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


class EnemyEvents:
    """The events each of `observers` has noticed of each of `targets` (agent numbers), for every round."""

    def __init__(
        self, rounds: int, observers: Any, targets: Any, seed: int, stream: int = 0, *, notice: Any = 1.0
    ) -> None:
        """`stream` tells this tracker's draws from another tracker's of the same seed. `notice` (one number or one per
        observer) is a factor on its chance to notice an event."""
        self.notice = np.broadcast_to(np.asarray(notice, np.float64), (len(np.asarray(observers)),))[None, :, None]
        self.observers, self.targets = np.asarray(observers), np.asarray(targets)
        self.seed = seed
        self.stream = stream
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
        reached: Any = None,
    ) -> None:
        """Take in one tick. `shots` (R x A) are the rounds each agent fired, `reloading` (R x A) who is reloading,
        `hurt` and `died` (R x A) who lost health and who died, `sight` (R x P x E) who sees whom, `positions`
        (R x A x 3) and `covered` (R x P x E, or None) whether cover is between the pair. `reached` (R x A x A, or
        None for any shot of the observer's) is which agent's rounds reached which."""
        own, foes = self.observers, self.targets
        distance = np.linalg.norm(positions[:, own][:, :, None, :] - positions[:, foes][:, None, :, :], axis=-1)
        cover = False if covered is None else covered
        chance = np.minimum(notice_chance(distance, cover) * self.notice, 1.0)
        shot_chance = np.minimum(notice_chance(distance, cover, shot=True) * self.notice, 1.0)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, TRACKER_STREAM, self.stream, tick]))
        draws = rng.random((*sight.shape, 3))
        fired = (np.asarray(shots)[:, own] > 0)[:, :, None]
        if reached is not None:
            fired = fired & np.asarray(reached)[:, own][:, :, foes]
        landed = fired & sight & np.asarray(hurt)[:, foes][:, None, :] & (draws[..., 0] < chance)
        self.at[..., HIT] = np.where(landed, tick, self.at[..., HIT])
        theirs = np.asarray(shots)[:, foes][:, None, :]
        seen_fire = sight & (theirs > 0) & (draws[..., 2] < shot_chance)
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
