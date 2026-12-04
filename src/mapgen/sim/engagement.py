"""The engagement model: who kills whom while enemies see each other.

A tick hook for `mapgen.sim.core.Batch`. Each living agent that sees an enemy
shoots at the nearest one it has had in view for the reaction time. The chance
to kill in one tick is `1 - exp(-rate * TICK)`, where the rate depends on the
distance, the target's exposure (the part of the target in view, from an
exposure function; whole by default), the stances of both agents and the
shooter's weapon class. All parameters are in `EngagementParams`. Every shot
of a tick is decided from the state at the start of the tick, so two agents can
kill each other in the same tick. A dead agent stays dead until the checkpoint
rules respawn it.

Each round draws its random numbers from its own generator (`Batch.generators`),
one per agent and tick, so a round's kills do not depend on the batch size.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from mapgen.sim import ladders
from mapgen.sim.core import TICK, Batch, Bools, Floats
from mapgen.sim.map import crouch_only
from mapgen.sim.settings import EngagementParams

DEFAULT_PARAMS = EngagementParams()

# (batch, sight R x A x A) -> the part of each target in view, 0 to 1, R x A x A.
ExposureFn = Callable[[Batch, Bools], Floats]


def full_exposure(batch: Batch, sight: Bools) -> Floats:
    """The default: a visible target is fully exposed."""
    result: Floats = np.ones(sight.shape, dtype=np.float64)
    return result


@dataclass(frozen=True)
class Kill:
    time: float
    killer: int
    victim: int


class Engagement:
    """The tick hook. Create one for each batch: it keeps that batch's state."""

    def __init__(
        self,
        weapons: Sequence[str],
        params: EngagementParams = DEFAULT_PARAMS,
        exposure: ExposureFn = full_exposure,
    ) -> None:
        known = {name for name, _ in params.base_rate}
        for weapon in weapons:
            if weapon not in known:
                raise ValueError(f"weapon class {weapon!r} is not one of {sorted(known)}")
        self.weapons = tuple(weapons)
        self.params = params
        self.exposure = exposure
        self._rate: npt.NDArray[np.float64] | None = None
        self._half: npt.NDArray[np.float64] | None = None
        self._visible_for: Floats | None = None
        self.kills: list[list[Kill]] = []

    def __call__(self, batch: Batch, sight: Bools) -> None:
        count = len(batch.agents)
        if len(self.weapons) != count:
            raise ValueError("the engagement model needs one weapon class for each agent")
        p = self.params
        rounds = sight.shape[0]
        if self._visible_for is None:
            self._rate = np.array([p.lookup("base_rate", w) for w in self.weapons])
            self._half = np.array([p.lookup("half_distance", w) for w in self.weapons])
            self._visible_for = np.zeros(sight.shape, dtype=np.float64)
            self.kills = [[] for _ in range(rounds)]
        assert self._rate is not None
        assert self._half is not None
        stances = ["crouch" if spec.gait == "crouch" else "stand" for spec in batch.agents]
        shooter = np.array([p.lookup("shooter_stance", s) for s in stances])
        # A player in a crouch-only area is crouched there, so it is a crouched target whatever its gait.
        target = np.where(
            crouch_only(batch.sim_map)[batch.area_index],
            p.lookup("target_stance", "crouch"),
            np.array([p.lookup("target_stance", s) for s in stances])[None, :],
        )

        self._visible_for = np.where(sight, self._visible_for + TICK, 0.0)
        ready = sight & (self._visible_for >= p.reaction_time - TICK / 2)
        delta = batch.positions[:, :, None, :] - batch.positions[:, None, :, :]
        distance = np.sqrt((delta**2).sum(axis=3))
        # The nearest ready enemy of each shooter; ties go to the lowest index.
        nearest = np.argmin(np.where(ready, distance, np.inf), axis=2)
        # A climber fires only when the game lets a player fire on a ladder.
        has = ready.any(axis=2) & (ladders.CAN_SHOOT | ~batch.climbing)
        d = np.take_along_axis(distance, nearest[..., None], axis=2)[..., 0]
        exposure = np.take_along_axis(self.exposure(batch, sight), nearest[..., None], axis=2)[..., 0]
        half = self._half[None, :]
        target_factor = np.take_along_axis(target, nearest, axis=1)
        rate = self._rate[None, :] * shooter[None, :] * target_factor * exposure / (1 + (d / half) ** 2)
        chance = np.where(has, 1 - np.exp(-rate * TICK), 0.0)

        now = batch.time
        hits = np.zeros(sight.shape[:2], dtype=bool)
        for r in range(rounds):
            if batch.round_over[r]:
                continue
            draws = batch.generators[r].random(count)
            for a in np.flatnonzero(draws < chance[r]):
                victim = int(nearest[r, a])
                hits[r, victim] = True
                self.kills[r].append(Kill(now, int(a), victim))
        batch.alive = batch.alive & ~hits
