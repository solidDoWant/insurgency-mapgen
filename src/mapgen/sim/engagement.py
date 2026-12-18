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

The bullet-damage switch (`bullet_weapons`, off by default) replaces the kill
chance on the target: each shooter fires its weapon's rounds on its gun's cycle
(no magazines here), and each round is a hit test of `mapgen.sim.bullet_hits`,
aimed at the middle of the target's chest with the aim error of
`mapgen.sim.limits.aim_spread_at`. A round takes the read health of its weapon,
hit group and distance, and a target at 0 health is dead. The errors are drawn
after the kill draws of the tick, so with the switch off nothing changes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from mapgen.sim import bullet_damage, bullet_hits, ladders, settings
from mapgen.sim.areageometry import Bools, Floats
from mapgen.sim.constants import TICK
from mapgen.sim.core import Batch
from mapgen.sim.explosive_use import blind_strength
from mapgen.sim.limits import AIM_ERROR_DEG, AIM_MAX_ERROR_DEG, AIM_TAIL_DF, aim_pitch_at, aim_spread_at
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
        *,
        bullet_weapons: Sequence[str] | None = None,
        cycles: Sequence[float] | None = None,
        theater: str = "stock",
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
        self._bullets: tuple[bullet_hits.HitGroupMap, bullet_hits.DamageTable] | None = None
        if bullet_weapons is not None:
            if cycles is None or len(cycles) != len(bullet_weapons) or len(bullet_weapons) != len(self.weapons):
                raise ValueError("bullet damage needs one weapon and one cycle for each agent")
            self._bullets = (bullet_hits.committed_map(theater), bullet_hits.damage_table(bullet_weapons, theater))
            self._cycles = np.asarray(cycles, dtype=np.float64)
            self._wait: Floats | None = None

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
        if batch.blind is not None:
            # A blinded shooter aims worse by its flash strength.
            rate = rate * (1.0 - blind_strength(np, *batch.blind, batch.tick))
        chance = np.where(has, 1 - np.exp(-rate * TICK), 0.0)

        now = batch.time
        if self._bullets is not None:
            self._bullet_tick(batch, has, nearest, d)
            return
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

    def _bullet_tick(self, batch: Batch, has: Bools, nearest: npt.NDArray[np.int64], d: Floats) -> None:
        """The switch: each ready shooter fires every cycle that starts in this tick; each round takes read health."""
        assert self._bullets is not None
        hit_map, table = self._bullets
        rounds, count = has.shape
        if self._wait is None:
            self._wait = np.zeros((rounds, count))
        wait = self._wait
        fires = has & batch.alive & ~batch.round_over[:, None]
        # Every cycle that starts inside this tick, as `mapgen.sim.jaxguns` fires them.
        can = fires & (wait < TICK - 1e-6)
        cycles = np.floor((TICK - 1e-6 - wait) / self._cycles[None, :]).astype(np.int64) + 1
        shots = np.where(can, cycles, 0)
        self._wait = np.where(shots > 0, wait + shots * self._cycles[None, :] - TICK, np.maximum(wait - TICK, 0.0))
        chest = bullet_damage.HIT_GROUPS.index("chest")
        crouched = crouch_only(batch.sim_map)[batch.area_index]
        gait = np.array([int(spec.gait == "crouch") for spec in batch.agents])
        stance = np.where(crouched, 1, gait[None, :])
        lost = np.zeros((rounds, count))
        for r in range(rounds):
            shooters = np.flatnonzero(shots[r])
            if shooters.size == 0:
                continue
            each = np.repeat(shooters, shots[r, shooters])
            target = nearest[r, each]
            distance = d[r, each]
            target_stance = stance[r, target]
            sigma = np.radians([aim_spread_at(AIM_ERROR_DEG, x) for x in distance])
            sigma_pitch = np.radians([aim_pitch_at(AIM_ERROR_DEG, x) for x in distance])
            draws = (
                batch.generators[r].standard_t(AIM_TAIL_DF, size=(2, each.size))
                if settings.HUMAN_AIM
                else batch.generators[r].normal(size=(2, each.size))
            )
            yaw_error = sigma * draws[0]
            pitch_error = sigma_pitch * draws[1]
            if settings.HUMAN_AIM:
                cap = np.radians(AIM_MAX_ERROR_DEG)
                yaw_error = np.clip(yaw_error, -cap, cap)
                pitch_error = np.clip(pitch_error, -cap, cap)
            aim = np.array(
                [hit_map.middle(bullet_hits.STANCES[s], bullet_damage.HIT_GROUPS[chest]) for s in target_stance]
            )
            _, health = bullet_hits.round_damage(
                hit_map,
                table,
                shooter=each.astype(np.int32),
                stance=target_stance.astype(np.int32),
                distance=distance,
                aim_height=aim,
                yaw_error=yaw_error,
                pitch_error=pitch_error,
            )
            if batch.blind is not None:
                # A blinded shooter's round misses with the chance of its flash strength.
                strength = blind_strength(np, *batch.blind, batch.tick)[r]
                health = np.where(batch.generators[r].random(each.size) < strength[each], 0.0, health)
            np.add.at(lost[r], target, health)
            before = batch.alive[r].copy()
            after = np.maximum(batch.health[r] - lost[r], 0.0)
            for victim in np.flatnonzero(before & (after <= 0.0)):
                killer = int(each[np.flatnonzero((target == victim) & (health > 0))[0]])
                self.kills[r].append(Kill(batch.time, killer, int(victim)))
        batch.health = np.maximum(batch.health - lost, 0.0)
        batch.alive = batch.alive & (batch.health > 0.0)
