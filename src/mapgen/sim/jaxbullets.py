"""The bullet-damage switch of the JAX engagement model (`mapgen.sim.jaxbatch.JaxEngagement`).

With the switch on, each round a shooter's gun fires this tick (``shots`` of `mapgen.sim.jaxguns`) is one
hit test on its target (`mapgen.sim.bullet_hits`): the round goes to the shooter's aim point, the middle of
the hit group it aims at (``aim_group``, an index into `mapgen.sim.bullet_damage.HIT_GROUPS`, chest at
first; a policy may write it) on the target's stance, plus a normal aim error of standard deviation
`mapgen.sim.jaxmotor.aim_spread_at` of the distance and the gun's spread, in yaw and in pitch. A round
takes the read health of its weapon, hit group and distance; a target at 0 health is dead. The calibrated
kill rate is not used for the target. The errors come from their own random stream, so the other draws of
a tick keep their bytes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import bullet_damage, bullet_hits, jaxsuppression, settings
from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import aim_error, aim_noise, aim_pitch_at, aim_spread_at
from mapgen.sim.limits import AIM_ERROR_DEG

# The random stream of the hit errors (`jax.random.fold_in` of the tick's key).
STREAM: Final = 3
# The random stream of the misses of a blinded shooter.
BLIND_STREAM: Final = 4
DEFAULT_AIM: Final = "chest"


class BulletHits:
    """Device tables for one batch: the hit-group map of `theater` and the damage of each agent's weapon.

    `weapons` names each agent's weapon (``weapon_m4a1``); `cycles` is each agent's gun cycle (seconds),
    which bounds the rounds of one tick. `aim_spread` is the aim error knob (degrees), one per agent."""

    def __init__(
        self,
        weapons: Sequence[str],
        cycles: Sequence[float],
        *,
        theater: str = "stock",
        aim_spread: Sequence[float] | None = None,
        suppression: bool = False,
    ) -> None:
        hit_map = bullet_hits.committed_map(theater)
        table = bullet_hits.damage_table(weapons, theater)
        f = jnp.float32
        self.cells = jnp.asarray(hit_map.cells)
        self.left, self.bottom, self.step = hit_map.left, hit_map.bottom, hit_map.step
        self.distances = jnp.asarray(table.distances, f)
        self.damages = jnp.asarray(table.damages, f)
        self.factors = jnp.asarray(table.factors, f)
        # The middle height of each hit group in each stance (S x G), NaN where a stance has none of it.
        middles = np.full((len(bullet_hits.STANCES), len(bullet_damage.HIT_GROUPS)), np.nan)
        for s, stance in enumerate(bullet_hits.STANCES):
            for g, group in enumerate(bullet_damage.HIT_GROUPS):
                if (hit_map.cells[s] == g).any():
                    middles[s, g] = hit_map.middle(stance, group)
        self.middles = jnp.asarray(np.where(np.isnan(middles), middles[:, [1]], middles), f)
        # The suppression switch: the eye of each stance is the middle of its head group, as the hit map has it.
        self.suppression: jaxsuppression.Suppression | None = None
        if suppression:
            self.suppression = jaxsuppression.Suppression(weapons, theater)
            self.eyes = jnp.asarray([hit_map.middle(stance, "head") for stance in bullet_hits.STANCES], f)
        spreads = [AIM_ERROR_DEG] * len(weapons) if aim_spread is None else list(aim_spread)
        self.aim_spread = jnp.asarray(spreads, f)
        # A gun fires at most every cycle that starts inside a tick.
        self.rounds = math.floor(TICK / min(cycles)) + 1

    def initial_aim(self, rounds: int, count: int) -> np.ndarray[Any, np.dtype[np.int32]]:
        return np.full((rounds, count), bullet_damage.HIT_GROUPS.index(DEFAULT_AIM), np.int32)

    def tick(
        self,
        *,
        key: Any,
        shots: Any,
        target: Any,
        distance: Any,
        stance: Any,
        aim_group: Any,
        spread_tan: Any,
        blind: Any = None,
        blocked: Any = None,
        view_error: Any = None,
        armour: Any = None,
    ) -> tuple[Any, Any, Any]:
        """The health each agent loses this tick (A), how many of each shooter's rounds hit (A), and the
        suppression each agent gains (A; None with the switch off). `armour` (A x G, or None for none) is the damage
        factor each agent's armour has for each hit group: a round takes the factor of the group it hits, as level 0's
        `mapgen.sim.jaxmotor.landing_damage` does. `blocked` (A, bool) marks the shooters
        whose rounds a wall stops: they add no suppression.

        `shots` (A) is the rounds each shooter fired at `target` (A, agent index) `distance` (A) away;
        `stance` (A) is each agent's stance index in `bullet_hits.STANCES`. `blind` (A) is each shooter's flash
        strength, or None: a round of a blinded shooter misses with that chance, from a stream of its own.
        `view_error` (A x 2, radians, NaN for none) is how far the view of a shooter its own motor turns
        (`mapgen.sim.level0hook.Level0Hook`) is off its aim point in yaw and pitch: such a round goes along the view,
        which already carries the shooter's aim error, so no aim error is drawn for it; the gun's spread still is.

        A shooter's suppression level does not move its rounds. Suppression widens the engine's view sway,
        but the engine's shots do not follow it: the measured shot spread of a standing `weapon_m4a1` with
        sights up stays about 0.09 degrees at levels 0, 50 and 100 while the sway radius goes from 0.4 to
        1.2 degrees (golden values `aim_range_suppressed.*`)."""
        count = shots.shape[0]
        shooter = jnp.arange(count)
        sigma = jnp.radians(aim_spread_at(self.aim_spread, distance))
        sigma_pitch = jnp.radians(aim_pitch_at(self.aim_spread, distance))
        spread = jnp.arctan(spread_tan)
        offset = jnp.zeros((count, 2), jnp.float32)
        if view_error is not None:
            from_view = ~jnp.isnan(view_error[:, 0])
            sigma = jnp.where(from_view, 0.0, sigma)
            sigma_pitch = jnp.where(from_view, 0.0, sigma_pitch)
            offset = jnp.where(from_view[:, None], view_error, 0.0)
        draws = jax.random.normal(jax.random.fold_in(key, STREAM), (self.rounds, 4, count))
        if settings.HUMAN_AIM:
            # The aim error (the first two draws of each round) has the measured heavy tail.
            heavy = aim_noise(jax.random.fold_in(jax.random.fold_in(key, STREAM), 1), (self.rounds, 2, count))
            draws = draws.at[:, :2].set(heavy)
        aim = self.middles[stance[target], aim_group]
        lost = jnp.zeros(count, jnp.float32)
        landed = jnp.zeros(count, jnp.int32)
        gained = None if self.suppression is None else jnp.zeros(count, jnp.float32)
        if blind is not None:
            misses = jax.random.uniform(jax.random.fold_in(key, BLIND_STREAM), (self.rounds, count)) < blind[None, :]
        for k in range(self.rounds):
            yaw_error = aim_error(draws[k, 0], sigma, radians=True) + spread * draws[k, 2] + offset[:, 0]
            pitch_error = aim_error(draws[k, 1], sigma_pitch, radians=True) + spread * draws[k, 3] + offset[:, 1]
            group, health = bullet_hits.jax_round_damage(
                self.cells,
                left=self.left,
                bottom=self.bottom,
                step=self.step,
                distances=self.distances,
                damages=self.damages,
                factors=self.factors,
                shooter=shooter,
                stance=stance[target],
                distance=distance,
                aim_height=aim,
                yaw_error=yaw_error,
                pitch_error=pitch_error,
            )
            fired = k < shots
            if blind is not None:
                fired = fired & ~misses[k]
            if armour is not None:
                health = health * armour[target, jnp.maximum(group, 0)]
            lost = lost.at[target].add(jnp.where(fired, health, 0.0))
            landed = landed + (fired & (group != bullet_hits.MISS)).astype(jnp.int32)
            if self.suppression is not None and gained is not None:
                up = aim + distance * jnp.tan(pitch_error)
                vertical = jaxsuppression.head_offset(up, self.eyes[stance[target]])
                reaches = fired if blocked is None else fired & ~blocked
                rise = self.suppression.round_rise(shooter, distance * jnp.tan(yaw_error), vertical, reaches)
                gained = gained.at[target].add(rise)
        if gained is not None:
            gained = jnp.minimum(gained, jaxsuppression.MAX_LEVEL)
        return lost, landed, gained


__all__ = ["DEFAULT_AIM", "STREAM", "BulletHits"]
