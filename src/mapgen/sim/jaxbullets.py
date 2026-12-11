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

from mapgen.sim import bullet_damage, bullet_hits, jaxsuppression
from mapgen.sim.core import TICK
from mapgen.sim.jaxmotor import aim_spread_at
from mapgen.sim.limits import AIM_ERROR_DEG

# The random stream of the hit errors (`jax.random.fold_in` of the tick's key).
STREAM: Final = 3
# The random stream of the misses of a blinded shooter.
BLIND_STREAM: Final = 4
# The random stream of the sway direction of each round.
SWAY_STREAM: Final = 5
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
        sway: bool = False,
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
        # The sway switch: each shooter's sway radius at level 0 in each stance (A x S), in degrees.
        self.sway: Any = None
        if sway:
            if not suppression:
                raise ValueError("sway needs suppression")
            self.sway = jaxsuppression.sway_degrees(weapons, theater)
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
        level: Any = None,
    ) -> tuple[Any, Any, Any]:
        """The health each agent loses this tick (A), how many of each shooter's rounds hit (A), and the
        suppression each agent gains (A; None with the switch off). `blocked` (A, bool) marks the shooters
        whose rounds a wall stops: they add no suppression.

        `shots` (A) is the rounds each shooter fired at `target` (A, agent index) `distance` (A) away;
        `stance` (A) is each agent's stance index in `bullet_hits.STANCES`. `blind` (A) is each shooter's flash
        strength, or None: a round of a blinded shooter misses with that chance, from a stream of its own.
        `level` (A) is each shooter's suppression level; with the sway switch on, each round moves by the
        shooter's sway radius at its stance and level, in a random direction from a stream of its own."""
        count = shots.shape[0]
        shooter = jnp.arange(count)
        sigma = jnp.radians(aim_spread_at(self.aim_spread, distance))
        spread = jnp.arctan(spread_tan)
        draws = jax.random.normal(jax.random.fold_in(key, STREAM), (self.rounds, 4, count))
        aim = self.middles[stance[target], aim_group]
        lost = jnp.zeros(count, jnp.float32)
        landed = jnp.zeros(count, jnp.int32)
        gained = None if self.suppression is None else jnp.zeros(count, jnp.float32)
        if blind is not None:
            misses = jax.random.uniform(jax.random.fold_in(key, BLIND_STREAM), (self.rounds, count)) < blind[None, :]
        sway_yaw = sway_pitch = jnp.zeros((self.rounds, count), jnp.float32)
        if self.sway is not None and level is not None:
            radius = self.sway[shooter, stance] * jaxsuppression.sway_radius_factor(level)
            sway_yaw, sway_pitch = jaxsuppression.sway_offsets(
                jax.random.fold_in(key, SWAY_STREAM), jnp.broadcast_to(jnp.radians(radius), (self.rounds, count))
            )
        for k in range(self.rounds):
            yaw_error = sigma * draws[k, 0] + spread * draws[k, 2] + sway_yaw[k]
            pitch_error = sigma * draws[k, 1] + spread * draws[k, 3] + sway_pitch[k]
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


__all__ = ["DEFAULT_AIM", "STREAM", "SWAY_STREAM", "BulletHits"]
