"""A round that goes through bodies (the rule of `docs/dev/bullet-penetration.md`, bodies only).

One round along a line can hit several players. The hits are taken in order of distance from the shooter. The
round carries a penetration value ``P`` that starts at 0. At a hit:

1. The power left is the ammo's ``PenetrationPower`` curve at the distance of the hit, minus ``P``. At 0 or less
   the round stops before it damages the body.
2. The damage of the hit is scaled by the ammo's ``PenetrationDamage`` curve read at ``P`` (1 for no curve).
3. The use is the cost of a body (`BODY_COST`) times its thickness (`BODY_THICKNESS`). ``P`` grows by the use. A use
   above the power left leaves no power for the bodies further on, so the round stops after this hit.

A body that the round misses changes nothing. The armour loss is 0 in both theaters, so armour adds nothing to
``P``. The cost of flesh is the TUG 3.9 value (the stock value is not read) and the thickness of a body is an
assumed width: both are what the operator check of the page would confirm.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.sim import bullet_damage, theater_values

# The power a body takes per unit of distance (`CHAR_TEX_FLESH`), TUG 3.9.
BODY_COST: Final = 35.0
# The distance in units that a round travels inside one body (about half the player's hull width).
BODY_THICKNESS: Final = 16.0
_POWER: Final = "penetrationpower/"
_SCALE: Final = "penetrationdamage/"

Floats = npt.NDArray[np.float64]


@dataclass(frozen=True)
class PierceTable:
    """Each weapon's two curves as arrays (W x P, padded by repeating the last point). A weapon without a
    ``PenetrationDamage`` curve has the points (0, 1)."""

    power_x: Floats
    power_y: Floats
    scale_x: Floats
    scale_y: Floats


def _pad(curves: Sequence[list[tuple[float, float]]]) -> tuple[Floats, Floats]:
    longest = max(len(c) for c in curves)
    padded = [c + [c[-1]] * (longest - len(c)) for c in curves]
    return np.array([[x for x, _ in c] for c in padded]), np.array([[y for _, y in c] for c in padded])


def has_power(values: Mapping[str, object], weapon: str, theater: str = "stock") -> bool:
    """Whether the theater values hold a penetration power curve for `weapon`."""
    return bool(bullet_damage.ammo_curve(values, weapon, theater, _POWER))


def pierce_table(
    weapons: Sequence[str], theater: str = "stock", values: Mapping[str, object] | None = None
) -> PierceTable:
    """The `PierceTable` of `weapons` from the theater values (the committed file by default)."""
    values = theater_values.load() if values is None else values
    power, scale = [], []
    for weapon in weapons:
        if not has_power(values, weapon, theater):
            raise ValueError(f"the {theater} theater values hold no penetration power for {weapon}")
        power.append(bullet_damage.ammo_curve(values, weapon, theater, _POWER))
        scale.append(bullet_damage.ammo_curve(values, weapon, theater, _SCALE) or [(0.0, 1.0)])
    power_x, power_y = _pad(power)
    scale_x, scale_y = _pad(scale)
    return PierceTable(power_x, power_y, scale_x, scale_y)


def chain_factors(
    *,
    power_x: Any,
    power_y: Any,
    scale_x: Any,
    scale_y: Any,
    distance: Any,
    hit: Any,
    cost: float = BODY_COST,
    thickness: float = BODY_THICKNESS,
) -> jax.Array:
    """The damage factor of each body a round meets (0 where the round never gets there or misses).

    `power_x`, `power_y`, `scale_x` and `scale_y` are the curves of the round's weapon (each R x P, one row for each
    round). `distance` and `hit` (R x K) are the distance of each of the K bodies from the shooter and whether the
    round hits it, in any order: the bodies are taken nearest first. Gives R x K, in the order given."""
    order = jnp.argsort(distance, axis=-1)
    near = jnp.take_along_axis(distance, order, axis=-1)
    struck = jnp.take_along_axis(hit, order, axis=-1)
    interp = jax.vmap(jnp.interp)

    def step(used: Any, column: tuple[Any, Any]) -> tuple[Any, Any]:
        at, hits = column
        left = interp(at, power_x, power_y) - used
        passes = hits & (left > 0.0)
        factor = jnp.where(passes, interp(used, scale_x, scale_y), 0.0)
        # A body with power left takes its damage and adds its use to `used`. When the use is above the power left,
        # `used` ends above the power of every body further on (the power curve never rises), so the round stops
        # there: the stop needs no test of its own.
        return jnp.where(passes, used + cost * thickness, used), factor

    start = jnp.zeros(distance.shape[0], jnp.float32)
    _, factors = jax.lax.scan(step, start, (near.T, struck.T))
    ordered = factors.T
    result: jax.Array = jnp.take_along_axis(ordered, jnp.argsort(order, axis=-1), axis=-1)
    return result


__all__ = ["BODY_COST", "BODY_THICKNESS", "PierceTable", "chain_factors", "pierce_table"]
