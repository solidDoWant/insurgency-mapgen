"""Sprint stamina, from the theater's player block (the stock values of the committed theater values).

A sprint takes `SPRINT_TAKE` a second and anything else gives `REGAIN` a second back, up to the maximum of the
carried weight. An empty bar ends the sprint: the bot goes at most at the run speed and does not sprint again until
it stops asking to (a press of the sprint key starts a sprint). The jump and damage costs are not modelled, and the
crouched and prone regain use the standing value, the only one the theater sets.
"""

from typing import Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.sim import theater_values

_VALUES: Final = theater_values.load()


def _value(key: str) -> float:
    value = theater_values.stock_value(_VALUES, "player", "player_settings", f"stamina/{key}")
    if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"the stock theater value of stamina/{key} is {value!r}, not a positive number")
    return float(value)


# Stamina a second.
SPRINT_TAKE: Final = _value("stamina_sprint_take")
REGAIN: Final = _value("stamina_regain")
# (carried weight, maximum stamina) points of the theater's curve.
MAX_BY_WEIGHT: Final = tuple((float(w), _value(f"staminamaxbyweight/{w}")) for w in (60, 640))


def stamina_max(weight: float) -> float:
    """The full bar of a bot that carries `weight`: linear between the curve's points, flat outside them."""
    return float(np.interp(weight, [w for w, _ in MAX_BY_WEIGHT], [s for _, s in MAX_BY_WEIGHT]))


def step(stamina: Any, full: Any, winded: Any, sprinting: Any, asks_sprint: Any, *, dt: float) -> tuple[Any, Any]:
    """(stamina, winded) after `dt` seconds. `winded` holds from the empty bar until the sprint is no longer asked
    for."""
    left = jnp.where(sprinting, jnp.maximum(stamina - SPRINT_TAKE * dt, 0.0), jnp.minimum(stamina + REGAIN * dt, full))
    return left.astype(jnp.float32), (winded & asks_sprint) | (left <= 0.0)


__all__ = ["MAX_BY_WEIGHT", "REGAIN", "SPRINT_TAKE", "stamina_max", "step"]
