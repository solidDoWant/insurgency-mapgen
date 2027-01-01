"""Whether there is room beside a bot for the lean it asks for: `CINSPlayer::HandleLeaning` of the server library."""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim._jaxmotor_kinematics import LEAN_NONE, MotorState, lean_shot_offset, to_world
from mapgen.sim.joined import hull_sight

# Half the width of the box that the game sweeps from the eye to the leaned eye.
BOX_HALF: Final = 12.0


def blocked(grid: tuple[Any, ...], motor: MotorState, eye_height: Any, asked: Any, crouched: Any) -> jax.Array:
    """Whether a wall of the hull field `grid` (as `hullfield.hull_sight` takes it) is in the way of the full lean
    `asked` (-1, 0 or 1) of a bot with its eye at `eye_height` above its feet.
    The box is read as three lines: through its middle and along its front and back."""
    side = jnp.asarray(asked, jnp.float32)
    offset = lean_shot_offset(side, crouched)[:2]
    eye = motor.position + jnp.array([0.0, 0.0, 1.0], jnp.float32) * eye_height
    end = eye + to_world(motor.yaw, offset + jnp.stack([-side * BOX_HALF, jnp.float32(0.0)]))
    turn = jnp.radians(motor.yaw)
    ahead = jnp.stack([jnp.cos(turn), jnp.sin(turn), jnp.zeros_like(turn)]) * BOX_HALF
    clear = jax.vmap(lambda k: hull_sight(grid, eye + ahead * k, end + ahead * k))(jnp.array([-1.0, 0.0, 1.0]))
    return (side != LEAN_NONE) & ~jnp.all(clear)


__all__ = ["BOX_HALF", "blocked"]
