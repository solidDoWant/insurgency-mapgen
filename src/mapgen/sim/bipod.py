"""The bipod: where it can deploy, and what a deployed one does to sway.

The deploy rule is a static read of `CINSWeapon::CanBipod` (0x2f9a30) in `server_srv.so` (sha256
`SOURCE_SHA256`). The gun sits `HEIGHT` below the eye, and the rule looks level along the view:

* Standing or crouched (the same rule for both): the engine tries gun heights from the standing eye down to the
  crouched eye, `LADDER_STEP` units at a time. At one height, the line to twice `LENGTH` ahead must be clear, and a
  trace of `TRACE_DOWN` units down from `LENGTH` ahead must hit something. So the top of the ledge must be in a band.
* Prone: only the line ahead at the gun's height must be clear. The ground holds the bipod.

The theater gives `HEIGHT`, `LENGTH` and the sway factors (`theater_reads.json`). Not modelled: the pitch of the view
(the simulator looks level), the surface normal (`sv_bipod_min_dot`; the hull field has floors and no normals), and
the need to stand on the ground.

What folds a deployed bipod, and the pin of a prone bot that fires, are in `mapgen.sim.jaxmotor.motor_step`. The
recoil factor is in `mapgen.sim.level0recoil`.
"""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import theater_reads
from mapgen.sim.jaxmotor import CROUCH_EYE_HEIGHT, PRONE_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.sightfield import line_clear

SOURCE_SHA256: Final = "5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483"
# Constants of the engine function: the step down the gun heights and the depth of the trace for a surface.
LADDER_STEP: Final = 4.0
TRACE_DOWN: Final = 6.0

_READS = theater_reads.load()["bipod"]
LENGTH: Final = float(_READS["template"]["bipod_length"]["value"])
HEIGHT: Final = float(_READS["template"]["bipod_height"]["value"])
SWAY_RADIUS_FRACTION: Final = float(_READS["sway"]["sway_radius_bipod_frac"]["value"])
SWAY_SPEED_FRACTION: Final = float(_READS["sway"]["sway_speed_bipod_frac"]["value"])


def _gun_heights() -> list[float]:
    top, bottom = STAND_EYE_HEIGHT - HEIGHT, CROUCH_EYE_HEIGHT - HEIGHT
    return [top - LADDER_STEP * k for k in range(int((top - bottom) // LADDER_STEP) + 1)]


def can_deploy(grid: tuple[Any, ...], feet: Any, yaw: Any, prone: Any) -> jax.Array:
    """Whether a bot with its feet at `feet` (3) that looks along `yaw` degrees can deploy a bipod on the sight field
    `grid` (as `sightfield.line_clear` takes it)."""
    turn = jnp.radians(yaw)
    forward = jnp.stack([jnp.cos(turn), jnp.sin(turn), jnp.zeros_like(turn)])
    up = jnp.array([0.0, 0.0, 1.0])

    def clear_ahead(height: Any) -> jax.Array:
        gun = feet + up * height
        return line_clear(grid, gun, gun + forward * 2.0 * LENGTH)

    def rests(height: Any) -> jax.Array:
        over = feet + up * height + forward * LENGTH
        return clear_ahead(height) & ~line_clear(grid, over, over - up * TRACE_DOWN)

    ledge = jnp.any(jax.vmap(rests)(jnp.asarray(_gun_heights(), jnp.float32)))
    return jnp.where(prone, clear_ahead(PRONE_EYE_HEIGHT - HEIGHT), ledge)


def sway_radius_factor(deployed: Any) -> jax.Array:
    """What a deployed bipod multiplies the sway radius by."""
    return jnp.where(deployed, SWAY_RADIUS_FRACTION, 1.0)


def sway_speed_factor(deployed: Any) -> jax.Array:
    """What a deployed bipod multiplies the sway speed by."""
    return jnp.where(deployed, SWAY_SPEED_FRACTION, 1.0)


__all__ = ["HEIGHT", "LENGTH", "can_deploy", "sway_radius_factor", "sway_speed_factor"]
