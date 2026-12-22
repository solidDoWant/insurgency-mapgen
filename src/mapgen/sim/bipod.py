"""The bipod: where it can deploy, and what a deployed one does to sway.

The deploy rule is a static read of `CINSWeapon::CanBipod` (0x2f9a30) in `server_srv.so` (sha256
`SOURCE_SHA256`). The gun sits `HEIGHT` below the eye, and the rule looks level along the view:

* Standing or crouched (the same rule for both): the engine tries gun heights from the standing eye down to the
  crouched eye, `LADDER_STEP` units at a time. At one height, the line to twice `LENGTH` ahead must be clear. Then a box
  with sides of twice `BOX_HALF` moves down `TRACE_DOWN` units from `LENGTH` ahead: it must start in the open and hit
  something. So the top of the ledge must be in a band. The bipod stands where the box stops, and the eye goes to
  `HEIGHT` above that (`CINSWeapon::ToggleBipod`), so it is `EYE_ABOVE_LEDGE` above the ledge.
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
# Constants of the engine function: the step down the gun heights and the depth of the trace for a surface, and
# half the side of the box that it moves.
LADDER_STEP: Final = 4.0
TRACE_DOWN: Final = 6.0
BOX_HALF: Final = 4.0

_READS = theater_reads.load()["bipod"]
LENGTH: Final = float(_READS["template"]["bipod_length"]["value"])
HEIGHT: Final = float(_READS["template"]["bipod_height"]["value"])
EYE_ABOVE_LEDGE: Final = BOX_HALF + HEIGHT
SWAY_RADIUS_FRACTION: Final = float(_READS["sway"]["sway_radius_bipod_frac"]["value"])
SWAY_SPEED_FRACTION: Final = float(_READS["sway"]["sway_speed_bipod_frac"]["value"])


def _gun_heights() -> list[float]:
    top, bottom = STAND_EYE_HEIGHT - HEIGHT, CROUCH_EYE_HEIGHT - HEIGHT
    return [top - LADDER_STEP * k for k in range(int((top - bottom) // LADDER_STEP) + 1)]


def deploy(grid: tuple[Any, ...], feet: Any, yaw: Any, prone: Any) -> tuple[jax.Array, jax.Array]:
    """Whether a bot with its feet at `feet` (3) that looks along `yaw` degrees can deploy a bipod on the sight field
    `grid` (as `sightfield.line_clear` takes it), and how high above its feet its eye then is. The box is tested along
    its middle line: the cells of the field are as wide as the box."""
    turn = jnp.radians(yaw)
    forward = jnp.stack([jnp.cos(turn), jnp.sin(turn), jnp.zeros_like(turn)])
    up = jnp.array([0.0, 0.0, 1.0])

    def clear_ahead(height: Any) -> jax.Array:
        gun = feet + up * height
        return line_clear(grid, gun, gun + forward * 2.0 * LENGTH)

    def clear_down(top: Any, bottom: Any) -> jax.Array:
        over = feet + forward * LENGTH
        return line_clear(grid, over + up * top, over + up * bottom)

    def rests(height: Any) -> jax.Array:
        starts = clear_down(height + BOX_HALF, height - BOX_HALF)
        return clear_ahead(height) & starts & ~clear_down(height - BOX_HALF, height - BOX_HALF - TRACE_DOWN)

    heights = jnp.asarray(_gun_heights(), jnp.float32)
    rest = jax.vmap(rests)(heights)
    # The highest gun height that works, and the ledge below it to one unit.
    box = heights[jnp.argmax(rest)] - BOX_HALF
    depths = jnp.arange(1.0, TRACE_DOWN + 1.0)
    fell = jnp.argmin(jax.vmap(lambda depth: clear_down(box, box - depth))(depths))
    eye = jnp.where(prone, PRONE_EYE_HEIGHT, box - fell + EYE_ABOVE_LEDGE)
    return jnp.where(prone, clear_ahead(PRONE_EYE_HEIGHT - HEIGHT), jnp.any(rest)), eye.astype(jnp.float32)


def can_deploy(grid: tuple[Any, ...], feet: Any, yaw: Any, prone: Any) -> jax.Array:
    """Whether the bot can deploy a bipod where it stands (`deploy`)."""
    return deploy(grid, feet, yaw, prone)[0]


def sway_radius_factor(deployed: Any) -> jax.Array:
    """What a deployed bipod multiplies the sway radius by."""
    return jnp.where(deployed, SWAY_RADIUS_FRACTION, 1.0)


def sway_speed_factor(deployed: Any) -> jax.Array:
    """What a deployed bipod multiplies the sway speed by."""
    return jnp.where(deployed, SWAY_SPEED_FRACTION, 1.0)


__all__ = ["EYE_ABOVE_LEDGE", "HEIGHT", "LENGTH", "can_deploy", "deploy", "sway_radius_factor", "sway_speed_factor"]
