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

import math
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import theater_reads
from mapgen.sim._jaxmotor_kinematics import CROUCH_EYE_HEIGHT, PRONE_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.sightfield import CELL, RISE, solid_at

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


_HEIGHTS: Final = tuple(_gun_heights())
# The points that `deploy` reads, instead of whole lines of the field: these few lines are at most `2 * LENGTH` long,
# and `sightfield.line_clear` spreads as many points over any line as the longest one of the map needs. Along the line
# ahead one point in every half cell. In the column over the ledge one just above the end of each unit of the way down,
# from the top of the box at the highest gun height to the end of the trace at the lowest.
_STEP: Final = CELL / 2.0
_AHEAD: Final = tuple(_STEP * (k + 0.5) for k in range(math.ceil(2.0 * LENGTH / _STEP)))
_TOP: Final = _HEIGHTS[0] + BOX_HALF
_UNITS: Final = round(_TOP - (_HEIGHTS[-1] - BOX_HALF - TRACE_DOWN))
_EDGE: Final = 0.01
assert _UNITS >= RISE > 1.0
# How many boxes of the field one call reads.
READS: Final = (len(_HEIGHTS) + 1) * len(_AHEAD) + _UNITS + len(_HEIGHTS)


def deploy(grid: tuple[Any, ...], feet: Any, yaw: Any, prone: Any) -> tuple[jax.Array, jax.Array]:
    """Whether a bot with its feet at `feet` (3) that looks along `yaw` degrees can deploy a bipod on the sight field
    `grid` (as `sightfield.solid_at` takes it), and how high above its feet its eye then is. The box is tested along
    its middle line: the cells of the field are as wide as the box."""
    turn = jnp.radians(yaw)
    forward = jnp.stack([jnp.cos(turn), jnp.sin(turn), jnp.zeros_like(turn)])
    up = jnp.array([0.0, 0.0, 1.0])

    def clear_ahead(heights: Any) -> jax.Array:
        way = feet + forward * jnp.asarray(_AHEAD, jnp.float32)[:, None]
        return ~solid_at(grid, way + up * heights[:, None, None]).any(axis=-1)

    def under(heights: Any) -> jax.Array:
        return solid_at(grid, feet + forward * LENGTH + up * heights[:, None])

    guns = jnp.asarray(_HEIGHTS, jnp.float32)
    *ahead, ahead_prone = clear_ahead(jnp.append(guns, PRONE_EYE_HEIGHT - HEIGHT))
    column = under(_TOP - 1.0 - jnp.arange(_UNITS, dtype=jnp.float32) + _EDGE)
    tops = under(guns + BOX_HALF - _EDGE)
    side, trace = round(2.0 * BOX_HALF), round(TRACE_DOWN)
    rest, fell = [], []
    for k, height in enumerate(_HEIGHTS):
        top = round(_TOP - BOX_HALF - height)
        below = column[top + side : top + side + trace]
        rest.append(ahead[k] & ~tops[k] & ~column[top : top + side].any() & below.any())
        # How many units the box falls before it meets the ledge.
        fell.append(jnp.argmax(below))
    # The highest gun height that works, and the ledge below it to one unit.
    works = jnp.stack(rest)
    best = jnp.argmax(works)
    eye = jnp.where(prone, PRONE_EYE_HEIGHT, guns[best] - BOX_HALF - jnp.stack(fell)[best] + EYE_ABOVE_LEDGE)
    return jnp.where(prone, ahead_prone, works.any()), eye.astype(jnp.float32)


def can_deploy(grid: tuple[Any, ...], feet: Any, yaw: Any, prone: Any) -> jax.Array:
    """Whether the bot can deploy a bipod where it stands (`deploy`)."""
    return deploy(grid, feet, yaw, prone)[0]


def sway_radius_factor(deployed: Any) -> jax.Array:
    """What a deployed bipod multiplies the sway radius by."""
    return jnp.where(deployed, SWAY_RADIUS_FRACTION, 1.0)


def sway_speed_factor(deployed: Any) -> jax.Array:
    """What a deployed bipod multiplies the sway speed by."""
    return jnp.where(deployed, SWAY_SPEED_FRACTION, 1.0)


__all__ = [
    "EYE_ABOVE_LEDGE",
    "HEIGHT",
    "LENGTH",
    "READS",
    "can_deploy",
    "deploy",
    "sway_radius_factor",
    "sway_speed_factor",
]
