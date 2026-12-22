"""Weapon lights, lasers and night vision: who is lit, who sees it, and what a stock bot notices.

A gun holds at most one accessory in its side rail, a flashlight or a laser (`GunTables.flashlight`, `.laser`). It
shines while its bearer orders it on, lives and holds that gun (`siderail_on`).

What a laser gives its user: nothing in the bullets. The server uses the laser switch for no spread, recoil or aim
value (static read: `IsLasersightsOn` has no caller there).

What a flashlight gives its user's side: light on what the beam falls on (`beam_light`), for every viewer, so a target
in a dark area is as easy to see as in a lit one. Night vision takes the darkness away for its wearer alone
(`dark_share`). It is a screen effect of the wearer's client: the server only plays its sound.

What gives the user away:

* A person sees the lamp from the front (`shows_to`), and then darkness does not hide its user (`dark_share`).
* A stock bot notices the spot where the light falls (`noticed`). Every `NOTICE_SECONDS` the server tests each bot of
  the other side: the spot is in its field of view with a clear line, and the user is within `SPOT_RANGE`. The bot then
  turns to the user's position or walks there (`OnSeeSomethingSuspicious`). Darkness does not matter. A flashlight
  whose user stands within `BLIND_RANGE` in the bot's view sends `OnBlinded` instead, which no stock behaviour acts on
  (static read of all its handlers), and the server then tests no further bot in that round.
"""

from __future__ import annotations

from typing import Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.sim.settings import Glare

NONE, FLASHLIGHT, LASER = range(3)

# Static read of `CINSPlayer::PostThink`: the seconds between two tests, and the distances in units.
NOTICE_SECONDS: Final = 1.5
SPOT_RANGE: Final = (0.0, 500.0, 300.0)  # by kind: the user is this close to the bot at most
BLIND_RANGE: Final = 200.0
# Half the angle, in degrees, inside which a person sees the lamp of each kind (a placeholder, not measured).
SHOWS_HALF_ANGLE: Final = (0.0, 90.0, 15.0)

# How far off the view, in degrees, the centre of the area where the light falls may lie.
SPOT_HALF_ANGLE: Final = 10.0


# What a bot knows of its own lights (`own_fields`), in this order.
OWN_FIELDS: Final = ("has_flashlight", "has_laser", "siderail_on", "has_goggles", "goggles_on", "light_here")


def own_fields(state: Any, light: Any, full_light: float) -> Any:
    """R x A x len(`OWN_FIELDS`), each 0 to 1: the accessory of the gun in hand, whether it is on, whether the bot has
    night vision goggles, whether they are on, and the light where the bot stands as a share of `full_light`. `light`
    (areas) is the light level of each area; a map with no light data has 0 everywhere, which reads as full light."""
    kind, goggles = np.asarray(state["siderail_kind"]), np.asarray(state["night_vision_gear"])
    here = np.asarray(light, np.float32)[np.asarray(state["area_index"])]
    share = np.minimum(here / full_light, 1.0) if np.any(np.asarray(light) > 0.0) else np.ones(here.shape)
    fields = (
        kind == FLASHLIGHT,
        kind == LASER,
        np.asarray(state["siderail_on"]),
        goggles,
        goggles & np.asarray(state["night_vision_order"]),
        share,
    )
    return np.stack([np.asarray(f, np.float32) for f in fields], axis=-1)


def siderail_kind(tables: Any) -> Any:
    """The accessory in the side rail of each gun of `tables`: NONE, FLASHLIGHT or LASER."""
    return jnp.where(tables.flashlight, FLASHLIGHT, jnp.where(tables.laser, LASER, NONE)).astype(jnp.int32)


def _beam(yaw: Any, pitch: Any) -> Any:
    """The unit vectors of views (degrees; a positive pitch looks up)."""
    y, p = jnp.radians(yaw), jnp.radians(pitch)
    return jnp.stack([jnp.cos(p) * jnp.cos(y), jnp.cos(p) * jnp.sin(y), jnp.sin(p)], axis=-1)


def beam_light(glare: Glare, eyes: Any, yaw: Any, pitch: Any, *, sight: Any, lit: Any) -> Any:
    """How much light, as a share of the full-light level, the lit flashlights throw on each of A agents.

    `eyes` (A x 3), `yaw` and `pitch` (A) the views, `sight` (A x A) whether the first agent has a line to the second,
    `lit` (A) whose flashlight is on. The beam has the shape that dazzles a viewer (`Glare.beam_power`, `.range`)."""
    line = eyes[None, :, :] - eyes[:, None, :]
    away = jnp.sqrt((line * line).sum(axis=-1))
    aimed = jnp.clip((line * _beam(yaw, pitch)[:, None, :]).sum(axis=-1) / jnp.maximum(away, 1e-6), 0.0, 1.0)
    light = aimed**glare.beam_power / (1.0 + (away / glare.range) ** 2)
    falls = lit[:, None] & sight & ~jnp.eye(eyes.shape[0], dtype=bool)
    return jnp.where(falls, light, 0.0).max(axis=0)


def dark_share(level: Any, full_light: float, shows: Any, night_vision: Any, xp: Any = jnp) -> Any:
    """V x T: the share of missing light (0..1) of each target for each viewer: `level` (T or V x T) is the light at
    the target, and a target whose lamp faces the viewer (`shows`, V x T) is as easy to see as in full light. A viewer
    with `night_vision` (V) misses none. Axes before these are kept; `xp` is `jax.numpy` or numpy."""
    share = xp.clip(1.0 - level / full_light, 0.0, 1.0)
    return xp.where(shows | night_vision[..., None], 0.0, share)


def shows_to(eyes: Any, yaw: Any, pitch: Any, kind: Any, on: Any) -> Any:
    """V x U (every agent as viewer and as user): the user's lamp or laser faces the viewer closely enough to be seen.
    The caller adds that the viewer sees the user."""
    line = eyes[:, None, :] - eyes[None, :, :]
    away = jnp.maximum(jnp.sqrt((line * line).sum(axis=-1)), 1e-6)
    aimed = (line * _beam(yaw, pitch)[None, :, :]).sum(axis=-1) / away
    least = jnp.cos(jnp.radians(jnp.asarray(SHOWS_HALF_ANGLE)))[kind]
    return on[None, :] & (aimed >= least[None, :]) & ~jnp.eye(eyes.shape[0], dtype=bool)


def spot_area(positions: Any, yaw: Any, centers: Any, sees: Any, area: Any) -> Any:
    """A: the nav area where the light of each agent falls: the farthest area that its own area sees (`sees`, A x N)
    within `SPOT_HALF_ANGLE` of its view, or its own area. The pitch of the view is not used."""
    line = centers[None, :, :2] - positions[:, None, :2]
    away = jnp.sqrt((line * line).sum(axis=-1))
    y = jnp.radians(yaw)
    ahead = line[..., 0] * jnp.cos(y)[:, None] + line[..., 1] * jnp.sin(y)[:, None]
    inside = sees & (ahead >= jnp.cos(jnp.radians(SPOT_HALF_ANGLE)) * away) & (away > 0.0)
    far = jnp.where(inside, away, -1.0)
    return jnp.where(inside.any(axis=1), jnp.argmax(far, axis=1), area).astype(jnp.int32)


def noticed(*, kind: Any, on: Any, positions: Any, enemy: Any, user_in_view: Any, spot_in_view: Any, bots: Any) -> Any:
    """A: the user whose light each bot notices in this test, or -1.

    `user_in_view` and `spot_in_view` (A x A, bot by user) hold the bot's field of view with a clear line to the user
    and to the spot its light falls on; `enemy` (A x A) and `bots` (A) say who is tested. The server goes over the
    bots of one user in index order and stops at the first one its flashlight blinds; a later user's light replaces
    an earlier one's."""
    line = positions[:, None, :] - positions[None, :, :]
    away = jnp.sqrt((line * line).sum(axis=-1))
    tested = bots[:, None] & enemy & on[None, :]
    blinded = tested & user_in_view & (kind[None, :] == FLASHLIGHT) & (away <= BLIND_RANGE)
    before = jnp.cumsum(blinded, axis=0) == 0
    sees = tested & before & spot_in_view & (away <= jnp.asarray(SPOT_RANGE)[kind][None, :])
    last = sees.shape[1] - 1 - jnp.argmax(sees[:, ::-1], axis=1)
    return jnp.where(sees.any(axis=1), last, -1).astype(jnp.int32)
