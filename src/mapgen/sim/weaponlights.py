"""Weapon lights, lasers and night vision: who is lit, who sees it, and what a stock bot notices.

A gun holds at most one accessory in its side rail, a flashlight or a laser (`GunTables.flashlight`, `.laser`). It
shines while its bearer orders it on, lives and holds that gun (`siderail_on`).

What a laser gives its user: nothing in the bullets. The server uses the laser switch for no spread, recoil or aim
value (static read: `IsLasersightsOn` has no caller there).

What a flashlight gives: light on what its beam falls on (`beam_light`). The client draws the beam of its own player and
that of another player in two ways, so the user sees much more by it than anybody else does. Night vision takes the
darkness away for its wearer alone (`dark_share`). It is a screen effect of the wearer's client: the server only plays
its sound.

What gives the user away:

* A person sees the lamp from the front (`shows_to`), and then darkness does not hide its user (`dark_share`).
* A stock bot notices the spot where the light falls (`noticed`). Every `NOTICE_SECONDS` the server tests each bot of
  the other side: the spot is in its field of view with a clear line, and the user is within `SPOT_RANGE`. The bot then
  turns to the user's position or walks there (`OnSeeSomethingSuspicious`). Darkness does not matter. A flashlight
  whose user stands within `BLIND_RANGE` in the bot's view sends `OnBlinded` instead, which no stock behaviour acts on
  (static read of all its handlers), and the server then tests no further bot in that round.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK

NONE, FLASHLIGHT, LASER = range(3)

# Static read of `CINSPlayer::PostThink`: the seconds between two tests, and the distances in units.
NOTICE_SECONDS: Final = 1.5
SPOT_RANGE: Final = (0.0, 500.0, 300.0)  # by kind: the user is this close to the bot at most
BLIND_RANGE: Final = 200.0
# Half the angle, in degrees, inside which a person sees the lamp of each kind (a placeholder, not measured).
SHOWS_HALF_ANGLE: Final = (0.0, 90.0, 15.0)

# The light of the user's own flashlight in its own picture (static read of the client library, default settings): a
# cone of 48 degrees that reaches 2,600 units, and a light that goes with 130 over the distance. The light model of the
# Source engine makes of these full light up to 130 units, and a fade to nothing over the last 40% of the reach.
CONE_HALF_ANGLE: Final = 24.0
CONE_FULL: Final = 130.0
CONE_REACH: Final = 2600.0
CONE_FADE: Final = 0.6
# The flashlight of another player in a viewer's picture (static read): the client follows the beam for 200 units and
# puts a light with a radius of 100 units where it ends.
OTHERS_REACH: Final = 200.0
OTHERS_RADIUS: Final = 100.0
# Half the width of a player's hull: a beam that passes this close to the middle of a player ends on it.
BODY_HALF_WIDTH: Final = 16.0

_FADES: Final = json.loads(Path(__file__).with_name("night_vision.json").read_text(encoding="utf-8"))
# The seconds that the screen of a wearer of goggles is black after they go on, and those that it then takes to clear:
# the longest of the theater's goggles (`mapgen.sim.weapon_stats` writes the file).
GLARE_HOLD: Final = max((hold for hold, _ in _FADES["fade"].values()), default=0.0)
GLARE_FADE: Final = max((fade for _, fade in _FADES["fade"].values()), default=0.0)

# How far off the view, in degrees, the centre of the area where the light falls may lie.
SPOT_HALF_ANGLE: Final = 10.0


# What a bot knows of its own lights (`own_fields`), in this order.
OWN_FIELDS: Final = ("has_flashlight", "has_laser", "siderail_on", "has_goggles", "goggles_on", "light_here")


def own_fields(state: Any, light: Any, full_light: float, xp: Any = np) -> Any:
    """R x A x len(`OWN_FIELDS`), each 0 to 1: the accessory of the gun in hand, whether it is on, whether the bot has
    night vision goggles, whether they are on, and the light where the bot stands as a share of `full_light`. `light`
    (areas) is the light level of each area; a map with no light data has 0 everywhere, which reads as full light."""
    kind, goggles = xp.asarray(state["siderail_kind"]), xp.asarray(state["night_vision_gear"])
    here = xp.asarray(light, xp.float32)[xp.asarray(state["area_index"])]
    share = xp.where(xp.any(xp.asarray(light) > 0.0), xp.minimum(here / full_light, 1.0), 1.0)
    fields = (
        kind == FLASHLIGHT,
        kind == LASER,
        xp.asarray(state["siderail_on"]),
        goggles,
        goggles & xp.asarray(state["night_vision_order"]),
        share,
    )
    return xp.stack([xp.asarray(f, xp.float32) for f in fields], axis=-1)


def siderail_kind(tables: Any) -> Any:
    """The accessory in the side rail of each gun of `tables`: NONE, FLASHLIGHT or LASER."""
    return jnp.where(tables.flashlight, FLASHLIGHT, jnp.where(tables.laser, LASER, NONE)).astype(jnp.int32)


def _beam(yaw: Any, pitch: Any) -> Any:
    """The unit vectors of views (degrees; a positive pitch looks up)."""
    y, p = jnp.radians(yaw), jnp.radians(pitch)
    return jnp.stack([jnp.cos(p) * jnp.cos(y), jnp.cos(p) * jnp.sin(y), jnp.sin(p)], axis=-1)


def beam_light(eyes: Any, yaw: Any, pitch: Any, *, sight: Any, lit: Any) -> Any:
    """V x T (every agent as viewer and as target): the light that the lit flashlights throw on each target in the
    picture of each viewer, as a share of the full-light level.

    `eyes` (A x 3), `yaw` and `pitch` (A) the views, `sight` (A x A) whether the first agent has a line to the second,
    `lit` (A) whose flashlight is on. A user sees its own cone. Everybody else sees a small ball of light where the
    beam ends: at the first player it meets, or `OTHERS_REACH` ahead. A wall that ends it sooner is not looked for."""
    beam = _beam(yaw, pitch)
    line = eyes[None, :, :] - eyes[:, None, :]
    away = jnp.maximum(jnp.sqrt((line * line).sum(axis=-1)), 1e-6)
    ahead = (line * beam[:, None, :]).sum(axis=-1)
    itself = jnp.eye(eyes.shape[0], dtype=bool)
    falls = lit[:, None] & sight & ~itself
    cone = _own_cone(away, ahead)
    beside = jnp.sqrt(jnp.maximum(away**2 - ahead**2, 0.0))
    meets = falls & (beside <= BODY_HALF_WIDTH) & (ahead > 0.0)
    end = jnp.minimum(jnp.where(meets, ahead, OTHERS_REACH).min(axis=1), OTHERS_REACH)
    off = eyes[None, :, :] - (eyes + end[:, None] * beam)[:, None, :]
    ball = jnp.clip(1.0 - jnp.sqrt((off * off).sum(axis=-1)) / OTHERS_RADIUS, 0.0, 1.0)
    own, others = jnp.where(falls, cone, 0.0), jnp.where(falls, ball, 0.0)
    # For each viewer, the balls of all users but itself.
    return jnp.maximum(own, jnp.where(itself[:, :, None], 0.0, others[None, :, :]).max(axis=1))


def own_beam_light(eyes: Any, yaw: Any, pitch: Any, *, lit: Any, points: Any) -> Any:
    """... x A x C: the light that the flashlight of each agent throws on each of the `points` (... x C x 3) in its own
    picture, as a share of the full-light level. A wall between them is not looked for: behind one the agent does not
    see the point."""
    line = points[..., None, :, :] - eyes[..., None, :]
    away = jnp.maximum(jnp.sqrt((line * line).sum(axis=-1)), 1e-6)
    ahead = (line * _beam(yaw, pitch)[..., None, :]).sum(axis=-1)
    return jnp.where(lit[..., None], _own_cone(away, ahead), 0.0)


def _own_cone(away: Any, ahead: Any) -> Any:
    """The light of the user's own cone at a point `away` from its eye, `ahead` of it along the beam."""
    fade = jnp.clip((CONE_REACH - away) / (CONE_REACH * (1.0 - CONE_FADE)), 0.0, 1.0)
    return jnp.minimum(CONE_FULL / away, 1.0) * fade * (ahead >= jnp.cos(jnp.radians(CONE_HALF_ANGLE)) * away)


def dark_share(level: Any, full_light: float, shows: Any, night_vision: Any, xp: Any = jnp) -> Any:
    """V x T: the share of missing light (0..1) of each target for each viewer: `level` (T or V x T) is the light at
    the target, and a target whose lamp faces the viewer (`shows`, V x T) is as easy to see as in full light. A viewer
    with `night_vision` (V) misses none. Axes before these are kept; `xp` is `jax.numpy` or numpy."""
    share = xp.clip(1.0 - level / full_light, 0.0, 1.0)
    return xp.where(shows | night_vision[..., None], 0.0, share)


def glare_share(goggles: Any, worn: Any) -> Any:
    """A: the share of the view that goggles which have just gone on still take from their wearer (1 is all of it):
    `goggles` (A) who has them on, `worn` (A) for how many ticks; 0 is a bot whose ticks nobody counts."""
    left = (GLARE_HOLD + GLARE_FADE - (worn - 1) * TICK) / max(GLARE_FADE, TICK)
    return jnp.where(goggles & (worn > 0), jnp.clip(left, 0.0, 1.0), 0.0)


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
