"""Whether a player makes out a small thing on the ground: past smoke, dark and its own flash blindness, as one
compiled function for all rounds, agents and things.

The rules are those by which our bots see each other (`mapgen.sim.sight`, `mapgen.sim.weaponlights`). `Level1Env` asks
for grenades, launcher rounds, charges, fires and dropped items, each with its own stream of look draws. Whether a
wall is between the two, and the field of view, are its caller's.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import weaponlights
from mapgen.sim.explosive_use import smoke_radii
from mapgen.sim.settings import Concealment, Darkness
from mapgen.sim.sight import Flash, Smoke, cover_chance, flash_passes, held_draws

# The chance a fire is seen through a smoke cloud on the sight line: 0.9 at `SMOKED_FIRE_NEAR` units or less, 0.5 at
# `SMOKED_FIRE_FAR` or more, a straight line between. From one capture at 720p (night map): the fire was mostly
# visible through a cloud at 400 units and a faint glow showed in about half the frames at 1,000. Refine them if a
# later capture disagrees. The fire landed about 8 s after the smoke and burned 15 s, inside the 25 s of the cloud.
# A cloud that lands on the fire never hides it, and a fire without smoke has no range fade.
SMOKED_FIRE_NEAR: Final = 400.0
SMOKED_FIRE_FAR: Final = 1000.0
SMOKED_FIRE_SEEN: Final = (0.9, 0.5)

# The entries of the core state that the rules read, where the state has them.
SMOKE_KEYS: Final = ("smoke_center", "smoke_until", "dust")
FLASH_KEYS: Final = ("blind_peak", "blind_from", "blind_ticks")
DARK_KEYS: Final = (
    "siderail_on",
    "siderail_kind",
    "view",
    "night_vision_order",
    "night_vision_gear",
    "low_light_strength",
)
STATE_KEYS: Final = ("sight_key", *SMOKE_KEYS, *FLASH_KEYS, *DARK_KEYS)


class Onlookers(NamedTuple):
    """Every agent as it looks now."""

    state: Mapping[str, Any]  # the `STATE_KEYS` that the core state has
    eyes: Any  # R x A x 3
    view_yaw: Any  # R x A, radians; None where no hook keeps the views
    miss_dark: Any  # A: the chance to miss a thing in full darkness; None where darkness is not played


class Looks(NamedTuple):
    """What decides a look that does not change in a stage."""

    smoke_radius: float | None  # None: no smoke in the stage
    smoke_life: int
    cover: Concealment
    dark: Darkness | None  # None: darkness is not played


def smoked_fire_seen_chance(distance: Any) -> Any:
    """The chance a fire `distance` units from the eye is seen through a cloud (`SMOKED_FIRE_SEEN`)."""
    ends = jnp.asarray((SMOKED_FIRE_NEAR, SMOKED_FIRE_FAR)), jnp.asarray(SMOKED_FIRE_SEEN)
    return jnp.interp(distance, *ends)


def chance_in_the_dark(who: Onlookers, where: Any, level: Any, dark: Darkness) -> Any:
    """R x A x C: the chance that each agent makes out a thing that lies at `where` (R x C x 3) in an area with the
    light `level` (R x C), as for a player who stands there: the agent's own flashlight and night vision help.
    An agent without a `view` looks along `view_yaw`."""
    state, eyes, view_yaw, miss_dark = who
    lit = state["siderail_on"] & (state["siderail_kind"] == weaponlights.FLASHLIGHT)
    yaw = jnp.degrees(view_yaw)
    pitch = jnp.zeros_like(yaw)
    if "view" in state:
        view = state["view"]
        looks = jnp.isfinite(view).all(axis=-1)
        yaw, pitch = jnp.where(looks, view[..., 0], yaw), jnp.where(looks, view[..., 1], pitch)
    beam = weaponlights.own_beam_light(eyes, yaw, pitch, lit=lit, points=where)
    goggles = state["night_vision_order"] & state["night_vision_gear"]
    share = weaponlights.dark_share(level[:, None, :] + dark.full_light * beam, dark.full_light, False, goggles)
    return 1.0 - state["low_light_strength"][:, None, None] * miss_dark[None, :, None] * share


def fire_chance_past_smoke(eyes: Any, where: Any, centers: Any, radii: Any) -> Any:
    """R x A x C: the chance that each eye sees each fire (`where`, R x C x 3) past the clouds (`centers`
    R x K x 3, `radii` R x K, below 0 for one that is not up). A cloud holding a fire does not count for it; any
    other cloud on the sight line leaves the chance `smoked_fire_seen_chance(range)`."""
    up = (radii >= 0.0)[:, None, :] & ~(((centers[:, None] - where[:, :, None]) ** 2).sum(-1) <= radii[:, None, :] ** 2)
    start = eyes[:, :, None, None, :]  # R x A x 1 x 1 x 3
    line = where[:, None, :, None, :] - start  # R x A x C x 1 x 3
    length = jnp.maximum((line**2).sum(-1), 1e-6)
    along = jnp.clip(((centers[:, None, None] - start) * line).sum(-1) / length, 0.0, 1.0)  # R x A x C x K
    nearest = start + along[..., None] * line
    near = ((nearest - centers[:, None, None]) ** 2).sum(-1) <= radii[:, None, None, :] ** 2
    through = (near & up[:, None]).any(-1)  # R x A x C
    return jnp.where(through, smoked_fire_seen_chance(jnp.sqrt(length[..., 0])), 1.0)


@functools.partial(jax.jit, static_argnames=("stream", "past_smoke", "looks"))
def clear_of_smoke_and_flash(
    who: Onlookers,
    where: Any,
    level: Any,
    tick: Any,
    *,
    stream: int,
    past_smoke: bool,
    looks: Looks,
) -> Any:
    """R x A x C: the observer's eye can see the thing at `where` (R x C x 3) through the smoke clouds up and its flash
    blindness: a chance that falls with the depth of the line in a cloud, against a draw of `stream` that holds for a
    time. In the dark the chance is lower, by the light `level` (R x C) where the thing lies; None for what makes its
    own light.
    With `past_smoke` (a fire or a dropped item), a cloud that holds the point itself does not hide it: a fire is seen
    under the cloud that lands on it, because the visible smoke rises off the ground. A cloud between the eye and the
    fire hides it with the chance `1 - smoked_fire_seen_chance(range)`."""
    state, eyes = who.state, who.eyes
    rounds, agents, things = where.shape[0], eyes.shape[1], where.shape[1]
    chance: Any = None
    if looks.dark is not None and level is not None:
        chance = chance_in_the_dark(who, where, level, looks.dark)
    if looks.smoke_radius is not None and "smoke_center" in state:
        centers, until = state["smoke_center"], state["smoke_until"]
        dust = state.get("dust", jnp.zeros(until.shape, jnp.int32))
        radius, life = looks.smoke_radius, looks.smoke_life
        if past_smoke:
            radii = smoke_radii(jnp, until, peak=radius, tick=tick, life=life, dust=dust)
            seen = fire_chance_past_smoke(eyes, where, centers, jnp.where(until > tick, radii, -1.0))
        else:
            seen = jax.vmap(
                lambda e, w, c, u, d: cover_chance(e, w, tick, Smoke(c, u, radius, life, d), cover=looks.cover)
            )(eyes, where, centers, until, dust)
        chance = seen if chance is None else chance * seen
    clear = jnp.ones((rounds, agents, things), bool)
    if chance is not None:
        draws = jax.vmap(lambda key: held_draws(key, stream, (agents, things), tick))(state["sight_key"])
        clear &= draws < chance
    if "blind_peak" in state:
        flash = Flash(*(state[k] for k in FLASH_KEYS))
        clear &= jax.vmap(lambda f, key: flash_passes(f, tick, key))(flash, state["sight_key"])[..., None]
    return clear


__all__ = [
    "SMOKED_FIRE_FAR",
    "SMOKED_FIRE_NEAR",
    "SMOKED_FIRE_SEEN",
    "STATE_KEYS",
    "Looks",
    "Onlookers",
    "chance_in_the_dark",
    "clear_of_smoke_and_flash",
    "fire_chance_past_smoke",
    "smoked_fire_seen_chance",
]
