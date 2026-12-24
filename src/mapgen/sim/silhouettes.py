"""How a stock bot makes out an enemy by the light, on a map with the key `nightlighting` (`mapgen.sim.mapkeys`).

Static read of `CINSBotVision::UpdateSilhouettes`, `GetSilhouetteType`, `IsVisibleEntityNoticed`, `CanReadSilhouette`
and `CINSNextBot::FireWeaponAtEnemy`. Every `bot_silhouette_scan_frequency` seconds the bot sorts each enemy it has a
clear line to by the nav's light where both stand, the distance, and whether the enemy moves (`kinds`):

* `DARK`: it does not see that enemy at all.
* `FUZZY`: it sees them, and fires only once it has had them in view for `bot_silhouette_readtime_fuzzy` seconds.
* `CLEAR`: it sees them and fires as on every other map.

An enemy that had no clear line at the last scan (`UNREAD`) is seen, but not fired at before the next scan. Only the
light baked into the nav counts: neither a flashlight nor a fire changes it. Without the key all of this is off.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax.numpy as jnp

from mapgen.sim import server_settings

UNREAD, DARK, FUZZY, CLEAR = -1, 0, 1, 2
# An enemy that is faster than this, in units a second over the ground, moves (a number of the library).
MOVES_OVER: Final = 50.0
# The factor on the reading times by the bots' difficulty, for hard (2) and impossible (3) (numbers of the library).
READ_FACTOR: Final[dict[int, float]] = {2: 0.75, 3: 0.5}


class Settings(NamedTuple):
    """The server's settings of the rule (console variables)."""

    low: float  # less light than this is dark
    medium: float  # more light than this is bright
    close: float  # units
    far: float  # units
    every: float  # seconds from one scan to the next
    read: tuple[float, float, float]  # seconds in view before the bot fires at a DARK, FUZZY and CLEAR enemy


def settings_of(server: server_settings.ServerSettings) -> Settings:
    """The settings on `server`, the game's defaults where it sets none."""

    def value(name: str, default: float) -> float:
        return server.number(f"bot_silhouette_{name}", default)

    factor = READ_FACTOR.get(int(server.number("ins_bot_difficulty", 1)), 1.0)
    reads = (("readtime_dark", 7.0), ("readtime_fuzzy", 1.2), ("readtime_clear", 0.0))
    dark, fuzzy, clear = (factor * value(name, default) for name, default in reads)
    return Settings(
        value("light_threshold_low", 0.4),
        value("light_threshold_medium", 0.7),
        value("range_close", 1200.0),
        value("range_far", 3000.0),
        value("scan_frequency", 0.5),
        (dark, fuzzy, clear),
    )


SETTINGS: Final = settings_of(server_settings.load())


def light_at(corner_light: Any, low: Any, high: Any, positions: Any) -> Any:
    """The nav's light at `positions` (... x 3) in areas with the light `corner_light` (... x 4: north-west, north-east,
    south-east, south-west) between the corners `low` and `high` (... x 2): a blend of the four
    (`CNavArea::GetLightIntensity`)."""
    size = jnp.maximum(high - low, 1e-6)
    share = jnp.clip((positions[..., :2] - low) / size, 0.0, 1.0)
    east, south = share[..., 0], share[..., 1]
    north_west, north_east, south_east, south_west = (corner_light[..., i] for i in range(4))
    north = north_west * (1.0 - east) + north_east * east
    return north * (1.0 - south) + (south_west * (1.0 - east) + south_east * east) * south


def kinds(own: Any, light: Any, distance: Any, moves: Any, settings: Settings = SETTINGS) -> Any:
    """P x A: the silhouette of each agent for each bot. `own` (P) is the light where the bot stands, `light` (A) that
    where the agent stands, `distance` is P x A, and `moves` (A) says who moves."""
    own, light, moves = own[:, None], light[None, :], moves[None, :].astype(jnp.int8)
    dark, bright = light < settings.low, light > settings.medium
    from_dark, from_bright = own < settings.low, own > settings.medium
    from_dim = ~from_dark & ~from_bright
    close, far = distance < settings.close, distance > settings.far
    outline = FUZZY + moves  # FUZZY, or CLEAR for one that moves
    at_dark = jnp.where(close, jnp.where(from_bright, moves, jnp.where(from_dark, FUZZY, outline)), 2 * moves)
    at_dark = jnp.where(from_bright, moves, at_dark)
    at_dim = jnp.where(from_dim, CLEAR, outline)
    at_dim = jnp.where(from_dark & close, CLEAR, at_dim)
    at_dim = jnp.where(far, jnp.where(from_dim, outline, moves), at_dim)
    at_dark = jnp.where(far, DARK, at_dark)
    return jnp.where(dark, at_dark, jnp.where(bright, CLEAR, at_dim)).astype(jnp.int8)


def readable(kind: Any, in_view: Any, settings: Settings = SETTINGS) -> Any:
    """Whether a bot can fire at an enemy of the silhouette `kind` that it has had in view for `in_view` seconds."""
    return (kind != UNREAD) & (in_view > jnp.asarray(settings.read, jnp.float32)[jnp.maximum(kind, 0)])


__all__ = [
    "CLEAR",
    "DARK",
    "FUZZY",
    "MOVES_OVER",
    "READ_FACTOR",
    "SETTINGS",
    "UNREAD",
    "Settings",
    "kinds",
    "light_at",
    "readable",
    "settings_of",
]
