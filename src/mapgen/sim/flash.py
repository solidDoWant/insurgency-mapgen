"""The strength of a flashbang on a player: how strongly and how long it blinds.

The duration is `FLASH_SECONDS` times `1 - distance / FLASH_FADE_DISTANCE`, times the share of the side the player sees
the flash from: in front, beside or behind (`FACING_ANGLES`), times the share that reaches the eye
(`mapgen.sim.flashlines`). The side also sets the strength. Beyond `FLASH_RADIUS`, and where nothing reaches the eye,
the flash is 0. These are static reads of the server library, and every ``flash.<sight>.<distance>.<angle>.<alpha|
duration>`` row of ``tests/fixtures/engine_golden.json`` fits them.

The fade after the blast is an assumption: a straight line from the blast strength to 0 over the duration. The
static reading of the game found no fade shape.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import numpy as np

# An installed package carries the file next to this module; a source checkout reads the fixture itself.
_PACKAGED_GOLDEN: Final = Path(__file__).resolve().with_name("engine_golden.json")
GOLDEN_FILE: Final = (
    _PACKAGED_GOLDEN
    if _PACKAGED_GOLDEN.is_file()
    else Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "engine_golden.json"
)

# Units from the blast beyond which a flashbang does nothing.
FLASH_RADIUS: Final = 1500.0
# Seconds a flash at the eye of a player facing it lasts: the theater's 12 s (`DetonateFlashDuration`) over 1.4.
FLASH_SECONDS: Final = 12.0 / 1.4
# Seconds a flash at the eye of a player facing it holds before it fades: the theater's damage of the grenade.
FLASH_HOLD: Final = 6.0
# The distance at which the duration would reach 0.
FLASH_FADE_DISTANCE: Final = 2.0 * FLASH_RADIUS
# Degrees off the view where a flash is no longer in front, and where it is behind.
FACING_ANGLES: Final = (60.0, 120.0)
# In front, beside and behind: the share of the duration, and the alpha of the game (0 to `MAX_ALPHA`).
SIDE_SECONDS: Final = (1.0, 0.75, 0.6)
SIDE_ALPHA: Final = (255.0, 240.0, 180.0)

# The game's largest flash alpha.
MAX_ALPHA: Final = 255.0


def facing_side(xp: Any, angle: Any) -> Any:
    """0 for a flash in front of a player, 1 beside it, 2 behind it. `angle` is degrees off its view."""
    off = xp.abs(angle)
    return (off >= FACING_ANGLES[0]).astype(xp.int32) + (off > FACING_ANGLES[1]).astype(xp.int32)


def flash_stops(xp: Any, distance: Any, angle: Any, sight: Any) -> Any:
    """How many seconds a flash stops a stock bot: the hold, which falls to 0 at `FLASH_RADIUS`, and half of the
    duration of `flash_peaks`. This is the timer of `CINSPlayer::Blind` (static read of the server library). It is not
    the duration that a client sees."""
    side = xp.asarray(SIDE_SECONDS, xp.float32)[facing_side(xp, angle)]
    hold = FLASH_HOLD * xp.maximum(1.0 - distance / FLASH_RADIUS, 0.0) * side
    seconds = flash_peaks(xp, distance, angle, sight)[1]
    return xp.where(seconds > 0.0, hold + 0.5 * seconds, 0.0)


def flash_peaks(xp: Any, distance: Any, angle: Any, sight: Any) -> tuple[Any, Any]:
    """The strength at the blast (0 to 1) and the duration in seconds, for arrays of distances, angles (degrees) and
    sight. `xp` is `numpy` or `jax.numpy`."""
    side = facing_side(xp, angle)
    on = sight & (distance <= FLASH_RADIUS)
    strength = xp.asarray(SIDE_ALPHA, xp.float32)[side] / MAX_ALPHA
    seconds = FLASH_SECONDS * (1.0 - distance / FLASH_FADE_DISTANCE) * xp.asarray(SIDE_SECONDS, xp.float32)[side]
    return xp.where(on, strength, 0.0), xp.where(on, seconds, 0.0)


def flash_duration(distance: float, angle: float, sight: bool) -> float:
    """Seconds a flash lasts on a player ``distance`` units from the blast, ``angle`` degrees off its view."""
    return float(flash_peaks(np, np.float64(distance), np.float64(angle), np.bool_(sight))[1])


def flash_strength(distance: float, angle: float, sight: bool, t: float) -> float:
    """The flash strength, 0 to 1, ``t`` seconds after the blast.

    ``angle`` is degrees off the player's view (0 faces the blast, 180 faces away); ``sight`` is whether the blast
    sees the player's eye.
    """
    peak, seconds = flash_peaks(np, np.float64(distance), np.float64(angle), np.bool_(sight))
    if seconds <= 0.0 or t < 0.0 or t >= seconds:
        return 0.0
    return float(peak * (1.0 - t / seconds))
