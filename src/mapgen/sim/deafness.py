"""Deafness after a blast: a player near a blast or a flash hears less for a few seconds.

What the server does is a static read of the game's library; how it sounds comes from the sound presets it asks the
player's game to play (derived numbers only).

* A blast (`CINSRules::RadiusDamage`) deafens every player that it does damage to, whatever the damage
  (`sv_radiusdamage_concussion` is on by default), `BLAST_DELAY` after it. A fire or an incendiary grenade does not
  (`Deafen` is off for them).
* A flash (`CFlashBangGrenade::DoDeafenEffect`, `CINSPlayer::Deafen`) deafens each player that it reaches, by the
  distance: `FLASH_ROWS`. The game shortens the distance for a player that is half covered. The simulator's sight is all
  or nothing, so it does not.

While it lasts, every sound has half its amplitude. A sound's amplitude falls with one over the distance, so a player
hears it as loud as before at half the distance, and here its hearing range halves. The presets also cut the high
sounds; the simulator's sounds have no spectrum, so that part is not here. Near a flash a player hears only the ringing.
A new effect takes the place of the one before, as a new preset does. The player's game fades the effect out; here it
ends at once.

The functions take `numpy` or `jax.numpy` as `xp`. The state is three arrays of one value per agent.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

from mapgen.sim.constants import TICK

# The share of its hearing range from which a sound still reaches a deafened player: the gain of the presets.
MUFFLED: Final = 0.5
SILENT: Final = 0.0
BLAST_DELAY: Final = 0.3
BLAST_SECONDS: Final = 3.0
FLASH_DELAY: Final = 0.25
# Nearer than this distance (units): for how long (seconds) and the share of its range at which a sound is heard.
FLASH_ROWS: Final = ((600.0, 1.6, SILENT), (800.0, 1.0, MUFFLED), (1000.0, 1.5, MUFFLED))


class Deafness(NamedTuple):
    """From which tick to which tick (not included) each agent hears less, and the share of a sound's range that
    it is left with."""

    start: Any
    end: Any
    share: Any


# The names of the three arrays in the core state of a batch.
KEYS: Final = ("deaf_start", "deaf_end", "deaf_share")


def _ticks(seconds: Any) -> int:
    return round(seconds / TICK + 1e-6)


def _replaced(xp: Any, deaf: Deafness, hit: Any, tick: Any, *, delay: float, ticks: Any, share: Any) -> Deafness:
    """`deaf` with a new effect for the agents of `hit`. The old one goes on through the delay: the new one
    takes its place from the start, as the state holds one effect."""
    begins = tick + _ticks(delay)
    running = (deaf.start <= tick) & (tick < deaf.end) & (deaf.end >= begins)
    start = xp.where(running, deaf.start, begins)
    return Deafness(
        xp.where(hit, start, deaf.start).astype(xp.int32),
        xp.where(hit, begins + ticks, deaf.end).astype(xp.int32),
        xp.where(hit, share, deaf.share).astype(xp.float32),
    )


def after_blast(xp: Any, deaf: Deafness, hurt: Any, tick: Any) -> Deafness:
    """`deaf` after a blast at `tick` that does damage to the agents of `hurt`."""
    return _replaced(xp, deaf, hurt, tick, delay=BLAST_DELAY, ticks=_ticks(BLAST_SECONDS), share=MUFFLED)


def after_flash(xp: Any, deaf: Deafness, distance: Any, reached: Any, tick: Any) -> Deafness:
    """`deaf` after a flash at `tick`, `distance` from each agent, that `reached` them."""
    ticks, share = xp.zeros_like(deaf.end), xp.ones_like(deaf.share)
    for most, seconds, left in reversed(FLASH_ROWS):
        ticks = xp.where(distance < most, _ticks(seconds), ticks)
        share = xp.where(distance < most, left, share)
    return _replaced(xp, deaf, reached & (ticks > 0), tick, delay=FLASH_DELAY, ticks=ticks, share=share)


def hearing(xp: Any, state: Any, tick: Any) -> Any:
    """The share of a sound's range at which each agent of the core `state` hears it at `tick` (1: as always); None for
    a batch without explosives."""
    if KEYS[0] not in state:
        return None
    start, end, share = (xp.asarray(state[k]) for k in KEYS)
    return xp.where((start <= tick) & (tick < end), share, 1.0).astype(xp.float32)


__all__ = ["KEYS", "Deafness", "after_blast", "after_flash", "hearing"]
