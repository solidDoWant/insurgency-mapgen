"""Voice lines: the shouts a character makes, heard by the players near enough (observations only, host side).

A character who reloads or throws a grenade shouts it. Other players hear the shout as they hear any sound: the
bot gets a noisy bearing and a noisy distance, and never the speaker or the words
(`mapgen.sim.level1hearing`, the same rows as heard landings). Nothing here is a rule or a reward:
a policy learns what to do with the shout.

* **Range.** The close voice is the sound script's `TALKING` level, 60 dB. The engine's range for it, from the
  sound level, is `CLOSE_VOICE_RANGE` (1000 units). Enemies hear it too: the scripts carry no team filter. Past
  1000 units the game swaps a callout for its radio version; whether enemies hear that version is not decided, so
  it is not modelled (`sound.voice_lines` in the mechanics ledger).
* **Repeat gate.** A speaker shouts one trigger again only after its respeak delay: 30 s for a reload, 7 s for a
  grenade. A shout inside the delay is silent.
* **Which events speak.** A reload starting, and a grenade leaving the hand. Hurt, suppression, friendly-fire and
  callout lines are not modelled.
* **Deaths.** A death is heard too, at the volume and level of its sound script. It has no gate.
"""

from __future__ import annotations

from functools import cache
from typing import Final

from mapgen.sim.stepperception import played_range

# What the sound scripts give the close voice (their `TALKING` level), and the range that the engine makes of it
# (`mapgen.sim.fireperception.hearing_range`; `CPASAttenuationFilter::Filter` in the server library).
VOICE_DB: Final = 60.0
CLOSE_VOICE_RANGE: Final = 1000.0
# The triggers, by index, and the seconds before a speaker shouts the same one again (the sound scripts'
# respeak delays).
RELOAD, GRENADE = 0, 1
TRIGGERS: Final = ("reload", "grenade")
GATE_SECONDS: Final = (30.0, 7.0)
# The volume and level (dB) of the death sound that others hear (the sound scripts).
DEATH_VOLUME: Final = 0.75
DEATH_DB: Final = 75.0


@cache
def death_range() -> float:
    """The distance (units) at which a death is last heard, about 1,025."""
    return played_range(DEATH_VOLUME, DEATH_DB)
