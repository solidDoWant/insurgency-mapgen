"""Voice lines: the shouts a character makes, heard by the players near enough (observations only, host side).

A character who reloads or throws a grenade shouts it. Other players hear the shout as they hear any sound: the
bot gets a noisy bearing and a noisy distance, and never the speaker or the words
(`mapgen.sim.grenadeperception.heard_rows`, the same rows as heard landings). Nothing here is a rule or a reward:
a policy learns what to do with the shout.

* **Range.** The close voice is the sound script's `TALKING` level, 60 dB. The engine's range for it, from the
  sound level, is `CLOSE_VOICE_RANGE` (500 units). Enemies hear it too: the scripts carry no team filter. Past
  1000 units the game swaps a callout for its radio version; whether enemies hear that version is not decided, so
  it is not modelled (`sound.voice_lines` in the mechanics ledger).
* **Repeat gate.** A speaker shouts one trigger again only after its respeak delay: 30 s for a reload, 7 s for a
  grenade. A shout inside the delay is silent.
* **Which events speak.** A reload starting, and a grenade leaving the hand. Hurt, suppression, friendly-fire and
  callout lines are not modelled.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from mapgen.sim.constants import TICK

# What the sound scripts give the close voice, and the range the engine makes of it.
CLOSE_VOICE_RANGE: Final = 500.0
# The sound level that `mapgen.sim.fireperception.hearing_range` turns into `CLOSE_VOICE_RANGE`. The scripts' own
# `TALKING` level is 60 dB, which that rule would make 1000 units; the read of the engine's filter gives 500.
VOICE_DB: Final = 55.0
# The triggers, by index, and the seconds before a speaker shouts the same one again (the sound scripts'
# respeak delays).
RELOAD, GRENADE = 0, 1
TRIGGERS: Final = ("reload", "grenade")
GATE_SECONDS: Final = (30.0, 7.0)


class VoiceLog:
    """The last shout of every agent of R rounds, and the gate of each trigger."""

    def __init__(self, rounds: int, agents: int) -> None:
        self.spoke_tick = np.full((rounds, agents), -1, np.int64)
        self.where = np.zeros((rounds, agents, 3), np.float64)
        self._last = np.full((rounds, agents, len(TRIGGERS)), -1, np.int64)
        self._reloading = np.zeros((rounds, agents), bool)

    def speak(self, trigger: int, wants: Any, *, tick: int, positions: Any, alive: Any) -> np.ndarray[Any, Any]:
        """Let the living agents in `wants` (R x A) shout `trigger` at `tick`, where the gate is open. Returns the
        agents that did."""
        last = self._last[..., trigger]
        gate = round(GATE_SECONDS[trigger] / TICK)
        spoke = np.asarray(wants) & np.asarray(alive) & ((last < 0) | (tick - last >= gate))
        self._last[..., trigger] = np.where(spoke, tick, last)
        self.spoke_tick = np.where(spoke, tick, self.spoke_tick)
        self.where = np.where(spoke[..., None], np.asarray(positions, np.float64), self.where)
        return spoke

    def reload_state(self, reloading: Any, *, tick: int, positions: Any, alive: Any) -> np.ndarray[Any, Any]:
        """Shout the reloads that began since the last call (`reloading` is R x A, true while one is under way)."""
        now = np.asarray(reloading, bool)
        began = now & ~self._reloading
        self._reloading = now.copy()
        return self.speak(RELOAD, began, tick=tick, positions=positions, alive=alive)

    def world(self) -> dict[str, Any]:
        """The shouts as sounds, in the keys `mapgen.sim.grenadeperception.heard_rows` reads: one column per agent,
        the speaker's place at the time, and the agent as the one who made it (so the speaker never hears itself)."""
        rounds, agents = self.spoke_tick.shape
        return {
            "where": self.where,
            "landed": self.spoke_tick >= 0,
            "landed_tick": self.spoke_tick,
            "thrower": np.broadcast_to(np.arange(agents), (rounds, agents)),
            "level_db": np.full((rounds, agents), VOICE_DB, np.float32),
        }
