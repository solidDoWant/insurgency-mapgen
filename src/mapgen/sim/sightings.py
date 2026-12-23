"""What a commander remembers of the enemies that its bots reported (`docs/design/level-contract.md`, "Status up").

The known-enemy tokens are the newest `KNOWN_ENEMY_SLOTS` delivered sighting events, one token per event (a player has
no enemy id, so events of one enemy are not merged), with ages up to the seconds of the commander's `history` knob.
`mapgen.sim.level2reports` works the events out."""

from __future__ import annotations

from typing import Final

# The delivered events a commander holds as tokens, newest first.
KNOWN_ENEMY_SLOTS: Final = 16
# Seconds after the sighting at which an event leaves the tokens, by default, and the unit of its age in the network.
KNOWN_ENEMY_MAX_AGE: Final = 30.0

__all__ = ["KNOWN_ENEMY_MAX_AGE", "KNOWN_ENEMY_SLOTS"]
