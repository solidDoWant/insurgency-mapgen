"""Constants the simulator's rounds share: the tick length, full health and the schema of a round record."""

from __future__ import annotations

from typing import Final

SCHEMA_NAME: Final = "sim_rounds"
SCHEMA_VERSION: Final = 1

# Game seconds per simulator tick.
TICK: Final = 0.1
# A player's full health: every spawn sets it.
FULL_HEALTH: Final = 100.0

# The level of a footstep, dB (the sound scripts). A sound told as a share of a step's gain is measured from it.
STEP_DB: Final = 90.0
