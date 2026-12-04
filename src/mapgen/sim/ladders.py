"""What a player can do on a ladder in the simulator: the one place both backends read it from.

SYNTHETIC: none of these values is measured yet. The measurement puppet will
measure the mount and dismount time and whether a player can fire on a ladder;
until then they are placeholders that keep the timing of the walkable graph
(no extra time on a ladder) and let a climber shoot. Replace them, and drop
this note, once the engine values are in `docs/design/game-mechanics.md`.
"""

from __future__ import annotations

from typing import Final

# True while the values below are placeholders, not engine measurements.
SYNTHETIC: Final = True

# Seconds a player needs to get onto a ladder, before the climb starts. SYNTHETIC.
MOUNT_SECONDS: Final = 0.0

# Seconds a player needs to get off a ladder, after the climb ends. SYNTHETIC.
DISMOUNT_SECONDS: Final = 0.0

# Whether a player on a ladder can fire. SYNTHETIC.
CAN_SHOOT: Final = True
