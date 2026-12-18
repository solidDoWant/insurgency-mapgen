"""What a player can do on a ladder in the simulator: the one place both backends read it from.

The mount and dismount times are measured in the game for each direction; a test ties them to the golden
values in `tests/fixtures/engine_golden.json`. The climb speed is `mapgen.model.navgraph.LADDER_SPEED`.
A player on a ladder cannot fire (measured: `engine_golden.json`, `ladder.up.fires`), so there is no constant for it.
"""

from __future__ import annotations

from typing import Final

# Seconds a player needs to get onto a ladder, before the climb starts: going up, going down.
MOUNT_UP_SECONDS: Final = 0.312
MOUNT_DOWN_SECONDS: Final = 0.718

# Seconds a player needs to get off a ladder, after the climb ends: going up, going down.
DISMOUNT_UP_SECONDS: Final = 0.281
DISMOUNT_DOWN_SECONDS: Final = 0.0
