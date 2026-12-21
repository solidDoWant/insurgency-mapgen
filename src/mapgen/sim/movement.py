"""The simulator's movement speeds, read from the stock theater values (`mapgen.sim.theater_values`).

Simulated players move as the engine baselines' puppets do: at ``speed_run`` standing and at
``speed_crouch_run`` crouched, sprinting only when ordered and never walking, so a nav area's WALK attribute does not
slow them. A crouch-only area (attribute CROUCH) is crossed crouched. The stock defenders use ``speed_run`` as well.
The layout analyzers keep their own speeds (`mapgen.model.navgraph`); these are for the simulator only.
"""

from __future__ import annotations

from typing import Final

from mapgen.model.nav import AreaAttribute, NavArea
from mapgen.model.navgraph import STAIRS_FACTOR
from mapgen.sim import theater_values


def _player_speed(key: str) -> float:
    value = theater_values.stock_value(theater_values.load(), "player", "player_settings", f"speed/{key}")
    if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"the stock theater value of speed/{key} is {value!r}, not a positive number")
    return float(value)


# Units per second.
RUN_SPEED: Final = _player_speed("speed_run")
CROUCH_RUN_SPEED: Final = _player_speed("speed_crouch_run")
WALK_SPEED: Final = _player_speed("speed_walk")
# Read for the gaits a level-1 order can ask for (`mapgen.sim.level0order`); no policy plays them yet.
CROUCH_WALK_SPEED: Final = _player_speed("speed_crouch_walk")
SPRINT_SPEED: Final = _player_speed("speed_sprint")
PRONE_SPEED: Final = _player_speed("speed_prone")
# The fractions of the speed a player keeps along the view when it goes back, and across it when it goes sideways.
# The game applies them to the move input after the stance's top speed has cut it (measured).
BACK_MOVE_FRACTION: Final = _player_speed("frac_back_move")
SIDE_MOVE_FRACTION: Final = _player_speed("frac_side_move")

# Units per second for each gait an agent can have. Every policy plays ``run``.
GAIT_SPEEDS: Final[dict[str, float]] = {"run": RUN_SPEED, "walk": WALK_SPEED, "crouch": CROUCH_RUN_SPEED}


def area_speed(area: NavArea) -> float:
    """Units per second of a running player across a nav area: crouched in a crouch-only area, and slowed on
    stairs as the layout analyzers assume (`mapgen.model.navgraph.STAIRS_FACTOR`)."""
    speed = CROUCH_RUN_SPEED if area.attributes & AreaAttribute.CROUCH else RUN_SPEED
    if area.attributes & AreaAttribute.STAIRS:
        speed *= STAIRS_FACTOR
    return speed


__all__ = [
    "CROUCH_RUN_SPEED",
    "CROUCH_WALK_SPEED",
    "GAIT_SPEEDS",
    "PRONE_SPEED",
    "RUN_SPEED",
    "SPRINT_SPEED",
    "WALK_SPEED",
    "area_speed",
]
