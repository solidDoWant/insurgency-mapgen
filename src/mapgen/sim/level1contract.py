"""The input columns of level 1 that the level-2 contract and the loadout inputs fill later.

With `Level1Config.contract` on, the observation holds these fields at their final width, all 0 until the
parts that fill them exist. With it off, none of them exist. The widths are fixed here so that a network built
for them keeps its input shape when the values arrive.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.policy import ENGAGEMENT_CLASSES

# The slot kinds a kit is bought in: primary, secondary, explosives, gear, upgrades.
SLOT_KINDS: Final = 5
# One entry per slot kind: how many items of it the class allows (the class's allowed-item summary).
ALLOWED_WIDTH: Final = SLOT_KINDS
# A teammate's reported kit: explosives by kind, the engagement class (one-hot) and the armour class (one-hot).
ALLY_KIT_WIDTH: Final = len(EXPLOSIVE_KINDS) + len(ENGAGEMENT_CLASSES) + len(ARMOUR_CLASSES)

# Observation field -> its shape after the leading (rounds, learners) axes, with "L" the learners of the team and
# "R" the area rows.
FIELDS: Final[dict[str, tuple[int | str, ...]]] = {
    "ally_velocity": ("L", 3),
    "ally_goal_row": ("L",),
    "ally_next_waypoint": ("L", 3),
    "ally_class": ("L", ALLOWED_WIDTH),
    "ally_kit": ("L", ALLY_KIT_WIDTH),
    "area_resupply": ("R",),
    "resupply_in": (),
    "supply_budget": (),
    "kit_change_pending": (),
    "allowed_items": (ALLOWED_WIDTH,),
}
# The fields by the part of the knowledge that carries them (`level1env.Knowledge`): the teammates' (team channel) and
# the bot's own; `area_resupply` is map knowledge.
TEAM_RESERVED: Final = ("ally_velocity", "ally_goal_row", "ally_next_waypoint", "ally_class", "ally_kit")
OWN_RESERVED: Final = ("resupply_in", "supply_budget", "kit_change_pending", "allowed_items")
INTEGER_FIELDS: Final = frozenset({"ally_goal_row"})


def reserved_columns(rounds: int, learners: int, area_rows: int) -> dict[str, Any]:
    """The reserved fields as all-zero numpy arrays (int32 for a row pointer, else float32)."""
    sizes = {"L": learners, "R": area_rows}
    return {
        name: np.zeros(
            (rounds, learners, *(sizes[d] if isinstance(d, str) else d for d in shape)),
            np.int32 if name in INTEGER_FIELDS else np.float32,
        )
        for name, shape in FIELDS.items()
    }


# The layout the fingerprint records: a change of a width must read as a retrain.
FIELDS_LAYOUT: Final = {name: [d if isinstance(d, int) else str(d) for d in shape] for name, shape in FIELDS.items()}
