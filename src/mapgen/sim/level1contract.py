"""The input columns of level 1 that the level-2 contract and the loadout inputs fill later.

With `Level1Config.contract` on, the observation holds these fields at their final width, all 0 until the
parts that fill them exist (the ally kit columns are filled from the `kit` report events, see `mapgen.sim.kitreport`).
With it off, none of them exist. The widths are fixed here so that a network built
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

# Observation field -> its shape after the leading (rounds, learners) axes, with "L" the learners of the team. A team
# channel value arrives late or not at all, so each ally row has a known flag (0 is unknown) and a report age.
FIELDS: Final[dict[str, tuple[int | str, ...]]] = {
    "ally_velocity": ("L", 3),
    "ally_known": ("L",),
    "ally_report_age": ("L",),
    "ally_next_waypoint": ("L", 3),
    "ally_class": ("L", ALLOWED_WIDTH),
    "ally_kit": ("L", ALLY_KIT_WIDTH),
    "resupply_in": (),
    "supply_budget": (),
    "kit_change_pending": (),
    "allowed_items": (ALLOWED_WIDTH,),
}
# The fields by the part of the knowledge that carries them (`level1env.Knowledge`): the teammates' (team channel) and
# the bot's own.
TEAM_RESERVED: Final = (
    "ally_velocity",
    "ally_known",
    "ally_report_age",
    "ally_next_waypoint",
    "ally_class",
    "ally_kit",
)
OWN_RESERVED: Final = ("resupply_in", "supply_budget", "kit_change_pending", "allowed_items")
# The columns that join each area row with the switch on (`areafeatures.FEATURES` come first): whether the area is a
# resupply zone of the bot's team, and whether a teammate's goal is this area (like `mate_here`).
AREA_COLUMNS: Final = ("resupply_zone", "ally_goal_here")


def reserved_columns(rounds: int, learners: int) -> dict[str, Any]:
    """The reserved fields as all-zero float32 numpy arrays."""
    sizes = {"L": learners}
    return {
        name: np.zeros(
            (rounds, learners, *(sizes[d] if isinstance(d, str) else d for d in shape)),
            np.float32,
        )
        for name, shape in FIELDS.items()
    }


# The layout the fingerprint records: a change of a width must read as a retrain.
FIELDS_LAYOUT: Final = {
    **{name: [d if isinstance(d, int) else str(d) for d in shape] for name, shape in FIELDS.items()},
    "area_columns": list(AREA_COLUMNS),
}
