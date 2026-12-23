"""The order schema of the level contract (`docs/design/level-contract.md`) that level 1 and level 2 share.

An order is a goal kind, an urgency and an optional watch; each bot reports back a goal status and a utility
status. Both levels import these constants from here, so the schema has one source and neither level keeps its own
copy.
"""

from __future__ import annotations

from typing import Final

# The goal kinds of an order; `GOAL_NONE` is no order.
GOAL_NONE, GOAL_MOVE, GOAL_TAKE, GOAL_HOLD, GOAL_LEAVE = range(5)
GOAL_KINDS: Final = 5
# The name of each goal kind, in `GOAL_*` order.
GOAL_NAMES: Final = ("none", "move", "take", "hold", "leave")
# The utility kinds of an order (the explosive it uses on area Y); `UTILITY_NONE` is no utility order. Each kind is
# 1 + its index in `mapgen.sim.explosive_use.ALL_KINDS`, so level 2 writes the number and level 1 reads it unchanged.
UTILITY_NONE, UTILITY_FRAG, UTILITY_SMOKE, UTILITY_LAUNCHER, UTILITY_FLASH, UTILITY_C4, UTILITY_BUNDLE = range(7)
# The two fire kinds: a molotov and an AN-M14.
UTILITY_FIRE, UTILITY_INCENDIARY = UTILITY_BUNDLE + 1, UTILITY_BUNDLE + 2
# The name of each utility kind, in `UTILITY_*` order.
UTILITY_NAMES: Final = ("none", "frag", "smoke", "launcher", "flash", "c4", "bundle", "fire", "incendiary")
# The urgencies an order can carry: the price of time against the bot's own safety. Take no risk, balance, go fast.
URGENCIES: Final = (0.0, 0.5, 1.0)

# What each bot reports of its goal: no order, under way, done, or no nav path from the bot's area to X.
GOAL_STATUS_NONE, GOAL_STATUS_IN_PROGRESS, GOAL_STATUS_DONE, GOAL_STATUS_BLOCKED = range(4)
# What each bot reports of its utility order: no order, under way, the item landed in Y, or it could not be done.
UTILITY_STATUS_NONE, UTILITY_STATUS_PENDING, UTILITY_STATUS_DONE, UTILITY_STATUS_FAILED = range(4)
# Seconds after a utility order arrives by which its item must land in Y, else the order failed. A starting value.
UTILITY_DEADLINE: Final = 10.0
# The same for a charge, which must explode near Y: laying it takes seconds, and so does leaving its blast at a run.
CHARGE_DEADLINE: Final = 30.0

__all__ = [
    "CHARGE_DEADLINE",
    "GOAL_HOLD",
    "GOAL_KINDS",
    "GOAL_LEAVE",
    "GOAL_MOVE",
    "GOAL_NAMES",
    "GOAL_NONE",
    "GOAL_STATUS_BLOCKED",
    "GOAL_STATUS_DONE",
    "GOAL_STATUS_IN_PROGRESS",
    "GOAL_STATUS_NONE",
    "GOAL_TAKE",
    "URGENCIES",
    "UTILITY_BUNDLE",
    "UTILITY_C4",
    "UTILITY_DEADLINE",
    "UTILITY_FIRE",
    "UTILITY_FLASH",
    "UTILITY_FRAG",
    "UTILITY_INCENDIARY",
    "UTILITY_LAUNCHER",
    "UTILITY_NAMES",
    "UTILITY_NONE",
    "UTILITY_SMOKE",
    "UTILITY_STATUS_DONE",
    "UTILITY_STATUS_FAILED",
    "UTILITY_STATUS_NONE",
    "UTILITY_STATUS_PENDING",
]
