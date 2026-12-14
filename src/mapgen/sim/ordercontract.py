"""The order schema of the level contract (`docs/design/level-contract.md`) that level 1 and level 2 share.

An order is a goal kind, an urgency and an optional watch. Both levels import these constants from here, so the
schema has one source and neither level keeps its own copy.
"""

from __future__ import annotations

from typing import Final

# The goal kinds of an order; `GOAL_NONE` is no order.
GOAL_NONE, GOAL_MOVE, GOAL_TAKE, GOAL_HOLD, GOAL_LEAVE = range(5)
GOAL_KINDS: Final = 5
# The urgencies an order can carry: the price of time against the bot's own safety. Take no risk, balance, go fast.
URGENCIES: Final = (0.0, 0.5, 1.0)

__all__ = ["GOAL_HOLD", "GOAL_KINDS", "GOAL_LEAVE", "GOAL_MOVE", "GOAL_NONE", "GOAL_TAKE", "URGENCIES"]
