"""The watch over level 1's utility orders (`mapgen.sim.level1watch`) as the host played it, the reference of its
tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4
from mapgen.sim.level1watch import UTILITY_LATE, UTILITY_NO_KIT, UTILITY_NOT_FAILED
from mapgen.sim.ordercontract import CHARGE_DEADLINE, UTILITY_DEADLINE
from mapgen.sim.utilityorder import ordered_item_went_off


class ByHand:
    """One team's utility orders."""

    def __init__(self, rounds: int, players: int) -> None:
        shape = (rounds, players)
        self.kind, self.area = np.full(shape, -1, np.int64), np.full(shape, -1, np.int64)
        self.since, self.done = np.zeros(shape, np.int64), np.full(shape, -1, np.int64)
        self.failed = np.full(shape, UTILITY_NOT_FAILED, np.int8)

    def hold(  # noqa: PLR0917 - the parts of one order
        self, new: Any, kind: Any, area: Any, tick: int, counts: Any, on: Any
    ) -> None:
        held = np.pad(np.asarray(counts), [(0, 0), (0, 0), (0, len(on) - np.shape(counts)[-1])])
        first = np.maximum(kind, 0)
        carried = np.take_along_axis(held, first[..., None], axis=2)[..., 0] > 0
        failed = np.where((kind < 0) | (np.asarray(on)[first] & carried), UTILITY_NOT_FAILED, UTILITY_NO_KIT)
        self.kind = np.where(new, kind, self.kind)
        self.area = np.where(new, area, self.area)
        self.since = np.where(new, tick, self.since)
        self.done = np.where(new, -1, self.done)
        self.failed = np.where(new, failed, self.failed).astype(np.int8)

    def watch(  # noqa: PLR0917 - what one tick shows
        self, tick: int, own: Any, ids: Any, players: Any, areas: Any, agents: int
    ) -> None:
        deadline = np.where(self.kind == C4, CHARGE_DEADLINE, UTILITY_DEADLINE)
        if own:
            went, at = ordered_item_went_off(
                own, np.asarray(ids), agents, players, areas, self.since, self.kind, self.area
            )
            new = (
                went
                & (self.kind >= 0)
                & (self.done < 0)
                & (self.failed == UTILITY_NOT_FAILED)
                & ((at - self.since) * TICK <= deadline + 1e-6)
            )
            self.done = np.where(new, at, self.done)
        late = (self.done < 0) & (self.failed == UTILITY_NOT_FAILED) & (self.kind >= 0)
        late &= (tick - self.since) * TICK > deadline + 1e-6
        self.failed = np.where(late, UTILITY_LATE, self.failed).astype(np.int8)
