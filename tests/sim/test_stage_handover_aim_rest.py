"""The hand-overs to the last two aim stages (`tests.sim.handover_sequence`). With the first two in one file it took
longer than one run has."""

from __future__ import annotations

from tests.sim.handover_sequence import HandOver, part


class TestLaterAimStages(HandOver):
    NAMES = part("aim")[2:]
