"""The hand-over from the move-and-shoot stage to the positional stage (`tests.sim.handover_sequence`)."""

from __future__ import annotations

from tests.sim.handover_sequence import HandOver, part


class TestPositionalStage(HandOver):
    NAMES = part("positional")
