"""The hand-overs from the movement stage through the aim skills to the aim stage (`tests.sim.handover_sequence`)."""

from __future__ import annotations

from tests.sim.handover_sequence import HandOver


class TestAimStages(HandOver):
    NAMES = ("turn", "static-fire", "track", "aim")
