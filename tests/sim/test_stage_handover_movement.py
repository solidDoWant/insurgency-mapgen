"""The hand-overs from the walk skill to the movement stage (`tests.sim.handover_sequence`)."""

from __future__ import annotations

from tests.sim.handover_sequence import HandOver


class TestMovementStages(HandOver):
    NAMES = ("walk", "ladders", "movement")
