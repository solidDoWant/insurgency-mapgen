"""The hand-over from the aim stage to the move-and-shoot stage, and the order of all stages
(`tests.sim.handover_sequence`)."""

from __future__ import annotations

from mapgen.sim import curriculum_run
from mapgen.sim.skillsources import source_named
from tests.sim.handover_sequence import PARTS, SEQUENCE, HandOver, gate_config, part


class TestMoveAndShootStage(HandOver):
    NAMES = part("move-and-shoot")


def test_the_sequence_is_the_one_of_the_gate_run() -> None:
    level0 = [str(source_named(name).stage) for name in (*SEQUENCE, "grenades")]
    stages = [s.name for s in curriculum_run.stages_for(gate_config())]
    assert stages[: len(level0)] == level0
    assert all(name.startswith("level1") for name in stages[len(level0) :])


def test_every_stage_of_the_sequence_belongs_to_a_part() -> None:
    assert [name for group in PARTS for name in part(group)] == list(SEQUENCE)
