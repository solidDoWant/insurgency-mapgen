"""The hand-overs from the walk skill to the movement stage (`tests.sim.handover_sequence`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.sim.handover_sequence import HandOver, check_that_a_changed_load_is_found, part
from tests.sim.level0_shared import quick_compiles


class TestMovementStages(HandOver):
    NAMES = part("movement")


def test_a_load_that_changes_the_network_of_a_movement_stage_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with quick_compiles():
        check_that_a_changed_load_is_found(tmp_path, "ladders", monkeypatch)
