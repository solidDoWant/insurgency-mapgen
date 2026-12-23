"""The bars of the level-1 stages with respawns and with fire (`tests.sim.stage_bars_level1`)."""

from __future__ import annotations

import pytest

from mapgen.sim.curriculum import LEVEL1, StageDeclaration
from tests.sim.stage_bars_level1 import check_bar


@pytest.mark.parametrize("stage", LEVEL1[2:4], ids=lambda s: s.name)
def test_a_good_scripted_bot_reaches_the_bar_and_a_bot_that_does_nothing_does_not(stage: StageDeclaration) -> None:
    check_bar(stage)
