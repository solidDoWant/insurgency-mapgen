"""The bar of the defend exam of each level-2 stage with an objective: defenders that get no order do not reach it.

The rule cell of the exam on the small test map, against the scripted attackers."""

from __future__ import annotations

from typing import Any

import jax
import pytest

from mapgen.sim import level2exam, level2stage
from mapgen.sim.level2env import Level2Config
from mapgen.sim.map import SimMap
from tests.sim.test_stage_bars_level2 import OBJECTIVE_STAGES, _idle, _sim


def _idle_defenders(_sim: SimMap) -> Any:
    return jax.jit(_idle)


@pytest.mark.parametrize("stage", OBJECTIVE_STAGES, ids=lambda s: s.name)
def test_defenders_without_orders_fail_the_defend_exam(stage: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the cell of the rule.
    config = Level2Config(stage=stage.stage, attackers=4, defenders=6, drawn_kits=True)
    rule = {level2exam.MID_CELL: level2exam.cells(config)[level2exam.MID_CELL]}
    monkeypatch.setattr(level2exam, "cells", lambda _config: rule)
    report = level2exam.run_defend(
        _idle_defenders,
        level2stage._ExamCommanders("scripted_defend", config),
        level2stage._ExamCommanders("scripted_attack", config),
        maps={"map": _sim(stage.stage.features.objectives)},
        rounds=8,
        seconds=90.0,
        config=config,
    )
    print(stage.name, report["mean"], report["gain"])
    assert not report["passed"], report["results"]
