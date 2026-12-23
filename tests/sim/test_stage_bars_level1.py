"""The bar of each level-1 stage: a good scripted bot reaches it and a bot that does nothing does not.

The stage's exam (`level1exam.stage_exam`) plays against the scripted benchmark on the small test map. The good bot is
the scripted policy with its bots at the best end of the knob ranges."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, level1exam
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level1policy import IdleLevel1Policy, Level1Policy
from mapgen.sim.map import SimMap
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
GAMES = 64


@functools.cache
def _sim() -> SimMap:
    return load_world(BSP)


@functools.cache
def _tables() -> Any:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _idle(env: Level1Env, _task: level1exam.Task) -> Level1Policy:
    return IdleLevel1Policy(env)


@pytest.mark.parametrize("stage", LEVEL1, ids=lambda s: s.name)
def test_a_good_scripted_bot_reaches_the_bar_and_a_bot_that_does_nothing_does_not(stage: Any) -> None:
    config = Level1Config(stage=stage.stage, rounds=16, episode_seconds=10.0, heads=True, area_rows=32)

    def tables(_map: SimMap) -> Any:
        return _tables()

    good = level1exam.stage_exam(
        [_sim()], config, level1exam.scripted_benchmark, games=GAMES, skill="high", tables_for=tables
    )
    idle = level1exam.play_cell(
        [_sim()],
        config,
        _idle,
        level1exam.scripted_benchmark,
        skill="mid",
        settings=config.settings,
        games=GAMES,
        seed=level1exam.EXAM_SEED,
        tables_for=tables,
    )
    nothing = {"holdout": {"policy": idle, "scripted": good["holdout"]["scripted"]}}
    shown = {who: (c["win_rate"], c["exchange_ratio"]) for who, c in good["holdout"].items()}
    shown["idle"] = (idle["win_rate"], idle["exchange_ratio"])
    print(stage.name, shown)
    assert {m.key for m in stage.metrics} <= set(good["holdout"]["policy"])
    assert not stage.meets_rules(nothing, None), shown
    assert stage.meets_rules(good, None), shown
