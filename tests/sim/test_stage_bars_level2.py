"""The bar of each level-2 stage: the scripted commander reaches it and a commander that gives no order does not.

Six attack one defender on the small test map, one cell of the level-2 exam. The scripted commander is the stage's
benchmark."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import jax
import pytest

from mapgen.sim import level2exam
from mapgen.sim.level2env import CommanderObs, Level2Config, Orders, no_orders, scripted_commander
from mapgen.sim.level2stage import LEVEL2
from mapgen.sim.map import SimMap
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


@functools.cache
def _sim() -> SimMap:
    return load_world(BSP)


def _idle(obs: CommanderObs) -> Orders:
    players = obs.alive.shape[1]
    return jax.vmap(lambda _k: no_orders(players))(obs.key)


@pytest.mark.parametrize("stage", LEVEL2, ids=lambda s: s.name)
def test_the_scripted_commander_reaches_the_bar_and_no_orders_do_not(stage: Any) -> None:
    config = Level2Config(stage=stage.stage, attackers=6, defenders=1, rounds=2, time_limit=90.0, drawn_kits=True)
    cell = level2exam.cells(config)["cross/mid/mid"]
    commanders = {"good": scripted_commander(_sim()), "idle": jax.jit(_idle)}
    played = {
        who: level2exam.play_cell(_sim(), config, commander, cell, level2exam.EXAM_SEED)
        for who, commander in commanders.items()
    }
    print(stage.name, played)
    key = stage.rules[0].metric
    assert played["good"][key] > 0.0, played
    good = {"holdout": {"policy": played["good"], "scripted": played["good"]}}
    idle = {"holdout": {"policy": played["idle"], "scripted": played["good"]}}
    assert stage.meets_rules(good, None), played
    assert not stage.meets_rules(idle, None), played
