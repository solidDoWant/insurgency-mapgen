"""The bar of each level-2 stage: the scripted commander reaches it and a commander that gives no order does not.

One cell of the level-2 exam on the small test map, six attack one defender. The scripted commander is the exam's
benchmark."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import pytest

from mapgen.sim import level2exam
from mapgen.sim.level2env import CommanderObs, Level2Config, Orders, no_orders
from mapgen.sim.level2stage import LEVEL2
from mapgen.sim.map import SimMap
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


@functools.cache
def _sim(objectives: str) -> SimMap:
    """The test map; for the cache stage with a cache in place of its first capture zone."""
    sim = load_world(BSP)
    if objectives != "cache":
        return sim
    first = sim.stages[0]
    assert first.objective is not None
    return replace(sim, stages=(replace(first, objective=replace(first.objective, kind="cache")),))


def _idle(obs: CommanderObs) -> Orders:
    players = obs.alive.shape[1]
    return jax.vmap(lambda _k: no_orders(players))(obs.key)


# The first stage has no objective and is judged on the lives ratio. On this map a commander with no order gets the
# same ratio as the scripted one, so its bar is not tested here: an open finding.
OBJECTIVE_STAGES = tuple(s for s in LEVEL2 if s.stage.features.objectives != "none")


@pytest.mark.parametrize("stage", OBJECTIVE_STAGES, ids=lambda s: s.name)
def test_the_scripted_commander_reaches_the_bar_and_no_orders_do_not(stage: Any) -> None:
    config = Level2Config(stage=stage.stage, attackers=6, defenders=1, rounds=2, time_limit=90.0, drawn_kits=True)
    sim = _sim(stage.stage.features.objectives)
    cell = level2exam.cells(config)["cross/mid/mid"]
    commanders = {"good": level2exam.benchmark_commander(config)(sim), "idle": jax.jit(_idle)}
    played = {
        who: level2exam.play_cell(sim, config, commander, cell, level2exam.EXAM_SEED)
        for who, commander in commanders.items()
    }
    print(stage.name, played)
    key = stage.rules[0].metric
    assert played["good"][key] > 0.0, played
    good = {"holdout": {"policy": played["good"], "scripted": played["good"]}}
    idle = {"holdout": {"policy": played["idle"], "scripted": played["good"]}}
    assert stage.meets_rules(good, None), played
    assert not stage.meets_rules(idle, None), played


class _Built(Exception):
    pass


def test_the_exam_takes_the_benchmark_commander_with_map_tables_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = next(s for s in LEVEL2 if s.stage.features.objectives == "cache")
    config = Level2Config(stage=stage.stage, drawn_kits=True)
    build = level2exam.benchmark_commander(config)
    assert build is not level2exam.scripted_commander

    def asked(got: Level2Config) -> Any:
        assert got.stage == stage.stage
        raise _Built

    monkeypatch.setattr(level2exam, "benchmark_commander", asked)
    with pytest.raises(_Built):
        level2exam.run(_idle, maps={"fixture_checkpoint": _sim("cache")}, inference_p99_ms=0.5, config=config)
