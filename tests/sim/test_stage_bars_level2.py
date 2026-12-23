"""The bar of each level-2 stage: a commander that gives no order does not reach it, in attack or defence, and neither
does one that only does as well as the scripted commander.

One cell of the level-2 exams on the small test map. The scripted commander is the exams' benchmark."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import pytest

from mapgen.sim import level2exam, level2stage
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


def _idle_defenders(_sim: SimMap) -> Any:
    return jax.jit(_idle)


# The first stage has no objective, and there the scripted commander gives no order either: an open finding.
OBJECTIVE_STAGES = tuple(s for s in LEVEL2 if s.stage.features.objectives != "none")


@pytest.mark.parametrize("stage", LEVEL2, ids=lambda s: s.name)
def test_a_commander_without_orders_fails_the_exam_and_so_does_a_tie(stage: Any) -> None:
    """The learning rule of the exam in its cell at the mid tier and mid skill. The scripted commander passes it against
    the one without orders, so the measure of the stage does see what orders do."""
    config = Level2Config(stage=stage.stage, attackers=6, defenders=1, rounds=4, time_limit=90.0, drawn_kits=True)
    sim = _sim(stage.stage.features.objectives)
    cell = level2exam.cells(config)[level2exam.MID_CELL]
    commanders = {"scripted": level2exam.benchmark_commander(config)(sim), "idle": jax.jit(_idle)}
    played = {}
    for who, commander in commanders.items():
        got = level2exam.play_cell(sim, config, commander, cell, level2exam.EXAM_SEED)
        played[who] = level2exam._over_maps({"map": [got]}, rounds=True)
    print(stage.name, played)
    assert not level2exam.beats(played["idle"], played["scripted"]), played
    assert not level2exam.beats(played["scripted"], played["scripted"])
    if stage in OBJECTIVE_STAGES:
        assert level2exam.beats(played["scripted"], played["idle"]), played


@pytest.mark.parametrize("stage", OBJECTIVE_STAGES, ids=lambda s: s.name)
def test_defenders_without_orders_fail_the_defend_exam(stage: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the cell of the rule.
    monkeypatch.setattr(level2exam, "TIERS", ("mid",))
    monkeypatch.setattr(level2exam, "CROSS_SKILLS", ("mid",))
    monkeypatch.setattr(level2exam, "EXAM_BUDGETS", level2exam.EXAM_BUDGETS[-1:])
    config = Level2Config(stage=stage.stage, attackers=4, defenders=6, drawn_kits=True)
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


def test_a_stage_passes_only_with_every_rule_of_its_exams() -> None:
    for stage in LEVEL2:
        leads = {m.key: 0.1 for m in stage.metrics if "lead" in m.key}
        exam = {"holdout": {"policy": {**leads, level2exam.RULES_HELD: 1.0}, "scripted": {}}}
        assert stage.meets_rules(exam, None)
        exam["holdout"]["policy"][level2exam.RULES_HELD] = 6 / 7
        assert not stage.meets_rules(exam, None)
        for name in leads:
            assert not stage.meets_rules(
                {"holdout": {"policy": {**leads, name: -0.01, level2exam.RULES_HELD: 1.0}, "scripted": {}}}, None
            )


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
