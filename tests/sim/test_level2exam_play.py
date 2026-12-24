"""A cell of the level-2 exam plays in one call on the device, and gives what the play second by second gives."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level2exam
from mapgen.sim.level2commanders import SECOND_TICKS
from mapgen.sim.level2deaths import DeathLog
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, scripted_commander
from mapgen.sim.level2pin import LowerLevels
from mapgen.sim.level2stage import scripted_defend_commander, scripted_of
from mapgen.sim.map import SimMap
from tests.sim.exam_cell_by_steps import cell_by_steps
from tests.sim.level0_shared import quick_compiles
from tests.sim.lower_levels import level0_checkpoint, level1_checkpoint
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
SEED = 3
CACHE_STAGE = next(s for s in LEVEL2_STAGES if s.features.objectives == "cache")


@functools.cache
def _sim(*, cache: bool) -> SimMap:
    sim = load_world(BSP)
    first = sim.stages[0]
    assert first.objective is not None
    return replace(sim, stages=(replace(first, objective=replace(first.objective, kind="cache")),)) if cache else sim


def _both(config: Level2Config, sim: SimMap) -> tuple[dict[str, Any], DeathLog]:
    """A cell of the exam in one call, which is the same cell second by second."""
    cell = level2exam.cells(config)["cross/mid/mid"]
    log = DeathLog()
    commander = level2exam.benchmark_commander(config)(sim)
    new = level2exam.play_cell(sim, config, commander, cell, SEED, deaths=log)

    led = config.learned_below
    config = replace(config, opponent_commanded=led)
    env = Level2Env(sim, config, SEED, episode=level2exam._episode(config, *cell, SEED))
    old, by_steps = cell_by_steps(env, commander, scripted_of("defend", env.sim_map, env.tables) if led else None)
    print("CELL", new, old, [len(r.events) for r in log.rounds], [len(r.deaths) for r in log.rounds])
    assert new == old
    assert log.classify() == by_steps.classify()
    for mine, other in zip(log.rounds, by_steps.rounds, strict=True):
        assert mine.deaths == other.deaths
        assert mine.objectives == other.objectives
        assert mine.end == other.end
        last = {(bot, int(np.ceil(at - 1e-6))): (bot, at, delay) for bot, at, delay in sorted(other.events)}
        assert sorted(mine.events) == sorted(last.values())
    return new, log


def test_a_cell_in_one_call_is_the_cell_by_seconds() -> None:
    config = Level2Config(stage=CACHE_STAGE, attackers=4, defenders=4, rounds=3, time_limit=60.5, drawn_kits=True)
    cell, log = _both(config, _sim(cache=True))
    assert cell["cache_seconds"] > 0
    assert any(r.deaths for r in log.rounds)
    assert any(r.events for r in log.rounds)


def test_a_cell_over_learned_levels_in_one_call_is_the_cell_by_seconds(tmp_path: Path) -> None:
    level0 = level0_checkpoint(tmp_path)
    lower = LowerLevels(level1=level1_checkpoint(tmp_path, level0=level0), level0=level0)
    config = Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3, rounds=2, time_limit=8.0, lower=lower)
    with quick_compiles():
        _both(config, _sim(cache=False))


@pytest.mark.parametrize("job", [level2exam._play_cell_job, level2exam._play_defend_job], ids=["attack", "defend"])
def test_cells_in_one_loop_are_the_cells_one_by_one(job: Any) -> None:
    config = Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3, rounds=2, time_limit=30.0)
    sim, names = _sim(cache=False), ("cross/weak/low", "cross/mid/mid", "cross/strong/high")
    builders: dict[str, Any] = dict.fromkeys(("policy", "benchmark", "attackers"), scripted_commander)
    if job is level2exam._play_defend_job:
        builders |= dict.fromkeys(("policy", "benchmark"), scripted_defend_commander)
    cells = {n: level2exam.cells(config)[n] for n in names}
    context = level2exam._exam_context({"a": sim}, config, SEED, builders, cells, deaths=True)
    played = []
    for group in (1, 2):
        with level2exam._Jobs(context, 1, group) as jobs:
            played.append(jobs.play(job, [("policy", n, "a") for n in names], "cells"))
    print("CELLS", played)
    assert played[0] == played[1]


def test_a_sighting_counts_in_the_second_that_its_tick_ends_or_lies_in() -> None:
    # The second after tick `began` is its next `SECOND_TICKS` ticks: `began` itself belongs to the second before.
    began, room = 2 * SECOND_TICKS, 4 * SECOND_TICKS
    sent = [began, began + 1, began + SECOND_TICKS, began + SECOND_TICKS + 1]
    ring = np.full((room, len(sent)), -1, np.int32)
    for bot, tick in enumerate(sent):
        ring[tick % room, bot] = tick
    seen = level2exam._Seen(0, len(sent), None, True)
    looks = seen({}, {"report.0.event_tick": ring}, {}, jnp.int32(began))
    assert np.asarray(looks["sent"]).tolist() == [-1, began + 1, began + SECOND_TICKS, -1]
