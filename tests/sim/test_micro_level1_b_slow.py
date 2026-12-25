"""Consolidated micro-tests: level1 b slow."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, level1exam, level1run
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1exam import PlayPool, PolicyFactory, scripted_benchmark
from mapgen.sim.map import SimMap
from tests.sim.support import load_world
from tests.sim.test_level1env import _config
from tests.sim.test_level1pinnedlevel0 import _mesh, _pinned, _regions

# --- test_level1_play_pool ---

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"

CONFIG = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0)


@functools.cache
def _sim() -> SimMap:
    return load_world(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _benchmark() -> PolicyFactory:
    return scripted_benchmark


def _play(workers: int) -> dict[str, float]:
    return level1exam.play_cell(
        [_sim()],
        CONFIG,
        scripted_benchmark,
        scripted_benchmark,
        skill="mid",
        settings=CONFIG.settings,
        games=16,
        seed=3,
        tables_for=lambda _m: _tables(),
        pool=PlayPool(workers, _benchmark, scripted_benchmark),
    )


@pytest.mark.usefixtures("free_compiled_loops_each_test")
def test_two_workers_play_the_same_games_as_one_process() -> None:
    serial = _play(1)
    assert serial["games"] == 16.0
    assert _play(2) == serial


# --- test_level1pinned_pool ---


def _benchmark_factory() -> Any:
    return level1exam.scripted_benchmark


@pytest.mark.usefixtures("free_compiled_loops_each_test")
def test_two_workers_play_a_check_over_the_pinned_level0_as_one_process_does(tmp_path: Path) -> None:
    regions = _regions()
    live = level1run.live_level0(_pinned(tmp_path, 1.0), regions)
    assert live is not None
    level1 = _config(0, opponents="goals", area_rows=6)
    tables = {id(sim): explosives.build_tables(sim, _mesh(source)) for _, sim, source in regions}

    def check(workers: int) -> dict[str, float]:
        return level1exam.play_cell(
            [sim for _, sim, _ in regions],
            level1,
            level1exam.scripted_benchmark,
            level1exam.scripted_benchmark,
            skill="mid",
            settings=level1.settings,
            games=4 * level1.rounds,
            seed=7,
            tables_for=lambda sim: tables[id(sim)],
            level0=live,
            pool=level1exam.PlayPool(workers, _benchmark_factory, level1exam.scripted_benchmark),
        )

    assert check(2) == check(1)
