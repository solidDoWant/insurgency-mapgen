"""`play_cell` over worker processes gives the bytes of the serial loop."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, level1exam
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1exam import PlayPool, PolicyFactory, scripted_benchmark
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
CONFIG = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0)

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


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


def test_two_workers_play_the_same_games_as_one_process() -> None:
    serial = _play(1)
    assert serial["games"] == 16.0
    assert _play(2) == serial
