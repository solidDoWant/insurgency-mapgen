"""The level-1 trainer: a short CPU run is repeatable for a seed and writes checkpoints that the exam plays."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1exam import play_cell, scripted_benchmark
from mapgen.sim.level1trainer import (
    Level1TrainConfig,
    Level1TrainError,
    load_params,
    param_bytes,
    policy_factory,
    train,
)
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import ROUND_SERVER

pytestmark = pytest.mark.xdist_group("level1trainer")

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
LEVEL1 = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0, area_rows=6)
CONFIG = Level1TrainConfig(
    seed=5,
    bc_groups=2,
    bc_epochs=30,
    iterations=2,
    episodes_per_iteration=2,
    checkpoint_every=1,
    league=LeagueConfig(pool_size=2),
)


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> explosives.ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _train(level1: Level1Config, config: Level1TrainConfig, run: Path) -> None:
    train([_sim()], level1, config, run, tables_for=lambda _m: _tables())


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    dirs = (tmp_path_factory.mktemp("a"), tmp_path_factory.mktemp("b"))
    for d in dirs:
        _train(LEVEL1, CONFIG, d)
    return dirs


def _lines(run: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]


def test_the_same_seed_writes_the_same_bytes(runs: tuple[Path, Path]) -> None:
    a, b = runs
    names = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    for written in ("checkpoints/warm_start.msgpack", "checkpoints/level1-00002.msgpack", "exams/league.json"):
        assert written in names
    assert "level1_train.json" in names
    for name in names:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_a_different_seed_trains_a_different_policy(runs: tuple[Path, Path], tmp_path: Path) -> None:
    _train(LEVEL1, replace(CONFIG, seed=6), tmp_path)
    final = "checkpoints/level1-00002.msgpack"
    assert (tmp_path / final).read_bytes() != (runs[0] / final).read_bytes()


def test_the_warm_start_loss_falls_and_each_update_is_logged(runs: tuple[Path, Path]) -> None:
    lines = _lines(runs[0])
    bc = [x for x in lines if x["phase"] == "bc"]
    ppo = [x for x in lines if x["phase"] == "ppo"]
    assert len(bc) == CONFIG.bc_epochs
    assert bc[-1]["bc_loss"] < 0.5 * bc[0]["bc_loss"]
    assert len(ppo) == CONFIG.iterations
    assert all(x["examples"] > 0 for x in ppo)


def test_ppo_moves_the_weights_off_the_warm_start(runs: tuple[Path, Path]) -> None:
    warm = load_params(runs[0] / "checkpoints" / "warm_start.msgpack")
    final = load_params(runs[0] / "checkpoints" / "level1-00002.msgpack")
    moved = [not np.array_equal(x, y) for x, y in zip(jax.tree.leaves(warm), jax.tree.leaves(final), strict=True)]
    assert any(moved)


def test_the_exam_plays_a_written_checkpoint(runs: tuple[Path, Path]) -> None:
    params = load_params(runs[0] / "checkpoints" / "level1-00002.msgpack")
    cell = play_cell(
        [_sim()],
        LEVEL1,
        policy_factory(params),
        scripted_benchmark,
        skill="mid",
        settings=ROUND_SERVER,
        games=2,
        seed=1,
        tables_for=lambda _m: _tables(),
    )
    assert cell["games"] == 2.0
    assert 0.0 <= cell["win_rate"] <= 1.0


def test_the_pool_memory_is_the_parameter_bytes_of_each_member(runs: tuple[Path, Path]) -> None:
    summary = json.loads((runs[0] / "level1_train.json").read_text())
    params = load_params(runs[0] / "checkpoints" / "warm_start.msgpack")
    assert summary["param_bytes"] == param_bytes(params) > 0


@pytest.mark.parametrize(
    "level1", [replace(LEVEL1, area_rows=0), replace(LEVEL1, urgency=True)], ids=["no-area-set", "urgency"]
)
def test_a_configuration_the_trainer_cannot_run_is_refused(level1: Level1Config, tmp_path: Path) -> None:
    with pytest.raises(Level1TrainError):
        _train(level1, CONFIG, tmp_path)
