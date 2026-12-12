"""Level-1 training episodes against the league: shares, the pool, the record on disk and repeatable bytes."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.elo import BENCHMARK_NAME
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.league import SELF_PLAY, WARM_START_NAME, League, LeagueConfig
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level1exam import Task
from mapgen.sim.level1league import EpisodeResult, run_league_training
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
CONFIG = Level1Config(stage=LEVEL1_1V1.stage, rounds=1, episode_seconds=1.0)

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _factory(env: Level1Env, task: Task) -> Level1Policy:
    return ScriptedLevel1Policy(env, task.area)


@functools.cache
def _cached() -> tuple[list[EpisodeResult], League]:
    return _run(None)


def _run(run_dir: Path | None, seed: int = 3) -> tuple[list[EpisodeResult], League]:
    league = League(LeagueConfig(pool_size=1), seed=seed)
    results = run_league_training(
        league,
        [_sim()],
        CONFIG,
        lambda _i: _factory,
        {WARM_START_NAME: _factory, BENCHMARK_NAME: _factory},
        iterations=4,
        episodes_per_iteration=4,
        checkpoint_every=2,
        seed=seed,
        run_dir=run_dir,
        tables_for=lambda _m: _tables(),
    )
    return results, league


def test_opponents_come_from_the_league_draws() -> None:
    results, league = _cached()
    # The pool is fixed until the first checkpoint joins (episode 8), so a fresh league repeats the draws.
    twin = League(LeagueConfig(pool_size=1), seed=3)
    expected = [twin.opponent(episode) for episode in range(8)]
    assert {r.opponent for r in results} <= {SELF_PLAY, WARM_START_NAME, BENCHMARK_NAME, "ckpt-1", "ckpt-3"}
    assert len(results) == 16
    assert [r.opponent for r in results][:8] == expected
    assert league.checkpoints == ("ckpt-3",)


def test_a_run_writes_the_league_record_with_the_pool_members_only(tmp_path: Path) -> None:
    _run(tmp_path)
    document = json.loads((tmp_path / "exams" / "league.json").read_bytes())
    assert document["schema"] == {"name": "league", "version": 1}
    assert document["pool"] == [BENCHMARK_NAME, WARM_START_NAME, "ckpt-3"]
    assert document["history"]
    for row in document["history"]:
        assert set(row["win_rate"]) <= set(document["pool"])


def test_two_runs_with_the_same_seed_write_the_same_bytes(tmp_path: Path) -> None:
    _run(tmp_path / "a")
    _run(tmp_path / "b")
    assert (tmp_path / "a" / "exams" / "league.json").read_bytes() == (
        tmp_path / "b" / "exams" / "league.json"
    ).read_bytes()


def test_shares_over_a_longer_stretch_follow_the_config() -> None:
    results, _ = _cached()
    counts = {n: sum(r.opponent == n for r in results) for n in {r.opponent for r in results}}
    assert sum(counts.values()) == 16
    assert counts[SELF_PLAY] > 0
    assert len(counts) >= 3
