"""`mapgen sim train` with `curriculum: level1`: the same files as calling the trainer directly, resume, and memory."""

from __future__ import annotations

import functools
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.cli import main
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, level1run, level1trainer
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1trainer import RESUME_FILE, Level1TrainConfig, train
from mapgen.sim.map import SimMap
from mapgen.sim.regions import RegionSource
from mapgen.sim.screen import load_sim_map
from mapgen.sim.trainer import TrainerError, read_config

pytestmark = pytest.mark.xdist_group("level1trainer")

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
LEVEL1 = {"rounds": 2, "episode_seconds": 1.0, "area_rows": 6}
TRAINER = {
    "seed": 5,
    "bc_groups": 2,
    "bc_epochs": 5,
    "iterations": 2,
    "episodes_per_iteration": 2,
    "checkpoint_every": 1,
    "league": {"pool_size": 2},
}
MESH = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _source() -> RegionSource:
    return RegionSource(_sim(), MESH)


@pytest.fixture(autouse=True)
def _sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(level1run, "shared_sources", lambda *_a, **_k: {"fixture_checkpoint": _source()})


def _config(folder: Path, **extra: Any) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    document = {"curriculum": "level1", "region_files": str(folder), "level1": {**LEVEL1, **TRAINER}, **extra}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _files(run: Path) -> dict[str, bytes]:
    skip = {"heartbeat.json", "starts.jsonl", "train.pid", "phase.json", "peak_memory.json", "timing.jsonl"}
    return {
        p.relative_to(run).as_posix(): p.read_bytes()
        for p in sorted(run.rglob("*"))
        if p.is_file() and p.name not in skip and p.name != "config.yaml"
    }


def _direct(run: Path) -> None:
    tables = explosives.build_tables(_sim(), MESH)
    level1 = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0, area_rows=6)
    config = Level1TrainConfig(
        seed=5,
        bc_groups=2,
        bc_epochs=5,
        iterations=2,
        episodes_per_iteration=2,
        checkpoint_every=1,
        league=LeagueConfig(pool_size=2),
    )
    train([_sim()], level1, config, run, tables_for=lambda _m: tables)


def test_the_command_writes_the_files_of_a_direct_run(tmp_path: Path) -> None:
    config = _config(tmp_path / "cli")
    assert main(["sim", "train", "--config", str(config)]) == 0
    _direct(tmp_path / "direct")
    cli, direct = _files(tmp_path / "cli"), _files(tmp_path / "direct")
    assert sorted(cli) == sorted(direct)
    assert "checkpoints/level1-00002.msgpack" in cli
    for name in cli:
        assert cli[name] == direct[name], name
    assert (tmp_path / "cli" / "train.pid").is_file()
    assert (tmp_path / "cli" / "heartbeat.json").is_file()


def test_the_command_resumes_a_stopped_run_to_the_bytes_of_an_unbroken_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unbroken = tmp_path / "unbroken"
    assert main(["sim", "train", "--config", str(_config(unbroken))]) == 0
    broken = tmp_path / "broken"
    config = _config(broken)
    stop = threading.Event()
    real = level1trainer._update
    warm_epochs: list[int] = []

    def update(net: Any, loss: Any, *args: Any) -> Any:
        if loss is level1trainer._ppo_loss:
            stop.set()  # the stop arrives during the first update
        else:
            warm_epochs.append(1)
        return real(net, loss, *args)

    monkeypatch.setattr(level1trainer, "_update", update)
    first = level1run.train_level1(broken, config=config, stop=stop)
    assert first.stopped
    assert (broken / RESUME_FILE).is_file()
    warm_epochs.clear()
    assert main(["sim", "train", "--config", str(config)]) == 0
    assert warm_epochs == []  # the warm start is not played again
    resumed, whole = _files(broken), _files(unbroken)
    assert sorted(resumed) == sorted(whole)
    for name in whole:
        assert resumed[name] == whole[name], name


def _fake_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    peak = {"value": 100}
    real = level1trainer._update

    def update(net: Any, loss: Any, *args: Any) -> Any:
        if loss is level1trainer._ppo_loss:
            peak["value"] = 5000  # the peak rises only in the PPO update
        return real(net, loss, *args)

    monkeypatch.setattr(level1trainer, "_update", update)
    monkeypatch.setattr(level1run, "device_memory_stats", lambda: {"peak_bytes_in_use": peak["value"]})


def test_the_run_writes_the_peak_memory_read_after_the_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_peak(monkeypatch)
    config = _config(tmp_path, memory_every=1)
    assert main(["sim", "train", "--config", str(config)]) == 0
    peak = json.loads((tmp_path / "peak_memory.json").read_text())
    assert peak["schema"] == "level1_peak_memory"
    assert peak["iteration"] == 1
    assert peak["device"] == {"peak_bytes_in_use": 5000}
    lines = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text().splitlines()]
    memory = [x for x in lines if x.get("phase") == "memory"]
    assert [x["step"] for x in memory] == [0, 1]
    assert all(x["peak_bytes_in_use"] == 5000 for x in memory)


def test_an_unknown_level1_key_is_refused(tmp_path: Path) -> None:
    path = _config(tmp_path)
    document = json.loads(path.read_text())
    document["level1"]["bc_epoch"] = 3
    path.write_text(json.dumps(document))
    with pytest.raises(TrainerError, match="bc_epoch"):
        level1run.settings_of(document["level1"])
    assert main(["sim", "train", "--config", str(path)]) == 2


def test_level1_settings_need_the_level1_curriculum(tmp_path: Path) -> None:
    path = _config(tmp_path, curriculum="level0")
    with pytest.raises(TrainerError, match="curriculum: level1"):
        read_config(path)
