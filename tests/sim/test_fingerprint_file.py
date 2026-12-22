"""A checkpoint's fingerprint, written to its file and read back, equals the one the code computes for the same run.

A value that JSON gives back as another type (a tuple comes back as a list) reads as a change of the network's input.
Then every checkpoint of the run is refused: by the next stage, by its exam and by the level above."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import fingerprint
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.level1run import settings_of
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.trainer import TrainConfig, read_config
from tests.sim.test_final_configs import TRAINER


def _level0() -> fingerprint.Fingerprint:
    return fingerprint.level0_fingerprint(read_config(TRAINER / "config.yaml"))


def _level1(index: int) -> fingerprint.Fingerprint:
    # Without the values that a chain gives to single stages.
    shared = {k: v for k, v in read_config(TRAINER / "level1.yaml").level1.items() if k != "stages"}
    run, _ = settings_of(shared)
    stage = dataclasses.replace(run, stage=LEVEL1[index].stage)
    return fingerprint.level1_fingerprint(stage, _level0())


def _level2(index: int, folder: Path) -> fingerprint.Fingerprint:
    maps: dict[str, Any] = {"level2_train_maps": ("a.bsp",), "level2_holdout_maps": ("b.bsp",)}
    config: TrainConfig = read_config(TRAINER / "level2.yaml").model_copy(update=maps)
    return fingerprint.level2_fingerprint(Level2Environment(config, folder, index).env)


def _check(folder: Path, now: fingerprint.Fingerprint) -> None:
    checkpoint = folder / "checkpoint.msgpack"
    fingerprint.write_sidecar(checkpoint, now)
    stored = fingerprint.read_sidecar(checkpoint)
    assert fingerprint.compare(stored, now) == fingerprint.Verdict("ok")
    assert stored == now


@pytest.mark.parametrize("throws", [False, True])
def test_a_level0_fingerprint_survives_its_file(throws: bool, tmp_path: Path) -> None:
    config = read_config(TRAINER / "config.yaml")
    _check(tmp_path, fingerprint.level0_fingerprint(config, throw_head=throws))


@pytest.mark.parametrize("index", range(len(LEVEL1)), ids=[d.stage.name for d in LEVEL1])
def test_a_level1_fingerprint_survives_its_file(index: int, tmp_path: Path) -> None:
    now = _level1(index)
    assert now["layout"]["observation"]["kit_stats"]
    _check(tmp_path, now)


@pytest.mark.parametrize("index", range(len(LEVEL2)), ids=[d.stage.name for d in LEVEL2])
def test_a_level2_fingerprint_survives_its_file(index: int, tmp_path: Path) -> None:
    _check(tmp_path, _level2(index, tmp_path))


def test_the_check_finds_a_tuple() -> None:
    verdict = fingerprint.compare({"layout": {"rows": [1, 2]}}, {"layout": {"rows": (1, 2)}})
    assert verdict == fingerprint.Verdict("retrain", ("rows",))
