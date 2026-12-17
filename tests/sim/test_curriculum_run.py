"""The config, fixtures and helpers that the level-0 curriculum run tests share, and the signal handling of
`mapgen sim train`. The tests that play whole runs are in `test_curriculum_full_runs.py`, which only `master` runs."""

from __future__ import annotations

import gc
import os
import signal
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import jax
import pytest

from mapgen.sim import curriculum_run
from mapgen.sim.curriculum_run import train_curriculum
from mapgen.sim.curriculum_trainer import CurriculumRun, CurriculumTrainer
from mapgen.sim.grenadestage import GrenadeEnvironment
from mapgen.sim.trainer import TrainConfig
from tests.conftest import trim_heap
from tests.sim.test_grenadeexam import FLOOR, WALL, _config

CONFIG = """\
curriculum: level0
fixed_weapon: true
continue_after_cap: true
hidden: 16
ppo_iterations: 6
aim_iterations: 4
shoot_iterations: 4
positional_iterations: 4
grenade_iterations: 4
rollout_episodes: 2
exam_episodes: 4
episode_seconds: 1.0
checkpoint_every: 3
log_every: 2
"""


@pytest.fixture(autouse=True)
def _grenade_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The grenade stage throws on regions that have a collision mesh, and the smoke config has no corpus: give it
    the one-wall test region, as the grenade stage tests do."""

    def make(config: TrainConfig) -> GrenadeEnvironment:
        env = GrenadeEnvironment(config)
        env.train_config = replace(_config(FLOOR, WALL), batch=config.rollout_episodes)
        return env

    monkeypatch.setattr(curriculum_run, "GrenadeEnvironment", make)


@pytest.fixture(autouse=True)
def _release_compiled_programs() -> Iterator[None]:
    """Each run compiles every stage's programs; dropping them after a test keeps the worker's memory from
    growing with each run (the peak of this file alone fell by about a sixth)."""
    yield
    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()
    trim_heap()


def _folder(path: Path) -> Path:
    path.mkdir()
    (path / "source.yaml").write_text(CONFIG, encoding="utf-8")
    return path


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_an_interrupt_or_terminate_signal_asks_the_run_to_stop_even_when_the_process_inherited_it_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals
) -> None:
    seen: list[bool] = []

    def run(self: CurriculumTrainer) -> CurriculumRun:
        os.kill(os.getpid(), signum)
        seen.append(self.stop.is_set())
        return CurriculumRun(0, (), "stopped at a checkpoint; run again to resume")

    monkeypatch.setattr(curriculum_run, "environments", lambda *_: {})
    monkeypatch.setattr(CurriculumTrainer, "run", run)
    before = signal.signal(signum, signal.SIG_IGN)  # what a background job of a non-interactive shell inherits
    try:
        train_curriculum(_folder(tmp_path / "run"), config=tmp_path / "run" / "source.yaml")
        assert signal.getsignal(signum) is signal.SIG_IGN, "the inherited disposition is put back"
    finally:
        signal.signal(signum, before)
    assert seen == [True]
