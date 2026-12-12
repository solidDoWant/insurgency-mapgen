"""Replay files written on the writer thread are the bytes the training thread would write."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import movementstage
from mapgen.sim.trainer import TrainConfig

CONFIG = TrainConfig(
    hidden=8, rollout_episodes=8, exam_episodes=4, episode_seconds=2.0, bc_steps=1, ppo_iterations=2, ppo_epochs=1
)


def _files(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((folder / "replays").iterdir())}


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, Path]:
    run = tmp_path_factory.mktemp("run")
    env = movementstage.MovementEnvironment(CONFIG, run)
    state = env.start(None)
    env.exam(state)
    return env, state, run


def test_background_writes_match_inline_writes_and_wait_for_the_flush(
    played: tuple[Any, Any, Path], tmp_path: Path
) -> None:
    env, state, _ = played
    inline, queued = tmp_path / "inline", tmp_path / "queued"
    inline.mkdir()
    queued.mkdir()
    env.trainer.background_writes = False
    env.record(state, 5, inline)
    env.trainer.background_writes = True
    env.record(state, 5, queued)
    env.trainer.flush_writes()
    env.trainer.background_writes = False
    first = _files(inline)
    assert len(first) == CONFIG.exam_episodes + 1
    assert _files(queued) == first


def test_a_failed_background_write_is_raised_by_the_flush(played: tuple[Any, Any, Path], tmp_path: Path) -> None:
    env, state, _ = played
    env.trainer.background_writes = True
    try:
        env.record(state, 6, tmp_path)
        (tmp_path / "replays").rename(tmp_path / "gone")
        (tmp_path / "replays").write_text("not a folder")
        with pytest.raises(OSError, match="replays"):
            env.trainer.flush_writes()
    finally:
        env.trainer.background_writes = False
        env.trainer.flush_writes()
