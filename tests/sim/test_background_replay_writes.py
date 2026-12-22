"""Replay files written on the writer thread are the bytes the training thread would write."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import aimstage, movementstage, positionalstage, shootstage
from mapgen.sim.trainer import MAX_PENDING_WRITES, WRITER_THREAD, TrainConfig, Trainer

CONFIG = TrainConfig(hidden=8, rollout_episodes=8, exam_episodes=4, episode_seconds=2.0, ppo_iterations=2, ppo_epochs=1)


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


def test_the_rollout_of_a_record_runs_on_the_writer_thread_in_a_training_run(tmp_path: Path) -> None:
    trainer = Trainer(tmp_path, CONFIG)
    seen: list[str] = []

    def play() -> Any:
        seen.append(threading.current_thread().name)
        raise RuntimeError("stop here")

    trainer.background_writes = True
    trainer.write_records(tmp_path, 3, play)
    with pytest.raises(RuntimeError, match="stop here"):
        trainer.flush_writes()
    assert len(seen) == 1
    assert seen[0].startswith(WRITER_THREAD)
    trainer.background_writes = False
    with pytest.raises(RuntimeError, match="stop here"):
        trainer.write_records(tmp_path, 3, play)
    assert seen[-1] == threading.current_thread().name


@pytest.mark.parametrize(
    "stage", [aimstage.AimEnvironment, positionalstage.PositionalEnvironment, shootstage.MoveAndShootEnvironment]
)
def test_records_from_the_writer_thread_match_the_inline_records(stage: Any, tmp_path: Path) -> None:
    env = stage(CONFIG)
    state = env.start(None)
    inline, queued = tmp_path / "inline", tmp_path / "queued"
    inline.mkdir()
    queued.mkdir()
    env.record(state, 5, inline)
    env.trainer.background_writes = True
    env.record(state, 5, queued)
    env.trainer.flush_writes()
    first = _files(inline)
    assert len(first) == CONFIG.exam_episodes + 1
    assert _files(queued) == first


def test_the_flush_stops_the_writer_thread(tmp_path: Path) -> None:
    trainer = Trainer(tmp_path, CONFIG)
    trainer.background_writes = True
    trainer.write_records(tmp_path, 3, lambda: (_ for _ in ()).throw(RuntimeError("stop here")))
    with pytest.raises(RuntimeError, match="stop here"):
        trainer.flush_writes()
    assert not [t for t in threading.enumerate() if t.name.startswith(WRITER_THREAD)]


@pytest.mark.parametrize(
    ("stage", "name"),
    [
        (aimstage.AimEnvironment, "level0-2-aim"),
        (shootstage.MoveAndShootEnvironment, "level0-3-move-and-shoot"),
        (positionalstage.PositionalEnvironment, "level0-4-positional-primitives"),
    ],
)
def test_a_replay_carries_the_name_of_the_stage_that_recorded_it(stage: Any, name: str, tmp_path: Path) -> None:
    env = stage(CONFIG)
    env.record(env.start(None), 5, tmp_path)
    replays = [p for p in sorted((tmp_path / "replays").glob("step-*.json")) if ".episode-" not in p.name]
    assert replays
    assert {json.loads(p.read_text())["stage"] for p in replays} == {name}


def test_a_movement_record_returns_before_a_slow_writer_is_done(played: tuple[Any, Any, Path], tmp_path: Path) -> None:
    env, state, _ = played
    release, started = threading.Event(), threading.Event()
    real = env.trainer._write_replay

    def slow(at: Any, rollout: Any) -> None:
        started.set()
        assert release.wait(timeout=30)
        real(at, rollout)

    env.trainer._write_replay = slow
    env.trainer.background_writes = True
    try:
        env.record(state, 7, tmp_path)  # returns although the writer is blocked
        assert started.wait(timeout=30)
        assert not list((tmp_path / "replays").iterdir())
        env.record(state, 8, tmp_path)  # a second one queues behind the first without waiting
        release.set()
        env.trainer.flush_writes()
    finally:
        release.set()
        env.trainer.__dict__.pop("_write_replay", None)
        env.trainer.background_writes = False
        env.trainer.flush_writes()
    names = sorted(p.name for p in (tmp_path / "replays").iterdir())
    assert len([n for n in names if n.startswith("step-00000007")]) == CONFIG.exam_episodes + 1
    assert len([n for n in names if n.startswith("step-00000008")]) == CONFIG.exam_episodes + 1


def test_the_queue_of_record_jobs_is_bounded(tmp_path: Path) -> None:
    trainer = Trainer(tmp_path, CONFIG)
    release = threading.Event()
    started: list[int] = []

    def job(n: int) -> Any:
        def run() -> None:
            started.append(n)
            assert release.wait(timeout=30)

        return run

    trainer.background_writes = True
    try:
        for n in range(MAX_PENDING_WRITES):
            trainer._run_or_queue(job(n))  # the queue takes these without waiting
        third = threading.Thread(target=trainer._run_or_queue, args=(job(MAX_PENDING_WRITES),))
        third.start()
        third.join(timeout=1.0)
        assert third.is_alive()  # waits for the oldest job
        release.set()
        third.join(timeout=30)
        assert not third.is_alive()
    finally:
        release.set()
        trainer.background_writes = False
        trainer.flush_writes()
    assert started == list(range(MAX_PENDING_WRITES + 1))


def test_two_runs_of_the_same_seed_write_the_same_record_bytes(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    for folder in (first, second):
        folder.mkdir()
        env = movementstage.MovementEnvironment(CONFIG, folder)
        state = env.start(None)
        env.exam(state)
        env.trainer.background_writes = True
        env.record(state, 5, folder)
        env.trainer.flush_writes()
    assert len(_files(first)) == CONFIG.exam_episodes + 1
    assert _files(first) == _files(second)


def test_finished_writes_are_dropped_from_the_queue(tmp_path: Path) -> None:
    trainer = Trainer(tmp_path, CONFIG)
    trainer.background_writes = True
    for _ in range(4):
        trainer._run_or_queue(lambda: None)
        trainer._writer.submit(lambda: None).result()  # ty: ignore[missing-union-attribute]
    trainer._put(tmp_path / "a.json", {})
    assert len(trainer._pending) == 1
    trainer.flush_writes()


def test_a_failed_write_survives_the_pruning_and_raises_at_the_flush(tmp_path: Path) -> None:
    trainer = Trainer(tmp_path, CONFIG)
    trainer.background_writes = True

    def fail() -> None:
        raise RuntimeError("stop here")

    trainer._run_or_queue(fail)
    trainer._writer.submit(lambda: None).result()  # ty: ignore[missing-union-attribute]
    trainer._run_or_queue(lambda: None)
    with pytest.raises(RuntimeError, match="stop here"):
        trainer.flush_writes()
