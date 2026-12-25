"""The resumable sweep driver on a tiny fake stage (CPU, seconds, no wall-clock assertions)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import curriculum_trainer
from mapgen.sim.curriculum import ExamRule, StageDeclaration, StageMetric
from mapgen.sim.features import CurriculumStage
from mapgen.sim.nvml import GpuReading
from mapgen.sim.sweep import SweepError
from mapgen.sim.sweep_driver import (
    PAUSE_NAME,
    STATUS_NAME,
    SweepConfig,
    SweepDriver,
    choose_parallel,
    gpu_state,
    in_window,
    pause,
)
from mapgen.sim.trainer import strip_human_limits

pytestmark = pytest.mark.slow_bench

STAGE = "tiny"
BASE = {"checkpoint_every": 2, "log_every": 1}
NO_GPU = {"state": "unknown", "memory_used_mb": None, "memory_total_mb": None, "utilisation": None}


def skip_heap_trims(monkeypatch: pytest.MonkeyPatch) -> None:
    """The trials run the real curriculum trainer, which collects garbage and trims the heap several times
    per seed. In a test process that holds JAX those calls took most of each sweep's time, and a tiny stage
    has nothing to free."""
    monkeypatch.setattr(curriculum_trainer, "trim_heap", lambda: None)
    monkeypatch.setattr(curriculum_trainer, "release_compiled_memory", lambda: None)


@pytest.fixture(autouse=True)
def _no_heap_trims(monkeypatch: pytest.MonkeyPatch) -> None:
    skip_heap_trims(monkeypatch)


@dataclass
class Tiny:
    """A stage whose score depends on the seed, the learning rate and the steps; `hook` runs at each step."""

    seed: int
    rate: float
    hook: Any = None

    def start(self, checkpoint: bytes | None) -> Any:
        if checkpoint is None:
            return {"hash": f"seed-{self.seed}", "steps": 0}
        return json.loads(checkpoint)

    def step(self, state: Any, step: int) -> Any:
        if self.hook is not None:
            self.hook(step)
        digest = hashlib.sha256(f"{state['hash']}:{step}".encode()).hexdigest()
        return {"hash": digest, "steps": state["steps"] + 1}

    def save(self, state: Any) -> bytes:
        return json.dumps(state, sort_keys=True).encode()

    def exam(self, state: Any) -> dict[str, Any]:
        noise = int(state["hash"][:4], 16) / 65535 * 0.1
        split = {
            "policy": {"score": min(1.0, state["steps"] * self.rate * 5 + noise)},
            "scripted": {"score": 0.5},
            "spread": {"score": 0.0},
        }
        return {"training": split, "holdout": split}


def _declaration() -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(STAGE),
        0,
        (StageMetric("score", "Score", "higher"),),
        (ExamRule("score", "value", 0.5),),
        ("position",),
        plateau_window=3,
        step_cap=8,
    )


def _driver(folder: Path, hook: Any = None, **extra: Any) -> SweepDriver:
    config = SweepConfig(stage=STAGE, base=BASE, trials=6, startup_trials=3, **extra)
    return SweepDriver(
        folder,
        config,
        make_environments=lambda settings, _d: {STAGE: Tiny(settings.seed, settings.learning_rate, hook)},
        declaration=_declaration(),
        gpu=lambda: dict(NO_GPU),
        poll_seconds=0.01,
    )


def _table(folder: Path) -> list[tuple[int, str, Any, Any]]:
    status = json.loads((folder / STATUS_NAME).read_text())
    return [(t["number"], t["status"], t["settings"], t["score"]) for t in status["trials"]]


def test_a_sweep_runs_every_trial_once_and_writes_the_status(tmp_path: Path) -> None:
    assert _driver(tmp_path / "s").run() is True
    status = json.loads((tmp_path / "s" / STATUS_NAME).read_text())
    assert status["schema_version"] == 1
    assert status["stage"] == STAGE
    assert [t["number"] for t in status["trials"]] == list(range(6))
    assert {t["status"] for t in status["trials"]} <= {"done", "pruned"}
    assert status["gpu"]["state"] == "unknown"
    assert status["best"] is not None
    first = status["trials"][0]
    assert first["run"] == "trials/trial-0000"
    assert first["seeds"] == [1, 2, 3]
    assert (tmp_path / "s" / first["run"] / "seed-1" / "exams.json").exists()


def test_the_same_seed_gives_the_same_study(tmp_path: Path) -> None:
    _driver(tmp_path / "a").run()
    _driver(tmp_path / "b").run()
    assert _table(tmp_path / "a") == _table(tmp_path / "b")
    _driver(tmp_path / "c", sampler_seed=9).run()
    assert [t[2] for t in _table(tmp_path / "c")] != [t[2] for t in _table(tmp_path / "a")]


def test_a_sweep_stopped_mid_trial_resumes_to_the_result_of_an_unstopped_sweep(tmp_path: Path) -> None:
    _driver(tmp_path / "whole").run()
    stopper: list[SweepDriver] = []
    calls = {"n": 0}

    def hook(step: int) -> None:
        calls["n"] += 1
        if calls["n"] == 9:  # inside the second trial
            stopper[0].stop.set()

    first = _driver(tmp_path / "split", hook)
    stopper.append(first)
    assert first.run() is False
    midway = json.loads((tmp_path / "split" / STATUS_NAME).read_text())
    assert [t["status"] for t in midway["trials"]].count("running") >= 1
    assert len(midway["trials"]) < 6
    assert _driver(tmp_path / "split").run() is True
    assert _table(tmp_path / "split") == _table(tmp_path / "whole")
    numbers = [t[0] for t in _table(tmp_path / "split")]
    assert numbers == sorted(set(numbers)) == list(range(6))
    folders = sorted(p.name for p in (tmp_path / "split" / "trials").iterdir())
    assert folders == [f"trial-{n:04d}" for n in range(6)]


def test_a_pause_stops_trials_at_a_checkpoint_and_starts_none(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    calls = {"n": 0}

    def hook(step: int) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            pause(folder)

    driver = _driver(folder, hook)
    assert driver.run() is False
    assert driver.stopped_because == "pause file"
    table = _table(folder)
    assert [row[1] for row in table] == ["running"]
    steps = calls["n"]
    # Nothing started afterwards, and a paused sweep that runs again stays paused.
    again = _driver(folder)
    assert again.run() is False
    assert len(_table(folder)) == 1
    assert (folder / PAUSE_NAME).exists()
    assert steps >= 3
    (folder / PAUSE_NAME).unlink()
    assert _driver(folder).run() is True
    assert len(_table(folder)) == 6


def test_a_start_with_other_settings_is_refused(tmp_path: Path) -> None:
    _driver(tmp_path / "s").run()
    with pytest.raises(SweepError, match="differs"):
        _driver(tmp_path / "s", seeds=(4, 5, 6))


def test_trials_run_at_once_and_still_finish(tmp_path: Path) -> None:
    assert _driver(tmp_path / "s", parallel=2).run() is True
    assert len(_table(tmp_path / "s")) == 6
    assert all(row[1] in ("done", "pruned") for row in _table(tmp_path / "s"))


def test_status_writes_from_many_threads_at_once_all_succeed(tmp_path: Path) -> None:
    driver = _driver(tmp_path / "s", parallel=2)
    assert driver.run() is True
    threads_count, rounds = 8, 40
    barrier = threading.Barrier(threads_count)
    errors: list[BaseException] = []

    def hammer() -> None:
        for _ in range(rounds):
            barrier.wait()
            try:
                driver.write_status()
            except BaseException as error:
                errors.append(error)

    threads = [threading.Thread(target=hammer) for _ in range(threads_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert json.loads((tmp_path / "s" / STATUS_NAME).read_text())["schema_version"] == 1
    assert sorted(p.name for p in (tmp_path / "s").glob(".*.tmp")) == []


def test_the_largest_parallel_count_under_the_slowdown_limit_is_chosen() -> None:
    assert choose_parallel({1: 10.0, 2: 12.0, 3: 14.9, 4: 15.0}) == 3
    assert choose_parallel({1: 10.0, 2: 15.1}) == 1
    assert choose_parallel({2: 10.0}) == 1


def test_the_time_window_may_span_midnight() -> None:
    window = ("18:00", "23:00")
    assert in_window(window, datetime(2026, 1, 1, 18, 0))
    assert not in_window(window, datetime(2026, 1, 1, 23, 0))
    assert not in_window(window, datetime(2026, 1, 1, 17, 59))
    overnight = ("22:00", "06:00")
    assert in_window(overnight, datetime(2026, 1, 1, 3, 0))
    assert not in_window(overnight, datetime(2026, 1, 1, 12, 0))
    assert not in_window(None, datetime(2026, 1, 1, 12, 0))


def test_a_trial_whose_seed_raises_fails_with_no_score(tmp_path: Path) -> None:
    def make(settings: Any, folder: Path) -> Any:
        broken = folder.parent.name == "trial-0001" and settings.seed == 2

        def hook(step: int) -> None:
            if broken and step > 2:  # after the first exam, so the trial has a reported value
                raise RuntimeError("no device")

        return {STAGE: Tiny(settings.seed, settings.learning_rate, hook)}

    space = tmp_path / "space.yaml"
    space.write_text(
        "schema: 1\nsettings:\n  ppo_epochs: {target: config, kind: int, low: 1, high: 10, stages: all}\n".replace(
            "\\n", "\n"
        ),
        encoding="utf-8",
    )
    config = SweepConfig(stage=STAGE, base=BASE, trials=6, startup_trials=3, space=str(space))
    driver = SweepDriver(
        tmp_path / "s",
        config,
        make_environments=make,
        declaration=_declaration(),
        gpu=lambda: dict(NO_GPU),
        poll_seconds=0.01,
    )
    driver.run()
    status = json.loads((tmp_path / "s" / STATUS_NAME).read_text())
    failed = status["trials"][1]
    assert failed["status"] == "failed"
    assert failed["score"] is None
    assert failed["seed_scores"][1] is None
    assert driver.study.get_trials()[1].state.name == "FAIL"
    assert driver.study.get_trials()[1].value is None
    assert status["best"] != 1
    assert (tmp_path / "s" / "trials" / "trial-0001").exists()


def test_a_smoke_sweep_leaves_the_size_settings_to_the_base_config(tmp_path: Path) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(
        "schema: 1\\nsettings:\\n"
        "  ppo_epochs: {target: config, kind: int, low: 1, high: 10, stages: all}\\n"
        "  rollout_episodes: {target: config, kind: choice, values: [2048, 4096], stages: all}\\n".replace("\\n", "\n"),
        encoding="utf-8",
    )
    base = {**BASE, "rollout_episodes": 11}

    def study(folder: Path, smoke: bool) -> SweepDriver:
        config = SweepConfig(stage=STAGE, base=base, trials=3, startup_trials=3, space=str(space), smoke=smoke)
        return SweepDriver(
            folder,
            config,
            make_environments=lambda s, _d: {STAGE: Tiny(s.seed, s.learning_rate)},
            declaration=_declaration(),
            gpu=lambda: dict(NO_GPU),
            poll_seconds=0.01,
        )

    smoke = study(tmp_path / "smoke", True)
    smoke.run()
    for t in json.loads((tmp_path / "smoke" / STATUS_NAME).read_text())["trials"]:
        assert sorted(t["settings"]) == ["ppo_epochs"]
    cfg = json.loads(
        strip_human_limits((tmp_path / "smoke" / "trials" / "trial-0000" / "seed-1" / "config.yaml").read_text())
    )
    assert cfg["rollout_episodes"] == 11

    normal = study(tmp_path / "normal", False)
    normal.run()
    first = json.loads((tmp_path / "normal" / STATUS_NAME).read_text())["trials"][0]["settings"]
    assert sorted(first) == ["ppo_epochs", "rollout_episodes"]
    again = study(tmp_path / "again", False)
    again.run()
    assert _table(tmp_path / "normal") == _table(tmp_path / "again")


def test_gpu_state_comes_from_nvml_then_jax_and_starts_no_process(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_process(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a subprocess was started")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    state = gpu_state(jax_memory=lambda: None, read=lambda _i: GpuReading(1024, 8192, 37))
    assert state == {"state": "ok", "memory_used_mb": 1024, "memory_total_mb": 8192, "utilisation": 37}
    missing = gpu_state(jax_memory=lambda: None, read=lambda _i: None)
    assert missing["state"] == "unknown"
    fallback = gpu_state(jax_memory=lambda: (5, 100), read=lambda _i: None)
    assert (fallback["memory_used_mb"], fallback["memory_total_mb"], fallback["utilisation"]) == (5, 100, None)


SPACE = (
    "schema: 1\nsettings:\n"
    "  ppo_epochs: {target: config, kind: int, low: 1, high: 10, stages: all}\n"
    "  clip_epsilon: {target: config, kind: float, low: 0.05, high: 0.4, stages: all}\n"
    "  hidden: {target: config, kind: choice, values: [32, 64], stages: all}\n"
    "  only_other: {target: config, kind: int, low: 0, high: 10, stages: [other]}\n"
)


def _chosen(folder: Path, space: Path, names: tuple[str, ...] | None, **extra: Any) -> SweepDriver:
    config = SweepConfig(stage=STAGE, base=BASE, trials=3, startup_trials=3, space=str(space), settings=names, **extra)
    return SweepDriver(
        folder,
        config,
        make_environments=lambda s, _d: {STAGE: Tiny(s.seed, s.learning_rate)},
        declaration=_declaration(),
        gpu=lambda: dict(NO_GPU),
        poll_seconds=0.01,
    )


def test_a_sweep_tunes_only_the_named_settings_and_keeps_the_list_on_resume(tmp_path: Path) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(SPACE, encoding="utf-8")
    _chosen(tmp_path / "s", space, ("ppo_epochs", "clip_epsilon")).run()
    for t in json.loads((tmp_path / "s" / STATUS_NAME).read_text())["trials"]:
        assert sorted(t["settings"]) == ["clip_epsilon", "ppo_epochs"]
    saved = SweepConfig.from_json((tmp_path / "s" / "sweep.json").read_text())
    assert saved.settings == ("ppo_epochs", "clip_epsilon")
    with pytest.raises(SweepError, match="differs"):
        _chosen(tmp_path / "s", space, ("ppo_epochs",))


@pytest.mark.parametrize("name", ["nonsense", "only_other"])
def test_an_unknown_setting_or_one_for_another_stage_is_refused(tmp_path: Path, name: str) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(SPACE, encoding="utf-8")
    with pytest.raises(SweepError, match=name):
        _chosen(tmp_path / "s", space, (name,))


def _network_checkpoint(path: Path, hidden: int, depth: int = 2, layer_norm: bool = False) -> None:
    import numpy as np  # noqa: PLC0415
    from flax import serialization  # noqa: PLC0415

    layer = {"kernel": np.zeros((5, hidden), np.float32), "bias": np.zeros(hidden)}
    layers: dict[str, Any] = {f"Dense_{i}": layer for i in range(2 * depth + 3)}
    if layer_norm:
        layers.update({f"LayerNorm_{i}": {"scale": np.ones(hidden)} for i in range(2 * depth)})
    params = {"params": layers}
    path.write_bytes(serialization.msgpack_serialize({"params": params, "step": 3}))


def test_a_network_size_that_differs_from_the_start_checkpoint_is_refused(tmp_path: Path) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(SPACE, encoding="utf-8")
    checkpoint = tmp_path / "start.msgpack"
    _network_checkpoint(checkpoint, 64)
    with pytest.raises(SweepError, match=r"hidden=64.*\[32\]"):
        _chosen(tmp_path / "a", space, ("hidden",), checkpoint=str(checkpoint))
    with pytest.raises(SweepError, match=r"hidden=64.*\[128\]"):
        SweepDriver(
            tmp_path / "b",
            SweepConfig(
                stage=STAGE,
                base={**BASE, "hidden": 128},
                space=str(space),
                settings=("ppo_epochs",),
                checkpoint=str(checkpoint),
            ),
            declaration=_declaration(),
        )
    _chosen(tmp_path / "c", space, ("ppo_epochs",), checkpoint=str(checkpoint))  # base hidden 64 matches


class _Recording(Tiny):
    """Tiny, but it takes a network checkpoint and notes the network size it started from."""

    def __init__(self, seed: int, rate: float, hidden: int, log: list[tuple[int, int | None]]) -> None:
        super().__init__(seed, rate)
        self.hidden = hidden
        self.log = log

    def start(self, checkpoint: bytes | None) -> Any:
        from mapgen.sim.sweep import checkpoint_hidden  # noqa: PLC0415

        if checkpoint is not None:
            self.log.append((self.hidden, checkpoint_hidden(checkpoint)))
        return {"hash": f"seed-{self.seed}", "steps": 0}


def _per_size(folder: Path, space: Path, paths: tuple[str, ...], log: list[tuple[int, int | None]]) -> SweepDriver:
    config = SweepConfig(
        stage=STAGE,
        base=BASE,
        trials=6,
        startup_trials=6,
        space=str(space),
        settings=("hidden",),
        checkpoints=paths,
        seeds=(1, 2),
    )
    return SweepDriver(
        folder,
        config,
        make_environments=lambda s, _d: {STAGE: _Recording(s.seed, s.learning_rate, s.hidden, log)},
        declaration=_declaration(),
        gpu=lambda: dict(NO_GPU),
        poll_seconds=0.01,
    )


def test_each_trial_starts_from_the_checkpoint_of_its_own_network_size(tmp_path: Path) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(SPACE, encoding="utf-8")
    paths = []
    for size in (32, 64):
        path = tmp_path / f"c{size}.msgpack"
        _network_checkpoint(path, size)
        paths.append(str(path))
    log: list[tuple[int, int | None]] = []
    _per_size(tmp_path / "s", space, tuple(paths), log).run()
    first_starts = [(trial, start) for trial, start in log if start is not None]  # later rungs resume own files
    assert all(trial == start for trial, start in first_starts)
    assert {trial for trial, _ in first_starts} == {32, 64}


def test_a_network_size_without_a_checkpoint_is_refused_and_a_repeated_size_too(tmp_path: Path) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(SPACE, encoding="utf-8")
    for size, name in ((32, "a"), (64, "b")):
        _network_checkpoint(tmp_path / f"{name}.msgpack", size)
    _network_checkpoint(tmp_path / "c.msgpack", 64)
    with pytest.raises(SweepError, match=r"hidden=\[64\]"):
        _per_size(tmp_path / "s1", space, (str(tmp_path / "a.msgpack"),), [])
    with pytest.raises(SweepError, match="two start checkpoints have hidden=64"):
        _per_size(tmp_path / "s2", space, (str(tmp_path / "b.msgpack"), str(tmp_path / "c.msgpack")), [])


def test_a_resume_keeps_the_checkpoints_and_other_checkpoints_are_an_error(tmp_path: Path) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(SPACE, encoding="utf-8")
    for size in (32, 64):
        _network_checkpoint(tmp_path / f"c{size}.msgpack", size)
    paths = (str(tmp_path / "c32.msgpack"), str(tmp_path / "c64.msgpack"))
    _per_size(tmp_path / "s", space, paths, []).run()
    saved = SweepConfig.from_json((tmp_path / "s" / "sweep.json").read_text())
    assert saved.checkpoints == paths
    _per_size(tmp_path / "s", space, paths, [])
    with pytest.raises(SweepError, match="differs"):
        _per_size(tmp_path / "s", space, paths[:1], [])


def test_a_single_checkpoint_sweep_file_has_no_checkpoints_key() -> None:
    assert "checkpoints" not in json.loads(SweepConfig(stage=STAGE, base=BASE, checkpoint="x").to_json())


SHAPE_SPACE = (
    "schema: 1\nsettings:\n"
    "  depth: {target: config, kind: choice, values: [2, 3], stages: all}\n"
    "  layer_norm: {target: config, kind: choice, values: [false, true], stages: all}\n"
    "  ppo_epochs: {target: config, kind: int, low: 1, high: 10, stages: all}\n"
)


def test_a_depth_that_differs_from_the_start_checkpoint_is_refused(tmp_path: Path) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(SHAPE_SPACE, encoding="utf-8")
    checkpoint = tmp_path / "start.msgpack"
    _network_checkpoint(checkpoint, 64)
    with pytest.raises(SweepError, match=r"depth=2.*depth=\[3\]"):
        _chosen(tmp_path / "a", space, ("depth",), checkpoint=str(checkpoint))
    _chosen(tmp_path / "b", space, ("ppo_epochs",), checkpoint=str(checkpoint))
    deep = tmp_path / "deep.msgpack"
    _network_checkpoint(deep, 64, depth=3)
    with pytest.raises(SweepError, match=r"depth=3.*depth=\[2\]"):
        _chosen(tmp_path / "c", space, ("ppo_epochs",), checkpoint=str(deep))


def test_a_layer_norm_that_differs_from_the_start_checkpoint_is_refused(tmp_path: Path) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(SHAPE_SPACE, encoding="utf-8")
    plain = tmp_path / "plain.msgpack"
    _network_checkpoint(plain, 64)
    with pytest.raises(SweepError, match="layer_norm=off"):
        _chosen(tmp_path / "a", space, ("layer_norm",), checkpoint=str(plain))
    normed = tmp_path / "normed.msgpack"
    _network_checkpoint(normed, 64, layer_norm=True)
    with pytest.raises(SweepError, match="layer_norm=on"):
        _chosen(tmp_path / "b", space, ("ppo_epochs",), checkpoint=str(normed))


def test_a_network_shape_without_a_checkpoint_is_refused(tmp_path: Path) -> None:
    space = tmp_path / "space.yaml"
    space.write_text(SHAPE_SPACE, encoding="utf-8")
    shallow = tmp_path / "shallow.msgpack"
    _network_checkpoint(shallow, 64)
    with pytest.raises(SweepError, match=r"depth=3, layer_norm=off.*no start checkpoint"):
        _per_shape(tmp_path / "a", space, (str(shallow),), ("depth",))
    deep = tmp_path / "deep.msgpack"
    _network_checkpoint(deep, 64, depth=3)
    _per_shape(tmp_path / "b", space, (str(shallow), str(deep)), ("depth",))
    with pytest.raises(SweepError, match=r"layer_norm=on.*no start checkpoint"):
        _per_shape(tmp_path / "c", space, (str(shallow), str(deep)), ("depth", "layer_norm"))


def _per_shape(folder: Path, space: Path, paths: tuple[str, ...], names: tuple[str, ...]) -> SweepDriver:
    config = SweepConfig(stage=STAGE, base=BASE, space=str(space), settings=names, checkpoints=paths)
    return SweepDriver(folder, config, declaration=_declaration())
