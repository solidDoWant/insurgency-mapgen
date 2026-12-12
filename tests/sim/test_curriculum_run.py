"""`mapgen sim train` on a config that names the level-0 curriculum: a CPU smoke run on micro-maps."""

from __future__ import annotations

import functools
import gc
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import jax
import pytest

from mapgen.cli import main
from mapgen.report import live
from mapgen.sim import curriculum_run
from mapgen.sim.curriculum import (
    LEVEL0_AIM,
    LEVEL0_GRENADES,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_MOVEMENT,
    LEVEL0_POSITIONAL,
)
from mapgen.sim.curriculum_run import shared_region_cache, train_curriculum
from mapgen.sim.curriculum_trainer import CurriculumRun
from mapgen.sim.grenadestage import GrenadeEnvironment
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import TrainConfig, read_config
from tests.conftest import trim_heap
from tests.sim.test_grenadeexam import FLOOR, WALL, _config

REPO = Path(__file__).resolve().parents[2]
CONFIG = """\
curriculum: level0
continue_after_cap: true
hidden: 16
bc_steps: 4
bc_episodes: 4
bc_batch: 32
ppo_iterations: 2
aim_iterations: 4
shoot_iterations: 4
positional_iterations: 4
grenade_iterations: 4
rollout_episodes: 4
exam_episodes: 8
episode_seconds: 2.0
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


# Files that hold the process ID or the wall-clock time (or the source path) by design; they are liveness and
# bookkeeping data, not training output.
_BOOKKEEPING = {
    "source.yaml",
    "train.pid",
    "timing.jsonl",
    "run.json",
    "heartbeat.json",
    "starts.jsonl",
    "paused.json",
    "phase.json",
}


def _files(folder: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(folder)): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name not in _BOOKKEEPING
    }


@functools.cache
def _whole_run(root: Path) -> tuple[Path, CurriculumRun]:
    """The uninterrupted run that three tests compare against, played once per process."""
    folder = _folder(root / "whole")
    return folder, train_curriculum(folder, config=folder / "source.yaml")


@functools.cache
def _resumed_run(root: Path) -> tuple[Path, CurriculumRun, list[bytes | None]]:
    """A run stopped after its first checkpoint and resumed, played once per process: the checkpoints that the
    resumed run started from are recorded. It is also the second run that the determinism check compares with
    the whole one."""
    folder = _folder(root / "split")
    stopped = train_curriculum(folder, config=folder / "source.yaml", stop_after_checkpoints=1)
    starts: list[bytes | None] = []
    original = MovementEnvironment.start

    def start(self: MovementEnvironment, checkpoint: bytes | None) -> object:
        starts.append(checkpoint)
        return original(self, checkpoint)

    MovementEnvironment.start = start  # type: ignore[method-assign]
    try:
        train_curriculum(folder, config=folder / "source.yaml")
    finally:
        MovementEnvironment.start = original  # type: ignore[method-assign]
    return folder, stopped, starts


# The tests that share a played run sit in one xdist group, so no second worker plays the same run again.
@pytest.mark.xdist_group("curriculum_run")
def test_the_curriculum_runs_all_five_stages_and_writes_the_run_folder(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    folder, run = _whole_run(tmp_path_factory.getbasetemp())
    names = [LEVEL0_MOVEMENT.name, LEVEL0_AIM.name, LEVEL0_MOVE_AND_SHOOT.name]
    names += [LEVEL0_POSITIONAL.name, LEVEL0_GRENADES.name]
    assert [r.name for r in run.results] == names
    stages = json.loads((folder / "stages.json").read_text())["stages"]
    assert stages[LEVEL0_MOVEMENT.name]["checkpoints"] == [3, 6]
    assert stages[LEVEL0_AIM.name]["checkpoints"] == [9, 10]
    assert stages[LEVEL0_MOVE_AND_SHOOT.name]["checkpoints"] == [13, 14]
    assert stages[LEVEL0_POSITIONAL.name]["checkpoints"] == [17, 18]
    assert stages[LEVEL0_GRENADES.name]["checkpoints"] == [21, 22]
    exams = json.loads((folder / "exams.json").read_text())["exams"]
    assert [e["stage"] for e in exams] == [n for name in names for n in (name, name)]
    assert (folder / "curriculum.json").exists()
    for step in (3, 6, 9, 10, 13, 14, 17, 18, 21, 22):
        assert (folder / "checkpoints" / f"step-{step:08d}.msgpack").exists()
    # The positional and grenade stages have no replay writer.
    for step in (3, 6, 9, 10, 13, 14):
        assert (folder / "replays" / f"step-{step:08d}.json").exists()
        assert (folder / "replays" / f"step-{step:08d}.episode-0.light.json").exists()


@pytest.mark.xdist_group("curriculum_run")
def test_two_runs_give_the_same_bytes(tmp_path_factory: pytest.TempPathFactory) -> None:
    first, _run = _whole_run(tmp_path_factory.getbasetemp())
    second, _stopped, _starts = _resumed_run(tmp_path_factory.getbasetemp())
    assert _files(first) == _files(second)


@pytest.mark.xdist_group("curriculum_run")
def test_a_run_stopped_after_the_first_checkpoint_resumes_to_the_same_bytes(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    whole, _run = _whole_run(tmp_path_factory.getbasetemp())
    split, stopped, starts = _resumed_run(tmp_path_factory.getbasetemp())
    assert stopped.stopped is not None
    assert "stopped at a checkpoint" in stopped.stopped
    assert stopped.step == 3
    assert starts == [(split / "checkpoints" / "step-00000003.msgpack").read_bytes()]
    assert _files(split) == _files(whole)


def test_the_command_runs_the_curriculum_config(tmp_path: Path) -> None:
    folder = _folder(tmp_path / "command")
    # Wiring only: one iteration per stage, no learning to check.
    tiny = CONFIG.replace("ppo_iterations: 2", "ppo_iterations: 1").replace("_iterations: 4", "_iterations: 1")
    (folder / "source.yaml").write_text(tiny.replace("checkpoint_every: 3", "checkpoint_every: 1"), encoding="utf-8")
    code = main(["sim", "train", "--config", str(folder / "source.yaml"), "--run-dir", str(folder)])
    assert code == 0
    assert (folder / "stages.json").exists()


@pytest.mark.parametrize("name", ["gpu-smoke.yaml", "config.yaml"])
def test_the_shipped_configs_name_the_level0_curriculum(name: str) -> None:
    config = read_config(REPO / "trainer" / name)
    assert config.curriculum == "level0"


def test_the_gpu_smoke_config_gives_two_checkpoints_to_each_stage() -> None:
    config = read_config(REPO / "trainer" / "gpu-smoke.yaml")
    assert config.steps // config.checkpoint_every >= 2
    assert config.aim_iterations // config.checkpoint_every >= 2
    assert config.shoot_iterations // config.checkpoint_every >= 2
    assert config.positional_iterations // config.checkpoint_every >= 2
    assert config.grenade_iterations // config.checkpoint_every >= 2
    assert config.continue_after_cap


@pytest.mark.xdist_group("curriculum_run")
def test_the_run_folder_has_the_files_the_dashboard_reads(tmp_path_factory: pytest.TempPathFactory) -> None:
    folder, _run = _whole_run(tmp_path_factory.getbasetemp())
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    assert {r["stage"] for r in rows} == {s.name for s in (LEVEL0_MOVEMENT, LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT)} | {
        LEVEL0_POSITIONAL.name,
        LEVEL0_GRENADES.name,
    }
    steps = [r["step"] for r in rows]
    assert steps == sorted(steps)
    timing = [json.loads(line) for line in (folder / "timing.jsonl").read_text().splitlines()]
    # The setup and checkpoint lines are timings of parts, which the readers of the logged steps skip.
    parts = {"setup", "checkpoint", "after_checkpoint", "memory"}
    assert [t["step"] for t in timing if t.get("phase") not in parts] == steps
    assert {t["stage"] for t in timing if t.get("phase") == "setup"} == {r["stage"] for r in rows}
    info = json.loads((folder / "run.json").read_text())
    assert info["device"]
    assert info["commit"]
    assert info["resume_command"]
    pages = live.render_pages(folder)
    assert "No data yet" not in pages[f"stage-{LEVEL0_AIM.name}.html"]
    assert info["device"].split(":")[0] in pages["run.html"]
    progress = live.progress(folder, now=json.loads((folder / "timing.jsonl").read_text().splitlines()[-1])["time"])
    assert progress["device"] == info["device"]
    assert progress["episodes_per_minute"] is not None
    assert progress["episodes_per_minute_history"]


def test_the_overview_of_a_running_curriculum_shows_the_rate_and_the_time_left(tmp_path: Path) -> None:
    folder = _folder(tmp_path / "run")
    (folder / "source.yaml").write_text(CONFIG.replace("ppo_iterations: 2", "ppo_iterations: 8"), encoding="utf-8")
    stopped = train_curriculum(folder, config=folder / "source.yaml", stop_after_checkpoints=3)
    assert stopped.stopped is not None
    overview = live.render_pages(folder)["index.html"]
    assert "Left for this stage" in overview
    assert "episodes per minute" in overview


@pytest.mark.xdist_group("curriculum_run")
def test_no_stage_compiles_again_after_its_first_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> None:
    folder, _run = _whole_run(tmp_path_factory.getbasetemp())
    stages = json.loads((folder / "stages.json").read_text())["stages"]
    rows = {int(r["step"]): r for r in map(json.loads, (folder / "metrics.jsonl").read_text().splitlines())}
    stage_of = {step: r["stage"] for step, r in rows.items()}
    # The trainer drops every compiled program when cloning ends, so the first checkpoint after that compiles again:
    # a stage settles at its first checkpoint in the PPO phase, or at its first checkpoint when it never clones.
    settled = {}
    for stage, info in stages.items():
        ppo = [c for c in sorted(info["checkpoints"]) if rows[c]["phase"] == "ppo"]
        settled[stage] = ppo[0] if ppo else min(info["checkpoints"])
    timing = [json.loads(line) for line in (folder / "timing.jsonl").read_text().splitlines()]
    assert any(t.get("compiles") for t in timing), "the compiles of the first checkpoints are recorded"
    again = {
        stage: sorted(
            name
            for t in timing
            if t.get("step", 0) > settled[stage] and stage_of.get(t["step"]) == stage
            for name in t.get("compiled", {})
        )
        for stage in stages
    }
    assert {stage: names for stage, names in again.items() if names} == {}


def test_runs_in_one_parent_folder_share_the_default_region_cache(tmp_path: Path) -> None:
    assert shared_region_cache(tmp_path / "runs" / "a") == shared_region_cache(tmp_path / "runs" / "b")
    assert shared_region_cache(tmp_path / "runs" / "a") == (tmp_path / "runs" / "regions").resolve()


def test_the_command_exits_with_two_on_a_missing_config_so_the_launcher_never_retries(tmp_path: Path) -> None:
    assert main(["sim", "train", "--run-dir", str(tmp_path)]) == 2
