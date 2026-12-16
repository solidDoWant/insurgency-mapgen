"""`mapgen sim train` on a config that names the level-0 curriculum: a CPU smoke run on micro-maps."""

from __future__ import annotations

import functools
import gc
import json
import os
import signal
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import pytest

from mapgen.cli import main
from mapgen.report import live
from mapgen.sim import curriculum_run, fingerprint
from mapgen.sim.curriculum import (
    LEVEL0_AIM,
    LEVEL0_GRENADES,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_MOVEMENT,
    LEVEL0_POSITIONAL,
)
from mapgen.sim.curriculum_run import train_curriculum
from mapgen.sim.curriculum_trainer import CurriculumRun, CurriculumTrainer
from mapgen.sim.examcache import clear_shared_scores
from mapgen.sim.grenadestage import GrenadeEnvironment
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import TrainConfig
from tests.conftest import trim_heap
from tests.sim.test_grenadeexam import FLOOR, WALL, _config

CONFIG = """\
curriculum: level0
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
def _whole_run(root: Path) -> tuple[Path, CurriculumRun, int]:
    """The uninterrupted run that several tests read, played once per process through `mapgen sim train`, so the
    command's test reads the same run: its folder, the run the command played, and the command's exit code."""
    folder = _folder(root / "whole")
    played: list[CurriculumRun] = []
    original = curriculum_run.train_curriculum

    def train(*args: Any, **kwargs: Any) -> CurriculumRun:
        played.append(original(*args, **kwargs))
        return played[-1]

    curriculum_run.train_curriculum = train
    try:
        code = main(["sim", "train", "--config", str(folder / "source.yaml"), "--run-dir", str(folder)])
    finally:
        curriculum_run.train_curriculum = original
    assert len(played) == 1, "the command plays the curriculum once"
    return folder, played[0], code


@functools.cache
def _resumed_run(root: Path) -> tuple[Path, CurriculumRun, list[bytes | None]]:
    """A run stopped after its first checkpoint and resumed, played once per process: the checkpoints that the
    resumed run started from are recorded. It is also the second run that the determinism check compares with
    the whole one."""
    folder = _folder(root / "split")
    # Play the scripted exams again rather than read the whole run's scores, so the comparison is of two real runs.
    clear_shared_scores()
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
    folder, run, _code = _whole_run(tmp_path_factory.getbasetemp())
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
        sidecar = json.loads((folder / "checkpoints" / f"step-{step:08d}.fingerprint.json").read_text())
        assert sidecar["layout"]["input_width"] > 0
        assert ("throw" in sidecar["layout"]["action_heads"]) == (step in (21, 22))
    # The positional and grenade stages have no replay writer.
    for step in (3, 6, 9, 10, 13, 14):
        assert (folder / "replays" / f"step-{step:08d}.json").exists()
        assert (folder / "replays" / f"step-{step:08d}.episode-0.light.json").exists()


@pytest.mark.xdist_group("curriculum_run")
def test_two_runs_give_the_same_bytes(tmp_path_factory: pytest.TempPathFactory) -> None:
    first, _run, _code = _whole_run(tmp_path_factory.getbasetemp())
    second, _stopped, _starts = _resumed_run(tmp_path_factory.getbasetemp())
    assert _files(first) == _files(second)


@pytest.mark.xdist_group("curriculum_run")
def test_a_run_stopped_after_the_first_checkpoint_resumes_to_the_same_bytes(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    whole, _run, _code = _whole_run(tmp_path_factory.getbasetemp())
    split, stopped, starts = _resumed_run(tmp_path_factory.getbasetemp())
    assert stopped.stopped is not None
    assert "stopped at a checkpoint" in stopped.stopped
    assert stopped.step == 3
    assert starts == [(split / "checkpoints" / "step-00000003.msgpack").read_bytes()]
    assert _files(split) == _files(whole)


@pytest.mark.xdist_group("curriculum_run")
def test_the_run_folder_has_the_files_the_dashboard_reads(tmp_path_factory: pytest.TempPathFactory) -> None:
    folder, _run, _code = _whole_run(tmp_path_factory.getbasetemp())
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    assert {r["stage"] for r in rows} == {s.name for s in (LEVEL0_MOVEMENT, LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT)} | {
        LEVEL0_POSITIONAL.name,
        LEVEL0_GRENADES.name,
    }
    steps = [r["step"] for r in rows]
    assert steps == sorted(steps)
    timing = [json.loads(line) for line in (folder / "timing.jsonl").read_text().splitlines()]
    # The setup and checkpoint lines are timings of parts, which the readers of the logged steps skip.
    parts = {"setup", "checkpoint", "after_checkpoint", "memory", "first_exam"}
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


@pytest.mark.xdist_group("curriculum_run")
def test_no_stage_compiles_again_after_its_first_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> None:
    folder, _run, _code = _whole_run(tmp_path_factory.getbasetemp())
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


@pytest.mark.xdist_group("curriculum_run")
def test_the_command_runs_the_curriculum_config(tmp_path_factory: pytest.TempPathFactory) -> None:
    folder, _run, code = _whole_run(tmp_path_factory.getbasetemp())
    assert code == 0
    assert (folder / "stages.json").exists()


@pytest.mark.xdist_group("curriculum_run")
def test_a_level0_run_with_orders_trains_every_stage_on_the_order_input(tmp_path: Path) -> None:
    folder = tmp_path / "orders"
    folder.mkdir()
    (folder / "source.yaml").write_text(CONFIG + "orders: true\nsenses: true\nfalling: true\n", encoding="utf-8")
    run = train_curriculum(folder, config=folder / "source.yaml")
    assert len(run.results) == 5
    for step in (3, 10, 14, 18, 22):
        sidecar = json.loads((folder / "checkpoints" / f"step-{step:08d}.fingerprint.json").read_text())
        assert sidecar["layout"]["order_interface"] == fingerprint.ORDER_INTERFACE_VERSION
        assert sidecar["layout"]["observation"]["orders"] is True


@pytest.mark.xdist_group("curriculum_run")
def test_a_level0_run_with_the_weapon_draw_plays_the_drawn_gun_on_the_gun_stages(tmp_path: Path) -> None:
    folder = tmp_path / "weapon_draw"
    folder.mkdir()
    (folder / "source.yaml").write_text(CONFIG + "episode_loadout: true\nweapon_draw: true\n", encoding="utf-8")
    run = train_curriculum(folder, config=folder / "source.yaml")
    assert len(run.results) == 5
    for step in (10, 14, 18):
        sidecar = json.loads((folder / "checkpoints" / f"step-{step:08d}.fingerprint.json").read_text())
        assert sidecar["layout"]["observation"]["weapon_draw"] == "drawn_gun_racked", step
        # The rack is played in both gun modes, though the run's own config keeps `guns` off.
        played = sidecar["layout"]["observation"]["weapon_played_columns"]
        assert "rack" in played["aim"], step
        assert "rack" in played["full"], step
        assert "magazine" in played["full"], step
        assert "magazine" not in played["aim"], step


@pytest.mark.xdist_group("curriculum_run")
def test_a_level0_run_with_a_launcher_mix_trains_every_stage_on_the_launcher_input(tmp_path: Path) -> None:
    folder = tmp_path / "launcher_mix"
    folder.mkdir()
    mix = "launcher_mix: [weapon_m203_he+underbarrel_m203_he, weapon_rpg7]\nlauncher_share: 0.25\n"
    (folder / "source.yaml").write_text(CONFIG + "orders: true\nsenses: true\nfalling: true\n" + mix, encoding="utf-8")
    run = train_curriculum(folder, config=folder / "source.yaml")
    assert len(run.results) == 5
    for step in (3, 10, 14, 18, 22):
        sidecar = json.loads((folder / "checkpoints" / f"step-{step:08d}.fingerprint.json").read_text())
        assert sidecar["layout"]["observation"]["launcher"] is True, step
        assert sidecar["layout"]["action_heads"]["switch"] > 0, step


@pytest.mark.xdist_group("curriculum_run")
def test_a_level0_run_with_orders_and_ladder_training_trains_every_stage(tmp_path: Path) -> None:
    folder = tmp_path / "ordered_ladders"
    folder.mkdir()
    (folder / "source.yaml").write_text(CONFIG + "orders: true\nladder_training: true\n", encoding="utf-8")
    run = train_curriculum(folder, config=folder / "source.yaml")
    assert len(run.results) == 5
    sidecar = json.loads((folder / "checkpoints" / "step-00000003.fingerprint.json").read_text())
    observation = sidecar["layout"]["observation"]
    assert observation["orders"] is True
    assert observation["ladder_training"] is True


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


@pytest.mark.xdist_group("curriculum_run")
def test_a_level0_run_with_falling_trains_every_stage_on_the_health_input(tmp_path: Path) -> None:
    folder = tmp_path / "falling"
    folder.mkdir()
    (folder / "source.yaml").write_text(CONFIG + "falling: true\n", encoding="utf-8")
    run = train_curriculum(folder, config=folder / "source.yaml")
    assert len(run.results) == 5
    sidecar = json.loads((folder / "checkpoints" / "step-00000003.fingerprint.json").read_text())
    assert sidecar["layout"]["observation"]["falling"] is True
