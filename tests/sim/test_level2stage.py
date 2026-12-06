"""The level-2 trainer: a CPU smoke run is the same for a seed, and writes a checkpoint the exam reads."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import level2exam
from mapgen.sim.curriculum_run import environments, stages_for
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.trainer import TrainConfig, TrainerError

FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"


@pytest.fixture(autouse=True)
def _small_sweeps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(level2exam, "SWEEP_NUMERIC", ("wave_count_attackers",))
    monkeypatch.setattr(level2exam, "SETTING_SWITCHES", ("bm2_respawn",))


def _config(tmp_path: Path, **extra: Any) -> TrainConfig:
    hold = tmp_path / "holdout_copy" / "holdout_copy.bsp"
    hold.parent.mkdir(exist_ok=True)
    for suffix in (".bsp", ".nav", ".txt"):
        shutil.copy(FIXTURE / f"fixture_checkpoint{suffix}", hold.with_suffix(suffix))
    return TrainConfig(
        curriculum="level2",
        level2_train_maps=(str(FIXTURE / "fixture_checkpoint.bsp"),),
        level2_holdout_maps=(str(hold),),
        level2_attackers=3,
        level2_defenders=3,
        level2_rounds=2,
        level2_seconds=8.0,
        level2_exam_rounds=2,
        level2_exam_seconds=8.0,
        bc_episodes=2,
        bc_steps=20,
        bc_batch=64,
        rollout_episodes=1,
        ppo_epochs=1,
        hidden=16,
        **extra,
    )


def _smoke(tmp_path: Path, name: str) -> tuple[bytes, bytes, dict[str, object]]:
    run = tmp_path / name
    config = _config(tmp_path)
    first, second = environments(config, run)[LEVEL2[0].name], environments(config, run)[LEVEL2[1].name]
    state = first.start(None)
    state = first.step(state, 0)
    warm = first.save(state)
    exam = first.exam(state)
    carried = second.start(warm)
    carried = second.step(carried, 1)
    second.exam(carried)
    report = (run / "exams" / "level2_exam.json").read_bytes()
    return warm, report, exam


def test_smoke_run_is_the_same_for_a_seed_and_writes_what_the_exam_reads(tmp_path: Path) -> None:
    one = _smoke(tmp_path, "a")
    two = _smoke(tmp_path, "b")
    assert one[0] == two[0]
    assert one[2] == two[2]
    report = json.loads(one[1])
    assert report["schema"] == "level2_exam"
    assert report["stage"] == LEVEL2[1].name
    assert report["maps"] == ["holdout_copy"]
    defend = [(tmp_path / n / "exams" / "level2_defend_exam.json").read_bytes() for n in ("a", "b")]
    assert defend[0] == defend[1]
    assert json.loads(defend[0])["schema"] == "level2_defend_exam"
    assert "defends_better_than_benchmark" in json.loads(defend[0])["rules"]
    assert (tmp_path / "a" / "metrics.jsonl").read_text().count('"phase": "ppo"') == 2


def test_warm_start_logs_its_held_back_loss(tmp_path: Path) -> None:
    config = _config(tmp_path)
    environments(config, tmp_path / "run")[LEVEL2[0].name].start(None)
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["phase"] == "clone"
    assert rows[0]["held_loss"] > 0.0


def test_a_hold_out_map_is_never_a_training_map(tmp_path: Path) -> None:
    both = str(FIXTURE / "fixture_checkpoint.bsp")
    config = TrainConfig(curriculum="level2", level2_train_maps=(both,), level2_holdout_maps=(both,))
    with pytest.raises(TrainerError, match="hold-out map"):
        Level2Environment(config, tmp_path, 1)


def test_the_stages_chain_and_take_their_caps_from_the_config(tmp_path: Path) -> None:
    stages = stages_for(_config(tmp_path, level2_iterations=7))
    assert [s.step_cap for s in stages] == [7] * len(stages)
    assert [s.starts_from for s in stages][1:] == [s.name for s in stages][:-1]


def test_first_stage_exam_scores_the_lives_ratio_through_the_level_exam(tmp_path: Path) -> None:
    config = _config(tmp_path)
    run = tmp_path / "ratio"
    first = environments(config, run)[LEVEL2[0].name]
    first.exam(first.start(None))
    report = json.loads((run / "exams" / "level2_exam.json").read_bytes())
    cell = report["results"]["policy"]["cross/mid/mid"]
    assert cell["measure"] == cell["lives_ratio"]
    assert not (run / "exams" / "level2_return_exam.json").exists()


def test_training_alternates_the_sides_and_logs_both(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(update={"rollout_episodes": 2})
    run = tmp_path / "sides"
    first = environments(config, run)[LEVEL2[0].name]
    first.step(first.start(None), 0)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["defend_share"] == 0.5


def test_a_checkpoint_joins_the_hall_of_fame_at_each_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mapgen.sim.level2stage.HALL_EVERY", 2)
    config = _config(tmp_path)
    first = environments(config, tmp_path / "hall")[LEVEL2[0].name]
    state = first.start(None)
    state = first.step(state, 0)
    assert len(state.hall) == 0
    state = first.step(state, 1)
    assert len(state.hall) == 1


def test_teams_of_unequal_size_are_refused_because_one_model_plays_both_sides(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(update={"level2_defenders": 4})
    with pytest.raises(TrainerError, match="both sides"):
        Level2Environment(config, tmp_path, 1)
