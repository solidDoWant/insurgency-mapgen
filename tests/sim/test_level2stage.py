"""The level-2 trainer: a CPU smoke run is the same for a seed, and writes a checkpoint the exam reads."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level2exam
from mapgen.sim.curriculum_run import environments, stages_for
from mapgen.sim.curriculum_trainer import FingerprintedEnvironment
from mapgen.sim.level2env import Level2Config, Level2Env, Level2EnvError, scripted_commander
from mapgen.sim.level2policy import TOKEN
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.screen import load_sim_map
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
        level2_exam_rounds=1,
        level2_exam_seconds=4.0,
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


def test_level2_starts_from_the_initialized_policy_without_cloning(tmp_path: Path) -> None:
    # Cloning with these sizes would not finish; the stage must not read them.
    config = _config(tmp_path)
    run = tmp_path / "run"
    first = environments(config, run)[LEVEL2[0].name]
    assert isinstance(first, Level2Environment)
    state = first.start(None)
    expected = first._init()
    assert jax.tree_util.tree_all(jax.tree_util.tree_map(lambda a, b: bool((a == b).all()), state.params, expected))
    assert not (run / "metrics.jsonl").exists()


@pytest.mark.parametrize("attribute", ["_clone", "_scripted_data", "_warm_ratio"])
def test_the_level2_environment_has_no_cloning_step(attribute: str) -> None:
    assert not hasattr(Level2Environment, attribute)


def test_the_removed_warm_start_floor_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"level2_warm_start_floor.*warm start was removed"):
        TrainConfig(curriculum="level2", level2_warm_start_floor=0.9)  # type: ignore[call-arg]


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


def test_the_attackers_benchmark_is_half_scripted_defenders_and_half_stock_defenders(tmp_path: Path) -> None:
    env = environments(_config(tmp_path), tmp_path / "mix")[LEVEL2[1].name]
    assert isinstance(env, Level2Environment)
    state = env.start(None)
    attack = [env._kind(state, step, i, "attack") for step in range(100) for i in range(4)]
    defend = [env._kind(state, step, i, "defend") for step in range(100) for i in range(4)]
    benchmark = [k for k in attack if k in ("scripted", "stock")]
    assert 0.4 <= len(benchmark) / len(attack) <= 0.6
    assert 0.4 <= attack.count("stock") / len(benchmark) <= 0.6
    assert "stock" not in defend


def test_stock_defenders_play_the_uncommanded_side_of_an_attack_learner() -> None:
    sim = load_sim_map(FIXTURE / "fixture_checkpoint.bsp")
    where = []
    for stock in (False, True):
        config = Level2Config(attackers=3, defenders=3, rounds=2, time_limit=20.0, stock_defenders=stock)
        env = Level2Env(sim, config, 3)
        env.play(scripted_commander(sim, tables=env.tables), seconds=20.0)
        where.append(np.asarray(env.batch.state["positions"])[:, 3:])
    assert not np.array_equal(where[0], where[1])
    with pytest.raises(Level2EnvError, match="stock defenders"):
        Level2Config(learner="defend", stock_defenders=True)


def test_a_level2_checkpoint_gets_a_fingerprint_that_names_the_token_width(tmp_path: Path) -> None:

    env = environments(_config(tmp_path), tmp_path / "fp")[LEVEL2[0].name]
    assert isinstance(env, FingerprintedEnvironment)
    found = env.fingerprint(env.start(None))
    assert found["layout"]["guns"] is False
    assert found["layout"]["observation"]["token"] == TOKEN
    assert found["layout"]["input_width"] == TOKEN


def _one_step(tmp_path: Path, name: str, **extra: Any) -> tuple[bytes, str]:
    run = tmp_path / name
    config = _config(tmp_path, **extra).model_copy(update={"rollout_episodes": 4, "ppo_minibatches": 1})
    stage = environments(config, run)[LEVEL2[0].name]
    state = stage.step(stage.start(None), 0)
    return stage.save(state), (run / "metrics.jsonl").read_text()


def test_forked_rollout_workers_give_the_result_of_one_process(tmp_path: Path) -> None:
    serial = _one_step(tmp_path, "serial")
    forked = _one_step(tmp_path, "forked", rollout_workers=2)
    assert serial[1] == forked[1]
    assert serial[0] == forked[0]


def test_a_progress_line_prints_inside_the_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("mapgen.sim.level2stage.PROGRESS_SECONDS", 0.0)
    _one_step(tmp_path, "progress")
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "episodes" in ln]
    assert [ln.split(": ")[1].split(" ")[0] for ln in lines] == ["1/4", "2/4", "3/4", "4/4"]


def test_environments_of_one_map_share_its_tables() -> None:
    sim = load_sim_map(FIXTURE / "fixture_checkpoint.bsp")
    config = Level2Config(attackers=3, defenders=3, rounds=1, time_limit=4.0)
    one, two = Level2Env(sim, config, 1), Level2Env(sim, config, 2)
    assert one.tables is two.tables
    assert one._walk_graph is two._walk_graph
    assert one._walk_to(one.sim_map.areas[0].id) is two._walk_to(one.sim_map.areas[0].id)
