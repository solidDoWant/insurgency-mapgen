"""The level-2 trainer: a CPU smoke run is the same for a seed, and writes a checkpoint the exam reads."""

from __future__ import annotations

import functools
import json
import multiprocessing
import shutil
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level2env, level2exam, level2stage
from mapgen.sim.curriculum_run import environments, stages_for
from mapgen.sim.curriculum_trainer import FingerprintedEnvironment
from mapgen.sim.jaxbatch import STEP_ROOM, keep_steps, step_traces
from mapgen.sim.level2env import Level2Config, Level2Env, Level2EnvError, scripted_commander
from mapgen.sim.level2policy import token_width
from mapgen.sim.level2stage import LEVEL2, Level2Environment, _one_batch
from mapgen.sim.routes import DEFAULT_PARAMS
from mapgen.sim.trainer import TrainConfig, TrainerError
from tests.sim.support import load_world

FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"


# The maps of every run in this file, loaded once: the compiled programs belong to the map objects.
_load = functools.cache(level2stage._load)


@pytest.fixture(scope="module", autouse=True)
def _forget_maps() -> Iterator[None]:
    # The two equal runs play more kinds of environments than the usual room holds.
    keep_steps(2 * STEP_ROOM)
    yield
    keep_steps(STEP_ROOM)
    _load.cache_clear()


@pytest.fixture(autouse=True)
def _small_exams(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fewest cells of each kind that the rules read. `test_level2exam.py` checks the whole table."""
    monkeypatch.setattr(level2stage, "_load", _load)
    monkeypatch.setattr(level2exam, "TIERS", ("mid", "strong"))
    monkeypatch.setattr(level2exam, "SKILLS", ("mid",))
    monkeypatch.setattr(level2exam, "CROSS_SKILLS", ("mid",))
    monkeypatch.setattr(level2exam, "SWEEP_NUMERIC", ())
    monkeypatch.setattr(level2exam, "SETTING_SWITCHES", ("counterattack_always",))
    monkeypatch.setattr(level2exam, "EXAM_BUDGETS", level2exam.EXAM_BUDGETS[:1])


def _config(tmp_path: Path, **extra: Any) -> TrainConfig:
    # Beside the folders of the tests, so that every test names the same file.
    hold = tmp_path.parent / "holdout_copy" / "holdout_copy.bsp"
    if not hold.parent.exists():
        hold.parent.mkdir()
        for suffix in (".bsp", ".nav", ".txt"):
            shutil.copy(FIXTURE / f"fixture_checkpoint{suffix}", hold.with_suffix(suffix))
    return TrainConfig(
        curriculum="level2",
        level2_train_maps=(str(FIXTURE / "fixture_checkpoint.bsp"),),
        level2_holdout_maps=(str(hold),),
        level2_attackers=3,
        level2_exam_defenders=(3,),
        level2_defender_range=(3, 3),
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
    built = step_traces()
    two = _smoke(tmp_path, "b")
    assert step_traces() == built, "the second run built programs again that the first one had"
    assert one[0] == two[0]
    assert one[2] == two[2]
    report = json.loads(one[1])
    assert report["schema"] == "level2_exam"
    assert report["stage"] == LEVEL2[1].name
    assert report["maps"] == ["holdout_copy"]
    defend = [(tmp_path / n / "exams" / "level2_defend_exam.json").read_bytes() for n in ("a", "b")]
    assert defend[0] == defend[1]
    assert json.loads(defend[0])["schema"] == "level2_defend_exam"
    assert "defends_better_than_benchmark_at_3_defenders" in json.loads(defend[0])["rules"]
    assert (tmp_path / "a" / "metrics.jsonl").read_text().count('"phase": "ppo"') == 2


def test_the_stages_of_a_run_share_the_loaded_maps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Their compiled programs belong to the map objects, so a stage with its own copy compiles all of them again."""
    calls: list[tuple[str, ...]] = []

    def load(maps: tuple[str, ...], *args: Any, **options: Any) -> Any:
        calls.append(maps)
        return _load(maps, *args, **options)

    monkeypatch.setattr(level2stage, "_load", load)
    config = _config(tmp_path)
    stages = [e for e in environments(config, tmp_path / "run").values() if isinstance(e, Level2Environment)]
    assert len(stages) == len(LEVEL2)
    for stage in stages:
        stage.maps()
    assert sorted(calls) == sorted([config.level2_train_maps, config.level2_holdout_maps])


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
        TrainConfig(curriculum="level2", level2_warm_start_floor=0.9)  # ty: ignore[unknown-argument]


def test_a_hold_out_map_is_never_a_training_map(tmp_path: Path) -> None:
    both = str(FIXTURE / "fixture_checkpoint.bsp")
    config = TrainConfig(curriculum="level2", level2_train_maps=(both,), level2_holdout_maps=(both,))
    with pytest.raises(TrainerError, match="hold-out map"):
        Level2Environment(config, tmp_path, 1)


def test_the_stages_chain_and_take_their_caps_from_the_config(tmp_path: Path) -> None:
    stages = stages_for(_config(tmp_path, level2_iterations=7))
    assert [s.step_cap for s in stages] == [7] * len(stages)
    assert [s.starts_from for s in stages][1:] == [s.name for s in stages][:-1]


def test_first_stage_exam_scores_the_lives_ratio_at_each_count_of_defenders(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(update={"level2_exam_defenders": (3, 25)})
    run = tmp_path / "ratio"
    first = environments(config, run)[LEVEL2[0].name]
    exam = first.exam(first.start(None))
    report = json.loads((run / "exams" / "level2_exam.json").read_bytes())
    assert sorted(report["defenders"], key=int) == ["3", "25"]
    for count in ("3", "25"):
        cell = report["defenders"][count]["results"]["policy"]["cross/mid/mid"]
        assert cell["measure"] == cell["lives_ratio"]
    assert {r.rpartition("_at_")[2] for r in exam["rules"]} == {"3_defenders", "25_defenders"}
    assert not (run / "exams" / "level2_return_exam.json").exists()


@pytest.mark.parametrize("fails_at", [None, 3, 25])
def test_a_stage_passes_its_exams_only_when_every_count_of_defenders_passes(
    fails_at: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exams are stood in for, so no round is played: what counts is which counts they are asked for and what the
    stage makes of their verdicts."""
    played: dict[str, list[int]] = {"attack": [], "defend": []}

    def report(schema: str, defenders: int) -> dict[str, Any]:
        lead = -0.5 if defenders == fails_at else 0.5
        cell = {"measure": 1.0 + lead, "objective_success": lead, "win_rate": 0.0, "lives_ratio": 0.0}
        base = {"measure": 0.5, "objective_success": 0.5, "win_rate": 0.0, "lives_ratio": 0.0}
        cells = (level2exam.MID_CELL, level2exam.STOCK_RULE_CELL)
        return {
            **{"schema": schema, "schema_version": level2exam.SCHEMA_VERSION, "stage": "s", "seed": 1},
            **{"rounds": 1, "seconds": 1.0, "maps": ["m"]},
            "results": {"policy": dict.fromkeys(cells, cell), "benchmark": dict.fromkeys(cells, base)},
            "rules": {"beats" if schema == "level2_exam" else "holds": lead > 0},
            "passed": lead > 0,
        }

    def attack(*_: Any, config: Any, **__: Any) -> dict[str, Any]:
        played["attack"].append(config.defenders)
        return report("level2_exam", config.defenders)

    def defend(*_: Any, config: Any, **__: Any) -> dict[str, Any]:
        played["defend"].append(config.defenders)
        return report("level2_defend_exam", config.defenders)

    monkeypatch.setattr(level2exam, "run", attack)
    monkeypatch.setattr(level2exam, "run_defend", defend)
    monkeypatch.setattr(Level2Environment, "_inference_ms", lambda *_: 0.5)
    config = _config(tmp_path).model_copy(update={"level2_exam_defenders": (3, 25)})
    index = next(i for i, stage in enumerate(LEVEL2) if stage.stage.features.objectives != "none")
    env = environments(config, tmp_path / "run")[LEVEL2[index].name]
    exam = env.exam(env.start(None))
    assert played == {"attack": [3, 25], "defend": [3, 25]}
    assert exam["passed_exam"] == (fails_at is None)
    assert exam["rules"] == {f"{rule}_at_{n}_defenders": n != fails_at for rule in ("beats", "holds") for n in (3, 25)}
    assert exam["holdout"]["policy"]["exam_rules_held"] == (1.0 if fails_at is None else 0.5)
    assert (exam["holdout"]["policy"]["attack_lead"] >= 0) == (fails_at is None)
    written = json.loads((tmp_path / "run" / "exams" / "level2_exam.json").read_bytes())
    assert [written["defenders"][n]["passed"] for n in ("3", "25")] == [fails_at != 3, fails_at != 25]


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


def test_one_step_trains_both_sides_against_a_drawn_number_of_defenders(tmp_path: Path) -> None:
    update = {"level2_exam_defenders": (4,), "level2_defender_range": (2, 5), "rollout_episodes": 2}
    env = Level2Environment(_config(tmp_path).model_copy(update=update), tmp_path, 1)
    assert (env.env.defenders, env.env.defender_range) == (5, (2, 5))
    exam = env._exam_config(4)
    assert (exam.attackers, exam.defenders, exam.defender_range) == (3, 4, None)
    state = env.step(env.start(None), 0)
    row = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[-1])
    assert state.step == 1
    assert row["defend_share"] == 0.5
    assert np.isfinite([row["value_loss"], row["approx_kl"], row["grad_norm"]]).all()


def test_the_smaller_team_of_a_batch_is_filled_up_with_bots_that_are_not_alive() -> None:
    rows = [
        {
            "alive": np.ones((2, p), bool),
            "tokens": np.ones((2, p, 4)),
            "advantage": np.ones((2, p)),
            "context": np.ones((2, 7)),
        }
        for p in (3, 5)
    ]
    batch = _one_batch(rows)
    assert batch["alive"].sum(axis=1).tolist() == [3, 3, 5, 5]
    assert batch["tokens"].shape == (4, 5, 4)
    assert not batch["advantage"][:2, 3:].any()
    assert batch["context"].shape == (4, 7)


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
    sim = load_world(FIXTURE / "fixture_checkpoint.bsp")
    where = []
    for stock in (False, True):
        config = Level2Config(attackers=3, defenders=3, rounds=2, time_limit=20.0, stock_defenders=stock)
        env = Level2Env(sim, config, 3)
        env.play(scripted_commander(sim, tables=env.tables), seconds=20.0)
        # Every bot: this map's point is one area, which both kinds of defenders hold until they die.
        where.append(np.asarray(env.batch.state["positions"]))
    assert not np.array_equal(where[0], where[1])
    with pytest.raises(Level2EnvError, match="stock defenders"):
        Level2Config(learner="defend", stock_defenders=True)


def test_a_level2_checkpoint_gets_a_fingerprint_that_names_the_token_width(tmp_path: Path) -> None:

    env = environments(_config(tmp_path), tmp_path / "fp")[LEVEL2[0].name]
    assert isinstance(env, FingerprintedEnvironment)
    found = env.fingerprint(env.start(None))
    assert found["layout"]["observation"]["token"] == token_width(kit_stats=False)
    assert found["layout"]["input_width"] == token_width(kit_stats=False)


def _one_step(tmp_path: Path, name: str, **extra: Any) -> tuple[bytes, str]:
    run = tmp_path / name
    config = _config(tmp_path, **extra).model_copy(update={"rollout_episodes": 4, "ppo_minibatches": 1})
    stage = environments(config, run)[LEVEL2[0].name]
    assert isinstance(stage, Level2Environment)
    try:
        state = stage.step(stage.start(None), 0)
    finally:
        stage.close()
    return stage.save(state), (run / "metrics.jsonl").read_text()


def test_rollout_workers_give_the_result_of_one_process(tmp_path: Path) -> None:
    serial = _one_step(tmp_path, "serial")
    parallel = _one_step(tmp_path, "parallel", rollout_workers=2)
    assert serial[1] == parallel[1]
    assert serial[0] == parallel[0]


def test_a_progress_line_prints_inside_the_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("mapgen.sim.level2stage.PROGRESS_SECONDS", 0.0)
    _one_step(tmp_path, "progress")
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "episodes" in ln]
    assert [ln.split(": ")[1].split(" ")[0] for ln in lines] == ["1/4", "2/4", "3/4", "4/4"]


def test_environments_of_one_map_share_its_tables() -> None:
    sim = load_world(FIXTURE / "fixture_checkpoint.bsp")
    config = Level2Config(attackers=3, defenders=3, rounds=1, time_limit=4.0)
    one, two = Level2Env(sim, config, 1), Level2Env(sim, config, 2)
    assert one.tables is two.tables
    assert one._walk_graph is two._walk_graph
    assert one._walk_to(one.sim_map.areas[0].id) is two._walk_to(one.sim_map.areas[0].id)


def _platforms_after_init(_: int) -> Any:
    return jax.config.jax_platforms


def test_a_rollout_worker_is_pinned_to_the_cpu(tmp_path: Path) -> None:
    config = _config(tmp_path)
    context = multiprocessing.get_context("spawn")
    with context.Pool(1, level2stage._worker_init, (config, tmp_path / "w", 0)) as pool:
        assert pool.apply(_platforms_after_init, (0,)) == "cpu"


def test_closing_a_stage_stops_its_rollout_workers(tmp_path: Path) -> None:
    config = _config(tmp_path, rollout_workers=2).model_copy(update={"rollout_episodes": 2, "ppo_minibatches": 1})
    stage = environments(config, tmp_path / "close")[LEVEL2[0].name]
    assert isinstance(stage, Level2Environment)
    stage.step(stage.start(None), 0)
    pool = stage._pool
    workers = list(pool._pool)
    assert all(w.is_alive() for w in workers)
    stage.close()
    assert not any(w.is_alive() for w in workers)
    assert stage._pool is None


def _tables_of(sim: Any, **config: Any) -> Any:
    return Level2Env(sim, Level2Config(attackers=3, defenders=3, rounds=1, time_limit=4.0, **config), 1).tables


def test_the_map_cache_keys_on_the_scripted_parameters() -> None:
    sim = load_world(FIXTURE / "fixture_checkpoint.bsp")
    base = _tables_of(sim)
    other = _tables_of(sim, scripted=replace(DEFAULT_PARAMS, spread=DEFAULT_PARAMS.spread + 1))
    assert other is not base
    assert _tables_of(sim) is base


def test_the_map_cache_drops_its_entries_at_the_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = load_world(FIXTURE / "fixture_checkpoint.bsp")
    monkeypatch.setattr(level2env, "MAP_CACHE_SIZE", 2)
    level2env._MAP_TABLES.clear()
    first = _tables_of(sim)
    for extra in (1.0, 2.0):
        _tables_of(sim, scripted=replace(DEFAULT_PARAMS, spread=DEFAULT_PARAMS.spread + extra))
    assert len(level2env._MAP_TABLES) <= 2
    assert _tables_of(sim) is not first
