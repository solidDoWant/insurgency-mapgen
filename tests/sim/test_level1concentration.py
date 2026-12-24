"""Damage concentration: the damage of a side split by ratio and by whether the victim died."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from mapgen.sim import level1exam
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.level1concentration import Concentration
from mapgen.sim.level1env import Level1Config, Level1Episode
from tests.sim.film_by_steps import FilmSteps
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_level1exam import _sim, _tables

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

CONFIG = Level1Config(stage=LEVEL1_1V1.stage, rounds=6, episode_seconds=3.0)


def _env(alive: list[bool], health: list[float]) -> Any:
    state = {
        "alive": np.array([alive]),
        "health": np.array([health], np.float32),
        "respawns": np.zeros((1, len(alive)), np.int32),
    }
    batch = SimpleNamespace(team=np.array([2, 2, 3, 3]), state=state, hook_state=[], tick=0)
    return SimpleNamespace(batch=batch, remembers={})


def _follow(env: Any) -> FilmSteps:
    return FilmSteps(env, [("core", name) for name in ("alive", "health", "respawns")])


def _step(steps: FilmSteps, env: Any, alive: list[bool], health: list[float], respawned: tuple[int, ...] = ()) -> None:
    for player in respawned:
        env.batch.state["respawns"][0, player] += 1
    env.batch.state["alive"] = np.array([alive])
    env.batch.state["health"] = np.array([health], np.float32)
    steps.step()


def _cell(report: dict[str, Any], side: str, ratio: str) -> dict[str, Any]:
    cell: dict[str, Any] = report["sides"][side][ratio]
    return cell


def test_damage_into_a_victim_who_died_and_into_one_who_lived_are_told_apart() -> None:
    env = _env([True] * 4, [100.0] * 4)
    total = Concentration()
    steps = _follow(env)
    _step(steps, env, [True, True, True, False], [100.0, 100.0, 40.0, 0.0])
    total.add(steps.film(), env.batch.team, 2)
    cell = _cell(total.report(), "learner", "even")
    assert (cell["into_dead"], cell["into_survivors"], cell["dead_share"]) == (100.0, 60.0, 0.625)
    assert _cell(total.report(), "opponent", "even")["dead_share"] is None


def test_damage_is_split_by_the_alive_counts_when_it_was_dealt() -> None:
    env = _env([True, False, True, True], [100.0, 0.0, 100.0, 100.0])
    total = Concentration()
    steps = _follow(env)
    # One learner against two opponents: the learner is outnumbered, the opponents outnumber.
    _step(steps, env, [True, False, True, True], [70.0, 0.0, 90.0, 100.0])
    total.add(steps.film(), env.batch.team, 2)
    report = total.report()
    assert _cell(report, "learner", "outnumbered")["into_survivors"] == 10.0
    assert _cell(report, "opponent", "outnumbering")["into_survivors"] == 30.0
    assert _cell(report, "learner", "even")["dead_share"] is None


def test_damage_dealt_before_the_victim_died_counts_into_the_dead_at_the_ratio_of_its_time() -> None:
    env = _env([True] * 4, [100.0] * 4)
    total = Concentration()
    steps = _follow(env)
    _step(steps, env, [True, True, True, True], [100.0, 100.0, 50.0, 100.0])
    _step(steps, env, [True, False, True, True], [100.0, 0.0, 50.0, 100.0])  # a teammate dies: 2 v 1 is not seen
    _step(steps, env, [True, False, False, True], [100.0, 0.0, 0.0, 100.0])
    total.add(steps.film(), env.batch.team, 2)
    report = total.report()
    assert _cell(report, "learner", "even")["into_dead"] == 50.0
    assert _cell(report, "learner", "outnumbered")["into_dead"] == 50.0
    assert _cell(report, "learner", "even")["into_survivors"] == 0.0


def test_report_and_flat_keys_are_deterministic_and_skip_cells_without_damage() -> None:
    env = _env([True] * 4, [100.0] * 4)
    total = Concentration()
    steps = _follow(env)
    _step(steps, env, [False, True, True, True], [0.0, 100.0, 100.0, 100.0])
    total.add(steps.film(), env.batch.team, 3)
    assert total.flat() == {"concentration_learner_even": 1.0}
    assert total.report()["schema_version"] == 1


def test_a_real_group_adds_the_same_damage_on_every_run() -> None:
    config = CONFIG
    sim, tables = _sim(), _tables()
    scripted = level1exam.scripted_benchmark
    tasks = level1exam.group_inputs([sim], config, 0, 1)
    sim_map, task_pair, group_seed = tasks
    knobs = level1exam.skill_knobs("mid", 1, group_seed)
    episode = Level1Episode((*knobs, *knobs), config.settings)
    total = Concentration()
    level1exam.play_group(
        sim_map, config, scripted, scripted, task_pair, episode, group_seed, tables, concentrated=total
    )
    report = total.report()
    assert report["schema_version"] == 1
    damage = sum(c["into_dead"] + c["into_survivors"] for s in report["sides"].values() for c in s.values())
    assert damage > 0.0
    again = Concentration()
    level1exam.play_group(
        sim_map, config, scripted, scripted, task_pair, episode, group_seed, tables, concentrated=again
    )
    assert json.dumps(again.report(), sort_keys=True) == json.dumps(report, sort_keys=True)


def _exam(config: Level1Config) -> dict[str, Any]:
    scripted = level1exam.scripted_benchmark
    report: dict[str, Any] = level1exam.run(
        scripted,
        warm_start=scripted,
        benchmark=scripted,
        regions=[_sim()],
        inference_p99_ms=0.5,
        config=config,
        episodes=12,
        elo_games=1,
        tables_for=lambda _m: _tables(),
    )
    return report


def test_the_exam_reports_the_damage_of_each_skill_setting_with_combat_on() -> None:
    with quick_compiles():
        on = _exam(CONFIG)["damage_concentration"]
    assert sorted(on) == sorted(level1exam.SETTINGS_SKILLS)
    assert all(v["schema_version"] == 1 for v in on.values())
    assert sum(c["into_dead"] for v in on.values() for s in v["sides"].values() for c in s.values()) > 0.0


def test_damage_into_an_enemy_that_died_and_respawned_in_the_same_step_counts_as_into_dead() -> None:
    env = _env([True] * 4, [100.0] * 4)
    total = Concentration()
    steps = _follow(env)
    _step(steps, env, [True, True, True, True], [100.0, 100.0, 70.0, 100.0])  # 30 taken
    # The killing shot and the respawn land in one step: the enemy is alive at full health again.
    _step(steps, env, [True, True, True, True], [100.0, 100.0, 100.0, 100.0], respawned=(2,))
    _step(steps, env, [True, True, True, True], [100.0, 100.0, 90.0, 100.0])  # 10 taken after the respawn
    total.add(steps.film(), env.batch.team, 2)
    cell = _cell(total.report(), "learner", "even")
    assert (cell["into_dead"], cell["into_survivors"]) == (100.0, 10.0)


def test_a_full_health_enemy_killed_and_respawned_in_one_step_counts_all_its_health_as_into_dead() -> None:
    env = _env([True] * 4, [100.0] * 4)
    total = Concentration()
    steps = _follow(env)
    _step(steps, env, [True, True, True, True], [100.0] * 4, respawned=(3,))
    total.add(steps.film(), env.batch.team, 2)
    cell = _cell(total.report(), "learner", "even")
    assert (cell["into_dead"], cell["into_survivors"]) == (100.0, 0.0)
