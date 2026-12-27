"""The level-0 exams on the held-out weapons: each exam plays one held-out weapon, a stage passes only when it passes
on every one, and the report has a row per weapon."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest import mock

import jax
import numpy as np
import pytest

from mapgen.sim import level0draw, level0weapons, weapon_stats
from mapgen.sim.curriculum import ExamRule, StageDeclaration, StageMetric
from mapgen.sim.examcache import ScriptedReference
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.level0env import Level0Config, Level0EnvError, _weapon_draws, reset, rollout, scripted_policy
from mapgen.sim.weaponexam import exam_on_classes, exam_on_weapons

HELD_OUT = ("weapon_l85a2", "weapon_sr25", "weapon_mk46", "weapon_p90", "weapon_kar98", "weapon_m590")
NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
SMALL = Level0Config(
    batch=8,
    episode_seconds=1.0,
    knob_ranges=NO_ERROR,
    guns="full",
    map_seeds=1,
    target_health=True,
    episode_loadout=True,
    weapon_draw=True,
)


def _decl() -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(name="t", features=mock.Mock(spec=Features)),
        0,
        (StageMetric("error", "Error", "lower", " units"),),
        (ExamRule("error", "scripted", 0.0),),
        (),
    )


def _split(error: float) -> dict[str, Any]:
    return {"policy": {"error": error}, "scripted": {"error": 10.0}, "spread": {"error": 0.0}}


def _exam(error: float, on: dict[str, float] | None = None) -> dict[str, Any]:
    exam: dict[str, Any] = {"training": _split(error), "holdout": _split(error)}
    if on is not None:
        exam["weapons"] = {k: {"training": _split(v), "holdout": _split(v)} for k, v in on.items()}
    return exam


def _env(on: bool = True) -> Any:
    config = SMALL if on else replace(SMALL, weapon_draw=False)
    trainer = SimpleNamespace(env=config, _scripted=ScriptedReference())
    return SimpleNamespace(trainer=trainer, train_config=config, _scripted=ScriptedReference())


def _run(env: Any) -> dict[str, Any]:
    def exam(_state: Any) -> dict[str, Any]:
        weapon = env.trainer.env.exam_weapon
        assert env.train_config.exam_weapon == weapon
        value = float(HELD_OUT.index(weapon)) if weapon else -1.0
        return {"training": _split(value), "holdout": _split(value)}

    return exam_on_weapons(env, exam, None)


def test_the_exam_plays_each_held_out_weapon_and_the_scripted_benchmark_the_same_one() -> None:
    env = _env()
    result = _run(env)
    assert list(result["weapons"]) == list(HELD_OUT)
    for i, weapon in enumerate(HELD_OUT):
        assert result["weapons"][weapon]["holdout"]["policy"]["error"] == float(i)
        assert result["weapons"][weapon]["holdout"]["scripted"]["error"] == 10.0
    assert env.trainer.env.exam_weapon is None
    assert env.train_config.exam_weapon is None


def test_without_the_draw_the_exam_has_no_weapons() -> None:
    assert _run(_env(on=False)) == {}


def test_the_scripted_scores_are_kept_apart_for_each_weapon() -> None:
    env = _env()
    own = env.trainer._scripted
    _run(env)
    assert env.trainer._scripted is own
    assert len({id(pair[0]) for pair in env._weapon_caches.values()}) == len(HELD_OUT)
    assert own not in [pair[0] for pair in env._weapon_caches.values()]


def test_two_runs_give_the_same_bytes() -> None:
    assert json.dumps(_run(_env()), sort_keys=True) == json.dumps(_run(_env()), sort_keys=True)


def test_the_stage_fails_when_one_held_out_weapon_fails_and_the_report_has_a_row_for_each() -> None:
    decl = _decl()
    warm = _exam(9.0)
    good = dict.fromkeys(HELD_OUT, 5.0)
    everywhere = _exam(5.0, good)
    one_bad = _exam(5.0, {**good, "weapon_p90": 12.0})
    assert decl.passes(everywhere, warm)
    assert not decl.passes(one_bad, warm)
    assert not decl.meets_rules(one_bad, warm)
    rows = decl.weapon_rows(one_bad, warm)
    assert [r["weapon"] for r in rows] == sorted(HELD_OUT)
    by_weapon = {r["weapon"]: r for r in rows}
    assert by_weapon["weapon_p90"] == {
        "weapon": "weapon_p90",
        "metric": "error",
        "learner": 12.0,
        "benchmark": 10.0,
        "passed": False,
    }
    assert [r["passed"] for r in rows] == [w != "weapon_p90" for w in sorted(HELD_OUT)]
    good_rank, bad_rank = decl.rank(everywhere, warm), decl.rank(one_bad, warm)
    assert good_rank is not None
    assert bad_rank is not None
    assert good_rank > 0 > bad_rank


def test_an_exam_without_weapons_is_judged_as_before() -> None:
    decl = _decl()
    assert decl.weapon_margins(_exam(5.0), _exam(9.0)) == {}
    assert decl.weapon_rows(_exam(5.0), _exam(9.0)) == []


def test_an_episode_plays_the_exam_weapon_with_the_draws_factors_and_the_target_keeps_its_own() -> None:
    drawn, _ = reset(jax.random.key(3), SMALL)
    doc = weapon_stats.load()
    for weapon in HELD_OUT:
        held, _ = reset(jax.random.key(3), replace(SMALL, exam_weapon=weapon))
        row = level0weapons.catalogue_index(weapon)
        assert np.asarray(held.loadout_ammo).tolist() == [row] * SMALL.batch
        assert row >= len(level0weapons.pool().weapons)
        raw = weapon_stats.raw_values(doc, weapon_stats.configure(doc, weapon))
        for i in range(SMALL.batch):
            expected = level0draw.apply_factors(raw, np.asarray(held.weapon_factors[i]))
            assert int(held.drawn_gun_table.magazine[i, 0]) == expected["magazine"]
            assert float(held.drawn_gun_table.rack[i, 0]) == pytest.approx(expected["rack"], rel=1e-5)
    assert not set(np.asarray(drawn.loadout_ammo).tolist()) & set(range(len(level0weapons.pool().weapons), 99))


def test_the_exam_weapon_replaces_the_learners_weapon_only() -> None:
    key = jax.random.key(3)
    drawn = _weapon_draws(SMALL, key)
    assert drawn is not None
    (index, factors), (target, target_factors) = drawn
    for weapon in HELD_OUT:
        fixed = _weapon_draws(replace(SMALL, exam_weapon=weapon), key)
        assert fixed is not None
        (held, held_factors), (held_target, held_target_factors) = fixed
        assert np.asarray(held).tolist() == [level0weapons.catalogue_index(weapon)] * SMALL.batch
        assert not np.array_equal(np.asarray(held), np.asarray(index))
        assert np.asarray(held_factors).tobytes() == np.asarray(factors).tobytes()
        assert np.asarray(held_target).tobytes() == np.asarray(target).tobytes()
        assert np.asarray(held_target_factors).tobytes() == np.asarray(target_factors).tobytes()


def test_the_learner_reads_the_exam_weapons_stat_vector() -> None:
    a, _ = reset(jax.random.key(3), replace(SMALL, exam_weapon="weapon_p90"))
    b, _ = reset(jax.random.key(3), replace(SMALL, exam_weapon="weapon_mk46"))
    assert np.asarray(a.loadout_weapon).tobytes() != np.asarray(b.loadout_weapon).tobytes()
    magazine = weapon_stats.LAYOUT.index("magazine")
    assert float(a.loadout_weapon[0, magazine]) != float(b.loadout_weapon[0, magazine])


def test_the_exam_weapon_must_be_a_held_out_one() -> None:
    with pytest.raises(Level0EnvError):
        replace(SMALL, exam_weapon=level0weapons.pool().weapons[0])
    with pytest.raises(Level0EnvError):
        replace(SMALL, exam_weapon="weapon_nothing")


def test_an_episode_waits_the_exam_weapons_rack_time() -> None:
    config = replace(SMALL, exam_weapon="weapon_mk46")
    assert config.played_seconds == pytest.approx(SMALL.episode_seconds + level0weapons.rack_seconds("weapon_mk46"))
    assert config.played_seconds != SMALL.played_seconds


def test_a_scripted_rollout_plays_on_a_held_out_weapon() -> None:
    config = replace(SMALL, exam_weapon="weapon_p90", batch=4)
    played = rollout(jax.random.key(5), config, scripted_policy)
    assert np.isfinite(np.asarray(played.rewards)).all()


def test_the_stage_page_has_a_row_for_each_weapon_with_both_scores_and_the_verdict() -> None:
    from mapgen.report.site import _weapon_table  # noqa: PLC0415

    rows = _decl().weapon_rows(_exam(5.0, {**dict.fromkeys(HELD_OUT, 5.0), "weapon_sr25": 12.0}), _exam(9.0))
    table = _weapon_table(rows)
    assert table.count("<tr><td>weapon_") == len(HELD_OUT)
    assert '<tr><td>weapon_sr25</td><td class="num">12</td><td class="num">10</td><td>does not pass</td></tr>' in table
    assert '<tr><td>weapon_p90</td><td class="num">5</td><td class="num">10</td><td>passes</td></tr>' in table


GROUPS = ("rifle", "bolt", "shotgun", "smg", "lmg")


def _class_group(index: int) -> str:
    doc = weapon_stats.load()
    return level0draw.group_of(doc["weapons"][level0weapons.pool().weapon_at(index)]["class"])


def _run_classes(env: Any) -> dict[str, Any]:
    def exam(_state: Any) -> dict[str, Any]:
        group = env.trainer.env.exam_class
        assert env.train_config.exam_class == group
        value = float(GROUPS.index(group))
        return {"training": _split(value), "holdout": _split(value)}

    return exam_on_classes(env, exam, None)


def test_the_exam_plays_each_weapon_class_and_the_scripted_benchmark_the_same_one() -> None:
    env = _env()
    result = _run_classes(env)
    assert list(result["classes"]) == list(GROUPS)
    for i, group in enumerate(GROUPS):
        assert result["classes"][group]["holdout"]["policy"]["error"] == float(i)
        assert result["classes"][group]["holdout"]["scripted"]["error"] == 10.0
    assert env.trainer.env.exam_class is None
    assert env.train_config.exam_class is None
    assert len({id(pair[0]) for pair in env._class_caches.values()}) == len(GROUPS)


def test_without_the_draw_the_exam_has_no_classes() -> None:
    assert _run_classes(_env(on=False)) == {}


def test_two_class_exam_runs_give_the_same_bytes() -> None:
    assert json.dumps(_run_classes(_env()), sort_keys=True) == json.dumps(_run_classes(_env()), sort_keys=True)


def test_one_failing_rare_class_fails_the_stage_and_the_report_has_a_row_for_each_class() -> None:
    decl = _decl()
    warm = _exam(9.0)
    good = dict.fromkeys(GROUPS, 5.0)

    def with_classes(values: dict[str, float]) -> dict[str, Any]:
        exam = _exam(5.0)
        exam["classes"] = {k: {"training": _split(v), "holdout": _split(v)} for k, v in values.items()}
        return exam

    everywhere = with_classes(good)
    one_bad = with_classes({**good, "shotgun": 12.0})
    assert decl.passes(everywhere, warm)
    assert not decl.passes(one_bad, warm)
    # A class the exam could not score (no learner value) has no margin, and a class with no margin never passes.
    unscored = with_classes(good)
    no_value = {"policy": {}, "scripted": {"error": 10.0}, "spread": {"error": 0.0}}
    unscored["classes"]["lmg"] = {"training": no_value, "holdout": no_value}
    assert decl.class_margins(unscored, warm)["lmg"] is None
    assert not decl.passes(unscored, warm)
    rows = decl.class_rows(one_bad, warm)
    assert [r["class"] for r in rows] == sorted(GROUPS)
    assert {r["class"]: r["passed"] for r in rows} == {g: g != "shotgun" for g in GROUPS}
    shotgun = next(r for r in rows if r["class"] == "shotgun")
    assert (shotgun["learner"], shotgun["benchmark"]) == (12.0, 10.0)
    rank_good, rank_bad = decl.rank(everywhere, warm), decl.rank(one_bad, warm)
    assert rank_good is not None
    assert rank_bad is not None
    assert rank_good > 0 > rank_bad
    assert decl.class_rows(_exam(5.0), warm) == []


def test_every_episode_of_a_class_exam_plays_a_weapon_of_that_class() -> None:
    for group in GROUPS:
        drawn = _weapon_draws(replace(SMALL, batch=32, exam_class=group), jax.random.key(3))
        assert drawn is not None
        seen = np.asarray(drawn[0][0]).tolist()
        assert {_class_group(i) for i in seen} == {group}
        assert {level0weapons.pool().weapon_at(i) for i in seen} <= set(level0weapons.class_members(group))


def test_a_class_exam_keeps_the_factors_and_the_targets_draw_of_the_training_draw() -> None:
    key = jax.random.key(3)
    drawn = _weapon_draws(SMALL, key)
    assert drawn is not None
    (_, factors), target = drawn
    for group in GROUPS:
        held = _weapon_draws(replace(SMALL, exam_class=group), key)
        assert held is not None
        (_, held_factors), held_target = held
        assert np.asarray(held_factors).tobytes() == np.asarray(factors).tobytes()
        assert np.asarray(held_target[0]).tobytes() == np.asarray(target[0]).tobytes()


def test_an_exam_class_must_be_a_group_and_cannot_join_an_exam_weapon() -> None:
    with pytest.raises(Level0EnvError):
        replace(SMALL, exam_class="pistol")
    with pytest.raises(Level0EnvError):
        replace(SMALL, exam_class="lmg", exam_weapon="weapon_p90")


def test_a_class_exam_waits_the_mean_rack_time_of_its_class() -> None:
    config = replace(SMALL, exam_class="bolt")
    members = level0weapons.class_members("bolt")
    mean = float(
        np.mean([float(level0weapons.catalogue().guns.rack[level0weapons.catalogue_index(w)]) for w in members])
    )
    assert config.played_seconds == pytest.approx(SMALL.episode_seconds + mean)


def test_the_stage_page_has_a_class_table_with_both_scores_and_the_verdict() -> None:
    from mapgen.report.site import _weapon_table  # noqa: PLC0415

    rows = [
        {"class": "bolt", "metric": "error", "learner": 12.0, "benchmark": 10.0, "passed": False},
        {"class": "lmg", "metric": "error", "learner": 5.0, "benchmark": 10.0, "passed": True},
    ]
    table = _weapon_table(rows, "class")
    assert "<th>Class</th>" in table
    assert '<tr><td>bolt</td><td class="num">12</td><td class="num">10</td><td>does not pass</td></tr>' in table
    assert '<tr><td>lmg</td><td class="num">5</td><td class="num">10</td><td>passes</td></tr>' in table
