"""The stages of the level-0 skills: what they draw, pay and examine, and that one trains, saves and resumes."""

from __future__ import annotations

from collections import Counter
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import episodetable, level0env, level0weapons, skillexam
from mapgen.sim.curriculum import LEVEL0, OUTCOME_TERMS, WALK_KINDS
from mapgen.sim.curriculum_run import stages_for
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0skills import SKILLS
from mapgen.sim.movementexam import terrain_kinds
from mapgen.sim.skillsources import LEVEL0_SOURCES, source_named
from mapgen.sim.skillstage import SkillEnvironment
from mapgen.sim.trainer import TrainConfig
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_movementexam import _maps

DECLARED = {s.name: s for s in LEVEL0}
TINY: dict[str, Any] = {
    "orders": True,
    "falling": True,
    "hidden": 8,
    "rollout_episodes": 8,
    "exam_episodes": 16,
}


@pytest.mark.parametrize("name", sorted(SKILLS))
def test_a_skill_pays_the_outcomes_its_source_declares(name: str) -> None:
    paid = set(SKILLS[name].rewards)
    assert paid == set(source_named(name).rewards)
    assert paid <= set(OUTCOME_TERMS)


def test_the_ladder_stage_needs_ladder_training() -> None:
    skills = [s.stage for s in LEVEL0_SOURCES if s.kind == "skill"]
    config = TrainConfig(curriculum="level0", orders=True, fixed_weapon=True)
    with_ladders = [
        s.name for s in stages_for(config.model_copy(update={"ladder_training": True})) if s.level == LEVEL0[0].level
    ]
    assert with_ladders == [s.name for s in LEVEL0]
    assert set(skills) <= set(with_ladders)
    without = [s.name for s in stages_for(config) if s.level == LEVEL0[0].level]
    assert without == [n for n in with_ladders if n != "level0-ladders"]


def test_the_walking_stage_draws_each_terrain_kind_in_an_equal_share() -> None:
    skill = SKILLS["walk"]
    config = skill.stage_environment(Level0Config(batch=512, rays=0, falling=True, fixed_maps=_maps()))
    state, _ = skillexam.reset(jax.random.key(3), skill, config)
    # A route is named after the hardest kind on its way to the goal, so a walk that starts flat can count as another.
    counts = Counter(terrain_kinds(state, config))
    assert set(counts) == set(WALK_KINDS)
    assert min(counts.values()) >= 0.15 * config.batch
    follows = np.asarray(state.follow_up) != level0env.FOLLOW_NONE
    assert 0.18 < follows.mean() < 0.32


def test_a_firing_exam_sorts_its_episodes_by_weapon_class() -> None:
    config = SKILLS["static-fire"].stage_environment(
        Level0Config(batch=64, rays=0, falling=True, target_health=True, episode_loadout=True, weapon_draw=True)
    )
    state, _ = skillexam.reset(jax.random.key(3), SKILLS["static-fire"], config)
    classes = skillexam.by_class(state, config)
    assert (np.sum(list(classes.values()), axis=0) == 1).all()
    assert state.loadout_ammo is not None
    drawn = level0weapons.catalogue_weapons()[int(np.asarray(state.loadout_ammo)[0])]
    assert drawn in level0weapons.class_members(next(name for name, episodes in classes.items() if episodes[0]))


def test_the_mixed_movement_stage_pools_the_terrain_and_the_walking_stage_judges_each_kind() -> None:
    kinds = (*WALK_KINDS, "ladder")
    values = {"reach_rate": 0.9, "time": 3.0, "fall_health": 0.0}
    good = {f"{name}_{kind}": value for kind in kinds for name, value in values.items()} | values
    good |= {f"episodes_{kind}": 200.0 for kind in kinds} | {"episodes": 1000.0}

    def exam(**worse: float) -> dict[str, Any]:
        holdout = {"policy": good | worse, "scripted": good, "spread": {}}
        return {"holdout": holdout, "training": {"policy": {"return": 1.0}, "scripted": {"return": 0.0}}}

    def failed(stage: str, played: dict[str, Any]) -> list[str]:
        results = DECLARED[stage].rule_results(played, None)
        return [r["metric"] for r in results if r["gate"] and r.get("ok") is False]

    # One kind far behind: the skill's exam, which runs again on the mixed stage's checkpoint, names it.
    one_kind = exam(reach_rate_drop=0.5)
    assert failed("level0-1-movement", one_kind) == []
    assert failed("level0-walk", one_kind) == ["reach_rate_drop"]
    assert failed("level0-1-movement", exam(reach_rate=0.5)) == ["reach_rate"]


def _table(**numbers: list[float]) -> episodetable.Table:
    values = {name: np.asarray(value, float) for name, value in numbers.items()}
    return values, {"near": np.array([True, True, True, False]), "far": np.array([False, False, False, True])}


def test_an_exam_compares_the_two_bots_episode_by_episode() -> None:
    learner = _table(kill_rate=[1, 0, 1, np.nan], time=[1.0, 2.0, 3.0, 4.0])
    reference = _table(kill_rate=[1, 1, 1, np.nan], time=[1.5, 2.5, 3.5, 4.5])
    entry = episodetable.entry(learner, reference, {"kill_rate": 0.5})
    assert entry["policy"]["episodes"] == 4.0
    assert entry["policy"]["episodes_near"] == 3.0
    assert entry["policy"]["kill_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert "kill_rate_far" not in entry["policy"]
    assert entry["scripted"]["time_near"] == 2.5
    # The same gap in every episode has no error, however much the episodes differ from each other.
    assert entry["se"]["time_near"] == 0.0
    assert entry["se"]["kill_rate"] == pytest.approx(np.std([0, -1, 0], ddof=1) / 3**0.5)
    assert entry["spread"] == {"kill_rate": pytest.approx(0.1667, abs=1e-4)}


def _without_values(result: dict[str, Any]) -> dict[str, Any]:
    return {split: {who: sorted(part) for who, part in result[split].items()} for split in ("training", "holdout")}


def test_a_skill_stage_trains_saves_resumes_and_sits_its_exam() -> None:
    with quick_compiles():
        env = SkillEnvironment(TrainConfig(**TINY), "turn")
        state = env.start(None)
        new = env.step(state, 0)
        moved = [
            not np.array_equal(a, b)
            for a, b in zip(jax.tree.leaves(state.params), jax.tree.leaves(new.params), strict=True)
        ]
        assert any(moved)
        saved = env.save(new)
        again = env.start(saved)
        assert again.step == 1
        # The same weights and optimiser state: only the order of the names in the file can differ.
        assert jax.tree.all(jax.tree.map(np.array_equal, (again.params, again.opt_state), (new.params, new.opt_state)))
        exam = env.exam(new)
    declared = DECLARED["level0-turn"]
    for split in ("training", "holdout"):
        policy, scripted, errors = (exam[split][k] for k in ("policy", "scripted", "se"))
        assert {m.key for m in declared.metrics} <= set(policy)
        # Every rule number with two or more episodes has its standard error.
        judged = {r.metric for r in declared.rules if r.count_key is None or policy.get(r.count_key, 0.0) >= 2.0}
        assert judged
        assert judged <= set(errors)
        assert policy["episodes"] == 16.0
        # The reference turns onto nearly every point, so a network that has learned nothing is behind it.
        assert scripted["on_point_rate"] > 0.9
        assert scripted["on_point_rate"] > policy["on_point_rate"]
    assert _without_values(exam) == _without_values(env.examine(saved))
    # Too few episodes: the rules are not measured, so the stage does not pass.
    assert not declared.passes(exam, None)
