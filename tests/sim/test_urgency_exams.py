"""The level-0 exams judged at fixed urgencies: one result per urgency, a pass only at every urgency, and nothing
changed with the switch off."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest import mock

import jax
import numpy as np

from mapgen.sim.curriculum import ExamRule, StageDeclaration, StageMetric
from mapgen.sim.examcache import ScriptedReference
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.grenadestage import GrenadeEnvironment
from mapgen.sim.level0env import Level0Config, reset
from mapgen.sim.urgencyexam import URGENCIES, exam_at_urgencies

SMALL = Level0Config(batch=8, episode_seconds=1.0, map_seeds=2)


def _decl(main_metric: str | None = None) -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(name="t", features=mock.Mock(spec=Features)),
        0,
        (StageMetric("error", "Error", "lower", " units"),),
        (ExamRule("error", "scripted", 0.0),),
        (),
        main_metric=main_metric,
    )


def _split(error: float) -> dict[str, Any]:
    return {"policy": {"error": error}, "scripted": {"error": 10.0}, "spread": {"error": 0.0}}


def _exam(error: float, at: dict[str, float] | None = None) -> dict[str, Any]:
    exam: dict[str, Any] = {"training": _split(error), "holdout": _split(error)}
    if at is not None:
        exam["urgencies"] = {k: {"training": _split(v), "holdout": _split(v)} for k, v in at.items()}
    return exam


def _env(on: bool) -> Any:
    """A stage environment whose exam score is the scripted urgency of its episodes, so each result is traceable."""
    trainer = SimpleNamespace(
        config=SimpleNamespace(urgency=on), exam_urgency=None, env=SMALL, _scripted=ScriptedReference()
    )
    return SimpleNamespace(trainer=trainer, train_config=SMALL, _scripted=ScriptedReference())


def _run(env: Any) -> Any:
    def exam(_state: Any) -> dict[str, Any]:
        seen = env.trainer.exam_urgency
        value = -1.0 if seen is None else seen
        assert env.trainer.env.urgency_value == seen
        assert env.train_config.urgency_value == seen
        return {"training": _split(value), "holdout": _split(value)}

    return exam_at_urgencies(env, exam, None)


def test_with_the_switch_on_the_exam_has_one_result_per_urgency() -> None:
    env = _env(True)
    result = _run(env)
    assert sorted(result["urgencies"]) == ["0", "0.5", "1"]
    for urgency in URGENCIES:
        assert result["urgencies"][f"{urgency:g}"]["holdout"]["policy"]["error"] == urgency
    assert result["holdout"]["policy"]["error"] == -1.0
    assert env.trainer.exam_urgency is None
    assert env.train_config is SMALL


def test_with_the_switch_off_the_exam_json_has_no_urgencies() -> None:
    env = _env(False)
    result = _run(env)
    assert "urgencies" not in result
    assert json.dumps(result, sort_keys=True) == json.dumps(
        {"training": _split(-1.0), "holdout": _split(-1.0)}, sort_keys=True
    )


def test_two_runs_give_the_same_bytes() -> None:
    a = json.dumps(_run(_env(True)), sort_keys=True)
    b = json.dumps(_run(_env(True)), sort_keys=True)
    assert a == b


def test_the_scripted_scores_are_kept_apart_for_each_urgency() -> None:
    env = _env(True)
    own = env.trainer._scripted
    _run(env)
    assert env.trainer._scripted is own
    assert len({id(pair[0]) for pair in env._urgency_caches.values()}) == len(URGENCIES)
    assert own not in [pair[0] for pair in env._urgency_caches.values()]


def test_the_replay_of_the_last_exam_is_the_drawn_urgency_one() -> None:
    env = _env(True)
    env._played = "drawn"

    def exam(_state: Any) -> dict[str, Any]:
        env._played = f"urgency {env.trainer.exam_urgency}"
        return {"training": _split(0.0), "holdout": _split(0.0)}

    exam_at_urgencies(env, exam, None)
    assert env._played == "urgency None"


def test_the_grenade_stage_is_not_judged_at_fixed_urgencies() -> None:
    env = _env(True)
    env.judged_at_urgencies = False
    assert "urgencies" not in _run(env)
    assert GrenadeEnvironment.judged_at_urgencies is False


def test_the_stage_fails_when_it_fails_at_one_urgency_only() -> None:
    decl = _decl()
    warm = _exam(9.0)
    everywhere = _exam(5.0, {"0": 5.0, "0.5": 5.0, "1": 5.0})
    one_bad = _exam(5.0, {"0": 5.0, "0.5": 5.0, "1": 12.0})
    assert decl.urgency_margins(everywhere, warm) == {"0": 5.0, "0.5": 5.0, "1": 5.0}
    bad = decl.urgency_margins(one_bad, warm)["1"]
    good = decl.rank(everywhere, warm)
    worst = decl.rank(one_bad, warm)
    assert bad is not None
    assert bad < 0
    assert good is not None
    assert worst is not None
    assert good > 0
    assert worst < 0
    assert decl.passes(everywhere, warm)
    assert not decl.passes(one_bad, warm)


def test_an_exam_without_urgencies_is_judged_as_before() -> None:
    decl = _decl()
    assert decl.urgency_margins(_exam(5.0), _exam(9.0)) == {}
    assert decl.rank(_exam(5.0), _exam(9.0)) == decl.rank(_exam(5.0, {}), _exam(9.0))


def test_a_fixed_urgency_gives_every_episode_that_urgency_and_no_other_draw_moves() -> None:
    drawn, _ = reset(jax.random.key(3), replace(SMALL, urgency=True))
    fixed, obs = reset(jax.random.key(3), replace(SMALL, urgency=True, urgency_value=0.5))
    assert np.asarray(fixed.urgency).tolist() == [0.5] * SMALL.batch
    assert np.asarray(obs.urgency).tolist() == [0.5] * SMALL.batch
    np.testing.assert_allclose(np.asarray(fixed.route), np.asarray(drawn.route), rtol=1e-6, atol=1e-4)
    off, _ = reset(jax.random.key(3), replace(SMALL, urgency_value=0.5))
    assert off.urgency is None
