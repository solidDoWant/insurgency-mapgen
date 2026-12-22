"""Every metric that a curriculum stage declares comes out of its exam, and can change.

A stage names its metrics, its main metric and the metrics and counts of its rules as text. A name that no exam gives
is a rule that judges nothing. A metric with one value for every player is a rule that nobody can fail. Two metrics
that always agree are one measurement under two names. So each stage's own exam runs here at a tiny size with the
switches of the gate run, on small maps that have every kind of ground and sight, and with other players in the
learner's place."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import aimexam, curriculum_run, level0env, preflight
from mapgen.sim.curriculum import CURRICULUM, FALL_HEALTH_CASES, LEVEL0_MOVEMENT, LEVEL1, StageDeclaration
from mapgen.sim.level2stage import LEVEL2
from tests.sim.declared_metrics import (
    DESIGNED,
    FILES,
    NOT_DESIGNED,
    SETTINGS,
    STAGES,
    check_exam,
    exams_of,
    fixed,
    missing,
    twins,
)

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


@pytest.mark.parametrize("name", FILES[Path(__file__).name])
def test_the_exam_gives_every_declared_metric_and_each_can_change(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_exam(name, tmp_path, monkeypatch)


def test_one_file_plays_the_exam_of_each_designed_stage_and_a_run_waits_for_all_of_them() -> None:
    assert sorted(name for names in FILES.values() for name in names) == sorted(DESIGNED)
    folder = Path(__file__).parent
    assert {path.name for path in folder.glob("test_declared_metrics*.py")} == set(FILES)
    assert {f"tests/sim/{name}" for name in FILES} <= set(preflight.CHECKS)


@pytest.mark.parametrize("name", DESIGNED)
def test_a_stage_has_a_rule_that_can_fail_it_and_every_rule_judges_a_declared_metric(name: str) -> None:
    stage = STAGES[name]
    declared = {m.key for m in stage.metrics}
    assert any(rule.gate and not rule.unused for rule in stage.rules)
    assert {rule.metric for rule in stage.rules} <= declared
    assert stage.main_metric in declared


def test_only_stages_above_level_0_wait_for_their_design() -> None:
    waiting = {s.name: s for s in (*CURRICULUM, *LEVEL2) if s.name in NOT_DESIGNED}
    assert set(waiting) == NOT_DESIGNED
    assert all(s.level > 0 for s in waiting.values())
    # A level-1 stage that has rules is designed: it leaves the list.
    assert not [s.name for s in LEVEL1 if s.rules]


def test_a_run_whose_bots_can_fall_is_judged_on_the_health_its_falls_cost() -> None:
    movement = LEVEL0_MOVEMENT.name
    without = curriculum_run.stages_for(SETTINGS.model_copy(update={"falling": False, "target_fires": False}))
    cases = {f"fall_health_{case}" for case in FALL_HEALTH_CASES}
    assert cases <= {r.metric for r in STAGES[movement].rules if r.gate}
    assert not cases & {r.metric for s in without if s.name == movement for r in s.rules}


def test_the_aim_exam_counts_only_targets_that_are_really_above_or_below() -> None:
    heights = np.array([0.0, 0.0, aimexam.VERTICAL_GAP, -aimexam.VERTICAL_GAP, -500.0])
    bot = np.zeros((1, len(heights), 3))
    nowhere = level0env.Observation(**dict.fromkeys(level0env.Observation._fields))
    target = bot + heights[None, :, None] * np.array([0.0, 0.0, 1.0])
    seen = nowhere._replace(position=bot, target_position=target)
    nothing: Any = None
    played = level0env.Rollout(seen, nothing, nothing, nothing)
    counts = {kind: int(aimexam.of_kind(played, kind).sum()) for kind in aimexam.KINDS}
    assert counts == {"static": 5, "moving": 5, "above": 1, "below": 2}
    # The scores of a kind come from its own episodes alone.
    below = np.asarray(aimexam.kind_only(played, "below").observations.target_position)
    assert (below[0, :, 2] <= -aimexam.VERTICAL_GAP).all()
    assert below.shape == (1, 2, 3)


def test_a_run_with_orders_has_no_rule_on_the_reloads_that_its_orders_start() -> None:
    name = "level0-3-move-and-shoot"
    without = {s.name: s for s in curriculum_run.stages_for(SETTINGS.model_copy(update={"orders": False}))}
    assert "bad_reload_seconds" in {r.metric for r in without[name].rules}
    assert "bad_reload_seconds" not in {m.key for m in STAGES[name].metrics} | {r.metric for r in STAGES[name].rules}


@pytest.fixture(scope="module")
def throws(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[StageDeclaration, list[dict[str, Any]]]]:
    """The grenade stage, whose exam compiles no step."""
    name = next(n for n in DESIGNED if "grenades" in n)
    with pytest.MonkeyPatch.context() as patch:
        yield STAGES[name], exams_of(name, tmp_path_factory.mktemp("throws"), patch)


def test_a_name_that_no_exam_gives_is_found(throws: tuple[StageDeclaration, list[dict[str, Any]]]) -> None:
    stage, exams = throws
    assert missing(replace(stage, main_metric="error_open_frag"), exams[0]) == {"error_open_frag"}
    first = stage.rules[0]
    for change in ({"metric": "success_frag"}, {"count_key": "throws_frag"}, {"sample_key": "few_throws"}):
        wrong = replace(first, **change)  # type: ignore[arg-type]
        assert missing(replace(stage, rules=(wrong,)), exams[0]) == set(change.values())


def test_a_metric_that_never_moves_and_a_metric_that_copies_another_are_found(
    throws: tuple[StageDeclaration, list[dict[str, Any]]],
) -> None:
    stage, exams = throws
    one, two = stage.metrics[0].key, stage.metrics[1].key
    for exam in exams:
        for split in ("training", "holdout"):
            exam[split] = {
                "policy": {**exam[split]["policy"], one: 0.5},
                "spread": {**exam[split]["spread"], one: 0.0},
            }
    assert fixed(stage, exams) == {one}
    for exam in exams:
        for split in ("training", "holdout"):
            for who in ("policy", "spread"):
                exam[split][who][one] = exam[split][who][two]
    assert (one, two) in twins(stage, exams)
