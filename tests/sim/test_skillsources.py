"""Skill sources: the declaration of each level-0 skill and aggregate, and which finished sources a stage rehearses."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest

from mapgen.sim.curriculum import LEVEL0, OUTCOME_TERMS
from mapgen.sim.curriculum_trainer import CurriculumTrainer
from mapgen.sim.skillsources import (
    LEVEL0_SOURCES,
    MAX_REHEARSED,
    SkillSource,
    rehearsed_sources,
    source_named,
    source_of_stage,
)
from tests.sim.test_curriculum_trainer import EVERY, _stage, _status
from tests.sim.test_rehearsal import Rehearsed

NAMES = [s.name for s in LEVEL0_SOURCES]


def test_level0_declares_the_ten_stages_of_the_design_in_training_order() -> None:
    assert [(s.name, s.kind, s.group) for s in LEVEL0_SOURCES] == [
        ("walk", "skill", "movement"),
        ("ladders", "skill", "movement"),
        ("movement", "aggregate", "movement"),
        ("turn", "skill", "aim"),
        ("static-fire", "skill", "aim"),
        ("track", "skill", "aim"),
        ("aim", "aggregate", "aim"),
        ("move-and-shoot", "aggregate", "move-and-shoot"),
        ("positional", "single", "positional"),
        ("grenades", "single", "grenades"),
    ]


def test_each_aggregate_retests_the_sources_of_its_group() -> None:
    members = {s.name: s.members for s in LEVEL0_SOURCES if s.kind == "aggregate"}
    assert members == {
        "movement": ("walk", "ladders"),
        "aim": ("turn", "static-fire", "track"),
        "move-and-shoot": ("movement", "aim"),
    }


def test_every_source_pays_outcome_terms_only_and_a_built_one_pays_some() -> None:
    for source in LEVEL0_SOURCES:
        assert set(source.rewards) <= set(OUTCOME_TERMS), source.name
        if source.stage is not None:
            assert source.rewards, source.name
    assert source_named("walk").rewards == ("goal", "time", "fall")
    assert source_named("positional").rewards == ("hit", "taken", "against_order", "carried_out")


def test_each_built_source_is_served_by_one_level0_stage() -> None:
    stages = [s.stage for s in LEVEL0_SOURCES if s.stage is not None]
    assert sorted(stages) == sorted(d.name for d in LEVEL0)
    assert source_of_stage("level0-1-movement") == source_named("movement")
    assert source_of_stage("level0-5-grenades") == source_named("grenades")
    assert source_of_stage("level1-1-one-v-one") is None


@pytest.mark.parametrize(
    ("rewards", "stage", "members", "kind"),
    [
        (("path_error",), None, (), "skill"),  # a process term
        ((), "level0-1-movement", (), "skill"),  # a built source that pays nothing
        (("goal",), None, (), "aggregate"),  # an aggregate without members
        (("goal",), None, ("walk",), "skill"),  # a skill with members
    ],
)
def test_a_malformed_declaration_is_refused(
    rewards: tuple[str, ...], stage: str | None, members: tuple[str, ...], kind: Literal["skill", "aggregate", "single"]
) -> None:
    with pytest.raises(ValueError, match="source 'x'"):
        SkillSource("x", kind, "g", rewards, stage, members)


@pytest.mark.parametrize(
    ("current", "expected"),
    [
        ("walk", ()),
        ("ladders", ("walk",)),
        ("movement", ("walk", "ladders")),
        ("turn", ("movement",)),
        ("static-fire", ("movement", "turn")),
        ("track", ("movement", "turn", "static-fire")),
        ("aim", ("movement", "turn", "static-fire", "track")),
        ("move-and-shoot", ("movement", "aim")),
        ("positional", ("movement", "aim", "move-and-shoot")),
        ("grenades", ("movement", "aim", "move-and-shoot", "positional")),
    ],
)
def test_a_stage_rehearses_the_finished_aggregates_and_its_own_group_finished_skills(
    current: str, expected: tuple[str, ...]
) -> None:
    finished = NAMES[: NAMES.index(current)]
    assert rehearsed_sources(current, finished) == expected
    assert len(expected) <= MAX_REHEARSED


def test_a_source_that_did_not_finish_is_not_rehearsed() -> None:
    finished = ["walk", "movement", "turn", "track"]  # ladders, static-fire failed
    assert rehearsed_sources("aim", finished) == ("movement", "turn", "track")


def test_the_trainer_rehearses_the_stages_of_the_drawn_sources_only(tmp_path: Path) -> None:
    sources = (
        SkillSource("one", "skill", "first", ("goal",), "one"),
        SkillSource("two", "skill", "second", ("hit",), "two"),
        SkillSource("three", "skill", "second", ("hit",), "three"),
    )
    passing = [0.5, 0.75, 0.9375, 0.875, 0.90625]
    envs = {name: Rehearsed(list(passing)) for name in ("one", "two", "three")}
    stages = (_stage("one"), _stage("two", "one"), _stage("three", "two"))
    CurriculumTrainer(
        tmp_path, envs, stages=stages, checkpoint_every=EVERY, rehearsal_share=0.25, skill_sources=sources
    ).run()
    status = _status(tmp_path)
    assert status["two"]["passed"]
    # "one" is a finished skill of another group, not an aggregate: only "two" is rehearsed.
    assert envs["three"].sets == [(0.25, 1)]
    assert status["three"]["rehearsal"]["stages"] == ["two"]
