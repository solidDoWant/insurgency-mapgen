"""A curriculum stage with a drawn weapon moves its training draw toward the class that lags in the per-class exam."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mapgen.sim.curriculum import ExamRule, StageDeclaration, StageMetric
from mapgen.sim.curriculum_trainer import CurriculumTrainer
from mapgen.sim.examcache import ScriptedReference
from mapgen.sim.features import CurriculumStage
from mapgen.sim.level0draw import GROUPS
from mapgen.sim.level0env import Level0Config
from mapgen.sim.rehearsal import Rehearsing

EVERY = 2
THRESHOLD = 0.8
DRAWN = Level0Config(batch=8, guns="full", target_health=True, episode_loadout=True, weapon_draw=True)


@dataclass
class DrawnStage(Rehearsing):
    """A stage that plays a drawn weapon: its exam of one class scores `lagging` (the others score 0.9), and each
    training step notes the draw shares it trained on."""

    lagging: str = "shotgun"
    seen: list[tuple[float, ...] | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.trainer = SimpleNamespace(env=DRAWN, config=SimpleNamespace(urgency=False), _scripted=ScriptedReference())
        self.train_config = DRAWN

    def start(self, checkpoint: bytes | None) -> Any:
        return {"steps": 0 if checkpoint is None else json.loads(checkpoint)["steps"]}

    def step(self, state: Any, step: int) -> Any:
        self.seen.append(self.draw_shares)
        return {"steps": state["steps"] + 1}

    def save(self, state: Any) -> bytes:
        return json.dumps(state, sort_keys=True).encode()

    def exam(self, _state: Any) -> dict[str, Any]:
        score = 0.5 if self.trainer.env.exam_class == self.lagging else 0.9
        split = {"policy": {"score": score}, "scripted": {"score": THRESHOLD}, "spread": {"score": 0.0625}}
        return {"training": split, "holdout": split}


def _stage(cap: int = 3 * EVERY) -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage("one"),
        0,
        (StageMetric("score", "Score", "higher"),),
        (ExamRule("score", "value", THRESHOLD),),
        ("position",),
        step_cap=cap,
    )


def _exams(run: Path) -> list[dict[str, Any]]:
    return list(json.loads((run / "exams.json").read_text())["exams"])


def test_the_lagging_class_gets_a_larger_share_after_each_exam_and_the_exam_records_it(tmp_path: Path) -> None:
    env = DrawnStage()
    CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage(),), checkpoint_every=EVERY, adapt_draw_shares=True).run()
    exams = _exams(tmp_path)
    assert exams
    for exam in exams:
        # The exam file keeps six decimals.
        assert exam["draw_shares"]["shotgun"] == pytest.approx(1 / 3, abs=1e-6)
        assert [exam["draw_shares"][g] for g in GROUPS if g != "shotgun"] == pytest.approx([1 / 6] * 4, abs=1e-6)
    # The steps before the first exam train on the pool's own shares, the steps after it on the moved ones.
    assert env.seen[:EVERY] == [None] * EVERY
    moved = env.seen[EVERY]
    assert moved is not None
    assert moved[GROUPS.index("shotgun")] == pytest.approx(1 / 3)
    assert all(s == moved for s in env.seen[EVERY:])
    # A later stage rehearses this one at the pool's own shares.
    assert env.draw_shares is None


def test_without_the_switch_the_draw_keeps_its_shares(tmp_path: Path) -> None:
    env = DrawnStage()
    CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage(),), checkpoint_every=EVERY).run()
    assert all("draw_shares" not in exam for exam in _exams(tmp_path))
    assert set(env.seen) == {None}


def test_a_resumed_stage_trains_on_at_the_shares_of_its_last_exam(tmp_path: Path) -> None:
    first = DrawnStage(lagging="lmg")
    stopped = CurriculumTrainer(
        tmp_path,
        {"one": first},
        stages=(_stage(),),
        checkpoint_every=EVERY,
        adapt_draw_shares=True,
        stop_after_checkpoints=1,
    ).run()
    assert stopped.stopped is not None
    again = DrawnStage(lagging="lmg")
    CurriculumTrainer(
        tmp_path, {"one": again}, stages=(_stage(),), checkpoint_every=EVERY, adapt_draw_shares=True
    ).run()
    resumed = again.seen[0]
    assert resumed is not None
    assert resumed[GROUPS.index("lmg")] == pytest.approx(1 / 3, abs=1e-6)
