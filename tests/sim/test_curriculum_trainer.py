"""The curriculum trainer on tiny synthetic stages: order, starting checkpoints, pass and plateau, records."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from mapgen.atomic import write_bytes_atomic
from mapgen.cli import main
from mapgen.report import live, site
from mapgen.sim import aimexam, curriculum_trainer
from mapgen.sim.curriculum import (
    CURRICULUM,
    LEVEL0_AIM,
    LEVEL0_MOVEMENT,
    MIN_RATE_EPISODES,
    ExamRule,
    StageDeclaration,
    StageMetric,
    movement_stage,
)
from mapgen.sim.curriculum_trainer import (
    END_STAGE_NAME,
    CurriculumError,
    CurriculumTrainer,
    best_exam,
    checkpoint_path,
    request_end_stage,
)
from mapgen.sim.features import CurriculumStage
from mapgen.sim.trainer import TrainConfig, Trainer

EVERY = 2
THRESHOLD = 0.8


@dataclass
class Synthetic:
    """A stage whose k-th exam scores `scores[k]` on the hold-out maps, with a fixed spread."""

    scores: list[float]
    spread: float = 0.0625
    fires: bool = False  # the exam reports a fire rate, as the shooting stages do
    starts: list[bytes | None] = field(default_factory=list)

    def start(self, checkpoint: bytes | None) -> Any:
        self.starts.append(checkpoint)
        origin = None if checkpoint is None else json.loads(checkpoint)
        return {"origin": origin, "steps": 0}

    def step(self, state: Any, step: int) -> Any:
        return {"origin": state["origin"], "steps": state["steps"] + 1, "at": step}

    def save(self, state: Any) -> bytes:
        return json.dumps(state, sort_keys=True).encode()

    def exam(self, state: Any) -> dict[str, Any]:
        score = self.scores[min(state["steps"] // EVERY - 1, len(self.scores) - 1)]
        rate = {"fire_rate": 10.0} if self.fires else {}
        split = {
            "policy": {"score": score, **rate},
            "scripted": {"score": THRESHOLD, **rate},
            "spread": {"score": self.spread},
        }
        return {"training": split, "holdout": split}


def _stage(name: str, starts_from: str | None = None, *, window: int = 3, cap: int = 40) -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(name),
        0,
        (StageMetric("score", "Score", "higher"),),
        (ExamRule("score", "value", THRESHOLD),),
        ("position",),
        starts_from=starts_from,
        plateau_window=window,
        step_cap=cap,
    )


def _status(run: Path) -> dict[str, Any]:
    return dict(json.loads((run / "stages.json").read_text())["stages"])


def test_level0_is_ten_ordered_substages_each_starting_from_the_previous() -> None:
    names = [s.name for s in CURRICULUM if s.level == 0]
    assert names == [
        "level0-walk",
        "level0-ladders",
        "level0-1-movement",
        "level0-turn",
        "level0-static-fire",
        "level0-track",
        "level0-2-aim",
        "level0-3-move-and-shoot",
        "level0-4-positional-primitives",
        "level0-5-grenades",
    ]
    level0 = [s for s in CURRICULUM if s.level == 0]
    assert level0[0].starts_from is None
    assert [s.starts_from for s in level0[1:]] == names[:-1]


def test_second_stage_starts_from_the_first_stage_best_checkpoint_with_the_same_bytes_twice(tmp_path: Path) -> None:
    stages = (_stage("one"), _stage("two", "one"))
    folders = []
    for run in ("a", "b"):
        one = Synthetic([0.5, 0.75, 0.9375, 0.875, 0.90625])
        two = Synthetic([0.9, 0.9, 0.9])
        folder = tmp_path / run
        result = CurriculumTrainer(folder, {"one": one, "two": two}, stages=stages, checkpoint_every=EVERY).run()
        assert result.stopped is None
        assert [r.best for r in result.results] == [6, 10]
        assert two.starts == [checkpoint_path(folder, 6).read_bytes()]
        assert _status(folder)["two"]["starts_from_checkpoint"] == 6
        folders.append(folder)
    files = sorted(p.relative_to(folders[0]) for p in folders[0].rglob("*") if p.is_file())
    assert files
    for name in files:
        assert (folders[0] / name).read_bytes() == (folders[1] / name).read_bytes(), name


def test_a_stage_that_passes_once_and_then_falls_back_fails_at_its_cap(tmp_path: Path) -> None:
    stages = (_stage("one", cap=20), _stage("two", "one"))
    two = Synthetic([0.9])
    result = CurriculumTrainer(
        tmp_path, {"one": Synthetic([0.9, 0.5] * 10), "two": two}, stages=stages, checkpoint_every=EVERY
    ).run()
    entry = _status(tmp_path)["one"]
    assert entry["checkpoints"] == list(range(2, 21, 2))
    assert entry["passed"] is False
    assert entry["capped"] is True
    assert entry["state"] == "failed"
    assert not result.results[0].advances
    assert two.starts == []


def test_a_stage_advances_on_its_best_checkpoint_after_two_passing_exams_in_a_row(tmp_path: Path) -> None:
    # Exams at steps 2 and 4 fail, 6 passes, 8 fails, 10 and 12 pass: the stage ends at step 12.
    one = Synthetic([0.5, 0.75, 0.875, 0.5, 0.9375, 0.90625])
    two = Synthetic([0.9])
    stages = (_stage("one", window=3), _stage("two", "one"))
    CurriculumTrainer(tmp_path, {"one": one, "two": two}, stages=stages, checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["checkpoints"] == [2, 4, 6, 8, 10, 12]
    assert entry["plateaued"] is True
    assert (entry["plateau_from"], entry["plateau_to"]) == (10, 12)
    assert entry["capped"] is False
    assert entry["result"] == "passed, plateaued"
    assert entry["best_checkpoint"] == 10
    assert two.starts == [checkpoint_path(tmp_path, 10).read_bytes()]


@dataclass
class FewEpisodes(Synthetic):
    """A stage that scores well but plays 3 episodes of a kind its required rule needs 5 of."""

    def exam(self, state: Any) -> dict[str, Any]:
        exam = super().exam(state)
        exam["holdout"]["policy"]["episodes_rare"] = 3.0
        return exam


def test_a_stage_blocked_by_too_few_episodes_of_a_required_rule_says_so(tmp_path: Path) -> None:
    stage = replace(
        _stage("one"),
        rules=(
            ExamRule("score", "value", THRESHOLD),
            ExamRule("score", "value", THRESHOLD, count_key="episodes_rare", min_count=5, required=True),
        ),
    )
    CurriculumTrainer(
        tmp_path, {"one": FewEpisodes([0.9, 0.9, 0.9, 0.9, 0.9])}, stages=(stage,), checkpoint_every=EVERY
    ).run()
    entry = _status(tmp_path)["one"]
    assert entry["state"] == "failed"
    assert entry["result"].endswith("not enough rare episodes (3 of 5)")


def test_a_stage_that_never_passes_runs_to_its_cap_and_does_not_advance(tmp_path: Path) -> None:
    two = Synthetic([0.9])
    stages = (_stage("one", cap=12), _stage("two", "one"))
    result = CurriculumTrainer(
        tmp_path, {"one": Synthetic([0.7]), "two": two}, stages=stages, checkpoint_every=EVERY
    ).run()
    entry = _status(tmp_path)["one"]
    assert entry["plateaued"] is False
    assert entry["passed"] is False
    assert entry["state"] == "failed"
    assert entry["checkpoints"] == list(range(2, 13, 2))
    assert two.starts == []
    assert "two" not in _status(tmp_path)
    assert result.stopped is not None
    assert "did not pass" in result.stopped


def test_the_run_stops_before_a_stage_without_an_environment(tmp_path: Path) -> None:
    stages = (_stage("one"), _stage("two", "one"))
    result = CurriculumTrainer(tmp_path, {"one": Synthetic([0.9])}, stages=stages, checkpoint_every=EVERY).run()
    assert result.stopped == "stage 'two' has no environment yet; the run stops before it"
    assert [r.name for r in result.results] == ["one"]
    assert "two" not in _status(tmp_path)


def test_a_run_starts_at_a_named_stage_from_a_given_checkpoint(tmp_path: Path) -> None:
    given = tmp_path / "given" / "step-00000040.msgpack"
    given.parent.mkdir()
    given.write_bytes(b'"warm"')
    one, two = Synthetic([0.9]), Synthetic([0.9])
    stages = (_stage("one"), _stage("two", "one"))
    run = tmp_path / "run"
    result = CurriculumTrainer(run, {"one": one, "two": two}, stages=stages, checkpoint_every=EVERY).run(
        start="two", checkpoint=given
    )
    assert one.starts == []
    assert two.starts == [b'"warm"']
    assert result.results[0].best == 42
    assert _status(run)["two"]["starts_from_checkpoint"] == 40
    with pytest.raises(CurriculumError, match="unknown stage"):
        CurriculumTrainer(run, {}, stages=stages).run(start="three")


def test_the_stage_records_load_in_the_dashboard(tmp_path: Path) -> None:
    stages = (_stage("one"), _stage("two", "one", cap=6), _stage("three", "two"))
    environments = {"one": Synthetic([0.9]), "two": Synthetic([0.5]), "three": Synthetic([0.9])}
    run = tmp_path / "run"
    CurriculumTrainer(run, environments, stages=stages, checkpoint_every=EVERY).run()
    out = tmp_path / "site"
    site.write_site(run, out)
    page = re.sub(r"<[^>]+>", " ", (out / "index.html").read_text(encoding="utf-8"))
    page = re.sub(r"\s+", " ", page)
    assert f"{site.stage_title('one')} ✔ passed" in page
    assert f"{site.stage_title('two')} ✘ failed" in page
    assert f"{site.stage_title('three')} ○ not started" in page
    records = {s["stage"]: s for s in live.stages_document(run)["stages"]}
    assert records["one"]["passed"] is True
    assert records["one"]["plateaued"] is True
    assert records["one"]["plateau"] == {"from": 2, "to": 4}
    assert records["one"]["best_checkpoint"] == 2
    assert records["two"]["passed"] is False


def test_a_stage_ends_on_its_best_checkpoint_when_the_score_collapses_after_the_peak(tmp_path: Path) -> None:
    one = Synthetic([0.5, 0.95, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1])
    two = Synthetic([0.9])
    stages = (_stage("one", cap=40), _stage("two", "one"))
    CurriculumTrainer(tmp_path, {"one": one, "two": two}, stages=stages, checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["best_checkpoint"] == 4
    assert entry["passed"] is True
    assert entry["collapsed"] is True
    assert entry["checkpoints"] == [2, 4, 6, 8, 10]
    assert two.starts == [checkpoint_path(tmp_path, 4).read_bytes()]


def test_with_run_to_cap_a_stage_that_peaks_and_falls_trains_to_its_cap(tmp_path: Path) -> None:
    one = Synthetic([0.5, 0.95, 0.9, 0.6, 0.4, 0.3, 0.2, 0.1])
    two = Synthetic([0.9])
    stages = (_stage("one", cap=20), _stage("two", "one", cap=2))
    CurriculumTrainer(tmp_path, {"one": one, "two": two}, stages=stages, checkpoint_every=EVERY, run_to_cap=True).run()
    entry = _status(tmp_path)["one"]
    assert entry["checkpoints"] == list(range(2, 21, 2))
    assert entry["capped"] is True
    assert entry["best_checkpoint"] == 4
    assert entry["passed"] is True
    assert two.starts == [checkpoint_path(tmp_path, 4).read_bytes()]


def test_with_run_to_cap_a_plateau_does_not_end_the_stage(tmp_path: Path) -> None:
    one = Synthetic([0.9], spread=0.0)
    CurriculumTrainer(
        tmp_path, {"one": one}, stages=(_stage("one", cap=12),), checkpoint_every=EVERY, run_to_cap=True
    ).run()
    entry = _status(tmp_path)["one"]
    assert entry["checkpoints"] == [2, 4, 6, 8, 10, 12]
    assert entry["plateaued"] is True
    assert entry["state"] == "passed"


def test_a_drop_of_exactly_the_collapse_limit_does_not_end_the_stage(tmp_path: Path) -> None:
    # Peak 0.96875 (margin 0.16875); the next exams sit 0.09375 below it, inside the limit of 0.1.
    one = Synthetic([0.96875, 0.875, 0.875, 0.875, 0.875], spread=0.0)
    CurriculumTrainer(tmp_path, {"one": one}, stages=(_stage("one", window=5, cap=10),), checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["collapsed"] is False
    assert entry["best_checkpoint"] == 2


def test_a_missing_rule_value_does_not_make_the_last_exam_the_best(tmp_path: Path) -> None:
    class Gappy(Synthetic):
        def exam(self, state: Any) -> dict[str, Any]:
            exam = super().exam(state)
            exam["holdout"]["policy"]["other"] = None
            return exam

    decl = StageDeclaration(
        CurriculumStage("one"),
        0,
        (StageMetric("score", "Score", "higher"), StageMetric("other", "Other", "higher")),
        (ExamRule("score", "value", THRESHOLD), ExamRule("other", "scripted", 0.0)),
        ("position",),
        plateau_window=9,
        step_cap=8,
    )
    CurriculumTrainer(tmp_path, {"one": Gappy([0.5, 0.95, 0.6, 0.5])}, stages=(decl,), checkpoint_every=EVERY).run()
    assert _status(tmp_path)["one"]["best_checkpoint"] == 4


def test_movement_rules_for_a_terrain_kind_without_episodes_are_not_measured_rather_than_failed() -> None:
    kinds = ("flat", "slope", "stairs")
    values = {f"{n}_{k}": v for k in kinds for n, v in (("reach_rate", 0.9), ("time", 3.0), ("fall_health", 0.0))}
    values.update({f"episodes_{k}": 64.0 for k in kinds})
    exam = {
        "holdout": {"policy": dict(values), "scripted": dict(values)},
        "training": {"policy": {"return": -5.0}, "scripted": {"return": -6.0}},
    }
    warm = {"training": {"policy": {"return": -9.0}}, "holdout": {"policy": {"time_flat": 4.0}}}
    assert LEVEL0_MOVEMENT.not_measured(exam) == ["fall_health_drop", "reach_rate_drop", "time_drop"]
    assert LEVEL0_MOVEMENT.passes(exam, warm)
    margin = LEVEL0_MOVEMENT.margin(exam, warm)
    assert margin is not None
    assert margin >= 0
    # A kind with episodes but a missing value still fails.
    del exam["holdout"]["policy"]["time_flat"]
    assert not LEVEL0_MOVEMENT.passes(exam, warm)


def test_ladder_rules_are_not_used_on_the_stock_maps_and_never_gate_the_movement_stage() -> None:
    kinds = ("flat", "slope", "stairs", "drop", "ladder")
    good = {f"{n}_{k}": v for k in kinds for n, v in (("reach_rate", 0.9), ("time", 3.0), ("fall_health", 0.0))}
    good.update({f"episodes_{k}": 64.0 for k in kinds})
    bad = {**good, "reach_rate_ladder": 0.0, "time_ladder": 9.0, "fall_health_ladder": 1.0}
    exam = {
        "holdout": {"policy": bad, "scripted": dict(good)},
        "training": {"policy": {"return": -5.0}, "scripted": {"return": -6.0}},
    }
    warm = {"training": {"policy": {"return": -9.0}}, "holdout": {"policy": {"time_flat": 4.0}}}
    assert LEVEL0_MOVEMENT.not_used() == ["fall_health_ladder", "reach_rate_ladder", "time_ladder"]
    assert LEVEL0_MOVEMENT.not_measured(exam) == []
    assert LEVEL0_MOVEMENT.passes(exam, warm)


@dataclass
class Batched(Synthetic):
    """A synthetic stage that also runs several steps per call, and records each call's count."""

    calls: list[int] = field(default_factory=list)

    def steps(self, state: Any, step: int, count: int) -> Any:
        self.calls.append(count)
        self.samples = 10 * count
        return {"origin": state["origin"], "steps": state["steps"] + count, "at": step + count - 1}


def test_a_batched_stage_runs_to_each_checkpoint_in_one_call_with_the_same_files(tmp_path: Path) -> None:
    scores = [0.5, 0.75, 0.9375, 0.5, 0.90625]
    stages = (_stage("one", cap=11),)
    single, batched = tmp_path / "single", tmp_path / "batched"
    CurriculumTrainer(single, {"one": Synthetic(scores)}, stages=stages, checkpoint_every=3).run()
    env = Batched(scores)
    CurriculumTrainer(batched, {"one": env}, stages=stages, checkpoint_every=3).run()
    assert env.calls == [3, 3, 3, 2]  # the last call stops at the step cap
    files = sorted(p.relative_to(single) for p in single.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(batched) for p in batched.rglob("*") if p.is_file())
    for name in files:
        assert (single / name).read_bytes() == (batched / name).read_bytes(), name


def test_a_batched_stage_stops_at_each_logged_step_and_logs_its_samples_per_second(tmp_path: Path) -> None:
    env = Batched([0.5, 0.75, 0.9375, 0.5, 0.90625])
    CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage("one", cap=11),), checkpoint_every=4, log_every=3).run()
    assert env.calls == [3, 1, 2, 2, 1, 2]  # to step 3 (log), 4 (checkpoint), 6 (log), 8 (both), 9, 11 (cap)
    lines = [json.loads(line) for line in (tmp_path / "timing.jsonl").read_text().splitlines()]
    timing = [line for line in lines if "phase" not in line]
    assert [line["step"] for line in timing] == [3, 4, 6, 8, 9, 11]
    assert [line["stage"] for line in lines if line.get("phase") == "setup"] == ["one"]
    assert all(line["samples_per_second"] > 0 for line in timing)


def _aim_exam(
    policy: dict[str, float],
    *,
    scripted: float = 60.0,
    spread: float = 0.5,
    ret: float = -5.0,
    episodes: float = 64.0,
) -> Any:
    """An exam of the aim stage: the health points removed from each kind of target, by default the scripted bot's."""
    kinds = ("static", "moving", "above", "below")
    removed = {k: policy.get(k, scripted) for k in kinds}
    keys = ("health_removed", *(f"health_removed_{k}" for k in kinds))
    return {
        "holdout": {
            "policy": {
                "health_removed": sum(removed.values()) / len(kinds),
                **{f"health_removed_{k}": removed[k] for k in kinds},
                **{f"episodes_{k}": episodes for k in kinds},
            },
            "scripted": dict.fromkeys(keys, scripted),
            "spread": dict.fromkeys(keys, spread),
        },
        "training": {"policy": {"return": ret}, "scripted": {"return": -6.0}},
    }


def test_aim_stage_that_equals_a_warm_start_meeting_every_rule_passes() -> None:
    warm = _aim_exam({})
    assert LEVEL0_AIM.warm_start_met_rules(warm)
    assert LEVEL0_AIM.passes(_aim_exam({}, ret=-4.0), warm)


def test_aim_stage_short_of_the_scripted_benchmark_by_more_than_the_spread_does_not_pass() -> None:
    warm = _aim_exam({"moving": 40.0}, episodes=1000.0)
    exam = _aim_exam({"moving": 44.0}, ret=-4.0, episodes=1000.0)
    assert LEVEL0_AIM.learned(exam, warm)
    assert not LEVEL0_AIM.passes(exam, warm)


def test_aim_stage_that_learned_and_ties_the_benchmark_within_the_spread_passes() -> None:
    warm = _aim_exam({"moving": 48.0, "static": 59.6})
    exam = _aim_exam({"moving": 60.2, "static": 59.7}, ret=-4.0)
    assert LEVEL0_AIM.passes(exam, warm)


def test_aim_stage_improvement_inside_the_spread_is_not_learning() -> None:
    warm = _aim_exam({"moving": 60.0}, spread=1.0)
    exam = _aim_exam({"moving": 62.0}, spread=1.0, ret=-4.0)
    assert not LEVEL0_AIM.learned(exam, warm)
    # The warm start already met every rule and the exam holds its level, so the stage passes all the same.
    assert LEVEL0_AIM.passes(exam, warm)


def test_a_stage_that_never_passed_does_not_collapse_when_its_exams_wobble_downward(tmp_path: Path) -> None:
    # Every exam is short of the threshold (negative margin) and the last three sit far below the best one.
    one = Synthetic([0.3, 0.45, 0.4, 0.15, 0.1, 0.05], spread=0.0)
    CurriculumTrainer(tmp_path, {"one": one}, stages=(_stage("one", window=6, cap=12),), checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["collapsed"] is False
    assert entry["checkpoints"] == [2, 4, 6, 8, 10, 12]


def test_a_stage_cannot_collapse_while_it_clones_the_scripted_controller(tmp_path: Path) -> None:
    scores = [0.5, 0.95, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1]
    cloning = replace(_stage("one", cap=40), collapse_after=12)
    CurriculumTrainer(tmp_path, {"one": Synthetic(scores)}, stages=(cloning,), checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["collapsed"] is True
    assert entry["checkpoints"] == [2, 4, 6, 8, 10, 12, 14]
    assert entry["best_checkpoint"] == 4


def test_a_stage_that_passed_and_then_falls_back_collapses(tmp_path: Path) -> None:
    scores = [0.5, 0.988, 0.7, 0.898, 0.410, 0.270, 0.2]
    CurriculumTrainer(
        tmp_path,
        {"one": Synthetic(scores, spread=0.0)},
        stages=(_stage("one", window=7, cap=40),),
        checkpoint_every=EVERY,
    ).run()
    entry = _status(tmp_path)["one"]
    assert entry["collapsed"] is True
    assert entry["best_checkpoint"] == 4
    assert entry["checkpoints"] == [2, 4, 6, 8, 10, 12, 14]


def test_a_drop_inside_the_exam_noise_band_does_not_collapse_a_stage_with_a_main_metric(tmp_path: Path) -> None:
    # The peak passes (0.95). The last exams sit 0.15 below it: more than the plain drop limit, inside the
    # band of twice the seed spread (0.2).
    one = Synthetic([0.95, 0.8, 0.8, 0.8], spread=0.1)
    stage = replace(_stage("one", window=6, cap=8), main_metric="score")
    CurriculumTrainer(tmp_path, {"one": one}, stages=(stage,), checkpoint_every=EVERY).run()
    assert _status(tmp_path)["one"]["collapsed"] is False


def test_a_drop_beyond_the_exam_noise_band_collapses_a_stage_with_a_main_metric(tmp_path: Path) -> None:
    one = Synthetic([0.95, 0.7, 0.7, 0.7], spread=0.1)
    stage = replace(_stage("one", window=6, cap=40), main_metric="score")
    CurriculumTrainer(tmp_path, {"one": one}, stages=(stage,), checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["collapsed"] is True
    assert entry["best_checkpoint"] == 2


def test_a_peak_then_fall_in_the_main_metric_collapses_the_stage(tmp_path: Path) -> None:
    scores = [0.5, 0.988, 0.7, 0.898, 0.410, 0.270]
    stage = replace(_stage("one", window=7, cap=40), main_metric="score")
    CurriculumTrainer(tmp_path, {"one": Synthetic(scores, spread=0.0)}, stages=(stage,), checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["collapsed"] is True
    assert entry["best_checkpoint"] == 4
    assert entry["checkpoints"] == [2, 4, 6, 8, 10]


@dataclass
class Retaining(Synthetic):
    """A stage that can also examine a later stage's checkpoint: it scores `retained`."""

    retained: float = 0.0
    examined: list[bytes] = field(default_factory=list)

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        self.examined.append(checkpoint)
        split = {"policy": {"score": self.retained}, "scripted": {"score": THRESHOLD}, "spread": {"score": self.spread}}
        return {"training": split, "holdout": split}


def _scored(name: str, starts_from: str | None = None) -> StageDeclaration:
    return replace(_stage(name, starts_from), main_metric="score")


def _retention_run(tmp_path: Path, retained: float) -> tuple[Any, Retaining, dict[str, Any]]:
    # The first stage's best exam scores 0.875 with a spread of 0.0625, so its noise band is 0.125.
    one = Retaining([0.5, 0.875, 0.875, 0.875], retained=retained)
    two = Synthetic([0.5, 0.9, 0.9, 0.9])
    stages = (_scored("one"), _scored("two", "one"))
    result = CurriculumTrainer(tmp_path, {"one": one, "two": two}, stages=stages, checkpoint_every=EVERY).run()
    return result, one, _status(tmp_path)


def test_a_later_stage_that_falls_just_short_of_an_earlier_stage_rule_forgot_it(tmp_path: Path) -> None:
    # There is no retention tolerance: the rule of the earlier stage must hold as it does for that stage.
    result, _, status = _retention_run(tmp_path, 0.79)
    assert result.stopped is not None
    kept = status["two"]["retention"]
    assert [(r["stage"], r["passes"], r["within_noise_band"], r["retained"]) for r in kept] == [
        ("one", False, False, False)
    ]
    assert status["two"]["forgot"] == ["one"]


def test_a_later_stage_that_forgets_an_earlier_stage_beyond_its_noise_band_fails(tmp_path: Path) -> None:
    result, _, status = _retention_run(tmp_path, 0.749)
    assert result.stopped is not None
    assert status["two"]["state"] == "failed"
    assert status["two"]["passed"] is False
    assert status["two"]["forgot"] == ["one"]
    assert status["two"]["result"] == "failed, forgot one"
    assert result.results[1].passed is False


def test_a_later_stage_that_still_passes_an_earlier_stage_passes_even_with_a_big_drop(tmp_path: Path) -> None:
    # 0.8 is the rule's threshold: a pass is retained whatever the band.
    one = Retaining([0.5, 0.99, 0.99, 0.99], retained=0.8)
    two = Synthetic([0.5, 0.9, 0.9, 0.9])
    stages = (_scored("one"), _scored("two", "one"))
    result = CurriculumTrainer(tmp_path, {"one": one, "two": two}, stages=stages, checkpoint_every=EVERY).run()
    assert result.stopped is None
    assert _status(tmp_path)["two"]["retention"][0]["passes"] is True


def test_retention_is_written_the_same_bytes_twice(tmp_path: Path) -> None:
    for run in ("a", "b"):
        _retention_run(tmp_path / run, 0.81)
    assert (tmp_path / "a" / "stages.json").read_bytes() == (tmp_path / "b" / "stages.json").read_bytes()


def test_the_stage_page_shows_which_earlier_stage_was_forgotten(tmp_path: Path) -> None:
    _retention_run(tmp_path / "run", 0.749)
    out = tmp_path / "site"
    site.write_site(tmp_path / "run", out)
    text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(out.rglob("*.html")))
    page = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))
    assert "Did it forget the earlier stages?" in page
    assert f"{site.stage_title('one')} 0.749" in page
    assert "forgotten" in page


@pytest.mark.parametrize(
    ("scores", "flat"),
    [([1.0, 1.0, 1.0, 1.0], 3), ([1.0, 2.0, 1.0, 1.0], 2), ([1.0, 1.0, 1.0, 2.0], 1)],
)
def test_the_record_counts_the_latest_exams_that_are_flat_together(
    tmp_path: Path, scores: list[float], flat: int
) -> None:
    one = Synthetic(scores, spread=0.0)
    trainer = CurriculumTrainer(
        tmp_path, {"one": one}, stages=(_stage("one", cap=8),), checkpoint_every=EVERY, run_to_cap=True
    )
    trainer.run()
    entry = _status(tmp_path)["one"]
    assert entry["plateau_window"] == 3
    assert entry["plateau_flat"] == flat
    assert entry["plateaued"] is True  # the last two exams pass, which is what plateaued now says


def test_the_record_holds_the_verdict_of_each_rule_on_the_best_checkpoint(tmp_path: Path) -> None:
    one = Synthetic([0.5, 0.9, 0.9, 0.9], spread=0.0)
    CurriculumTrainer(
        tmp_path, {"one": one}, stages=(_stage("one", cap=8),), checkpoint_every=EVERY, run_to_cap=True
    ).run()
    (rule,) = _status(tmp_path)["one"]["rule_results"]
    assert rule["status"] == "measured"
    assert rule["ok"] is True
    assert rule["achieved"] == pytest.approx(0.1)


def test_every_exam_records_each_rule_with_the_learner_and_benchmark_values(tmp_path: Path) -> None:
    one = Synthetic([0.5, 0.9], spread=0.0)
    CurriculumTrainer(
        tmp_path, {"one": one}, stages=(_stage("one", cap=4),), checkpoint_every=EVERY, run_to_cap=True
    ).run()
    exams = json.loads((tmp_path / "exams.json").read_text(encoding="utf-8"))["exams"]
    (rule,) = exams[1]["rule_results"]
    assert rule["ok"] is True
    assert rule["learner"] == pytest.approx(0.9)
    assert rule["band"] == 0.0


def _drop_exam(policy_falls: float, count: float) -> dict[str, Any]:
    values = {"fall_rate_drop": policy_falls, "episodes_drop": count}
    return {
        "holdout": {
            "policy": values,
            "scripted": {"fall_rate_drop": 0.0},
            "spread": {"fall_rate_drop": 0.0017},
        }
    }


def test_a_fall_rate_a_few_episodes_above_the_benchmark_is_a_tie_but_ten_episodes_are_not() -> None:
    rule = ExamRule("fall_rate_drop", "scripted", 0.0, count_key="episodes_drop")
    metrics = {"fall_rate_drop": StageMetric("fall_rate_drop", "Falls", "lower")}
    assert rule.assess(metrics, _drop_exam(round(1 / 51, 4), 51.0), None) == (0.0, True)
    assert rule.assess(metrics, _drop_exam(round(2 / 51, 4), 51.0), None) == (0.0, True)
    gap, tie = rule.assess(metrics, _drop_exam(round(10 / 51, 4), 51.0), None)
    assert not tie
    assert gap is not None
    assert gap < 0


def test_the_parts_of_a_setup_are_written_to_the_timing_log_when_a_stage_starts(tmp_path: Path) -> None:
    from mapgen.sim import setuptiming  # noqa: PLC0415

    setuptiming.drain()
    setuptiming.record("hull_links_build", 12.5, "yard_coop", process=True)
    setuptiming.record("regions_sample", 3.25)
    env = Batched([0.5])
    CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage("one", cap=1),), checkpoint_every=4).run()
    lines = [json.loads(line) for line in (tmp_path / "timing.jsonl").read_text().splitlines()]
    parts = [(x["stage"], x["part"], x.get("map"), x["seconds"]) for x in lines if "part" in x]
    assert parts == [("one", "hull_links_build", "yard_coop", 12.5), ("one", "regions_sample", None, 3.25)]
    assert setuptiming.drain() == []


def test_cloning_steps_of_a_stage_log_the_cloning_phase(tmp_path: Path) -> None:
    env = Batched([0.5, 0.75, 0.9375, 0.5, 0.90625])
    stage = replace(_stage("one", cap=11), collapse_after=4)
    CurriculumTrainer(tmp_path, {"one": env}, stages=(stage,), checkpoint_every=4, log_every=3, run_to_cap=True).run()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [(r["step"], r["phase"]) for r in rows] == [
        (3, "bc"),
        (4, "bc"),
        (6, "ppo"),
        (8, "ppo"),
        (9, "ppo"),
        (11, "ppo"),
    ]


def test_rl_steps_inside_the_collapse_window_log_the_ppo_phase(tmp_path: Path) -> None:
    class Updating(Batched):
        @property
        def logged(self) -> dict[str, float]:
            return {"policy_loss": 0.5}

    env = Updating([0.5, 0.75, 0.9375, 0.875, 0.90625])
    stage = replace(_stage("one", cap=11), collapse_after=4)
    CurriculumTrainer(tmp_path, {"one": env}, stages=(stage,), checkpoint_every=4, log_every=3, run_to_cap=True).run()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert {r["phase"] for r in rows} == {"ppo"}


def test_cloning_updates_log_the_cloning_phase_after_the_collapse_window(tmp_path: Path) -> None:
    class Cloning(Batched):
        @property
        def logged(self) -> dict[str, float]:
            return {"bc_loss": 0.5}

    env = Cloning([0.5, 0.75, 0.9375, 0.875, 0.90625])
    CurriculumTrainer(
        tmp_path, {"one": env}, stages=(_stage("one", cap=11),), checkpoint_every=4, log_every=3, run_to_cap=True
    ).run()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert {r["phase"] for r in rows} == {"bc"}


def test_a_stage_that_does_not_clone_logs_only_ppo(tmp_path: Path) -> None:
    env = Batched([0.5, 0.75, 0.9375, 0.5, 0.90625])
    CurriculumTrainer(
        tmp_path, {"one": env}, stages=(_stage("one", cap=11),), checkpoint_every=4, log_every=3, run_to_cap=True
    ).run()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert {r["phase"] for r in rows} == {"ppo"}


def test_checkpoint_lines_keep_the_training_value_and_carry_the_exam_value_under_its_own_key(tmp_path: Path) -> None:
    class Logging(Synthetic):
        @property
        def logged(self) -> dict[str, float]:
            return {"score": 0.125}

    env = Logging([0.75])
    CurriculumTrainer(
        tmp_path, {"one": env}, stages=(_stage("one", cap=8),), checkpoint_every=4, log_every=2, run_to_cap=True
    ).run()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert {r["score"] for r in rows} == {0.125}
    assert [r["step"] for r in rows if "exam_score" in r] == [4, 8]
    assert {r["exam_score"] for r in rows if "exam_score" in r} == {0.75}


@dataclass
class _SlowSetup(Batched):
    """A stage whose start builds two maps' hull links and sees the timing log after the first."""

    seen: list[list[dict[str, Any]]] = field(default_factory=list)
    run_dir: Path | None = None

    def start(self, checkpoint: bytes | None) -> Any:
        from mapgen.sim import setuptiming  # noqa: PLC0415

        setuptiming.record("hull_links_build", 4.0, "yard_coop")
        assert self.run_dir is not None
        timing = self.run_dir / "timing.jsonl"
        self.seen.append([json.loads(x) for x in timing.read_text().splitlines()] if timing.exists() else [])
        setuptiming.record("hull_links_build", 5.0, "court_coop")
        return super().start(checkpoint)


def test_each_part_of_a_setup_is_in_the_timing_log_as_soon_as_it_ends(tmp_path: Path) -> None:
    from mapgen.sim import setuptiming  # noqa: PLC0415

    setuptiming.drain()
    env = _SlowSetup([0.5], run_dir=tmp_path)
    CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage("one", cap=1),), checkpoint_every=4).run()
    assert [(x["phase"], x["stage"], x["part"], x["map"]) for x in env.seen[0]] == [
        ("setup", "one", "hull_links_build", "yard_coop")
    ]
    lines = [json.loads(line) for line in (tmp_path / "timing.jsonl").read_text().splitlines()]
    assert [(x["map"], x["seconds"]) for x in lines if "part" in x] == [("yard_coop", 4.0), ("court_coop", 5.0)]
    assert setuptiming.drain() == []


@dataclass
class Compiling(Synthetic):
    """A stage that compiles a program in its first step and notes, at its start, how many programs are cached."""

    program: Any = None  # a jitted function
    cached_at_start: list[int] = field(default_factory=list)

    def start(self, checkpoint: bytes | None) -> Any:
        self.cached_at_start.append(self.program._cache_size())
        return super().start(checkpoint)

    def step(self, state: Any, step: int) -> Any:
        self.program(1.0)
        return super().step(state, step)


def test_a_stage_hands_over_without_the_programs_it_compiled(tmp_path: Path) -> None:
    import jax  # noqa: PLC0415

    program = jax.jit(lambda x: x * 3.0)
    one = Compiling([0.9, 0.9, 0.9], program=program)
    two = Compiling([0.9, 0.9, 0.9], program=program)
    CurriculumTrainer(
        tmp_path, {"one": one, "two": two}, stages=(_stage("one"), _stage("two", "one")), checkpoint_every=EVERY
    ).run()
    assert one.cached_at_start == [0]
    assert program._cache_size() == 0  # ty: ignore[missing-attribute]
    assert two.cached_at_start == [0]


def test_run_files_are_written_without_a_visible_partial_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "exams.json"
    target.write_bytes(b'{"old": 1}')
    real = Path.write_bytes
    direct: list[Path] = []

    def spy(self: Path, data: Any) -> int:
        if self == target:
            direct.append(self)
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", spy)
    write_bytes_atomic(target, b'{"new": 2}')
    assert target.read_bytes() == b'{"new": 2}'
    assert not direct
    assert not (tmp_path / "exams.json.tmp").exists()


def test_each_checkpoint_writes_the_seconds_of_its_parts_and_of_the_steps_after_it(tmp_path: Path) -> None:
    env = Batched([0.5, 0.75, 0.9375, 0.5, 0.90625])
    CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage("one", cap=11),), checkpoint_every=4, log_every=3).run()
    lines = [json.loads(line) for line in (tmp_path / "timing.jsonl").read_text().splitlines()]
    checkpoints = [line for line in lines if line.get("phase") == "checkpoint"]
    assert [line["step"] for line in checkpoints] == [4, 8, 11]
    for line in checkpoints:
        assert {"save_seconds", "exam_seconds", "write_seconds"} <= line.keys()
        assert all(line[k] >= 0 for k in line if k.endswith("_seconds"))
    after = [line for line in lines if line.get("phase") == "after_checkpoint"]
    assert [line["step"] for line in after] == [6, 9]  # the steps that follow the checkpoints at 4 and 8
    assert [line["steps"] for line in after] == [2, 1]


def test_a_run_that_does_not_log_writes_no_checkpoint_timing(tmp_path: Path) -> None:
    CurriculumTrainer(
        tmp_path, {"one": Synthetic([0.5, 0.75, 0.9375])}, stages=(_stage("one", cap=6),), checkpoint_every=3
    ).run()
    assert not (tmp_path / "timing.jsonl").exists() or "checkpoint" not in (tmp_path / "timing.jsonl").read_text()


def test_the_run_page_reads_the_step_times_and_skips_the_checkpoint_timing_lines(tmp_path: Path) -> None:
    from mapgen.report import site  # noqa: PLC0415

    rows = [
        {"step": 4, "time": 100.0},
        {"phase": "checkpoint", "step": 4, "time": 250.0, "exam_seconds": 9.0},
        {"phase": "after_checkpoint", "step": 6, "time": 260.0, "seconds": 5.0, "steps": 2},
        {"step": 6, "time": 101.0},
    ]
    (tmp_path / "timing.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert site.timing(tmp_path) == {4: 100.0, 6: 101.0}


@dataclass
class Forgetting(Retaining):
    """An earlier stage that scores `retained` on every checkpoint except those trained for `forgot_at` steps."""

    forgot_at: tuple[int, ...] = ()

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        self.examined.append(checkpoint)
        score = 0.0 if json.loads(checkpoint)["steps"] in self.forgot_at else self.retained
        rate = {"fire_rate": 10.0} if self.fires else {}
        split = {
            "policy": {"score": score, **rate},
            "scripted": {"score": THRESHOLD, **rate},
            "spread": {"score": self.spread},
        }
        return {"training": split, "holdout": split}


def _two_stages(tmp_path: Path, two_scores: list[float], one: Retaining, **options: Any) -> Any:
    stages = (_scored("one"), _scored("two", "one"))
    trainer = CurriculumTrainer(
        tmp_path, {"one": one, "two": Synthetic(two_scores)}, stages=stages, checkpoint_every=EVERY, **options
    )
    return trainer.run()


def _retention_records(run: Path) -> list[dict[str, Any]]:
    return list(json.loads((run / "exams.json").read_text())["retention"])


def test_earlier_stages_are_examined_every_nth_checkpoint_of_a_stage(tmp_path: Path) -> None:
    one = Retaining([0.5, 0.9, 0.9, 0.9], retained=0.9)
    _two_stages(tmp_path, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.75], one, retest_every=3)
    two_steps = _status(tmp_path)["two"]["checkpoints"]
    records = [r for r in _retention_records(tmp_path) if r["during"] == "two"]
    assert [r["step"] for r in records[:3]] == [two_steps[2], two_steps[5], two_steps[8]]
    assert {r["stage"] for r in records} == {"one"}


def test_the_best_checkpoint_skips_one_that_forgot_an_earlier_stage(tmp_path: Path) -> None:
    # The stage's best exam (the third, 0.99) forgot stage one; the second (0.9) did not and passes.
    one = Forgetting([0.5, 0.9, 0.9, 0.9], retained=0.9, forgot_at=(6,))
    result = _two_stages(tmp_path, [0.5, 0.9, 0.99, 0.9, 0.9, 0.9], one, retest_every=1)
    entry = _status(tmp_path)["two"]
    steps = entry["checkpoints"]
    assert result.stopped is None
    assert entry["best_checkpoint"] == steps[1]
    assert entry["state"] == "passed"
    forgot = [r["step"] for r in _retention_records(tmp_path) if r["during"] == "two" and not r["retained"]]
    assert forgot == [steps[2]]


def test_a_best_checkpoint_not_yet_examined_is_examined_before_the_stage_ends(tmp_path: Path) -> None:
    one = Forgetting([0.5, 0.9, 0.9, 0.9], retained=0.9, forgot_at=(6,))
    _two_stages(tmp_path, [0.5, 0.9, 0.99, 0.9, 0.9, 0.9], one, retest_every=100)
    entry = _status(tmp_path)["two"]
    assert entry["best_checkpoint"] == entry["checkpoints"][1]
    assert {r["step"] for r in _retention_records(tmp_path) if r["during"] == "two"} >= {entry["best_checkpoint"]}


def test_a_failed_stage_that_goes_on_records_its_retention_without_gating(tmp_path: Path) -> None:
    one = Retaining([0.5, 0.9, 0.9, 0.9], retained=0.0)
    result = _two_stages(tmp_path, [0.1] * 12, one, advance_on_fail=True, retest_every=100)
    entry = _status(tmp_path)["two"]
    assert entry["state"] == "failed"
    assert entry["retention"][0]["stage"] == "one"
    assert entry["retention"][0]["retained"] is False
    assert "forgot" not in entry
    assert result.results[1].best == entry["best_checkpoint"]


def test_retention_exams_survive_a_resumed_run(tmp_path: Path) -> None:
    one = Retaining([0.5, 0.9, 0.9, 0.9], retained=0.9)
    stages = (_scored("one"), _scored("two", "one"))
    environments = {"one": one, "two": Synthetic([0.1] * 12)}
    CurriculumTrainer(
        tmp_path, environments, stages=stages, checkpoint_every=EVERY, retest_every=1, stop_after_checkpoints=6
    ).run()
    before = _retention_records(tmp_path)
    CurriculumTrainer(tmp_path, environments, stages=stages, checkpoint_every=EVERY, retest_every=1).run()
    assert _retention_records(tmp_path)[: len(before)] == before


def test_the_stage_page_charts_each_earlier_stage_over_the_checkpoints_with_a_forgot_mark(tmp_path: Path) -> None:
    one = Forgetting([0.5, 0.9, 0.9, 0.9], retained=0.9, forgot_at=(6,))
    _two_stages(tmp_path / "run", [0.5, 0.9, 0.99, 0.9, 0.9, 0.9], one, retest_every=1)
    out = tmp_path / "site"
    site.write_site(tmp_path / "run", out)
    text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(out.rglob("*.html")))
    assert "Earlier skills on this stage" in text
    assert "its own best" in text
    assert "forgot" in text
    assert "forgotten at 1 checkpoint(s)" in text


def test_each_stage_start_logs_the_resident_memory_at_its_phases(tmp_path: Path) -> None:
    CurriculumTrainer(
        tmp_path,
        {"one": Synthetic([0.9, 0.9, 0.9]), "two": Synthetic([0.9, 0.9, 0.9])},
        stages=(_stage("one"), _stage("two", "one")),
        checkpoint_every=EVERY,
        log_every=1,
    ).run()
    lines = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    memory = [x for x in lines if x.get("phase") == "memory"]
    starts = [(x["stage"], x["part"]) for x in memory if x["part"] != "step"]
    parts = ["stage_start", "after_start", "after_first_step"]
    assert starts == [("one", p) for p in parts] + [("two", p) for p in parts]
    assert all(x["rss_anon_bytes"] > 0 and x["compiles_total"] >= 0 for x in memory)
    # One `step` line per logged step, in the order of the logged steps.
    metrics = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    stepped = [x["step"] for x in memory if x["part"] == "step"]
    assert stepped
    assert stepped == [x["step"] for x in metrics]
    counts = [x["compiles_total"] for x in memory]
    assert counts == sorted(counts)  # a running total never goes down


def test_a_forced_pass_counts_a_failing_stage_as_passed(tmp_path: Path) -> None:
    stages = (_stage("one"), _stage("two", "one"))
    result = CurriculumTrainer(
        tmp_path,
        {"one": Synthetic([0.1]), "two": Synthetic([0.1])},
        stages=stages,
        checkpoint_every=EVERY,
        force_pass=True,
    ).run()
    assert result.results[0].passed
    assert _status(tmp_path)["one"]["passed"] is True


def test_memory_every_writes_a_memory_line_at_every_that_many_steps(tmp_path: Path) -> None:
    CurriculumTrainer(
        tmp_path,
        {"one": Synthetic([0.9, 0.5, 0.9, 0.5, 0.9, 0.5])},
        stages=(_stage("one"),),
        checkpoint_every=EVERY,
        log_every=3,
        memory_every=1,
    ).run()
    lines = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    stepped = [x["step"] for x in lines if x.get("phase") == "memory" and x["part"] == "step"]
    logged = [json.loads(x)["step"] for x in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {1, 2, 3, 4, 5} <= set(stepped)
    assert stepped == sorted(stepped)
    assert len(stepped) == len(set(stepped))  # never twice for one step
    assert set(logged) <= set(stepped)


def test_the_heap_is_trimmed_after_the_first_step_and_after_the_first_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []
    monkeypatch.setattr(curriculum_trainer, "trim_heap", lambda: seen.append(len(list(tmp_path.glob("checkpoints/*")))))
    CurriculumTrainer(
        tmp_path,
        {"one": Synthetic([0.1, 0.1, 0.1, 0.1])},
        stages=(_stage("one", cap=3 * EVERY),),
        checkpoint_every=EVERY,
    ).run()
    assert seen[0] == 0
    assert seen[1] >= 1  # first step: before any checkpoint; second: after the first one
    assert len(seen) == 2  # not at every later checkpoint


@pytest.mark.parametrize("free", [True, False])
def test_the_exams_compiled_programs_are_dropped_after_a_checkpoint_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free: bool
) -> None:
    kept: dict[str, Any] = {"exam": object()}
    monkeypatch.setattr(aimexam, "_RESETS", kept)
    CurriculumTrainer(
        tmp_path,
        {"one": Synthetic([0.1, 0.1, 0.1, 0.1])},
        stages=(_stage("one", cap=2 * EVERY),),
        checkpoint_every=EVERY,
        free_exam_programs=free,
    ).run()
    assert (len(kept) == 0) is free


class _Interrupted(Exception):
    pass


@dataclass
class _DiesBeforeFirstCheckpoint(Synthetic):
    def step(self, state: Any, step: int) -> Any:
        raise _Interrupted


def test_a_stage_that_started_but_has_no_checkpoint_shows_as_training(tmp_path: Path) -> None:
    run = tmp_path / "run"
    trainer = CurriculumTrainer(
        run, {"one": _DiesBeforeFirstCheckpoint([0.5])}, stages=(_stage("one"),), checkpoint_every=EVERY
    )
    with pytest.raises(_Interrupted):
        trainer.run()
    assert _status(run)["one"]["state"] == "training"
    assert json.loads((run / "stages.json").read_text())["current"] == "one"
    records = {s["stage"]: s for s in live.stages_document(run)["stages"]}
    assert records["one"]["state"] == "training"
    out = tmp_path / "site"
    site.write_site(run, out)
    page = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", (out / "index.html").read_text(encoding="utf-8")))
    assert f"{site.stage_title('one')} ○ not started" not in page


@dataclass
class Requesting(Synthetic):
    """A stage that files an end-stage request while it trains its `at`-th step."""

    run: Path | None = None
    at: int = 3
    stage: str | None = None

    def step(self, state: Any, step: int) -> Any:
        if state["steps"] + 1 == self.at and self.run is not None:
            request_end_stage(self.run, self.stage)
        return super().step(state, step)


def test_an_end_stage_request_ends_the_stage_at_its_next_checkpoint_and_hands_on_its_best(tmp_path: Path) -> None:
    scores = [0.81 + 0.05 * (k % 2) if k % 2 else 0.5 for k in range(10)]
    one = Requesting(scores, run=tmp_path)
    two = Synthetic([0.9])
    stages = (_stage("one", cap=20), _stage("two", "one"))
    CurriculumTrainer(tmp_path, {"one": one, "two": two}, stages=stages, checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["checkpoints"] == [2, 4]
    assert entry["ended_by_request"] is True
    assert entry["state"] == "passed"
    assert entry["result"] == "capped, not plateaued, ended by request"
    assert entry["best_checkpoint"] == 4
    assert two.starts == [checkpoint_path(tmp_path, 4).read_bytes()]
    assert not (tmp_path / END_STAGE_NAME).exists()
    assert "ended_by_request" not in _status(tmp_path)["two"]


def test_an_end_stage_request_for_another_stage_is_left_alone(tmp_path: Path) -> None:
    scores = [0.9, 0.5] * 5
    one = Requesting(scores, run=tmp_path, stage="two")
    stages = (_stage("one", cap=8), _stage("two", "one"))
    CurriculumTrainer(tmp_path, {"one": one, "two": Synthetic([0.9])}, stages=stages, checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["checkpoints"] == [2, 4, 6, 8]
    assert "ended_by_request" not in entry


def test_the_stage_page_says_ended_by_request(tmp_path: Path) -> None:
    scores = [0.81 + 0.05 * k for k in range(10)]
    stages = (_stage("one", cap=20), _stage("two", "one"))
    run = tmp_path / "run"
    CurriculumTrainer(
        run, {"one": Requesting(scores, run=run), "two": Synthetic([0.9])}, stages=stages, checkpoint_every=EVERY
    ).run()
    out = tmp_path / "site"
    site.write_site(run, out)
    text = (out / f"stage-{site.slug('one')}.html").read_text(encoding="utf-8")
    assert "ended by request" in text


def test_the_end_stage_command_writes_the_request_file(tmp_path: Path) -> None:
    assert main(["sim", "train", "end-stage", "--run-dir", str(tmp_path), "--stage", "aim"]) == 0
    assert json.loads((tmp_path / END_STAGE_NAME).read_text(encoding="utf-8")) == {"stage": "aim"}


def _ladder_exam(ladder: dict[str, float], episodes: float = 64.0) -> dict[str, Any]:
    kinds = ("flat", "slope", "stairs", "drop", "ladder")
    good = {f"{n}_{k}": v for k in kinds for n, v in (("reach_rate", 0.9), ("time", 3.0), ("fall_health", 0.0))}
    good.update({f"episodes_{k}": 64.0 for k in kinds})
    policy = {**good, **ladder, "episodes_ladder": episodes}
    return {
        "holdout": {"policy": policy, "scripted": dict(good)},
        "training": {"policy": {"return": -5.0}, "scripted": {"return": -6.0}},
    }


_LADDER_WARM = {"training": {"policy": {"return": -9.0}}, "holdout": {"policy": {"time_flat": 4.0}}}


def test_ladder_training_fails_a_policy_below_the_scripted_mover_on_ladders() -> None:
    stage = movement_stage(ladder_training=True)
    assert stage.not_used() == []
    for worse in ({"reach_rate_ladder": 0.5}, {"time_ladder": 3.5}, {"fall_health_ladder": 5.0}):
        assert not stage.passes(_ladder_exam(worse), _LADDER_WARM)


def test_ladder_training_passes_a_policy_at_parity_on_ladders() -> None:
    stage = movement_stage(ladder_training=True)
    assert stage.passes(_ladder_exam({}), _LADDER_WARM)


def test_ladder_rules_with_too_few_episodes_do_not_block_the_stage_without_ladder_training() -> None:
    stage = movement_stage()
    assert stage.unmeasured_required(_ladder_exam({}, episodes=3.0)) == []
    assert stage.passes(_ladder_exam({"reach_rate_ladder": 0.0}, episodes=3.0), _LADDER_WARM)


def _rule_json(stage: StageDeclaration) -> list[dict[str, Any]]:
    rules: Any = stage.as_json()["rules"]
    return list(rules)


def test_a_stage_without_ladder_training_writes_no_ladder_floor_keys() -> None:
    stage = movement_stage()
    exam = _ladder_exam({}, episodes=0.0)
    exam["holdout"]["policy"]["episodes_stairs"] = 0.0
    for entry in stage.rule_results(exam, _LADDER_WARM):
        assert "required" not in entry
    assert all("required" not in r for r in _rule_json(stage))
    assert {r["min_count"] for r in _rule_json(stage) if "min_count" in r} == {MIN_RATE_EPISODES}


def test_ladder_training_names_the_missing_ladder_episodes() -> None:
    stage = movement_stage(ladder_training=True)
    exam = _ladder_exam({}, episodes=11.0)
    assert stage.unmeasured_required_reasons(exam) == ["not enough ladder episodes (11 of 64)"]
    assert stage.unmeasured_required_reasons(_ladder_exam({}, episodes=64.0)) == []
    results = stage.rule_results(exam, _LADDER_WARM)
    assert [r["required"] for r in results if r["status"] == "not_measured"] == [True] * 3
    ladder = {r["min_count"] for r in _rule_json(stage) if r["metric"].endswith("_ladder")}
    assert ladder == {64}


def test_ladder_training_leaves_a_ladder_with_too_few_episodes_not_measured() -> None:
    stage = movement_stage(ladder_training=True)
    bad = {"reach_rate_ladder": 0.0}
    assert stage.not_measured(_ladder_exam(bad, episodes=63.0)) == [
        "fall_health_ladder",
        "reach_rate_ladder",
        "time_ladder",
    ]
    assert stage.unmeasured_required(_ladder_exam(bad, episodes=63.0)) == stage.not_measured(
        _ladder_exam(bad, episodes=63.0)
    )
    assert not stage.passes(_ladder_exam({}, episodes=63.0), _LADDER_WARM)
    assert stage.passes(_ladder_exam({}, episodes=64.0), _LADDER_WARM)
    assert stage.not_measured(_ladder_exam(bad, episodes=64.0)) == []
    assert not stage.passes(_ladder_exam(bad, episodes=64.0), _LADDER_WARM)


@dataclass
class TwoMetrics(Synthetic):
    """A stage with a main metric `score` and a second rule metric `other`; it examines a later checkpoint with
    `other_now` on the second one and a score inside the noise band on the first."""

    other_now: float = 0.0

    def exam(self, state: Any) -> dict[str, Any]:
        score = self.scores[min(state["steps"] // EVERY - 1, len(self.scores) - 1)]
        return self._split(score, 0.9)

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        return self._split(0.875, self.other_now)

    def _split(self, score: float, other: float) -> dict[str, Any]:
        split = {
            "policy": {"score": score, "other": other},
            "scripted": {"score": THRESHOLD, "other": 0.5},
            "spread": {"score": self.spread, "other": 0.0},
        }
        return {"training": split, "holdout": split}


def _two_metric_stage(name: str, starts_from: str | None = None) -> StageDeclaration:
    return replace(
        _stage(name, starts_from),
        metrics=(StageMetric("score", "Score", "higher"), StageMetric("other", "Other", "higher")),
        rules=(ExamRule("score", "value", THRESHOLD), ExamRule("other", "value", 0.5)),
        main_metric="score",
    )


def _two_metric_run(tmp_path: Path, other_now: float) -> dict[str, Any]:
    one = TwoMetrics([0.5, 0.875, 0.875, 0.875], other_now=other_now)
    stages = (_two_metric_stage("one"), _scored("two", "one"))
    CurriculumTrainer(
        tmp_path, {"one": one, "two": Synthetic([0.5, 0.9, 0.9, 0.9])}, stages=stages, checkpoint_every=EVERY
    ).run()
    return _status(tmp_path)


def test_losing_a_rule_other_than_the_main_metric_fails_retention(tmp_path: Path) -> None:
    status = _two_metric_run(tmp_path, 0.1)
    entry = status["two"]["retention"][0]
    assert entry["retained"] is False
    assert {r["metric"]: r["retained"] for r in entry["rules"]} == {"score": True, "other": False}
    assert status["two"]["forgot"] == ["one"]


def test_keeping_every_rule_retains_the_stage_with_one_verdict_per_rule(tmp_path: Path) -> None:
    status = _two_metric_run(tmp_path, 0.9)
    entry = status["two"]["retention"][0]
    assert entry["retained"] is True
    assert [r["metric"] for r in entry["rules"]] == ["score", "other"]
    assert status["two"]["passed"] is True


def _movement_exam(step: int, *, reach: float, time: float, fall: float, ret: float) -> dict[str, Any]:
    kinds = ("flat", "slope", "stairs", "drop")
    policy: dict[str, float] = {"return": ret}
    scripted: dict[str, float] = {"return": 0.0}
    for kind in kinds:
        policy |= {f"reach_rate_{kind}": reach, f"time_{kind}": time}
        policy |= {f"fall_health_{kind}": fall, f"episodes_{kind}": 64}
        scripted |= {f"reach_rate_{kind}": 0.9, f"time_{kind}": 4.0}
        scripted |= {f"fall_health_{kind}": 0.05, f"episodes_{kind}": 64}
    spread = dict.fromkeys(policy, 0.0)
    split = {"policy": policy, "scripted": scripted, "spread": spread}
    return {"training": split, "holdout": split, "step": step}


def _movement_retention(now: dict[str, Any]) -> dict[str, Any]:
    decl = LEVEL0_MOVEMENT
    warm = _movement_exam(0, reach=0.2, time=9.0, fall=0.3, ret=-9.0)
    best = _movement_exam(10, reach=0.95, time=5.0, fall=0.02, ret=-2.0)
    return curriculum_trainer.retention_entry(decl, now, [warm, best])


def test_a_retention_entry_carries_the_benchmark_flaws_of_its_exam() -> None:
    now = _movement_exam(20, reach=0.95, time=5.0, fall=0.02, ret=-2.0)
    for kind in ("flat", "slope", "stairs", "drop"):
        now["holdout"]["scripted"][f"reach_rate_{kind}"] = 0.01
    flaws = LEVEL0_MOVEMENT.benchmark_flaws(now)
    assert flaws
    assert _movement_retention(now)["benchmark_flaws"] == flaws


def test_a_policy_with_zeroed_movement_weights_fails_movement_retention() -> None:
    zeroed = _movement_exam(20, reach=0.0, time=0.0, fall=30.0, ret=-9.0)
    entry = _movement_retention(zeroed)
    assert entry["retained"] is False
    failed = {r["metric"] for r in entry["rules"] if not r["retained"]}
    assert {"reach_rate_flat", "fall_health_flat"} <= failed


def test_a_movement_time_worse_than_the_benchmark_is_not_retained_whatever_its_own_best() -> None:
    # The old 10% tolerance of the stage's own best is gone: only the pass rule counts.
    assert _movement_retention(_movement_exam(20, reach=0.95, time=5.49, fall=0.02, ret=-2.0))["retained"] is False
    assert _movement_retention(_movement_exam(20, reach=0.95, time=5.51, fall=0.02, ret=-2.0))["retained"] is False


def test_a_return_that_moved_between_stages_does_not_fail_retention() -> None:
    entry = _movement_retention(_movement_exam(20, reach=0.95, time=4.0, fall=0.02, ret=-50.0))
    assert entry["retained"] is True
    assert all(r["metric"] != "return" for r in entry["rules"])


@dataclass
class SlowRecord(Synthetic):
    """A stage whose record plays a slow rollout on the trainer's writer thread, as the stages with their own do."""

    trainer: Trainer | None = None
    done: list[int] = field(default_factory=list)
    reads: list[bool] = field(default_factory=list)

    def record(self, state: Any, step: int, run_dir: Path) -> None:
        assert self.trainer is not None

        def play() -> Any:
            time.sleep(0.3)
            self.reads.append("exam" in aimexam._RESETS)
            self.done.append(step)
            raise _Interrupted

        self.trainer.write_records(run_dir, step, play)


def _slow_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: Any
) -> tuple[SlowRecord, CurriculumTrainer, Trainer]:
    monkeypatch.setattr(aimexam, "_RESETS", {"exam": object()})
    trainer = Trainer(tmp_path, TrainConfig(hidden=8, rollout_episodes=8, exam_episodes=4, episode_seconds=1.0))
    env = SlowRecord([0.1] * 8, trainer=trainer)
    run = CurriculumTrainer(
        tmp_path, {"one": env}, stages=(_stage("one", cap=8 * EVERY),), checkpoint_every=EVERY, **options
    )
    return env, run, trainer


def test_a_stop_waits_for_the_record_the_last_checkpoint_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, run, _ = _slow_run(tmp_path, monkeypatch, stop_after_checkpoints=1)
    with pytest.raises(_Interrupted):
        run.run()
    assert env.done == [EVERY]


def test_exam_programs_are_not_dropped_while_a_record_rollout_may_read_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, run, _ = _slow_run(tmp_path, monkeypatch, stop_after_checkpoints=1, free_exam_programs=True)
    with pytest.raises(_Interrupted):
        run.run()
    assert env.reads == [True]


class _Clock:
    """A fake monotonic clock that the stage environment advances."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Timed(Batched):
    """A batched stage whose steps take 2 s per step and 10 samples per step, and whose exam takes 100 s."""

    clock: _Clock = field(default_factory=_Clock)

    def start(self, checkpoint: bytes | None) -> Any:
        self.clock.now += 50.0  # setup and cloning
        return super().start(checkpoint)

    def steps(self, state: Any, step: int, count: int) -> Any:
        self.clock.now += 2.0 * count
        return super().steps(state, step, count)

    def exam(self, state: Any) -> dict[str, Any]:
        self.clock.now += 100.0
        return super().exam(state)


@pytest.mark.parametrize("name", ["level0-2-aim", "level0-3-shoot", "level0-4-positional", "level0-5-grenades"])
def test_samples_per_second_counts_training_steps_since_the_last_line(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Timed([0.5, 0.75, 0.9375, 0.875, 0.90625])
    monkeypatch.setattr(time, "monotonic", env.clock)
    CurriculumTrainer(tmp_path, {name: env}, stages=(_stage(name, cap=8),), checkpoint_every=4, log_every=2).run()
    lines = [json.loads(line) for line in (tmp_path / "timing.jsonl").read_text().splitlines()]
    timing = [line for line in lines if "phase" not in line]
    assert [line["step"] for line in timing] == [2, 4, 6, 8]
    # 10 samples per 2 s step: 5 per second, whatever the setup, exam and the lines before took.
    assert [line["samples_per_second"] for line in timing] == [5.0, 5.0, 5.0, 5.0]


@dataclass
class SlowRetention(Retaining):
    """An earlier stage whose exam of a later stage's checkpoint takes 1000 s on the fake clock."""

    clock: _Clock = field(default_factory=_Clock)

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        self.clock.now += 1000.0
        return super().examine(checkpoint)


def test_samples_per_second_leaves_out_the_exams_of_earlier_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock()
    one = SlowRetention([0.5, 0.9, 0.9, 0.9], retained=0.9, clock=clock)
    two = Timed([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], clock=clock)
    monkeypatch.setattr(time, "monotonic", clock)
    stages = (_scored("one"), _scored("two", "one"))
    CurriculumTrainer(
        tmp_path,
        {"one": one, "two": two},
        stages=stages,
        checkpoint_every=EVERY,
        log_every=1,
        retest_every=1,
    ).run()
    lines = [json.loads(line) for line in (tmp_path / "timing.jsonl").read_text().splitlines()]
    rates = [
        line["samples_per_second"]
        for line in lines
        if "phase" not in line and line["step"] > 0 and "samples_per_second" in line
    ]
    # 10 samples per 2 s step: 5 per second, with no retention exam time in any window.
    assert len(rates) > 2
    assert set(rates) == {5.0}


def _falling_below_the_warm_start() -> StageDeclaration:
    return replace(_stage("one", window=20, cap=20), main_metric="score")


def test_two_exams_in_a_row_below_the_warm_start_log_a_collapse_alert_and_the_stage_goes_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scores = [0.5, 0.3, 0.2, 0.2, 0.2]
    CurriculumTrainer(
        tmp_path,
        {"one": Synthetic(scores, spread=0.0, fires=True)},
        stages=(_falling_below_the_warm_start(),),
        checkpoint_every=EVERY,
    ).run()
    assert "collapse: stage one step 6" in capsys.readouterr().err
    exams = json.loads((tmp_path / "exams.json").read_text())["exams"]
    assert ["collapse" in e for e in exams[:4]] == [False, False, True, True]
    assert _status(tmp_path)["one"]["checkpoints"][-1] == 20


def test_with_stop_on_collapse_two_exams_below_the_warm_start_end_the_stage_as_failed(tmp_path: Path) -> None:
    scores = [0.5, 0.3, 0.2, 0.2, 0.2]
    trainer = CurriculumTrainer(
        tmp_path,
        {"one": Synthetic(scores, spread=0.0, fires=True)},
        stages=(_falling_below_the_warm_start(),),
        checkpoint_every=EVERY,
        stop_on_collapse=True,
    )
    trainer.run()
    entry = _status(tmp_path)["one"]
    assert entry["checkpoints"] == [2, 4, 6]
    assert entry["collapsed"] is True
    assert entry["state"] == "failed"


def test_a_stage_without_firing_never_collapses_however_far_its_metric_falls(tmp_path: Path) -> None:
    trainer = CurriculumTrainer(
        tmp_path,
        {"one": Synthetic([0.5, 0.3, 0.2, 0.2, 0.2], spread=0.0)},
        stages=(_falling_below_the_warm_start(),),
        checkpoint_every=EVERY,
        stop_on_collapse=True,
    )
    trainer.run()
    exams = json.loads((tmp_path / "exams.json").read_text())["exams"]
    assert not any("collapse" in e for e in exams)
    assert _status(tmp_path)["one"]["checkpoints"][-1] == 20


def test_a_collapse_after_a_passing_best_checkpoint_records_the_stage_as_passed(tmp_path: Path) -> None:
    trainer = CurriculumTrainer(
        tmp_path,
        {"one": Synthetic([0.5, 0.9, 0.2, 0.2, 0.2], spread=0.0, fires=True)},
        stages=(_falling_below_the_warm_start(),),
        checkpoint_every=EVERY,
        stop_on_collapse=True,
    )
    trainer.run()
    entry = _status(tmp_path)["one"]
    assert entry["collapsed"] is True
    assert entry["state"] == "passed"


@dataclass
class Fingerprinted(Synthetic):
    """A stage that says what its checkpoints were trained against."""

    def fingerprint(self, state: Any) -> dict[str, Any]:
        return {"schema": {"name": "checkpoint-fingerprint", "version": 1}, "layout": {"steps": state["steps"]}}


@dataclass
class WithLevel0Config(Synthetic):
    """A stage of another level that holds a level-0 config, as the level-2 environment does, but no fingerprint."""

    config: TrainConfig = field(default_factory=TrainConfig)


def test_only_a_stage_that_gives_a_fingerprint_gets_a_sidecar(tmp_path: Path) -> None:
    stages = (_stage("one", cap=4), _stage("two", "one", cap=4))
    CurriculumTrainer(
        tmp_path,
        {"one": Fingerprinted([0.9] * 3), "two": WithLevel0Config([0.9] * 3)},
        stages=stages,
        checkpoint_every=EVERY,
    ).run()
    names = sorted(p.name for p in (tmp_path / "checkpoints").glob("*.fingerprint.json"))
    assert names == ["step-00000002.fingerprint.json", "step-00000004.fingerprint.json"]
    assert json.loads((tmp_path / "checkpoints" / names[0]).read_text())["layout"] == {"steps": 2}


@dataclass
class StopsAt(Synthetic):
    """A stage that asks its run to stop during the step numbered `stop_step`."""

    stop_step: int = 3
    run: CurriculumTrainer | None = None

    def step(self, state: Any, step: int) -> Any:
        if state["steps"] + 1 == self.stop_step and self.run is not None:
            self.run.stop.set()
        return super().step(state, step)


def test_a_stop_requested_between_checkpoints_saves_a_checkpoint_at_the_next_step_and_resumes_from_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = StopsAt([0.5, 0.9, 0.9, 0.9], stop_step=3)
    run = CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage("one"),), checkpoint_every=EVERY)
    env.run = run
    result = run.run()
    assert result.stopped == "stopped at a checkpoint; run again to resume"
    assert result.step == 3
    assert sorted(p.name for p in (tmp_path / "checkpoints").glob("*")) != []
    assert "stop requested at step 3; stopping after this iteration" in capsys.readouterr().err
    resumed = Synthetic([0.5, 0.9, 0.9, 0.9])
    CurriculumTrainer(tmp_path, {"one": resumed}, stages=(_stage("one"),), checkpoint_every=EVERY).run()
    assert json.loads(resumed.starts[0])["steps"] == 3  # ty: ignore[invalid-argument-type]


def _gate_history(reach: list[float], time_flat: list[float]) -> list[dict[str, Any]]:
    exams = []
    for step, (r, t) in enumerate(zip(reach, time_flat, strict=True)):
        exam = _ladder_exam({"reach_rate_ladder": r})
        exam["step"] = 250 * (step + 1)
        exam["holdout"]["policy"]["time_flat"] = t
        exam["holdout"]["scripted"]["time_flat"] = 4.0
        exam["holdout"]["spread"] = {}
        exams.append(exam)
    return exams


def test_a_failing_stage_whose_best_checkpoint_stopped_improving_plateaus_though_a_passing_metric_creeps() -> None:
    stage = replace(movement_stage(ladder_training=True), plateau_window=5, min_exams=4)
    # The ladder reach rate fails its rule and peaks at the second exam; time_flat already beats the benchmark and
    # keeps moving by about its own size, so the metrics are never flat together.
    reach = [0.70, 0.79, 0.76, 0.73, 0.70, 0.68, 0.66]
    time_flat = [3.9, 3.5, 3.6, 3.55, 3.6, 3.55, 3.6]
    exams = _gate_history(reach, time_flat)
    assert not stage.passes(exams[1], exams[0])
    assert best_exam(stage, exams) is exams[1]
    assert curriculum_trainer._plateau(stage, exams) == (exams[2]["step"], exams[6]["step"])
    # While the best checkpoint is still gaining inside the window, the stage keeps running.
    rising = _gate_history([0.60, 0.65, 0.70, 0.75, 0.79, 0.79], [3.9, 3.8, 3.7, 3.6, 3.5, 3.4])
    assert curriculum_trainer._plateau(stage, rising) is None


def test_a_failing_stage_whose_best_checkpoint_is_not_beaten_still_runs_to_its_cap(tmp_path: Path) -> None:
    # Peak at the second exam, below the threshold, then a slow drift down: still not collapsed, never improving.
    one = Synthetic([0.5, 0.6, 0.59, 0.58, 0.57, 0.56, 0.55, 0.54], spread=0.0)
    CurriculumTrainer(tmp_path, {"one": one}, stages=(_stage("one", cap=40),), checkpoint_every=EVERY).run()
    entry = _status(tmp_path)["one"]
    assert entry["passed"] is False
    assert entry["best_checkpoint"] == 4
    assert entry["checkpoints"] == list(range(2, 41, 2))
    assert entry["capped"] is True


def _scored_exams(scores: list[float]) -> list[dict[str, Any]]:
    exams = []
    for k, score in enumerate(scores):
        exam = Synthetic([score], spread=0.0).exam({"steps": EVERY})
        exam["step"] = EVERY * (k + 1)
        exams.append(exam)
    return exams


def test_a_forgotten_checkpoint_does_not_make_the_stage_stalled() -> None:
    stage = replace(_stage("one", window=3), min_exams=3)
    exams = _scored_exams([0.5, 0.7, 0.6, 0.55, 0.5])
    window = exams[-3:]
    # The peak is older than the window, so with every checkpoint eligible the stage stalled.
    assert curriculum_trainer._stalled(stage, exams, window)
    # The peak forgot an earlier stage: the ranking skips it, so the best one is inside the window.
    forgotten = {int(exams[1]["step"])}
    assert best_exam(stage, exams, forgotten) is exams[2]
    assert not curriculum_trainer._stalled(stage, exams, window, forgotten)
    assert curriculum_trainer._plateau(stage, exams) is not None
    assert curriculum_trainer._plateau(stage, exams, forgotten) is None


def test_a_plateau_window_that_covers_every_exam_is_not_stalled() -> None:
    stage = replace(_stage("one", window=5), min_exams=5)
    exams = _scored_exams([0.5, 0.6, 0.5, 0.4, 0.3])
    assert curriculum_trainer._stalled(stage, exams, exams) is False
    assert curriculum_trainer._plateau_state(stage, exams) == (None, False)


def test_the_trainer_judges_a_stalled_stage_once_per_exam(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = replace(_stage("one", window=3), min_exams=3)
    exams = _scored_exams([0.5, 0.7, 0.6, 0.55, 0.5])
    calls: list[int] = []
    real = curriculum_trainer._stalled

    def counting(*args: Any, **kwargs: Any) -> bool:
        calls.append(1)
        return bool(real(*args, **kwargs))

    monkeypatch.setattr(curriculum_trainer, "_stalled", counting)
    window, stalled = curriculum_trainer._plateau_state(stage, exams)
    assert window is not None
    assert stalled is True
    assert len(calls) == 1


def test_every_stage_main_metric_is_a_metric_the_stage_declares() -> None:
    for decl in CURRICULUM:
        if decl.main_metric is not None:
            assert decl.main_metric in {m.key for m in decl.metrics}, decl.stage.name


class _Cfg(BaseModel):
    model_config = ConfigDict(frozen=True)
    exam_seed: int = 7


@dataclass
class Seeded(Synthetic):
    config: Any = field(default_factory=_Cfg)
    seen: list[int] = field(default_factory=list)

    def exam(self, state: Any) -> dict[str, Any]:
        self.seen.append(self.config.exam_seed)
        return super().exam(state)


def test_exams_alternate_their_seed_and_the_configured_seed_is_put_back(tmp_path: Path) -> None:
    env = Seeded([0.9, 0.5] * 4)
    CurriculumTrainer(tmp_path, {"one": env}, stages=(_stage("one", cap=8),), checkpoint_every=EVERY).run()
    assert env.seen == [7, 1007, 7, 1007]
    assert env.config.exam_seed == 7
    assert [e["exam_seed"] for e in json.loads((tmp_path / "exams.json").read_text())["exams"]] == [7, 1007, 7, 1007]
