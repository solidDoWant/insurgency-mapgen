"""`advance_on_fail`: a failed stage hands its best checkpoint on, stays failed, and the run's verdict stays fail."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from mapgen.report import site
from mapgen.sim.curriculum_trainer import CurriculumRun, CurriculumTrainer, checkpoint_path
from tests.sim.test_curriculum_trainer import EVERY, Retaining, Synthetic, _scored, _stage, _status


def _run(folder: Path, first: Synthetic, stages: Any, *, advance: bool) -> tuple[CurriculumRun, Synthetic]:
    second = Synthetic([0.5, 0.9, 0.9, 0.9])
    run = CurriculumTrainer(
        folder, {"one": first, "two": second}, stages=stages, checkpoint_every=EVERY, advance_on_fail=advance
    ).run()
    return run, second


def _cap_failure() -> tuple[Synthetic, Any]:
    return Synthetic([0.5, 0.6]), (_stage("one", cap=6), _stage("two", "one"))


def _plateau_failure() -> tuple[Synthetic, Any]:
    return Synthetic([0.7]), (_stage("one", cap=40), _stage("two", "one"))


def _forgot_failure() -> tuple[Synthetic, Any]:
    # The first stage's best exam is 0.875 with a spread of 0.0625; the checkpoint of the second scores 0.749 on it.
    return Retaining([0.5, 0.875, 0.875, 0.875], retained=0.749), (_scored("one"), _scored("two", "one"))


FAILURES = [_cap_failure, _plateau_failure, _forgot_failure]


def _failing_stage(failure: Any) -> str:
    return "two" if failure is _forgot_failure else "one"


@pytest.mark.parametrize("failure", FAILURES)
def test_a_failed_stage_stops_the_run_without_the_option(tmp_path: Path, failure: Any) -> None:
    first, stages = failure()
    run, second = _run(tmp_path, first, stages, advance=False)
    assert run.stopped is not None
    assert not run.passed
    assert "continued" not in _status(tmp_path)[_failing_stage(failure)]
    if failure is not _forgot_failure:
        assert second.starts == []


@pytest.mark.parametrize("failure", [_cap_failure, _plateau_failure])
def test_a_failed_stage_hands_its_best_checkpoint_on_with_the_option(tmp_path: Path, failure: Any) -> None:
    first, stages = failure()
    run, second = _run(tmp_path, first, stages, advance=True)
    status = _status(tmp_path)
    assert status["one"]["state"] == "failed"
    assert status["one"]["passed"] is False
    assert status["one"]["continued"] is True
    assert second.starts == [checkpoint_path(tmp_path, status["one"]["best_checkpoint"]).read_bytes()]
    assert status["two"]["state"] == "passed"
    assert run.stopped is None
    assert run.failed == ("one",)
    assert not run.passed


def test_a_stage_that_forgot_an_earlier_stage_is_failed_and_continued_with_the_option(tmp_path: Path) -> None:
    one = Retaining([0.5, 0.875, 0.875, 0.875], retained=0.749)
    two = Synthetic([0.5, 0.9, 0.9, 0.9])
    stages = (_scored("one"), _scored("two", "one"), _scored("three", "two"))
    three = Synthetic([0.5, 0.9, 0.9, 0.9])
    run = CurriculumTrainer(
        tmp_path,
        {"one": one, "two": two, "three": three},
        stages=stages,
        checkpoint_every=EVERY,
        advance_on_fail=True,
    ).run()
    status = _status(tmp_path)
    assert status["two"]["state"] == "failed"
    assert status["two"]["forgot"] == ["one"]
    assert status["two"]["continued"] is True
    assert "three" in status
    assert run.failed[0] == "two"
    assert not run.passed


def test_a_run_that_passes_every_stage_has_a_passing_verdict(tmp_path: Path) -> None:
    run, _ = _run(tmp_path, Synthetic([0.9]), (_stage("one"), _stage("two", "one")), advance=True)
    assert run.passed
    assert run.failed == ()
    assert all("continued" not in e for e in _status(tmp_path).values())


def test_a_resumed_run_whose_last_stage_failed_goes_on_only_with_the_option(tmp_path: Path) -> None:
    first, stages = _plateau_failure()
    stopped, _ = _run(tmp_path, first, stages, advance=False)
    assert stopped.stopped is not None
    again, second = _run(tmp_path, Synthetic([0.7]), stages, advance=False)
    assert again.stopped is not None
    assert second.starts == []
    resumed, second = _run(tmp_path, Synthetic([0.7]), stages, advance=True)
    assert resumed.stopped is None
    assert second.starts != []
    assert _status(tmp_path)["one"]["continued"] is True
    assert not resumed.passed


def test_the_dashboard_shows_a_continued_stage_as_failed_and_continued(tmp_path: Path) -> None:
    first, stages = _cap_failure()
    _run(tmp_path / "run", first, stages, advance=True)
    out = tmp_path / "site"
    site.write_site(tmp_path / "run", out)
    page = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", (out / "index.html").read_text(encoding="utf-8")))
    assert f"{site.stage_title('one')} ✘ failed (continued)" in page
    assert f"{site.stage_title('two')} ✔ passed" in page
    assert "The run failed." in page
    assert "capped" not in page.lower().replace("capped, not plateaued", "")


def test_a_continued_stage_of_a_run_with_continue_after_cap_is_not_shown_as_capped(tmp_path: Path) -> None:
    first, stages = _cap_failure()
    run = tmp_path / "run"
    _run(run, first, stages, advance=True)
    (run / "config.yaml").write_text("continue_after_cap: true\n", encoding="utf-8")
    assert site._state(site._load(run, tmp_path / "out"), "one")["state"] == "failed"
