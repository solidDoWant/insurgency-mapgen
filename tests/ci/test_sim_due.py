"""Which part of the daily stages a push run plays."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from tests.ci import quick_plan as qp
from tests.ci import sim_due as sd
from tests.ci import sim_groups as sg

HOUR = 3600.0
NOW = datetime.fromisoformat(sd.GROUPS_SINCE).timestamp() + 1000 * HOUR
NAMES = ["sim-5", "sim-6", "sim-7", "perf"]
PLANS = dict.fromkeys(NAMES, (2000, 600.0))


def _run(hours: float, **results: str | None) -> list[dict[str, Any]]:
    """The check runs of a run that ended `hours` ago; one with None never ended, so it has no times."""

    def text(seconds: float) -> str:
        return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    end = NOW - hours * HOUR
    return [
        {
            "id": i,
            "name": f"stage: {name.replace('_', '-')}",
            "conclusion": result or "failure",
            "started_at": text(end - 600 if result else end),
            "completed_at": text(end),
        }
        for i, (name, result) in enumerate({"unit": "success", **results}.items())
    ]


def _history(*runs: list[dict[str, Any]]) -> sd.History:
    return sd.read_history([str(i) for i in range(len(runs))], NAMES, NOW, lambda sha: runs[int(sha)])


def test_the_newest_result_of_a_stage_counts_and_a_skipped_or_unfinished_one_is_none() -> None:
    history = _history(
        [],  # superseded: no stage at all
        _run(1, sim_5="skipped", sim_6="failure", sim_7=None),
        _run(3, sim_5="success", sim_6="success", sim_7="success"),
    )
    assert history.played == ["1", "2"]
    assert {n: (r.age / HOUR, r.passed, r.run) for n, r in history.last.items()} == {
        "sim-5": (3, True, 1),
        "sim-6": (1, False, 0),
        "sim-7": (3, True, 1),
    }


def test_a_result_that_the_report_at_the_end_of_the_run_gave_counts() -> None:
    def reported(name: str, result: str, title: str) -> dict[str, Any]:
        now = datetime.fromtimestamp(NOW, UTC).isoformat()
        times = {"started_at": now, "completed_at": now}
        return {"name": f"stage: {name}", "conclusion": result, **times, "output": {"title": title}}

    ended = sd.ended_stages(
        [
            reported("sim-5", "success", "sim-5 passed in 1350s"),
            reported("sim-6", "failure", "sim-6 failed in 2282s"),
            reported("sim-7", "failure", "sim-7 did not finish: the ci pod was deleted"),
        ]
    )
    assert ended == {"sim-5": (NOW, True), "sim-6": (NOW, False)}


def test_a_result_from_before_the_files_moved_between_the_groups_does_not_count() -> None:
    before = (NOW - datetime.fromisoformat(sd.GROUPS_SINCE).timestamp()) / HOUR + 1
    assert _history(_run(before, sim_5="success")).last == {}


def test_a_stage_is_due_when_it_was_changed_is_red_or_has_no_result_of_the_last_day() -> None:
    fresh = _history(_run(1, sim_5="success", sim_6="success", sim_7="success", perf="success"))
    assert sd.choose(fresh, {}, PLANS) == []
    assert sd.choose(fresh, {"sim-7": 1, "sim-6": 5}, PLANS) == ["sim-6", "sim-7"]
    red = _history(_run(1, sim_5="success", sim_6="failure", sim_7="success", perf="success"))
    assert sd.choose(red, {}, PLANS) == ["sim-6"]
    old = _history(_run(1, sim_5="success"), _run(25, sim_6="success"), _run(30, sim_7="success"))
    assert sd.choose(old, {}, PLANS) == ["perf", "sim-7", "sim-6"]  # never played, then the longest ago


def test_red_stages_leave_half_of_the_first_part_to_the_oldest_ones_and_a_long_run_goes_on() -> None:
    names = [f"sim-{n}" for n in range(5, 75)]
    plans = dict.fromkeys(names, (2000, 600.0))  # three fit side by side, so the first part holds nine
    red = names[:20]
    history = sd.History(last={n: sd.Result(HOUR, False, 0) for n in red})
    chosen = sd.choose(history, {}, plans)
    first = chosen[:9]
    assert qp.play({n: plans[n] for n in first}) <= sd.PART_SECONDS
    assert (len(set(first) & set(red)), len(set(first) - set(red))) == (3, 6)
    assert len(chosen) == 42  # fourteen times three in LONG_SECONDS
    assert qp.play({n: plans[n] for n in chosen}) <= sd.LONG_SECONDS
    assert sd.choose(history, {}, {n: plans[n] for n in red}) == red  # nothing else is due


def test_a_stage_that_is_longer_than_a_part_is_played_alone() -> None:
    assert sd.choose(sd.History(), {}, {"sim-slow": (2000, 9000.0), "perf": (3000, 300.0)}) == ["sim-slow"]


def test_a_changed_stage_stays_first_until_it_has_run_but_for_two_runs_at_most(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sd, "touched", lambda changed, names: dict.fromkeys(changed, 1))
    changes = {"0": ["sim-5"], "1": ["sim-5", "sim-6", "sim-7"], "2": ["perf"]}
    history = _history(_run(1, sim_6="success"), _run(2, sim_5="success", sim_7="success"), _run(3, perf="success"))
    touch = sd.recently_touched(history, NAMES, "head", lambda base, head: changes[base])
    # sim-6 has run since its change; sim-7 changed after the run before the last one and has not run since.
    assert touch == {"sim-5": 1, "sim-7": 1}


def test_a_change_touches_the_stages_of_its_own_tests() -> None:
    names = sd.stages()
    file = next(f for f in sg.shard()[sg.QUICK_GROUPS] if f.startswith("tests/sim/"))
    importers = set(sd.st.own_and_importing_tests([file]))
    assert file in importers
    touch = sd.touched([file], names)
    assert set(touch) == {sd.st.file_stage(f) for f in importers} & set(names)
    assert touch[f"sim-{sg.QUICK_GROUPS + 1}"] == 1
    source, tests = next((s, t) for s, t in sd.must_tests().items() if any(sd.st.file_stage(f) in names for f in t))
    touch = sd.touched([source], names)
    assert max(touch.values()) >= sd.MUST_WEIGHT, (source, tests)


def test_the_files_of_the_must_list_exist() -> None:
    for source, tests in sd.must_tests().items():
        for file in (source, *tests):
            assert (sg.ROOT / file).is_file(), f"{sd.MUST_FILE} names {file}"


def test_ci_gives_each_stage_to_the_run_that_its_tests_belong_to() -> None:
    stages = yaml.safe_load((sg.ROOT / "ci.yaml").read_text())["stages"]
    daily = {name for name, stage in stages.items() if stage.get("push-run") == "daily"}
    assert {name for name, stage in stages.items() if "push-run" in stage} == daily
    assert daily >= {*sd.stages(), "daily"}
    assert not daily & {"quick", "lint", "unit", "solve", "docs", "scripts"}
    simulator = {name for name in stages if name == "sim" or name.startswith("sim-")}
    assert {name for name in simulator if not sg.is_quick_group(name)} == simulator & daily


def test_every_push_run_keeps_the_quick_stages() -> None:
    names = set(sd.stages())
    quick = {"sim"} | {f"sim-{n}" for n in range(2, sg.QUICK_GROUPS + 1)}
    assert not names & {*quick, "lint", "unit", "solve", "docs", "scripts"}
    assert names | quick >= {f"sim-{n}" for n in range(2, sg.GROUPS + 1)} | {"sim-slow", "sim-pipeline", "perf"}
    assert set(qp.daily_stages(sorted(names))) == names


def _lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    sd.main()
    return capsys.readouterr().out.splitlines()


def test_a_run_writes_its_part_and_skips_the_other_daily_stages(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setenv("CI_SHARED_DIR", str(tmp_path))
    monkeypatch.setattr(sd, "newest_commits", lambda head, now: [])
    monkeypatch.delenv(sd.SWITCH, raising=False)
    assert _lines(capsys) == []
    monkeypatch.setenv(sd.SWITCH, "1")
    monkeypatch.setattr(sd, "choose", lambda *_: ["perf", "sim-9"])
    skipped = _lines(capsys)
    assert skipped == [f"{name} {sd.REASON}" for name in sd.stages() if name not in ("perf", "sim-9")] != []
    assert (tmp_path / "part-stages").read_text() == "perf\nsim-9\n"
    # The red-master guard takes a skipped stage with this word for a cancelled run.
    assert "superseded:" not in sd.REASON


def test_a_daily_run_plays_nothing_when_github_does_not_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def no_answer(*_: object) -> list[str]:
        raise OSError("no route")

    monkeypatch.setenv(sd.SWITCH, "1")
    monkeypatch.setenv("CI_SHARED_DIR", str(tmp_path))
    monkeypatch.setattr(sd, "newest_commits", no_answer)
    # `daily` is not skipped: it finds no stage and fails, so a lasting fault is seen.
    assert [line.split()[0] for line in _lines(capsys)] == sd.stages()
    assert not (tmp_path / "part-stages").exists()


def test_the_daily_result_is_skipped_when_no_stage_is_due(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(sd.SWITCH, "1")
    monkeypatch.setattr(sd, "newest_commits", lambda head, now: [])
    monkeypatch.setattr(sd, "choose", lambda *_: [])
    assert [line.split()[0] for line in _lines(capsys)] == [*sd.stages(), "daily"]
