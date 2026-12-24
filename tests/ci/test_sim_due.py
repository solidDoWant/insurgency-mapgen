"""Which part of the daily stages a push run plays."""

import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from tests.ci import quick_plan as qp
from tests.ci import select_tests as st
from tests.ci import sim_due as sd
from tests.ci import sim_groups as sg

HOUR = 3600.0
NOW = datetime.fromisoformat(sd.FULL_SINCE).timestamp() + 1000 * HOUR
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


def _files(**stages: str) -> dict[str, frozenset[str]]:
    """Stages and their files, one letter each."""
    return {name.replace("_", "-"): frozenset(files) for name, files in stages.items()}


FILES = _files(sim_5="a", sim_6="b", sim_7="c", perf="p")


def _history(*runs: list[dict[str, Any]]) -> sd.History:
    return sd.read_history([str(i) for i in range(len(runs))], FILES, NOW, lambda sha: runs[int(sha)], lambda _: FILES)


def test_a_stage_stopped_by_the_limit_of_its_run_has_no_result() -> None:
    stopped = f"ci-stages: {sd.RUN_LIMIT}"
    reports = {
        "sim-5": stopped,
        "sim-6": f"FAILED tests/sim/test_x.py::test_x\n{stopped}",
        "sim-7": "hang guard of 1800 s",
    }
    runs = _run(1, sim_5="failure", sim_6="failure", sim_7="failure")
    for run in runs:
        run["output"] = {"text": reports.get(run["name"].removeprefix("stage: "), "")}
    assert set(reports) & set(sd.ended_stages(runs)) == {"sim-6", "sim-7"}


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


def test_a_result_from_before_a_daily_stage_played_all_its_tests_does_not_count() -> None:
    before = (NOW - datetime.fromisoformat(sd.FULL_SINCE).timestamp()) / HOUR + 1
    assert _history(_run(before, sim_5="success")).last == {}


def _regrouped(now: dict[str, frozenset[str]]) -> sd.History:
    then = _files(sim_6="a", sim_7="bc", sim_8="d")
    runs = _run(1, sim_6="success", sim_7="success", sim_8="failure")
    return sd.read_history(["0"], now, NOW, lambda _: runs, lambda _: then)


def test_a_regrouping_leaves_the_stages_counted_whose_files_it_did_not_change() -> None:
    now = _files(sim_6="a", sim_7="b", sim_8="d", sim_9="c")
    history = _regrouped(now)
    assert {n: r.passed for n, r in history.last.items()} == {"sim-6": True, "sim-8": False}
    plans = dict.fromkeys(now, (2000, 600.0))
    assert sorted(sd.choose(history, {}, plans)) == ["sim-7", "sim-8", "sim-9"]  # the two new lists and the red one


def test_a_result_follows_its_files_to_another_number() -> None:
    history = _regrouped(_files(sim_6="d", sim_7="a", sim_8="cb"))
    assert {n: r.passed for n, r in history.last.items()} == {"sim-6": False, "sim-7": True, "sim-8": True}


def test_a_stage_with_a_file_more_or_less_has_no_result() -> None:
    assert list(_regrouped(_files(sim_6="ae", sim_7="b", sim_8="d")).last) == ["sim-8"]


def test_the_files_of_a_commit_are_worked_out_by_the_code_of_that_commit(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=/dev/null"]
        return subprocess.run(["git", *who, *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout

    paths = ["Makefile", sg.PAUSED_FILE, sg.QUICK_FILE, "tests/__init__.py", *sg.EXTRA_FILES]
    paths += [p.relative_to(sg.ROOT).as_posix() for p in (sg.ROOT / "tests" / "ci").glob("*.py")]
    for path in paths:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(sg.ROOT / path, tmp_path / path)
    (tmp_path / "tests" / "sim").mkdir()
    one = "tests/sim/test_one.py"
    # A file of the quick run too: without one the quick groups take any file.
    for path in (one, min(sg.quick())):
        (tmp_path / path).write_text("def test_it() -> None: ...\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "one")
    first = git("rev-parse", "HEAD").strip()
    (tmp_path / "tests" / "sim" / "test_two.py").write_text("def test_it() -> None: ...\n")
    then = sd.files_at(first, tmp_path)
    holds = [name for name, files in then.items() if one in files]
    assert len(holds) == 1
    assert not sg.is_quick_group(holds[0])
    assert then[holds[0]] == {one}  # without the file that came after that commit
    assert then["perf"] == {"perf"}
    assert set(sd.stages()) <= set(then)


def test_a_stage_is_due_when_it_was_changed_is_red_or_has_no_result_of_the_last_day() -> None:
    fresh = _history(_run(1, sim_5="success", sim_6="success", sim_7="success", perf="success"))
    assert sd.choose(fresh, {}, PLANS) == []
    assert sd.choose(fresh, {"sim-7": 1, "sim-6": 5}, PLANS) == ["sim-6", "sim-7"]
    red = _history(_run(1, sim_5="success", sim_6="failure", sim_7="success", perf="success"))
    assert sd.choose(red, {}, PLANS) == ["sim-6"]
    old = _history(_run(1, sim_5="success"), _run(25, sim_6="success"), _run(30, sim_7="success"))
    assert sd.choose(old, {}, PLANS) == ["perf", "sim-7", "sim-6"]  # never played, then the longest ago


def test_a_stage_is_due_at_half_a_day_so_that_no_result_gets_a_day_old() -> None:
    history = _history(_run(11, sim_5="success"), _run(13, sim_6="success"), _run(1, sim_7="success", perf="success"))
    assert sd.choose(history, {"sim-7": 1}, PLANS) == ["sim-6", "sim-7"]


def test_stages_without_a_result_come_before_changed_and_red_ones_and_a_long_run_goes_on() -> None:
    names = [f"sim-{n}" for n in range(5, 75)]
    plans = dict.fromkeys(names, (2000, 600.0))  # three fit side by side
    red, waiting = names[:20], names[20:]
    history = sd.History(last={n: sd.Result(HOUR, False, 0) for n in red})
    chosen = sd.choose(history, {names[0]: 5}, plans)
    assert chosen == waiting[:42]  # fourteen times three in LONG_SECONDS
    assert qp.play({n: plans[n] for n in chosen}) <= sd.LONG_SECONDS
    some = {n: plans[n] for n in [*red[:3], *waiting[:3]]}
    assert sd.choose(history, {red[1]: 5}, some) == [*waiting[:3], red[1], red[0], red[2]]


def test_a_long_stage_that_was_never_played_starts_first() -> None:
    plans = {f"sim-{n}": (2000, 700.0) for n in range(6, 40)} | {"sim-slow-2": (2944, 1930.0)}
    history = sd.History(last={"sim-6": sd.Result(30 * HOUR, True, 0)})
    chosen = sd.choose(history, dict.fromkeys(plans, 1), plans)
    assert chosen[0] == "sim-slow-2"
    assert "sim-6" not in chosen[:10]  # it has a result, if an old one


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
    empty = set(st.empty_stages())  # groups that wait for new files
    assert names | quick | empty >= {f"sim-{n}" for n in range(2, sg.GROUPS + 1)} | {"sim-slow", "sim-pipeline", "perf"}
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
