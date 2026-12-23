"""When a push run runs the simulator stages itself, and when it leaves them to a later run."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.ci import sim_due as sd
from tests.ci import sim_groups as sg

HOUR = 3600.0
NOW = 1_800_000_000.0
NAMES = ["sim", "sim-2", "sim-3", "sim-4"]


def _runs(hours: float, *conclusions: str | None, minutes: float = 30) -> list[dict[str, Any]]:
    """A run that started `hours` ago; a stage with no conclusion was reported as failed, without its times."""
    start = NOW - hours * HOUR
    names = [*NAMES, "unit"]

    def text(seconds: float) -> str:
        return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    end = start + minutes * 60
    return [
        {
            "name": f"stage: {n}",
            "conclusion": c or "failure",
            "started_at": text(start if c else end),
            "completed_at": text(end),
        }
        for n, c in zip(names, conclusions, strict=False)
    ]


QUICK = _runs(0.1, "skipped", "skipped", "skipped", "skipped", "success")


@pytest.mark.parametrize(
    ("history", "due"),
    [
        ([QUICK, _runs(1, *["success"] * 4)], False),
        ([QUICK, _runs(23, *["success"] * 4)], False),
        ([QUICK, _runs(25, *["success"] * 4)], True),
        ([_runs(1, *["failure"] * 4)], False),  # a red run is a result too
        ([_runs(1, "success", None, None, None), _runs(26, *["success"] * 4)], True),  # it died early
        ([_runs(5, "success", None, None, None, minutes=230)], False),  # stopped at its time limit
        ([[]] * 20 + [_runs(1, *["success"] * 4)], False),  # superseded runs have no stages
        ([QUICK] * 5, True),  # never seen
        ([], True),
    ],
)
def test_the_full_run_comes_a_day_after_the_start_of_the_last_one(
    history: list[list[dict[str, Any]]], due: bool
) -> None:
    assert sd.decide([str(i) for i in range(len(history))], NAMES, NOW, lambda sha: history[int(sha)])[0] is due


def test_the_stages_that_a_stopped_full_run_did_not_reach_are_named() -> None:
    history = [_runs(25, "success", None, "failure", None, minutes=230)]
    full, _, unreached = sd.decide(["0"], NAMES, NOW, lambda sha: history[0])
    assert (full, unreached) == (True, ["sim-2", "sim-4"])


def test_a_quick_run_keeps_the_quick_groups_and_leaves_out_every_other_simulator_stage() -> None:
    names = set(sd.stages())
    quick = {"sim"} | {f"sim-{n}" for n in range(2, sg.QUICK_GROUPS + 1)}
    assert not names & quick
    assert not names & {"lint", "unit", "solve", "docs", "scripts"}
    assert names | quick >= {f"sim-{n}" for n in range(2, sg.GROUPS + 1)} | {"sim-slow", "sim-pipeline", "perf"}


def _lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    sd.main()
    return capsys.readouterr().out.splitlines()


def test_a_quick_run_names_what_it_skips_and_so_does_a_run_without_an_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(sd, "newest_commits", lambda head, now: [head])
    monkeypatch.setattr(sd, "decide", lambda *_: (False, "fresh", []))
    monkeypatch.delenv(sd.SWITCH, raising=False)
    assert _lines(capsys) == []
    monkeypatch.setenv(sd.SWITCH, "1")
    assert _lines(capsys) == [f"{name} {sd.REASON}" for name in sd.stages()] != []
    # The red-master guard takes a skipped stage with this word for a cancelled run.
    assert "superseded:" not in sd.REASON

    def no_answer(*_: object) -> tuple[bool, str]:
        raise OSError("no route")

    monkeypatch.setattr(sd, "decide", lambda *_: (True, "a day ago", ["sim-9", "perf"]))
    monkeypatch.setenv("CI_SHARED_DIR", str(tmp_path))
    assert _lines(capsys) == []
    assert (tmp_path / "first-stages").read_text() == "sim-9\nperf\n"
    monkeypatch.setattr(sd, "decide", no_answer)
    assert len(_lines(capsys)) == len(sd.stages())


def test_earlier_commits_come_from_github(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """CI's clone holds one commit, so git alone can't say when the stages last ended."""
    monkeypatch.setenv(sd.SWITCH, "1")
    now = sd.datetime.now(UTC)
    start, end = (now - timedelta(hours=2)).isoformat(), now.isoformat()
    fresh = [
        {"name": f"stage: {name}", "conclusion": "success", "started_at": start, "completed_at": end}
        for name in sd.stages()
    ]

    def answer(path: str) -> Any:
        if path.startswith("commits?"):
            return [{"sha": "new"}, {"sha": "old"}]
        return {"check_runs": fresh if path.startswith("commits/old/") else []}

    monkeypatch.setattr(sd, "ask", answer)
    sd.main()
    printed = capsys.readouterr()
    assert "on old" in printed.err
    assert len(printed.out.splitlines()) == len(sd.stages())
