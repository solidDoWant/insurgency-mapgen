"""When a push run runs the simulator stages itself, and when it leaves them to a later run."""

from datetime import UTC, datetime
from typing import Any

import pytest

from tests.ci import sim_due as sd

HOUR = 3600.0
NOW = 1_800_000_000.0
NAMES = ["sim", "sim-2", "sim-3", "sim-4"]


def _runs(hours: float, *conclusions: str | None) -> list[dict[str, Any]]:
    end = datetime.fromtimestamp(NOW - hours * HOUR, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    names = [*NAMES, "unit"]
    return [
        {"name": f"stage: {n}", "conclusion": c, "completed_at": end if c else None}
        for n, c in zip(names, conclusions, strict=False)
    ]


SHORT = _runs(0.1, "skipped", "skipped", "skipped", "skipped", "success")


@pytest.mark.parametrize(
    ("history", "due"),
    [
        ([SHORT, _runs(1, *["success"] * 4)], False),
        ([SHORT, _runs(6, *["success"] * 4)], True),
        ([_runs(1, "failure", "success", "success", "success")], False),  # a failure is a result too
        ([_runs(1, "success", "cancelled", None, None), _runs(6, *["success"] * 4)], True),  # it died early
        ([_runs(1, "success", "success", "failure", "failure")], False),  # half of the stages is enough
        ([_runs(1, "success", "failure", "failure", "failure")], True),  # its pod died after the first stage
        ([[]] * 20 + [_runs(1, *["success"] * 4)], False),  # superseded runs have no stages
        ([SHORT] * 5, True),  # never seen
        ([], True),
    ],
)
def test_the_stages_run_when_they_last_ended_hours_ago(history: list[list[dict[str, Any]]], due: bool) -> None:
    assert sd.decide([str(i) for i in range(len(history))], NAMES, NOW, lambda sha: history[int(sha)])[0] is due


def test_only_simulator_stages_are_left_out() -> None:
    names = set(sd.stages())
    assert {"sim", "sim-15", "sim-slow", "sim-pipeline"} <= names
    assert {name for name in names if name.split("-")[0] != "sim"} == set()


def _lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    sd.main()
    return capsys.readouterr().out.splitlines()


def test_nothing_is_skipped_without_the_switch_or_an_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sd, "newest_commits", lambda head: [head])
    monkeypatch.setattr(sd, "decide", lambda *_: (False, "fresh"))
    monkeypatch.delenv(sd.SWITCH, raising=False)
    assert _lines(capsys) == []
    monkeypatch.setenv(sd.SWITCH, "1")
    assert _lines(capsys) == [f"{name} {sd.REASON}" for name in sd.stages()] != []
    # The red-master guard takes a skipped stage with this word for a cancelled run.
    assert "superseded:" not in sd.REASON

    def no_answer(*_: object) -> tuple[bool, str]:
        raise OSError("no route")

    monkeypatch.setattr(sd, "decide", no_answer)
    assert _lines(capsys) == []


def test_earlier_commits_come_from_github(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """CI's clone holds one commit, so git alone can't say when the stages last ended."""
    monkeypatch.setenv(sd.SWITCH, "1")
    fresh = [
        {"name": f"stage: {name}", "conclusion": "success", "completed_at": sd.datetime.now().astimezone().isoformat()}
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
