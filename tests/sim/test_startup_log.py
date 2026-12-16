"""The startup steps print their seconds, and a long loop prints its progress."""

from __future__ import annotations

import pytest

from mapgen.sim import startup


def test_a_step_prints_its_start_and_its_seconds(capsys: pytest.CaptureFixture[str]) -> None:
    with startup.step("regions", "4 regions"):
        pass
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "mapgen: startup: regions (4 regions) ..."
    assert lines[1].startswith("mapgen: startup: regions (4 regions) done in ")
    assert lines[1].endswith("s")


def test_a_failing_step_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="boom"), startup.step("clone"):
        raise ValueError("boom")
    assert "mapgen: startup: clone failed in " in capsys.readouterr().err


def test_a_ticker_prints_once_each_thirty_seconds(capsys: pytest.CaptureFixture[str]) -> None:
    now = [0.0]
    ticker = startup.Ticker("games played", clock=lambda: now[0])
    ticker(0, 10)
    now[0] = 29.9
    ticker(3, 10)
    assert capsys.readouterr().err == ""
    now[0] = 30.0
    ticker(4, 10)
    now[0] = 59.9
    ticker(5, 10)
    now[0] = 60.0
    ticker(6, 10)
    assert capsys.readouterr().err.splitlines() == [
        "mapgen: startup: games played: 4 of 10",
        "mapgen: startup: games played: 6 of 10",
    ]
