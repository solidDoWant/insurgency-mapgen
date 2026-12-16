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


GIB = 1024**3


def test_auto_workers_take_the_fewer_of_the_cores_and_the_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(startup.WORKERS_ENV, raising=False)
    assert startup.auto_workers(cores=6, budget=100 * GIB) == 6
    assert startup.auto_workers(cores=16, budget=7 * GIB) == 3
    assert startup.auto_workers(cores=16, budget=100 * GIB) == startup.MAX_AUTO_WORKERS


def test_auto_workers_are_at_least_one_and_the_environment_names_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(startup.WORKERS_ENV, raising=False)
    assert startup.auto_workers(cores=4, budget=0) == 1
    monkeypatch.setenv(startup.WORKERS_ENV, "3")
    assert startup.auto_workers(cores=1, budget=0) == 3
