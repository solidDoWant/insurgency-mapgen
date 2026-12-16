"""The informative-death diagnostic: which own deaths count as informative, the chance of an objective after each,
and the report of the level-2 exam."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import level2exam
from mapgen.sim.level2deaths import BOOTSTRAP_RESAMPLES, DeathLog, _Round
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, scripted_commander
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _log(**kwargs: Any) -> DeathLog:
    log = DeathLog()
    log.rounds.append(_Round(**kwargs))
    return log


def _informative(events: list[tuple[int, float, float]], death: float = 10.0) -> int:
    log = _log(events=events, deaths=[(0, death)], objectives=[death + 5.0], end=100.0)
    return int(log.classify()["informative"]["deaths"])


def test_a_sighting_that_arrives_after_the_death_makes_it_informative() -> None:
    assert _informative([(0, 9.0, 2.0)]) == 1  # sent at 9, arrives at 11, the bot died at 10


def test_a_sighting_that_arrived_before_the_death_does_not() -> None:
    assert _informative([(0, 9.0, 1.0)]) == 0  # arrives exactly at the death: not after it
    assert _informative([(0, 9.0, 0.5)]) == 0


def test_the_sight_window_is_three_seconds_before_the_death() -> None:
    assert _informative([(0, 7.0, 5.0)]) == 1  # exactly 3 s before
    assert _informative([(0, 6.9, 5.0)]) == 0  # more than 3 s before


def test_only_a_sighting_of_the_dead_bot_counts() -> None:
    assert _informative([(1, 9.0, 5.0)]) == 0


def test_the_chance_of_an_objective_is_given_for_each_kind_with_an_interval() -> None:
    # Four informative deaths with an objective in the next 60 s for three of them, and one other death with none.
    log = _log(
        events=[(0, 9.0, 5.0), (1, 29.0, 5.0), (2, 49.0, 5.0), (3, 69.0, 5.0)],
        deaths=[(0, 10.0), (1, 30.0), (2, 50.0), (3, 70.0), (4, 80.0)],
        objectives=[20.0, 40.0, 100.0],
        end=300.0,
    )
    report = log.classify()
    assert report["informative"]["deaths"] == 4
    assert report["informative"]["objective_chance"] == pytest.approx(1.0)
    assert report["uninformative"]["deaths"] == 1
    assert report["uninformative"]["objective_chance"] == pytest.approx(1.0)
    # An objective exactly 60 s after counts; one a moment later does not.
    edge = _log(deaths=[(0, 10.0), (1, 10.0)], objectives=[70.0], end=300.0).classify()["uninformative"]
    assert edge["objective_chance"] == pytest.approx(1.0)
    late = _log(deaths=[(0, 10.0)], objectives=[70.5], end=300.0).classify()["uninformative"]
    assert late["objective_chance"] == pytest.approx(0.0)
    assert late["interval"] == [0.0, 0.0]


def test_the_interval_is_wide_for_a_mixed_sample_and_the_resample_count_is_fixed() -> None:
    log = _log(
        deaths=[(0, 10.0 * k) for k in range(1, 11)],
        objectives=[10.0 * k + 1.0 for k in range(1, 6)],
        end=1000.0,
    )
    out = log.classify()["uninformative"]
    low, high = out["interval"]
    assert out["objective_chance"] == pytest.approx(0.5)
    assert 0.1 <= low < 0.5 < high <= 0.9
    assert BOOTSTRAP_RESAMPLES == 2000
    assert log.classify() == log.classify()


def test_a_death_whose_window_the_round_did_not_outlast_is_censored() -> None:
    out = _log(deaths=[(0, 50.0)], end=100.0).classify()["uninformative"]
    assert out == {"deaths": 1, "censored": 1, "objective_chance": None, "interval": None}


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


def _exam(contract: bool, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    config = Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3, contract=contract)
    cell = level2exam.cells(config)["cross/mid/mid"]
    # One cell is enough here; the pass rules need the whole grid and are not under test.
    monkeypatch.setattr(level2exam, "cells", lambda _c: {"cross/mid/mid": cell})
    monkeypatch.setattr(level2exam, "pass_rules", lambda *_a: {"within_inference_budget": True})
    report = level2exam.run(
        scripted_commander(_sim(), contract=contract),
        maps={"fixture_checkpoint": _sim()},
        inference_p99_ms=0.5,
        rounds=2,
        seconds=60.0,
        config=config,
        benchmark=functools.partial(scripted_commander, contract=contract),
    )
    document: dict[str, Any] = json.loads(level2exam.report_bytes(report))
    return document


@pytest.mark.xdist_group("level2_deaths_exam")
def test_the_exam_reports_the_death_counts_under_the_contract_and_not_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = _exam(True, monkeypatch)
    deaths = report["deaths"]
    assert set(deaths) == {"sight_window_s", "objective_window_s", "informative", "uninformative"}
    for kind in ("informative", "uninformative"):
        assert deaths[kind]["deaths"] >= deaths[kind]["censored"] >= 0
    assert deaths["informative"]["deaths"] + deaths["uninformative"]["deaths"] > 0
    assert json.dumps(report, sort_keys=True) == json.dumps(_exam(True, monkeypatch), sort_keys=True)
    assert "deaths" not in _exam(False, monkeypatch)
    assert np.isfinite(report["results"]["policy"]["cross/mid/mid"]["measure"])


def test_extend_appends_the_rounds_of_another_log_after_its_own() -> None:
    first, second = DeathLog(), DeathLog()
    first.start_cell(2)
    second.start_cell(3)
    second.rounds[0].end = 7.0
    first.extend(second)
    assert [r.end for r in first.rounds] == [0.0, 0.0, 7.0, 0.0, 0.0]
    assert first.start_cell(1) == [5]
