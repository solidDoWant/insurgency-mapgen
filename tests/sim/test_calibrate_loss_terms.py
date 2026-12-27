"""The fit loss's spread floors, the spread's cell size, the one-run check and the loss terms of the report."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from mapgen.sim.calibrate import (
    DISTRIBUTIONS,
    FIT_CELL,
    CalibrationError,
    EngineRun,
    MapInput,
    _map_terms,
    _spread,
    distributions,
    emd,
    loss_rows,
    require_two_runs,
    spread_floors,
)
from mapgen.sim.map import SimMap
from mapgen_trace.record import RoundRecord
from tests.sim.test_calibrate import build, quick


def _item(name: str, runs: int) -> MapInput:
    return MapInput(name, mock.Mock(spec=SimMap), None, tuple(EngineRun(f"run-{i}", ()) for i in range(runs)), 2, 2)


def _spreads(values: dict[str, float | None]) -> dict[str, dict[str, float | None]]:
    return {n: dict.fromkeys(DISTRIBUTIONS, v) for n, v in values.items()}


def test_the_floor_of_a_distribution_is_the_25th_percentile_of_its_known_spreads() -> None:
    maps = [_item(n, 2) for n in "abcde"]
    spreads = _spreads({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": None})
    spreads["a"]["kills"] = 10.0
    floors = spread_floors(maps, spreads)
    assert floors["occupancy"] == pytest.approx(1.75)
    assert floors["kills"] == pytest.approx(float(np.percentile([10.0, 2.0, 3.0, 4.0], 25)))
    assert set(floors) == set(DISTRIBUTIONS)


def test_a_distribution_without_a_known_spread_is_an_error_that_names_it() -> None:
    spreads = _spreads({"a": 1.0, "b": 2.0})
    spreads["a"]["lifetimes"] = None
    spreads["b"]["lifetimes"] = None
    with pytest.raises(CalibrationError, match="lifetimes"):
        spread_floors([_item("a", 2), _item("b", 2)], spreads)


def test_a_term_below_the_floor_divides_by_the_floor_of_its_distribution() -> None:
    engine = distributions([RoundRecord(((10.0, 10.0),), (5.0,), (), (), None)], FIT_CELL)
    played = [[RoundRecord(((10.0, 10.0),), (9.0,), (), (), None)]]
    spreads = dict.fromkeys(DISTRIBUTIONS, 0.5)
    floors = dict.fromkeys(DISTRIBUTIONS, 2.0)
    distance = emd(engine, distributions(played[0], FIT_CELL), FIT_CELL)["lifetimes"]
    assert distance == pytest.approx(4.0)
    assert _map_terms(played, engine, spreads, floors)[0] == pytest.approx(4.0 / 2.0)
    assert _map_terms(played, engine, {**spreads, "lifetimes": 8.0}, floors)[0] == pytest.approx(4.0 / 8.0)


def test_a_fit_map_with_one_usable_run_is_refused_with_its_name_and_run_count() -> None:
    with pytest.raises(CalibrationError, match=r"solo \(1 usable run\).*none \(0 usable runs\)"):
        require_two_runs([_item("solo", 1), _item("pair", 2), _item("none", 0)])
    require_two_runs([_item("pair", 2)])


def test_calibrate_stops_on_a_one_run_fit_map_before_any_fit_work(tmp_path: Path) -> None:
    maps = build(tmp_path)
    maps = [replace(m, runs=m.runs[:1]) for m in maps]
    with pytest.raises(CalibrationError, match="usable run"):
        quick(maps)


def test_the_spread_of_two_runs_is_their_distance_on_fit_cells() -> None:
    near = RoundRecord(((10.0, 10.0), (100.0, 10.0)), (), (), (), None)
    far = RoundRecord(((60.0, 10.0), (300.0, 10.0)), (), (), (), None)
    item = MapInput("m", mock.Mock(spec=SimMap), None, (EngineRun("a", (near,)), EngineRun("b", (far,))), 2, 2)
    fit = emd(distributions([near], FIT_CELL), distributions([far], FIT_CELL), FIT_CELL)["occupancy"]
    fine = emd(distributions([near]), distributions([far]))["occupancy"]
    assert fit != pytest.approx(fine)
    assert _spread(item)["occupancy"] == pytest.approx(fit)


def test_loss_rows_hold_every_fit_map_and_distribution_and_the_shares_sum_to_one() -> None:
    maps = [_item("b", 2), _item("a", 2)]
    spreads = _spreads({"a": 1.0, "b": 4.0})
    floors = dict.fromkeys(DISTRIBUTIONS, 2.0)
    emds: dict[str, dict[str, float | None]] = {n: dict.fromkeys(DISTRIBUTIONS, 3.0) for n in "ab"}
    emds["b"]["kills"] = None
    rows = loss_rows(maps, spreads, floors, emds)
    assert [(r["map"], r["distribution"]) for r in rows] == [(n, d) for n in "ab" for d in DISTRIBUTIONS]
    assert rows[0]["spread_used"] == 2.0
    assert rows[0]["term"] == 1.5
    assert rows[len(DISTRIBUTIONS)]["spread_used"] == 4.0
    assert sum(float(str(r["share"])) for r in rows if r["share"] is not None) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.xdist_group("calibrate_report")
def test_the_report_has_one_loss_row_per_fit_map_and_distribution_and_the_floors(report: Any) -> None:
    rows = report["loss_terms"]
    fit = report["split"]["fit"]
    assert [(r["map"], r["distribution"]) for r in rows] == [(n, d) for n in sorted(fit) for d in DISTRIBUTIONS]
    assert sum(r["share"] for r in rows if r["share"] is not None) == pytest.approx(1.0, abs=1e-9)
    assert set(report["fit"]["spread_floors"]) == set(DISTRIBUTIONS)
    assert all(r["floor"] == report["fit"]["spread_floors"][r["distribution"]] for r in rows)


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return quick(build(tmp_path_factory.mktemp("loss_terms")))


def _round(objectives: int) -> RoundRecord:
    return RoundRecord(((10.0, 10.0),), (5.0,), (), (30.0,) * objectives, None)


def test_the_objective_count_term_is_positive_when_the_simulator_reaches_fewer_objectives_with_the_same_times() -> None:
    engine = distributions([_round(2), _round(2)], FIT_CELL)
    played = [[_round(1), _round(1), _round(1), _round(1)]]
    spreads = dict.fromkeys(DISTRIBUTIONS, 1.0)
    floors = dict.fromkeys(DISTRIBUTIONS, 1.0)
    distances = emd(engine, distributions(played[0], FIT_CELL), FIT_CELL)
    assert distances["objective_times"] == pytest.approx(0.0)
    assert distances["objective_counts"] == pytest.approx(1.0)
    only_counts = {**spreads, "occupancy": 1e9, "kills": 1e9, "lifetimes": 1e9, "objective_times": 1e9}
    assert _map_terms(played, engine, only_counts, {**floors, "occupancy": 1e9})[0] == pytest.approx(1.0, abs=1e-6)


def test_the_objective_count_term_is_zero_when_the_counts_match() -> None:
    engine = distributions([_round(1), _round(3)], FIT_CELL)
    simulated = distributions([_round(3), _round(1)], FIT_CELL)
    assert emd(engine, simulated, FIT_CELL)["objective_counts"] == 0.0
