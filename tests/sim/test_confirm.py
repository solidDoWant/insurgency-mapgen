"""Engine confirmation on a map built in code and engine telemetry written in code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mapgen import cli
from mapgen.analyze.output import dumps
from mapgen.sim import confirm, evolve
from mapgen.sim.calibrate import RoundRecord
from tests.sim.support import OPEN_AIR
from tests.sim.test_calibrate import write_run
from tests.sim.test_scripted import two_route_map


def genome(**changes: float) -> dict[str, float]:
    base = dict(zip(evolve.names(evolve.ATTACK), evolve.default_vector(evolve.ATTACK), strict=True))
    return {**{k: float(v) for k, v in base.items()}, **changes}


def archive(fitnesses: dict[str, float]) -> dict[str, Any]:
    return {
        "schema": {"name": "sim-evolve-archive", "version": 1},
        "cells": {
            "attackers": [{"cell": cell, "fitness": f, "genome": genome()} for cell, f in fitnesses.items()],
            "defenders": [],
        },
    }


def result(win_rate: float, seconds: float | None, kills: list[tuple[float, float]]) -> confirm.Result:
    return confirm.Result(win_rate, seconds, tuple(kills), 10)


def test_the_plan_takes_the_best_strategies_first_and_names_each_run_folder() -> None:
    document = confirm.plan(archive({"a": 0.2, "b": 0.9, "c": 0.5}), "m", 2)
    assert [(s["cell"], s["run"], s["rank"]) for s in document["strategies"]] == [
        ("b", "strategy-1", 1),
        ("c", "strategy-2", 2),
    ]
    assert document["schema"] == {"name": "sim-confirmation-plan", "version": 1}


def test_equal_fitness_is_ordered_by_cell_name() -> None:
    document = confirm.plan(archive({"z": 0.5, "a": 0.5}), "m", 2)
    assert [s["cell"] for s in document["strategies"]] == ["a", "z"]


def test_a_plan_from_an_archive_without_attackers_is_refused() -> None:
    with pytest.raises(confirm.ConfirmError):
        confirm.plan({"cells": {"attackers": []}}, "m")
    with pytest.raises(confirm.ConfirmError):
        confirm.plan(archive({"a": 1.0}), "m", 0)
    with pytest.raises(confirm.ConfirmError):
        confirm.plan(archive({"a": 1.0}), "m", confirm.MAX_COUNT + 1)


def test_the_plan_files_are_the_same_bytes_in_two_runs(tmp_path: Path) -> None:
    document = confirm.plan(archive({"a": 0.2, "b": 0.9}), "m", 2)
    first = confirm.write_plan(document, tmp_path / "x")
    second = confirm.write_plan(document, tmp_path / "y")
    assert [p.name for p in first] == ["plan.json", "strategy-1.genome.json", "strategy-2.genome.json"]
    for one, two in zip(first, second, strict=True):
        assert one.read_bytes() == two.read_bytes()
    assert confirm.read_genome(first[1]) == genome()


def test_a_genome_with_a_missing_or_out_of_bounds_parameter_is_refused(tmp_path: Path) -> None:
    good = genome()
    name = evolve.names(evolve.ATTACK)[0]
    low, high = evolve.bounds(evolve.ATTACK)[0]
    for bad in ({k: v for k, v in good.items() if k != name}, {**good, name: high + 1.0}, {**good, "extra": 1.0}):
        path = tmp_path / "g.json"
        path.write_text(json.dumps(bad))
        with pytest.raises(confirm.ConfirmError):
            confirm.read_genome(path)
    path.write_text(json.dumps({**good, name: low}))
    assert confirm.read_genome(path)[name] == low
    path.write_text(json.dumps({**good, name: high}))
    assert confirm.read_genome(path)[name] == high


def test_engine_and_simulator_results_that_disagree_are_marked() -> None:
    engine = result(0.0, 120.0, [(100.0, 100.0)])
    far = result(0.0, 120.0, [(5000.0, 5000.0)])
    assert confirm.compare(engine, result(0.0, 120.0, [(100.0, 100.0)]))["agrees"] is True
    assert confirm.compare(engine, result(1.0, 120.0, [(100.0, 100.0)]))["disagreements"] == ["win_rate"]
    assert confirm.compare(engine, result(0.0, 300.0, [(100.0, 100.0)]))["disagreements"] == ["seconds_per_objective"]
    assert confirm.compare(engine, far)["disagreements"] == ["kill_locations"]
    assert confirm.compare(engine, result(0.0, 120.0, []))["disagreements"] == ["kill_locations"]


def test_a_gap_exactly_at_the_tolerance_agrees_and_just_over_it_does_not() -> None:
    engine = result(0.5, 100.0, [(0.0, 0.0)])
    at = result(0.5 + confirm.WIN_RATE_TOLERANCE, 100.0 * (1 + confirm.TIME_TOLERANCE), [(0.0, 0.0)])
    assert confirm.compare(engine, at)["agrees"] is True
    over = result(0.5 + confirm.WIN_RATE_TOLERANCE + 0.01, 100.0 * (1 + confirm.TIME_TOLERANCE) + 1, [(0.0, 0.0)])
    assert confirm.compare(engine, over)["disagreements"] == ["win_rate", "seconds_per_objective"]


def test_a_round_is_won_only_when_every_objective_was_taken() -> None:
    won = RoundRecord((), (), (), (30.0,), None)
    lost = RoundRecord((), (), (), (), 60.0)
    summary = confirm.summarise([won, lost, lost, lost])
    assert summary.win_rate == 0.25
    assert summary.rounds == 4


@pytest.fixture(scope="module")
def reported(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, Any], Path]:
    root = tmp_path_factory.mktemp("confirm")
    plan = confirm.plan(archive({"a": 0.9, "b": 0.5}), "two_routes", 2)
    write_run(root / "engine", "two_routes", "strategy-1", 2, capture=None, shift=0.0)
    write_run(root / "engine", "two_routes", "strategy-2", 2, capture=40.0, shift=10.0)
    item = evolve.EvolveMap("two_routes", two_route_map(), OPEN_AIR)
    document = confirm.report(plan, item, root / "engine" / "two_routes", rounds=3, seed=1)
    return plan, document, root


def test_the_report_compares_each_strategy_and_lists_its_disagreements(
    reported: tuple[dict[str, Any], dict[str, Any], Path],
) -> None:
    _, document, _ = reported
    assert document["schema"] == {"name": "sim-confirmation", "version": 1}
    assert [s["run"] for s in document["strategies"]] == ["strategy-1", "strategy-2"]
    first = document["strategies"][0]
    assert first["engine"]["win_rate"] == 0.0  # no objective was ever captured in the engine run
    assert first["engine"]["rounds"] == 2
    assert first["simulator"]["rounds"] == 3
    assert document["disagreements"] == [s["run"] for s in document["strategies"] if not s["agrees"]]
    assert all(s["agrees"] == (not s["disagreements"]) for s in document["strategies"])


def test_the_report_is_the_same_bytes_in_two_runs(reported: tuple[dict[str, Any], dict[str, Any], Path]) -> None:
    plan, document, root = reported
    item = evolve.EvolveMap("two_routes", two_route_map(), OPEN_AIR)
    again = confirm.report(plan, item, root / "engine" / "two_routes", rounds=3, seed=1)
    assert dumps(again) == dumps(document)


def test_a_strategy_without_an_engine_run_is_refused(tmp_path: Path) -> None:
    item = evolve.EvolveMap("two_routes", two_route_map(), OPEN_AIR)
    with pytest.raises(confirm.ConfirmError, match="strategy-1"):
        confirm.report(confirm.plan(archive({"a": 1.0}), "m", 1), item, tmp_path)


def test_calibration_input_lists_only_the_disagreements_sorted_by_map() -> None:
    def entry(run: str, agrees: bool) -> dict[str, Any]:
        side = {"win_rate": 0.0, "seconds_per_objective": None}
        return {
            "run": run,
            "cell": "c",
            "agrees": agrees,
            "disagreements": [] if agrees else ["win_rate"],
            "engine": side,
            "simulator": {**side, "win_rate": 1.0},
        }

    reports = [
        {"map": "zeta", "strategies": [entry("strategy-1", True)]},
        {"map": "alpha", "strategies": [entry("strategy-1", False), entry("strategy-2", True)]},
    ]
    data = confirm.calibration_input(reports)
    assert [m["map"] for m in data["maps"]] == ["alpha", "zeta"]
    assert [d["run"] for d in data["maps"][0]["disagreements"]] == ["strategy-1"]
    assert data["maps"][1]["disagreements"] == []
    assert data["maps"][0]["strategies"] == 2


def test_a_report_of_another_schema_version_is_refused_and_the_plan_command_writes_the_files(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"schema": {"name": "sim-confirmation", "version": 2}}))
    with pytest.raises(confirm.ConfirmError):
        confirm.read_report(path)
    assert (
        cli.main(["sim", "confirm", "plan", str(tmp_path / "missing.json"), "--map", "m", "--out", str(tmp_path)]) == 1
    )
    arch = tmp_path / "archive.json"
    arch.write_text(json.dumps(archive({"a": 0.1, "b": 0.7})))
    assert (
        cli.main(["sim", "confirm", "plan", str(arch), "--map", "m", "--count", "1", "--out", str(tmp_path / "o")]) == 0
    )
    assert json.loads((tmp_path / "o" / "plan.json").read_text())["strategies"][0]["cell"] == "b"
