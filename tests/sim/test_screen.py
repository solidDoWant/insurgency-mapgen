"""The simulator screen: metrics of played rounds, the thresholds file and the verdict."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.calibrate import PARAMETERS
from mapgen.sim.screen import (
    METRICS,
    SIM_VERSION,
    ScreenError,
    SimScreen,
    judge,
    load_sim_map,
    parameters_sha256,
    play_metrics,
    read_thresholds,
    thresholds_document,
)

# One worker runs the module, so the plays its tests cache are made once.
pytestmark = pytest.mark.xdist_group("screen")

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
VECTOR = [1.0, 0.3, 1.0]
ROUNDS = 2


def values(**changes: float | None) -> dict[str, float | None]:
    base: dict[str, float | None] = dict.fromkeys(METRICS, 1.0)
    base.update(changes)
    return base


def wide_stock() -> dict[str, dict[str, float | None]]:
    return {"a": values(), "b": values(**dict.fromkeys(METRICS, 3.0))}


def test_a_value_exactly_on_a_bound_passes_and_just_outside_fails() -> None:
    thresholds = thresholds_document(wide_stock(), VECTOR, rounds=ROUNDS, seed=1)
    assert judge(values(), thresholds) == []
    assert judge(values(hold_share=3.0), thresholds) == []
    below = judge(values(hold_share=0.999), thresholds)
    above = judge(values(hold_share=3.001), thresholds)
    assert [v["metric"] for v in below] == ["hold_share"] == [v["metric"] for v in above]


def test_a_missing_median_fails_but_a_missing_route_count_does_not() -> None:
    thresholds = thresholds_document(wide_stock(), VECTOR, rounds=ROUNDS, seed=1)
    assert [v["metric"] for v in judge(values(seconds_per_objective=None), thresholds)] == ["seconds_per_objective"]
    assert judge(values(routes_used=None), thresholds) == []


def test_the_ranges_are_the_lowest_and_highest_stock_values_and_skip_maps_without_one() -> None:
    stock = {"a": values(routes_used=None, hold_share=0.4), "b": values(routes_used=2.0, hold_share=0.9)}
    document = thresholds_document(stock, VECTOR, rounds=ROUNDS, seed=1)
    assert document["ranges"]["hold_share"] == {"low": 0.4, "high": 0.9}
    assert document["ranges"]["routes_used"] == {"low": 2.0, "high": 2.0}
    assert document["parameters_sha256"] == parameters_sha256(VECTOR)


def test_thresholds_with_other_parameters_or_another_simulator_version_are_refused(tmp_path: Path) -> None:
    document = thresholds_document(wide_stock(), VECTOR, rounds=ROUNDS, seed=1)
    path = tmp_path / "t.json"
    path.write_bytes(dumps(document))
    assert read_thresholds(path)["ranges"] == document["ranges"]
    path.write_bytes(dumps({**document, "parameters": [*VECTOR[:-1], 801.0]}))
    with pytest.raises(ScreenError, match="hash"):
        read_thresholds(path)
    path.write_bytes(dumps({**document, "simulator_version": SIM_VERSION + "0"}))
    with pytest.raises(ScreenError, match="simulator version"):
        read_thresholds(path)
    path.write_text(json.dumps({"schema": {"name": "other", "version": 1}}), encoding="utf-8")
    with pytest.raises(ScreenError, match="not a sim-thresholds"):
        read_thresholds(path)


@pytest.fixture(scope="module")
def own() -> dict[str, float | None]:
    return play_metrics(load_sim_map(BSP), VECTOR, rounds=ROUNDS, processes=1)


def test_the_metrics_do_not_depend_on_the_number_of_processes(own: dict[str, float | None]) -> None:
    one = own
    assert one == play_metrics(load_sim_map(BSP), VECTOR, rounds=ROUNDS, processes=2)
    assert 0.0 <= (one["first_objective_share"] or 0.0) <= 1.0
    assert one["routes_used"] in (None, 1.0, 2.0)


def test_a_map_inside_its_own_ranges_passes_and_one_outside_fails_with_its_values(
    own: dict[str, float | None],
) -> None:
    inside = thresholds_document({"x": own}, VECTOR, rounds=ROUNDS, seed=1)
    verdict = SimScreen(inside, processes=1).verdict(BSP)
    assert verdict["passed"] is True
    assert verdict["values"] == own
    assert verdict["thresholds_sha256"] == SimScreen(inside).thresholds_sha256
    outside = thresholds_document({"x": {**own, "first_objective_share": 2.0}}, VECTOR, rounds=ROUNDS, seed=1)
    assert [v["metric"] for v in judge(verdict["values"], outside)] == ["first_objective_share"]
    assert SimScreen(outside, processes=1).verdict(BSP) == {
        **verdict,
        "thresholds_sha256": SimScreen(outside).thresholds_sha256,
        "passed": False,
        "violations": judge(verdict["values"], outside),
    }


OLDER_TEN_VALUES = [1.0, 1.0, 0.3, 0.5, 0.5, 0.3, 1.0, 1000.0, 30.0, 0.3]
TEN_VALUES_REFUSED = rf"has {len(PARAMETERS)} values \(.*\), not 10: run the calibration again"


def test_a_screen_with_a_fitted_vector_plays_and_an_older_ten_value_vector_is_refused(tmp_path: Path) -> None:
    sim = load_sim_map(BSP)
    assert set(play_metrics(sim, VECTOR, rounds=1, processes=1)) == set(METRICS)
    with pytest.raises(ScreenError, match=TEN_VALUES_REFUSED):
        play_metrics(sim, OLDER_TEN_VALUES, rounds=1, processes=1)
    path = tmp_path / "t.json"
    path.write_bytes(dumps(thresholds_document(wide_stock(), OLDER_TEN_VALUES, rounds=ROUNDS, seed=1)))
    with pytest.raises(ScreenError, match=TEN_VALUES_REFUSED):
        read_thresholds(path)
