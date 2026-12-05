"""The fit-noise measurement on a fixture map set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.calibrate import CalibrationError, measure_fit_noise
from tests.sim.test_calibrate import FIT_CHUNK, build


def measure(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {"rounds": [2, 4], "repeats": 3, "held_out": 2, "fit_chunk": FIT_CHUNK}
    settings.update(overrides)
    return measure_fit_noise(build(tmp_path), **settings)


@pytest.fixture(scope="module")
def document(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return measure(tmp_path_factory.mktemp("noise"))


def test_the_measurement_gives_every_seed_of_every_rounds_value_and_the_spread_per_map(
    document: dict[str, Any],
) -> None:
    assert document["schema"] == {"name": "fit-noise", "version": 1}
    assert [v["fit_rounds"] for v in document["values"]] == [2, 4]
    fit = document["split"]["fit"]
    assert len(fit) == 2
    for value in document["values"]:
        assert len(value["losses"]) == 3
        assert sorted(value["per_map"]) == sorted(fit)
        for entry in value["per_map"].values():
            assert len(entry["terms"]) == 3
            assert entry["std"] >= 0.0
        # The map terms add up to the loss of each seed.
        sums = [sum(value["per_map"][n]["terms"][k] for n in fit) for k in range(3)]
        assert sums == pytest.approx(value["losses"])
        assert value["loss_std"] > 0.0


def test_different_seeds_give_different_losses(document: dict[str, Any]) -> None:
    for value in document["values"]:
        assert len(set(value["losses"])) > 1


def test_the_same_seeds_give_identical_bytes_and_other_seeds_do_not(tmp_path: Path, document: dict[str, Any]) -> None:
    again = measure(tmp_path)
    assert dumps(again) == dumps(document)
    assert dumps(measure(tmp_path / "other", seed=50)) != dumps(document)


def test_the_wall_time_of_each_value_is_reported_apart_from_the_document(tmp_path: Path) -> None:
    seconds: dict[int, float] = {}
    measure(tmp_path, rounds=[2], repeats=1, seconds=seconds)
    assert list(seconds) == [2]
    assert seconds[2] > 0.0


def test_no_repeats_or_no_rounds_are_refused(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError):
        measure(tmp_path, repeats=0)
    with pytest.raises(CalibrationError):
        measure(tmp_path / "b", rounds=[])
