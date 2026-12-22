"""Whole-pipeline calibration runs (a fit file, a warm start, chunked reports) on a map built in code.
They take the longest of the simulator tests, so they run in their own stage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import mapgen.sim.calibrate as calibrate_module
from mapgen.analyze.output import dumps
from mapgen.sim.calibrate import PARAMETERS, CalibrationError, calibrate, read_fit, write_fit
from tests.sim.test_calibrate import FIT_CHUNK, build, quick, quick_fit


def _warm_report(maps: Any) -> Any:
    return calibrate(maps, rounds=3, fit_rounds=2, max_iterations=2, population=1, held_out=2, fit_chunk=FIT_CHUNK)


@pytest.fixture(scope="module")
def fit_bytes(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """The fit file of one quick calibration."""
    return dumps(quick_fit(build(tmp_path_factory.mktemp("fit"))))


def test_the_fit_file_has_identical_bytes_across_two_runs(tmp_path: Path, fit_bytes: bytes) -> None:
    again = quick_fit(build(tmp_path))
    assert dumps(again) == fit_bytes
    assert again["schema"] == {"name": "sim-calibration-fit", "version": 1}


def test_the_fit_is_saved_before_the_report_and_survives_a_failing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = tmp_path / "out" / "calibration.fit.json"

    def broken(*args: Any, **kwargs: Any) -> Any:
        assert saved.is_file()
        raise MemoryError("report ran out of memory")

    monkeypatch.setattr(calibrate_module, "simulate", broken)
    with pytest.raises(MemoryError):
        quick(build(tmp_path / "maps"), on_fit=lambda fit: write_fit(fit, saved))
    assert read_fit(json.loads(saved.read_text()))["fit"]["parameters"][0]["name"] == PARAMETERS[0][0]
    assert not list(saved.parent.glob("*.tmp"))


def test_a_fit_file_of_another_parameter_list_or_schema_version_is_refused(fit_bytes: bytes) -> None:
    fit = json.loads(fit_bytes)
    renamed = json.loads(json.dumps(fit))
    renamed["fit"]["parameters"][0]["name"] = "something_else"
    shorter = json.loads(json.dumps(fit))
    del shorter["fit"]["parameters"][-1]
    newer = {**fit, "schema": {"name": "sim-calibration-fit", "version": 2}}
    bad_files: list[Any] = [renamed, shorter, newer, {"schema": {"name": "sim-calibration", "version": 1}}, []]
    for bad in bad_files:
        with pytest.raises(CalibrationError):
            read_fit(bad)


def test_a_warm_start_reaches_the_loss_of_its_source_with_fewer_evaluations(tmp_path: Path) -> None:
    maps = build(tmp_path)
    source: Any = _warm_report(maps)
    warm: Any = calibrate(
        maps, rounds=3, fit_rounds=2, held_out=2, max_iterations=1, population=1, warm_start=source, fit_chunk=FIT_CHUNK
    )
    assert source["fit"]["search"]["kind"] == "global"
    assert warm["fit"]["search"]["kind"] == "warm"
    assert warm["fit"]["loss"] <= source["fit"]["loss"]
    assert warm["fit"]["search"]["evaluations"] < source["fit"]["search"]["evaluations"]
    assert warm["fit"]["search"]["source_inputs_sha256"]


def test_the_report_is_identical_for_any_report_chunk_size(tmp_path: Path) -> None:
    maps = build(tmp_path)

    def run(chunk: int) -> bytes:
        return dumps(
            calibrate(
                maps,
                rounds=5,
                held_out=2,
                neutral=True,  # the fit does not read the size of the report's chunks
                report_chunk=chunk,
            )
        )

    assert run(2) == run(5)
