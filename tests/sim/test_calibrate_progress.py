"""Calibration progress lines and the simulator-map cache."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.sim import calibrate as calibrate_module
from mapgen.sim.calibrate import MapInput, calibrate, load_inputs
from mapgen.sim.map import SimMap, build_sim_map
from tests.sim.test_calibrate import NAMES, build, quick, write_run

FIXTURE = Path(__file__).parent.parent / "fixtures" / "fixture_checkpoint"


def test_calibrate_prints_the_device_and_one_line_for_each_phase(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(calibrate_module, "_DEVICE_LOGGED", False)
    import tempfile  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as root:
        calibrate(build(Path(root)), rounds=2, fit_rounds=2, max_iterations=2, population=2, held_out=2)
    lines = capsys.readouterr().err.splitlines()

    def count(text: str) -> int:
        return sum(text in line for line in lines)

    assert count("JAX backend") == 1
    assert count("baselines loaded") == 1
    assert count("fit evaluation") >= 1
    assert count("fit generation") >= 1
    assert count("report: simulating") == 1
    assert count("report: ranking") == 1


def _corpus(tmp_path: Path) -> tuple[Path, Path]:
    corpus, engine = tmp_path / "corpus", tmp_path / "engine"
    folder = corpus / "fixture_checkpoint"
    folder.mkdir(parents=True)
    for suffix in (".bsp", ".nav", ".txt"):
        shutil.copy(FIXTURE / f"fixture_checkpoint{suffix}", folder)
    write_run(engine, "fixture_checkpoint", "run-1", 2, capture=None, shift=0.0)
    return engine, corpus


def test_the_second_load_reads_the_cache_and_a_changed_map_is_rebuilt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine, corpus = _corpus(tmp_path)
    cache = tmp_path / "cache"
    calls: list[Path] = []

    def builder(path: Path) -> SimMap:
        calls.append(path)
        return build_sim_map(path)

    first = load_inputs(engine, corpus, cache, builder)
    second = load_inputs(engine, corpus, cache, builder)
    assert len(calls) == 1
    assert "read from the cache" in capsys.readouterr().err
    assert dumps(quick_report(first)) == dumps(quick_report(second))

    nav = corpus / "fixture_checkpoint" / "fixture_checkpoint.nav"
    nav.write_bytes(nav.read_bytes() + b"\0")
    rebuilt: list[Path] = []

    def stand_in(path: Path) -> SimMap:
        # The edited .nav is no longer a valid nav file, so the stand-in returns the map built earlier.
        rebuilt.append(path)
        return first[0].sim_map

    load_inputs(engine, corpus, cache, stand_in)
    assert len(rebuilt) == 1


def quick_report(inputs: list[MapInput]) -> dict[str, object]:
    from dataclasses import replace  # noqa: PLC0415

    maps = [replace(inputs[0], name=n, sim_map=replace(inputs[0].sim_map, map_name=n)) for n in NAMES]
    report: dict[str, object] = quick(maps)
    return report
