"""Calibration progress lines and the simulator-map cache."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mapgen.sim import calibrate as calibrate_module
from mapgen.sim.calibrate import MapInput, _suspect_rounds, calibrate, load_inputs
from mapgen.sim.map import SimMap, build_sim_map, write_sim_map
from mapgen.sim.screen import _where
from tests.sim.test_calibrate import build, write_run

FIXTURE = Path(__file__).parent.parent / "fixtures" / "fixture_checkpoint"


def test_calibrate_prints_the_device_and_one_line_for_each_phase(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(calibrate_module, "_DEVICE_LOGGED", False)
    import tempfile  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as root:
        calibrate(build(Path(root)), rounds=2, fit_rounds=2, max_iterations=2, population=2, held_out=2, fit_chunk=8)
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
    err = capsys.readouterr().err
    assert "read from the cache" in err
    assert "walk tables fixture_checkpoint: built in" in err
    assert "walk tables fixture_checkpoint: read from cache in" in err
    assert _map_bytes(first, tmp_path / "first") == _map_bytes(second, tmp_path / "second")

    nav = corpus / "fixture_checkpoint" / "fixture_checkpoint.nav"
    nav.write_bytes(nav.read_bytes() + b"\0")
    rebuilt: list[Path] = []

    def stand_in(path: Path) -> SimMap:
        # The edited .nav is no longer a valid nav file, so the stand-in returns the map built earlier.
        rebuilt.append(path)
        return first[0].sim_map

    capsys.readouterr()
    load_inputs(engine, corpus, cache, stand_in)
    assert len(rebuilt) == 1
    assert "walk tables fixture_checkpoint: built in" in capsys.readouterr().err


def _map_bytes(inputs: list[MapInput], folder: Path) -> dict[str, bytes]:
    """The simulator map file of each input, written the way the cache writes it."""
    for item in inputs:
        write_sim_map(item.sim_map, folder)
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def test_suspect_rounds_skips_blocks_that_are_not_flags() -> None:
    block = {
        "camping": {"rounds": 3, "share": 0.5, "round_ids": [1, 2, 3]},
        "calm": {"rounds": 0, "share": 0.0, "round_ids": []},
        "friendly_kills": {"rounds": 2, "round_ids": [4, 5], "kills": 6},
        "suspect_share": 0.1,
    }
    assert _suspect_rounds(block) == {"camping": [1, 2, 3]}


def test_screen_where_skips_blocks_that_are_not_flags() -> None:
    block = {
        "camping": {"rounds": 3, "share": 0.5, "round_ids": [1, 2, 3]},
        "friendly_kills": {"rounds": 2, "round_ids": [4, 5], "kills": 6},
        "suspect_share": 0.1,
    }
    assert _where(block) == "camping in rounds [1, 2, 3]"
