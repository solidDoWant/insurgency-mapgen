"""Exporting the region sources to derived files and loading regions from them without the map's game files."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from mapgen.cli import main
from mapgen.sim.regions import Region, RegionError, export_sources, load_exported_sources, load_sources, sample_regions

FIXTURES = Path(__file__).parents[1] / "fixtures"
NAME = "fixture_checkpoint"
GAME_SUFFIXES = (".bsp", ".nav", ".vpk", ".mdl", ".phy", ".vmt", ".vtf", ".vvd", ".vtx", ".txt")


def _signature(regions: tuple[Region, ...]) -> list[tuple[object, ...]]:
    return [(r.name, r.area_ids, r.centers.tobytes(), r.neighbors, r.visible.tobytes()) for r in regions]


def _regions(sources: dict[str, object]) -> tuple[Region, ...]:
    return sample_regions(sources, 8, 5, holdout=False, held_out=())  # type: ignore[arg-type]


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A corpus folder holding the fixture map, with the simulator cache under `tmp_path`."""
    monkeypatch.setenv("MAPGEN_SIM_CACHE", str(tmp_path / "cache"))
    folder = tmp_path / "corpus"
    shutil.copytree(FIXTURES / NAME, folder / NAME)
    return folder


def test_regions_from_the_export_alone_equal_regions_from_the_map(tmp_path: Path, corpus: Path) -> None:
    original = load_sources(corpus, [NAME])
    expected = _signature(_regions(original))  # type: ignore[arg-type]
    original_mesh = original[NAME].mesh
    assert original_mesh is not None
    out = tmp_path / "export"
    assert main(["sim", "export-regions", "--corpus", str(corpus), "--out", str(out), "--maps", NAME]) == 0
    shutil.rmtree(corpus)
    shutil.rmtree(tmp_path / "cache")
    exported = load_exported_sources(out, [NAME])
    mesh = exported[NAME].mesh
    assert mesh is not None
    assert len(mesh.faces) > 0
    assert mesh.vertices.tobytes() == original_mesh.vertices.tobytes()
    assert mesh.faces.tobytes() == original_mesh.faces.tobytes()
    assert _signature(_regions(exported)) == expected  # type: ignore[arg-type]


def test_the_export_holds_no_game_file_and_the_same_bytes_twice(tmp_path: Path, corpus: Path) -> None:
    first = export_sources(corpus, tmp_path / "first", [NAME])
    second = export_sources(corpus, tmp_path / "second", [NAME])
    files = sorted(p for p in (tmp_path / "first").rglob("*") if p.is_file())
    assert files == first
    assert not [p for p in files if p.suffix.lower() in GAME_SUFFIXES]
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]


@pytest.mark.parametrize("name", ["../escape", "/abs", "a/b", ".hidden", ""])
def test_a_map_name_that_leaves_the_folder_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(RegionError):
        export_sources(tmp_path / "corpus", tmp_path / "out", [name])
    with pytest.raises(RegionError):
        load_exported_sources(tmp_path / "out", [name])
    assert not (tmp_path / "out").exists()


def test_a_map_outside_the_corpus_exports_from_its_own_folder(tmp_path: Path, corpus: Path) -> None:
    elsewhere = tmp_path / "anywhere" / "deep"
    shutil.copytree(FIXTURES / NAME, elsewhere)
    empty_corpus = tmp_path / "empty_corpus"
    empty_corpus.mkdir()
    bsp = elsewhere / f"{NAME}.bsp"
    out = tmp_path / "export"
    args = ["sim", "export-regions", "--corpus", str(empty_corpus), "--out", str(out), "--map", str(bsp)]
    assert main(args) == 0
    expected = export_sources(corpus, tmp_path / "from_corpus", [NAME])
    written = sorted(p for p in out.rglob("*") if p.is_file())
    assert [p.name for p in written] == [p.name for p in expected]
    assert [p.read_bytes() for p in written] == [p.read_bytes() for p in expected]
    assert sorted(p.name for p in elsewhere.iterdir()) == sorted(p.name for p in (FIXTURES / NAME).iterdir())
    assert not [p for p in written if p.suffix.lower() in GAME_SUFFIXES]


def test_a_map_given_by_path_and_by_name_is_refused(tmp_path: Path, corpus: Path) -> None:
    with pytest.raises(RegionError):
        export_sources(corpus, tmp_path / "out", [NAME], maps=[corpus / NAME / f"{NAME}.bsp"])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("stem", ["..", ".hidden"])
def test_a_map_path_whose_name_would_leave_the_output_folder_is_refused(tmp_path: Path, stem: str) -> None:
    with pytest.raises(RegionError):
        export_sources(tmp_path / "corpus", tmp_path / "out", [], maps=[tmp_path / f"{stem}.bsp"])
    assert not (tmp_path / "out").exists()


def test_export_without_hull_links_writes_no_hull_file_and_the_loader_builds_it(tmp_path: Path, corpus: Path) -> None:
    out = tmp_path / "export"
    args = ["sim", "export-regions", "--corpus", str(corpus), "--out", str(out), "--maps", NAME, "--no-hull-links"]
    assert main(args) == 0
    assert not list(out.glob("*.simhull.json"))
    assert (out / f"{NAME}.simmap.json").is_file()
    assert (out / f"{NAME}.simmesh.npz").is_file()
    load_exported_sources(out, [NAME])
    assert (out / f"{NAME}.simhull.json").is_file()


def test_export_writes_hull_links_by_default(tmp_path: Path, corpus: Path) -> None:
    written = export_sources(corpus, tmp_path / "out", [NAME])
    assert (tmp_path / "out" / f"{NAME}.simhull.json") in written
    assert not [p for p in export_sources(corpus, tmp_path / "out2", [NAME], hull_links=False) if "simhull" in p.name]


def test_parallel_export_writes_the_same_bytes_as_a_serial_one(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    second = "fixture_copy"
    shutil.copytree(corpus / NAME, tmp_path / "extra" / second)
    for path in (tmp_path / "extra" / second).iterdir():
        path.rename(path.with_name(path.name.replace(NAME, second)))
    outside = [tmp_path / "extra" / second / f"{second}.bsp"]
    serial = export_sources(corpus, tmp_path / "serial", [NAME], maps=outside)
    parallel = export_sources(corpus, tmp_path / "parallel", [NAME], maps=outside, jobs=2)
    assert [p.name for p in parallel] == [p.name for p in serial]
    assert any(second in p.name for p in parallel)
    assert [p.read_bytes() for p in parallel] == [p.read_bytes() for p in serial]


def test_export_log_gives_the_seconds_of_each_part_of_each_map(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert main(["sim", "export-regions", "--corpus", str(corpus), "--out", str(out), "--maps", NAME]) == 0
    err = capsys.readouterr().err
    for part in ("read map", "export check", "write map files", "hull links"):
        assert re.search(rf"export {NAME}: {part} \d+\.\d s", err)
