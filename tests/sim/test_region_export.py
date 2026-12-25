"""Exporting the region sources to derived files and loading regions from them without the map's game files."""

from __future__ import annotations

import ast
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import jax
import numpy as np
import pytest

from mapgen.cli import main
from mapgen.hashing import file_sha256
from mapgen.sim import breakage, foliage, hullroutes
from mapgen.sim import map as sim_map_module
from mapgen.sim import regions as regions_module
from mapgen.sim.builderhash import BUILDER_MODULES, builder_hash, module_text
from mapgen.sim.level1run import training_sources
from mapgen.sim.map import SimMap, build_sim_map, cached_sim_map, sim_cache_dir, source_stamp_path
from mapgen.sim.regions import (
    Region,
    RegionError,
    export_sources,
    load_exported_maps,
    load_exported_sources,
    load_sources,
    sample_regions,
)
from mapgen.sim.trainer import TrainConfig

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


def test_an_export_with_plants_loads_with_them_unless_the_caller_says_not(tmp_path: Path, corpus: Path) -> None:
    out = tmp_path / "export"
    assert main(["sim", "export-regions", "--corpus", str(corpus), "--out", str(out), "--maps", NAME]) == 0
    digest = json.loads((out / f"{NAME}.simmap.simsrc.json").read_text())["bsp_sha256"]
    plant = foliage.foliage_of([(0.0, 0.0, 40.0, 30.0, 1.0)])
    foliage.write_foliage(plant, digest, out / f"{NAME}{foliage.SUFFIX}")
    for mesh in (load_exported_sources(out, [NAME])[NAME].mesh, load_exported_maps(out, [NAME])[NAME][1]):
        assert mesh is not None
        assert foliage.key_of(mesh) is not None
        # The mesh that the breakables give in its place keeps them.
        other = breakage._marked(mesh, np.zeros(len(mesh.faces), dtype=bool))
        assert foliage.key_of(other) == foliage.key_of(mesh)
        # So with the areas, on which the hull field's floors stay.
        assert mesh.walked is not None
        assert len(mesh.walked) > 0
        assert other.walked is mesh.walked
    without = load_exported_sources(out, [NAME], plants=False)[NAME].mesh
    assert without is not None
    assert foliage.key_of(without) is None
    assert foliage.key_of(load_exported_maps(out, [NAME], plants=False)[NAME][1]) is None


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


def test_a_level1_run_reads_the_named_maps_of_an_export_that_lacks_others(tmp_path: Path, corpus: Path) -> None:
    out = tmp_path / "export"
    export_sources(corpus, out, [NAME])
    level1 = {"curriculum": "level1", "level1": {"kit_stats": True}, "region_files": str(out)}
    assert list(training_sources(TrainConfig(**level1, region_maps=(NAME,)))) == [NAME]
    with pytest.raises(RegionError, match=r"absent_a, absent_b missing from the exported region files.*region_maps"):
        training_sources(TrainConfig(**level1, region_maps=("absent_b", NAME, "absent_a")))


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
    serial = export_sources(corpus, tmp_path / "serial", [NAME], maps=outside, jobs=1)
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


def test_a_failed_worker_names_its_map_and_the_finished_maps_still_log(
    tmp_path: Path, corpus: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="mapgen.export")
    missing = tmp_path / "gone" / "no_such_map.bsp"
    with pytest.raises(RegionError, match="no_such_map"):
        export_sources(corpus, tmp_path / "out", [NAME], maps=[missing], jobs=2)
    assert any(f"export {NAME}: hull links" in message for message in caplog.messages)
    assert any(f"export {NAME}: process peak" in message for message in caplog.messages)


@pytest.mark.parametrize(("jobs", "device", "expected"), [(8, 24 * 1024**3, 3), (2, 24 * 1024**3, 2), (8, None, 1)])
def test_export_workers_share_the_device_memory_budget(
    monkeypatch: pytest.MonkeyPatch, jobs: int, device: int | None, expected: int
) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(hullroutes, "device_bytes", lambda: device)
    assert hullroutes.export_pool(13, jobs) == (expected, device)


def test_export_workers_on_the_cpu_follow_the_job_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert hullroutes.export_pool(13, 8) == (8, None)
    assert hullroutes.export_pool(3, 8) == (3, None)


def test_a_serial_failure_names_its_map(tmp_path: Path, corpus: Path) -> None:
    with pytest.raises(RegionError, match="no_such_map"):
        export_sources(corpus, tmp_path / "out", [], maps=[tmp_path / "gone" / "no_such_map.bsp"], jobs=1)


def test_workers_that_do_not_use_the_device_set_no_device_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(hullroutes, "device_bytes", lambda: 24 * 1024**3)
    assert hullroutes.export_pool(13, 8, uses_device=False) == (8, None)


def test_a_map_whose_worker_ran_out_of_device_memory_is_exported_again_alone(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from concurrent.futures import Future  # noqa: PLC0415

    from mapgen.sim import regions  # noqa: PLC0415

    class FullDevicePool:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def __enter__(self) -> FullDevicePool:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def submit(self, *args: object, **kwargs: object) -> Future[object]:
            future: Future[object] = Future()
            future.set_exception(RuntimeError("RESOURCE_EXHAUSTED: Out of memory"))
            return future

    monkeypatch.setattr(regions, "ProcessPoolExecutor", FullDevicePool)
    caplog.set_level("INFO", logger="mapgen.export")
    other = "fixture_copy"
    shutil.copytree(corpus / NAME, tmp_path / "extra" / other)
    for path in (tmp_path / "extra" / other).iterdir():
        path.rename(path.with_name(path.name.replace(NAME, other)))
    outside = [tmp_path / "extra" / other / f"{other}.bsp"]
    written = export_sources(corpus, tmp_path / "out", [NAME], maps=outside, jobs=2)
    for name in (NAME, other):
        assert tmp_path / "out" / f"{name}.simhull.json" in written
    assert any("ran out of device memory" in message for message in caplog.messages)


def test_export_workers_on_the_cpu_are_limited_by_the_memory_of_one_export_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(hullroutes, "container_limits", lambda *_: (32, 28 * 1024**3))
    monkeypatch.setattr(hullroutes, "physical_cores", lambda *_: 32)
    monkeypatch.delenv(hullroutes.WORKERS_CAP_ENV, raising=False)
    # 28 GiB holds four processes of 6.5 GiB and not five.
    assert hullroutes.export_pool(13)[0] == 4
    monkeypatch.setattr(hullroutes, "container_limits", lambda *_: (32, 26 * 1024**3 - 1))
    assert hullroutes.export_pool(13)[0] == 3


def test_an_export_worker_may_take_a_share_of_the_device_big_enough_for_the_biggest_map() -> None:
    import os  # noqa: PLC0415

    with hullroutes.pool_environment(24 * 1024**3):
        assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.0625"


def test_an_export_with_the_game_files_holds_each_faces_material(tmp_path: Path, corpus: Path) -> None:
    content = tmp_path / "install" / "insurgency"
    (content / "scripts").mkdir(parents=True)
    (content / "scripts" / "surfaceproperties_manifest.txt").write_text(
        '"surfaceproperties_manifest" { "file" "scripts/surfaceproperties.txt" }'
    )
    (content / "scripts" / "surfaceproperties.txt").write_text('"default"\n{\n"gamematerial" "R"\n}\n')
    args = ["sim", "export-regions", "--corpus", str(corpus), "--maps", NAME, "--no-hull-links"]
    args += ["--game-dir", str(tmp_path / "install")]
    for out in ("first", "second"):
        assert main([*args, "--out", str(tmp_path / out)]) == 0
    mesh = load_exported_sources(tmp_path / "first", [NAME])[NAME].mesh
    assert mesh is not None
    assert set(mesh.face_materials[~mesh.clip_faces].tolist()) == {ord("R")}
    first, second = (tmp_path / out / f"{NAME}.simmesh.npz" for out in ("first", "second"))
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        (lambda codes: codes[:-1], "face materials have the wrong shape or type"),
        (lambda codes: codes.astype(np.int64), "face materials have the wrong shape or type"),
        (lambda codes: np.full_like(codes, 200), "names no material"),
    ],
    ids=["shape", "dtype", "unknown code"],
)
def test_bad_face_materials_in_an_export_are_refused(
    tmp_path: Path, corpus: Path, spoil: Callable[[np.ndarray], np.ndarray], message: str
) -> None:
    out = tmp_path / "export"
    args = ["sim", "export-regions", "--corpus", str(corpus), "--maps", NAME, "--no-hull-links"]
    assert main([*args, "--out", str(out)]) == 0
    path = out / f"{NAME}.simmesh.npz"
    with np.load(path) as stored:
        arrays = dict(stored)
    arrays["face_materials"] = spoil(arrays["face_materials"])
    np.savez(path, **arrays)
    with pytest.raises(RegionError, match=message):
        load_exported_sources(out, [NAME])


def _other_text(module: str) -> bytes:
    """The builder's code with one constant changed."""
    text = module_text(module)
    if module != "mapgen.sim.ground":
        return text
    assert b"SNAP_LIMIT: Final = 128.0" in text
    return text.replace(b"SNAP_LIMIT: Final = 128.0", b"SNAP_LIMIT: Final = 129.0")


def test_a_changed_constant_of_the_builder_changes_the_stamp_and_builds_a_kept_map_again(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bsp = corpus / NAME / f"{NAME}.bsp"
    built: list[Path] = []

    def build(path: Path) -> SimMap:
        built.append(path)
        return build_sim_map(path)

    first = cached_sim_map(bsp, sim_cache_dir(), build)
    again = cached_sim_map(bsp, sim_cache_dir(), build)
    assert (first[1], again[1], len(built)) == (False, True, 1)
    changed = builder_hash(_other_text)
    assert changed != builder_hash()
    monkeypatch.setattr(sim_map_module, "running_builder", lambda: changed)
    assert not cached_sim_map(bsp, sim_cache_dir(), build)[1]
    assert len(built) == 2


def test_a_changed_comment_of_the_builder_leaves_the_stamp_as_it_is() -> None:
    def other_words(module: str) -> bytes:
        return b"# another comment\n" + module_text(module).replace(b'"""', b'"""Other words. ', 1)

    assert other_words("mapgen.sim.ground") != module_text("mapgen.sim.ground")
    assert builder_hash(other_words) == builder_hash()
    assert builder_hash(_other_text) != builder_hash()


def test_an_export_of_other_code_is_refused_unless_a_measurement_allows_it(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    export_sources(corpus, out, [NAME])
    stamp = source_stamp_path(out / f"{NAME}.simmap.json")
    held = json.loads(stamp.read_text(encoding="utf-8"))
    assert held["bsp_sha256"] == file_sha256(corpus / NAME / f"{NAME}.bsp")
    load_exported_sources(out, [NAME])
    monkeypatch.setattr(regions_module, "running_builder", lambda: "other code")
    with pytest.raises(RegionError, match="export-regions"):
        load_exported_sources(out, [NAME])
    assert NAME in load_exported_sources(out, [NAME], allow_stale=True)
    monkeypatch.undo()
    stamp.unlink()  # an export from before the stamp
    with pytest.raises(RegionError, match=f"built the export of {NAME}"):
        load_exported_sources(out, [NAME])


# The modules the builder imports that decide nothing in a map file, its mesh or its hull links.
NOT_BUILDER = {
    "mapgen.analyze": "the analyzer registry",
    "mapgen.analyze.output": "the JSON writer: the file formats have versions",
    "mapgen.atomic": "writes files",
    "mapgen.corpus": "the name of the corpus folder",
    "mapgen.hashing": "hashes files",
    "mapgen.memory": "memory limits",
    "mapgen.sim": "the package",
    "mapgen.sim.builderhash": "the hash itself",
    "mapgen.sim.limits": "constants of the motor; `RUN_SPEED` is in the hash",
    "mapgen.sim.regions": "only the type of a region, which is cut from a finished map",
    "mapgen.sim.settings": "game settings",
    "mapgen.sim.setuptiming": "timings",
    "mapgen.sim.sightfield": "the field of a view; the stored links read the mover's field",
    "mapgen.sim.startup": "progress lines",
    "mapgen.sim.theater_values": "the speeds taken from it are in the hash",
    "mapgen.sim.walks": "walk tables of a finished map",
    "mapgen.workerpool": "processes",
}


def test_every_module_a_builder_module_imports_is_in_the_hash_or_named_as_no_part_of_it() -> None:
    found = set()
    for module in BUILDER_MODULES:
        for node in ast.walk(ast.parse(module_text(module))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("mapgen"):
                found |= {name for a in node.names if resolves(name := f"{node.module}.{a.name}")} or {node.module}
            elif isinstance(node, ast.Import):
                found |= {a.name for a in node.names if a.name.startswith("mapgen.")}
    assert found - set(BUILDER_MODULES) - set(NOT_BUILDER) == set()


def resolves(module: str) -> bool:
    try:
        module_text(module)
    except OSError:
        return False
    return True
