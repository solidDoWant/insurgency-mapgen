"""Parallel export, chunked tile rasterization parity, and structured per-phase export timing logs."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import _hullfield_build as hb
from mapgen.sim import hullfield
from mapgen.sim.regions import export_sources

FIXTURES = Path(__file__).parents[1] / "fixtures"
NAME = "fixture_checkpoint"


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A corpus folder holding the fixture map, with the simulator cache isolated under `tmp_path`."""
    monkeypatch.setenv("MAPGEN_SIM_CACHE", str(tmp_path / "cache"))
    folder = tmp_path / "corpus"
    shutil.copytree(FIXTURES / NAME, folder / NAME)
    return folder


def _copy_map_outside(corpus: Path, dest: Path, name: str) -> Path:
    shutil.copytree(corpus / NAME, dest)
    for path in dest.iterdir():
        path.rename(path.with_name(path.name.replace(NAME, name)))
    return dest / f"{name}.bsp"


def test_export_sources_parallel_matches_serial_bytes(tmp_path: Path, corpus: Path) -> None:
    second = "fixture_parallel_copy"
    outside = [_copy_map_outside(corpus, tmp_path / "extra" / second, second)]
    serial = export_sources(corpus, tmp_path / "serial", [NAME], maps=outside, jobs=1)
    parallel = export_sources(corpus, tmp_path / "parallel", [NAME], maps=outside, jobs=2)
    assert [p.name for p in parallel] == [p.name for p in serial]
    assert [p.read_bytes() for p in parallel] == [p.read_bytes() for p in serial]


def _synthetic_multi_chunk_mesh() -> hullfield.MeshTriangles:
    """A mesh large enough to span several rasterization chunks, including degenerate and thin flat triangles."""
    rng = np.random.default_rng(7)
    n_tris = 4_000
    base = rng.uniform(-512.0, 512.0, size=(n_tris, 3))
    offsets = rng.uniform(-128.0, 128.0, size=(n_tris, 2, 3))
    tri = np.stack([base, base + offsets[:, 0], base + offsets[:, 1]], axis=1)
    # Include degenerate triangles (collinear in XY) and flat thin strips to exercise every branch.
    tri[:20, 2, :2] = tri[:20, 0, :2]
    tri[20:60, 1, 2] = tri[20:60, 0, 2]
    tri[20:60, 2, 2] = tri[20:60, 0, 2]
    tri[20:60, 1, 0] = tri[20:60, 0, 0] + 30.0
    tri[20:60, 1, 1] = tri[20:60, 0, 1] + 2.0
    tri[20:60, 2, 0] = tri[20:60, 0, 0] + 15.0
    tri[20:60, 2, 1] = tri[20:60, 0, 1] + 0.5
    verts = tri.reshape(-1, 3)
    faces = np.arange(n_tris * 3, dtype=np.int64).reshape(-1, 3)
    sheet = rng.random(n_tris) < 0.2
    return hullfield.mesh_triangles(CollisionMesh(verts, faces, sheet_faces=sheet))


def test_tile_hits_many_parallel_matches_serial_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    # Shrink chunk size so this test exercises multi-chunk threaded execution quickly in CI.
    monkeypatch.setattr(hb, "_HITS_BLOCK", 1 << 14)
    triangles = _synthetic_multi_chunk_mesh()
    boxes = [
        np.array([-512.0, -512.0, 128.0, 128.0]),
        np.array([-128.0, -512.0, 512.0, 128.0]),
        np.array([-512.0, -128.0, 128.0, 512.0]),
        np.array([-128.0, -128.0, 512.0, 512.0]),
    ]
    serial = hullfield.tile_hits_many(triangles, boxes, workers=1)
    assert sum(len(tile.rays) for tile in serial) > 0
    for workers in (2, 4):
        parallel = hullfield.tile_hits_many(triangles, boxes, workers=workers)
        assert len(parallel) == len(serial)
        for left, right in zip(serial, parallel, strict=True):
            assert left.box == right.box
            assert np.array_equal(left.origin, right.origin)
            assert np.array_equal(left.ids, right.ids)
            assert np.array_equal(left.nz, right.nz)
            assert np.array_equal(left.rays, right.rays)
            assert np.array_equal(left.faces, right.faces)
            assert np.array_equal(left.heights, right.heights)
            assert np.array_equal(left.inner, right.inner)
            assert np.array_equal(left.walls.rays, right.walls.rays)
            assert np.array_equal(left.walls.low, right.walls.low)
            assert np.array_equal(left.walls.high, right.walls.high)
            assert np.array_equal(left.walls.triangle, right.walls.triangle)


def test_raster_workers_respects_hull_link_workers_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAPGEN_HULL_LINK_WORKERS", "1")
    monkeypatch.setenv("MAPGEN_RAY_THREADS", "8")
    assert hb._raster_workers() == 1
    assert hb._raster_workers(3) == 3

    monkeypatch.setenv("MAPGEN_HULL_LINK_WORKERS", "3")
    monkeypatch.setenv("MAPGEN_RAY_THREADS", "8")
    assert hb._raster_workers() == 3

    monkeypatch.setenv("MAPGEN_HULL_LINK_WORKERS", "8")
    monkeypatch.setenv("MAPGEN_RAY_THREADS", "2")
    assert hb._raster_workers() == 2

    monkeypatch.delenv("MAPGEN_HULL_LINK_WORKERS", raising=False)
    monkeypatch.setenv("MAPGEN_RAY_THREADS", "4")
    assert hb._raster_workers() == 4


def test_export_emits_structured_per_phase_timing_logs(
    tmp_path: Path, corpus: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="mapgen.export")
    export_sources(corpus, tmp_path / "with_links", [NAME], hull_links=True, jobs=1)
    pattern = (
        rf"export {NAME}: total \d+\.\d s "
        rf"\(map_files_s=\d+\.\d{{2}} hull_links_s=\d+\.\d{{2}} total_s=\d+\.\d{{2}}\)"
    )
    assert any(re.search(pattern, message) for message in caplog.messages)
    assert any(re.search(r"export summary: maps=1 jobs=1 wall_s=\d+\.\d{2}", message) for message in caplog.messages)

    caplog.clear()
    export_sources(corpus, tmp_path / "without_links", [NAME], hull_links=False, jobs=1)
    no_links = [m for m in caplog.messages if f"export {NAME}: total " in m]
    assert len(no_links) == 1
    assert "hull_links_s=0.00" in no_links[0]
