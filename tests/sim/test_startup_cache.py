"""The startup steps print their seconds, and the explosive tables are kept between runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, startup
from mapgen.sim.map import SimArea, SimMap, visibility_matrix

CENTERS = {1: 0.0, 2: 400.0, 3: 700.0}
EMPTY = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def _map(shift: float = 0.0) -> SimMap:
    areas = []
    for area_id, base in sorted(CENTERS.items()):
        x = base + shift
        corners = ((x - 50, -50, 0.0), (x + 50, -50, 0.0), (x + 50, 50, 0.0), (x - 50, 50, 0.0))
        areas.append(SimArea(area_id, (x, 0.0, 0.0), 0, corners, None))
    return SimMap("code_map", 2, tuple(areas), (), visibility_matrix(sorted(CENTERS), {}), ())


def _wall() -> CollisionMesh:
    x = 550.0
    return CollisionMesh(
        [(x, -3000.0, -10.0), (x, 3000.0, -10.0), (x, 3000.0, 150.0), (x, -3000.0, 150.0)], [(0, 1, 2), (0, 2, 3)]
    )


def _bytes(tables: explosives.ExplosiveTables, path: Path) -> bytes:
    explosives.write_tables(tables, path)
    return path.read_bytes()


def test_cached_tables_are_the_bytes_of_fresh_ones(tmp_path: Path) -> None:
    sim = _map().with_ray_visibility(_wall())
    cache = tmp_path / "cache"
    fresh = _bytes(explosives.build_tables(sim, _wall()), tmp_path / "fresh.npy")
    first = _bytes(explosives.cached_tables(sim, _wall(), cache), tmp_path / "first.npy")
    assert len(list(cache.glob("*.simexp.npy"))) == 1
    second = _bytes(explosives.cached_tables(sim, _wall(), cache), tmp_path / "second.npy")
    assert first == fresh == second


def test_the_second_call_reads_the_file_and_does_not_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim = _map().with_ray_visibility(_wall())
    explosives.cached_tables(sim, _wall(), tmp_path)

    def refuse(*_: object) -> explosives.ExplosiveTables:
        raise AssertionError("built again")

    monkeypatch.setattr(explosives, "build_tables", refuse)
    explosives.cached_tables(sim, _wall(), tmp_path)


def test_a_changed_map_or_mesh_makes_a_new_key() -> None:
    base = explosives.tables_key(_map().with_ray_visibility(_wall()), _wall())
    assert base == explosives.tables_key(_map().with_ray_visibility(_wall()), _wall())
    assert base != explosives.tables_key(_map(1.0).with_ray_visibility(_wall()), _wall())
    assert base != explosives.tables_key(_map().with_ray_visibility(_wall()), EMPTY)


def test_a_corrupt_cache_file_is_built_again(tmp_path: Path) -> None:
    sim = _map().with_ray_visibility(_wall())
    path = tmp_path / f"{explosives.tables_key(sim, _wall())}.simexp.npy"
    path.write_bytes(b"not a table")
    tables = explosives.cached_tables(sim, _wall(), tmp_path)
    assert _bytes(tables, tmp_path / "a.npy") == _bytes(explosives.build_tables(sim, _wall()), tmp_path / "b.npy")


def test_a_step_prints_its_start_and_its_seconds(capsys: pytest.CaptureFixture[str]) -> None:
    with startup.step("regions", "4 regions"):
        pass
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "mapgen: startup: regions (4 regions) ..."
    assert lines[1].startswith("mapgen: startup: regions (4 regions) done in ")
    assert lines[1].endswith("s")


def test_a_failing_step_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="boom"), startup.step("clone"):
        raise ValueError("boom")
    assert "mapgen: startup: clone failed in " in capsys.readouterr().err
