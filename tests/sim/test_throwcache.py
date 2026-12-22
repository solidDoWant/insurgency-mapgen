"""The throw tables of a map are built once and then read from their file."""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import level2env, throwcache
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.grenadetable import LandingTable
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.map import SIM_CACHE_ENV
from tests.sim.test_level2_cache import NO_MESH, _sim

TARGETS = np.asarray([4, 0], np.int64)


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The name of each map whose tables were built."""
    seen: list[str] = []
    build = throwcache.build_tables

    def counted(sim: Any, *args: Any, **named: Any) -> ExplosiveTables:
        seen.append(sim.map_name)
        return build(sim, *args, **named)

    monkeypatch.setattr(throwcache, "build_tables", counted)
    return seen


def _same(a: ExplosiveTables, b: ExplosiveTables) -> None:
    for field in fields(ExplosiveTables):
        one, two = getattr(a, field.name), getattr(b, field.name)
        if isinstance(one, LandingTable):
            assert isinstance(two, LandingTable)
            assert one.flat().keys() == two.flat().keys()
            one, two = tuple(one.flat().values()), tuple(two.flat().values())
        if not isinstance(one, tuple):
            one, two = (one,), (two,)
        for x, y in zip(one, two, strict=True):
            np.testing.assert_array_equal(x, y, err_msg=field.name)
            assert np.asarray(x).dtype == np.asarray(y).dtype, field.name


def test_the_second_start_reads_the_same_tables_and_builds_none(tmp_path: Path, builds: list[str]) -> None:
    built, read = (throwcache.saved_tables(_sim(), NO_MESH, TARGETS, tmp_path) for _ in range(2))
    assert len(builds) == 1
    _same(built, read)
    assert [p.name for p in tmp_path.iterdir() if p.suffix != ".lock"] == [next(tmp_path.glob("*.npz")).name]


def test_a_change_of_what_the_build_reads_asks_for_another_file() -> None:
    sim = _sim()
    moved = replace(sim.areas[0], center=(sim.areas[0].center[0] + 1.0, *sim.areas[0].center[1:]))
    wall = CollisionMesh(np.asarray([[0.0, 0, 0], [0, 100, 0], [0, 0, 100]]), np.asarray([[0, 1, 2]]))
    glass = CollisionMesh(wall.vertices, wall.faces, glass_faces=np.asarray([True]))
    digests = [
        throwcache.tables_digest(*case)
        for case in (
            (sim, NO_MESH, TARGETS),
            (replace(sim, areas=(moved, *sim.areas[1:])), NO_MESH, TARGETS),
            (sim, NO_MESH, TARGETS[::-1]),
            (sim, wall, TARGETS),
            (sim, glass, TARGETS),
        )
    ]
    assert len(set(digests)) == len(digests)
    assert digests[0] == throwcache.tables_digest(sim, NO_MESH, TARGETS)


def test_a_broken_file_is_built_again(tmp_path: Path, builds: list[str]) -> None:
    built = throwcache.saved_tables(_sim(), NO_MESH, TARGETS, tmp_path)
    path = next(tmp_path.glob("*.npz"))
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    _same(built, throwcache.saved_tables(_sim(), NO_MESH, TARGETS, tmp_path))
    assert len(builds) == 2
    assert len(path.read_bytes()) == len(whole)


def test_without_a_folder_nothing_is_kept(tmp_path: Path, builds: list[str]) -> None:
    throwcache.saved_tables(_sim(), NO_MESH, TARGETS, tmp_path / "none")
    assert builds
    assert not list(tmp_path.iterdir())


def test_level_2_reads_the_file_at_its_next_start(
    tmp_path: Path, builds: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SIM_CACHE_ENV, str(tmp_path))
    config = Level2Config(stage=LEVEL2_STAGES[3], attackers=1, defenders=1, rounds=1)
    for _ in range(2):
        monkeypatch.setattr(level2env, "_MAP_TABLES", {})  # as a new process has it
        Level2Env(_sim(), config, 4)
    assert len(builds) == 1
