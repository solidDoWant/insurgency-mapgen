"""The kept 3D data of a map, and the server that makes it when a map is first opened."""

from __future__ import annotations

import os
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import live, map3d, map_cache
from tests.report.map3d_fixture import NAME, write_export


@pytest.fixture
def export(tmp_path: Path) -> Path:
    write_export(tmp_path / "export")
    return tmp_path / "export"


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    made: list[str] = []
    build = map3d.map_script

    def counted(export_dir: Path, name: str, allow_stale: bool = False) -> str:
        made.append(name)
        return build(export_dir, name, allow_stale=allow_stale)

    monkeypatch.setattr(map3d, "map_script", counted)
    return made


def _kept(cache: Path) -> list[Path]:
    return sorted(cache.glob("*/*.js"))


def test_a_second_request_reads_the_kept_data(export: Path, tmp_path: Path, builds: list[str]) -> None:
    first = map_cache.map_data(export, NAME, tmp_path / "cache")
    assert map_cache.map_data(export, NAME, tmp_path / "cache") == first
    assert first.startswith(b"MAP3D.register(")
    assert builds == [NAME]


def test_a_changed_map_is_built_again_and_the_old_file_removed(export: Path, tmp_path: Path, builds: list[str]) -> None:
    map_cache.map_data(export, NAME, tmp_path / "cache")
    old = _kept(tmp_path / "cache")
    mesh = export / f"{NAME}.simmesh.npz"
    os.utime(mesh, ns=(mesh.stat().st_atime_ns, mesh.stat().st_mtime_ns + 1_000_000_000))
    map_cache.map_data(export, NAME, tmp_path / "cache")
    assert builds == [NAME, NAME]
    assert len(_kept(tmp_path / "cache")) == 1
    assert _kept(tmp_path / "cache") != old


def test_changed_code_is_built_again(
    export: Path, tmp_path: Path, builds: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    map_cache.map_data(export, NAME, tmp_path / "cache")
    monkeypatch.setattr(map_cache, "_code", lambda: "other code")
    map_cache.map_data(export, NAME, tmp_path / "cache")
    assert builds == [NAME, NAME]


@pytest.mark.parametrize("damage", [b"", b"half", None])
def test_a_damaged_file_is_built_again(export: Path, tmp_path: Path, builds: list[str], damage: bytes | None) -> None:
    first = map_cache.map_data(export, NAME, tmp_path / "cache")
    path = _kept(tmp_path / "cache")[0]
    path.write_bytes(path.read_bytes()[:-20] if damage is None else damage)
    assert map_cache.map_data(export, NAME, tmp_path / "cache") == first
    assert builds == [NAME, NAME]


def test_a_cache_that_cannot_be_written_still_answers(export: Path, tmp_path: Path) -> None:
    (tmp_path / "cache").write_text("a file, not a folder", encoding="utf-8")
    assert map_cache.map_data(export, NAME, tmp_path / "cache").startswith(b"MAP3D.register(")


@pytest.fixture
def parent(tmp_path: Path) -> Path:
    run = tmp_path / "train" / "l0"
    run.mkdir(parents=True)
    (run / "run.json").write_text('{"schema": "core_train_run", "level": "level0"}', encoding="utf-8")
    (tmp_path / "train" / "exams.json").write_text(
        '{"exams": [{"checkpoint": "latest", "stage": "core <level0>", "passed": false}]}',
        encoding="utf-8",
    )
    return tmp_path / "train"


@pytest.fixture
def url(parent: Path, export: Path, tmp_path: Path) -> Iterator[str]:
    server = live.make_server(parent, 0, maps_dir=export, cache_dir=tmp_path / "cache")
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


def _get(address: str) -> str:
    with urllib.request.urlopen(address, timeout=30) as response:
        return response.read().decode("utf-8")


def test_a_map_is_built_when_it_is_first_asked_for(url: str, builds: list[str]) -> None:
    assert builds == []
    assert _get(f"{url}/l0/map3d-data/{NAME}.js").startswith("MAP3D.register(")
    assert _get(f"{url}/l0/map3d-data/{NAME}.js").startswith("MAP3D.register(")
    assert builds == [NAME]
    with pytest.raises(urllib.error.HTTPError) as error:
        _get(f"{url}/l0/map3d-data/other.js")
    assert error.value.code == 404


def test_a_parent_of_runs_lists_its_levels_and_exams_and_serves_each(url: str, parent: Path) -> None:
    page = _get(url + "/")
    assert 'href="l0/index.html"' in page
    assert "core &lt;level0&gt;: not passed" in page
    assert 'href="l1/index.html"' not in page
    assert 'href="../index.html"' in _get(url + "/l0/index.html")
    assert '"step"' in _get(url + "/l0/api/progress")
    assert "Map" in _get(url + "/l0/map3d.html")
    (parent / "l1").mkdir()
    (parent / "l1" / "run.json").write_text('{"schema": "core_train_run", "level": "level1"}', encoding="utf-8")
    assert 'href="l1/index.html"' in _get(url + "/")
    assert "level1" in _get(url + "/l1/index.html")


def test_a_folder_that_also_holds_a_sweep_is_not_a_level_root(parent: Path) -> None:
    assert live.is_level_root(parent)
    assert not live.is_level_root(parent / "l0")
    (parent / "sweep").mkdir()
    (parent / "sweep" / "status.json").write_text('{"schema": "sweep_status"}', encoding="utf-8")
    (parent / "sweep" / "metrics.jsonl").write_text("", encoding="utf-8")
    assert not live.is_level_root(parent)
