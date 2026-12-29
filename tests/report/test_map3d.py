"""The 3D map viewer's data and files, from a map built in code."""

from __future__ import annotations

import base64
import json
import re
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry import collision
from mapgen.report import assets, live, map3d
from mapgen.sim.record import write_npz
from mapgen.sim.regions import MESH_SCHEMA, MESH_VERSION, RegionError, load_exported_sources
from tests.report.map3d_fixture import NAME, PROP_FACES, SEES, write_export


def _document(out: Path) -> dict[str, object]:
    text = (out / map3d.DATA_FOLDER / f"{NAME}.js").read_text(encoding="utf-8")
    match = re.fullmatch(r'MAP3D\.register\("[^"]+",(.*)\);\n', text, re.S)
    assert match
    document: dict[str, object] = json.loads(match.group(1))
    return document


@pytest.fixture
def written(tmp_path: Path) -> tuple[Path, list[Path]]:
    export = tmp_path / "export"
    write_export(export)
    return tmp_path / "viewer", map3d.write_viewer(export, tmp_path / "viewer")


def test_viewer_has_the_page_the_script_and_one_data_file_per_map(written: tuple[Path, list[Path]]) -> None:
    out, files = written
    names = {p.relative_to(out).as_posix() for p in files}
    assert {"map3d.html", "map3d.js", "three.min.js", f"map3d-data/{NAME}.js"} <= names
    assert NAME in (out / "map3d.html").read_text(encoding="utf-8")


def test_data_holds_the_sight_matrix_rows_the_map_has(written: tuple[Path, list[Path]]) -> None:
    document = _document(written[0])
    rows = np.frombuffer(base64.b64decode(str(document["sight"])), np.uint8).reshape(
        4, int(str(document["sight_row_bytes"]))
    )
    seen = np.unpackbits(rows, axis=1)[:, :4]
    for i, sees in SEES.items():
        assert [int(j) for j in np.flatnonzero(seen[i])] == sees


def test_data_lists_every_connection_kind_between_area_indices(written: tuple[Path, list[Path]]) -> None:
    edges = _document(written[0])["edges"]
    assert edges == [[0, 1, "walk"], [1, 0, "walk"], [1, 2, "ladder"], [2, 3, "drop"], [3, 2, "jump"]]


def test_viewer_files_are_the_same_bytes_on_a_second_run(tmp_path: Path) -> None:
    export = tmp_path / "export"
    write_export(export)
    first = {p.name: p.read_bytes() for p in map3d.write_viewer(export, tmp_path / "a")}
    second = {p.name: p.read_bytes() for p in map3d.write_viewer(export, tmp_path / "b")}
    assert first == second


def test_an_empty_export_folder_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(RegionError):
        map3d.write_viewer(tmp_path, tmp_path / "out")


def test_reduce_mesh_merges_close_vertices_and_drops_degenerate_and_repeated_faces() -> None:
    vertices = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0.1, 0, 0], [5, 5, 0]], np.float64)
    faces = np.array([[0, 1, 2], [3, 1, 2], [0, 3, 1], [1, 2, 2]], np.int64)
    positions, indices = map3d.reduce_mesh(vertices, faces)
    assert len(indices) == 1
    assert len(positions) == 3


def test_reduce_mesh_keeps_the_largest_faces_over_the_cap() -> None:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [100, 0, 0], [0, 100, 0]], np.float64)
    faces = np.array([[0, 1, 2], [3, 4, 5]], np.int64)
    positions, indices = map3d.reduce_mesh(vertices, faces, max_faces=1)
    assert len(indices) == 1
    assert float(positions.max()) == 100.0


def test_reduce_mesh_keeps_the_winding_of_each_face() -> None:
    vertices = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0]], np.float64)
    faces = np.array([[0, 1, 2], [3, 2, 1]], np.int64)
    positions, indices = map3d.reduce_mesh(vertices, faces)
    normals = [np.cross(positions[t[1]] - positions[t[0]], positions[t[2]] - positions[t[0]]) for t in indices]
    assert [float(n[2]) for n in normals] == [100.0, 100.0]


RUN = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


def test_a_site_links_to_the_viewer_only_when_given_maps(tmp_path: Path) -> None:
    from mapgen.report import site  # noqa: PLC0415

    export = tmp_path / "export"
    write_export(export)
    site.write_site(RUN, tmp_path / "plain")
    written = site.write_site(RUN, tmp_path / "with", maps_dir=export)
    assert 'href="map3d.html"' not in (tmp_path / "plain" / "index.html").read_text(encoding="utf-8")
    assert not (tmp_path / "plain" / map3d.PAGE).exists()
    assert 'href="map3d.html"' in (tmp_path / "with" / "index.html").read_text(encoding="utf-8")
    assert tmp_path / "with" / map3d.DATA_FOLDER / f"{NAME}.js" in written
    assert 'href="index.html"' in (tmp_path / "with" / map3d.PAGE).read_text(encoding="utf-8")


def test_the_live_server_serves_the_viewer_only_when_given_maps(tmp_path: Path) -> None:
    import threading  # noqa: PLC0415
    import urllib.error  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    from mapgen.report import live  # noqa: PLC0415

    export = tmp_path / "export"
    write_export(export)

    def get(maps: Path | None, path: str) -> tuple[int, bytes]:
        server = live.make_server(RUN, 0, maps_dir=maps)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}{path}") as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, b""
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    for path in (f"/{map3d.PAGE}", f"/{map3d.SCRIPT}", f"/{map3d.THREE}", f"/{map3d.DATA_FOLDER}/{NAME}.js"):
        assert get(export, path)[0] == 200
        assert get(None, path)[0] == 404
    assert b'href="map3d.html"' in get(export, "/index.html")[1]
    assert b'href="map3d.html"' not in get(None, "/index.html")[1]
    assert get(export, f"/{map3d.DATA_FOLDER}/..%2Fx.js")[0] == 404


def test_prop_faces_are_marked_in_the_export_and_kept_apart_in_the_viewer_data(
    written: tuple[Path, list[Path]], tmp_path: Path
) -> None:

    mesh = load_exported_sources(tmp_path / "export", [NAME])[NAME].mesh
    assert mesh is not None
    assert mesh.prop_faces.tolist() == PROP_FACES
    document = _document(written[0])
    assert len(base64.b64decode(str(document["indices"]))) == 3 * 3 * 4
    assert len(base64.b64decode(str(document["prop_indices"]))) == 1 * 3 * 4


def test_an_export_without_prop_marks_reads_with_no_prop_faces(tmp_path: Path) -> None:

    write_export(tmp_path)
    old = np.load(tmp_path / f"{NAME}.simmesh.npz")
    write_npz(
        tmp_path / f"{NAME}.simmesh.npz",
        {
            "schema": np.array(MESH_SCHEMA),
            "version": np.array(MESH_VERSION),
            "vertices": old["vertices"],
            "faces": old["faces"],
        },
    )
    mesh = load_exported_sources(tmp_path, [NAME])[NAME].mesh
    assert mesh is not None
    assert not mesh.prop_faces.any()
    assert len(mesh.prop_faces) == 4


def test_loading_the_collision_mesh_marks_the_faces_of_static_props(monkeypatch: pytest.MonkeyPatch) -> None:

    fixture = Path(__file__).parent.parent / "fixtures" / "fixture_box" / "fixture_box.bsp"
    prop = (
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float64),
        np.array([[0, 1, 2], [0, 1, 3]], np.int64),
    )
    monkeypatch.setattr(collision, "static_prop_pieces", lambda bsp, root, names: names.append("a.mdl") or iter([prop]))
    world = collision.load_collision_mesh(fixture)
    mesh = collision.load_collision_mesh(fixture, fixture.parent)
    count = len(world.faces)
    assert not world.prop_faces.any()
    assert mesh.prop_faces.tolist() == [False] * count + [True, True]


def test_a_requested_region_is_written_with_its_anchor_and_areas(tmp_path: Path) -> None:
    export = tmp_path / "export"
    write_export(export)
    requests = [map3d.parse_region(f"1:{NAME}@11"), map3d.parse_region(f"{NAME}@10")]
    map3d.write_viewer(export, tmp_path / "viewer", requests)
    regions = _document(tmp_path / "viewer")["regions"]
    assert regions == [
        {"level": 0, "anchor": 10, "area_ids": [10, 11, 12, 13]},
        {"level": 1, "anchor": 11, "area_ids": [10, 11, 12, 13]},
    ]


def test_without_requested_regions_the_document_has_none(written: tuple[Path, list[Path]]) -> None:
    assert _document(written[0])["regions"] == []


@pytest.mark.parametrize("text", ["nothing", "2:m@1", "m@x", "m@-1", "@3", "a:b:m@1", "x:m@1"])
def test_a_malformed_region_is_an_error(text: str) -> None:
    with pytest.raises(RegionError):
        map3d.parse_region(text)


def test_a_region_on_a_map_that_was_not_exported_is_an_error(tmp_path: Path) -> None:
    write_export(tmp_path / "export")
    with pytest.raises(RegionError):
        map3d.write_viewer(tmp_path / "export", tmp_path / "v", [map3d.RegionRequest(0, "other", 10)])


def test_an_anchor_that_is_not_an_area_is_an_error(tmp_path: Path) -> None:
    write_export(tmp_path / "export")
    with pytest.raises(RegionError):
        map3d.write_viewer(tmp_path / "export", tmp_path / "v", [map3d.RegionRequest(0, NAME, 12345)])


def test_the_served_viewer_is_written_again_when_the_assets_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_export(tmp_path / "export")
    server = live.make_server(RUN, 0, maps_dir=tmp_path / "export")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/{map3d.PAGE}"
    try:
        with urllib.request.urlopen(url) as response:
            assert f"map3d.js?v={assets.version()}".encode() in response.read()
        monkeypatch.setattr(assets, "version", lambda: "changed")
        with urllib.request.urlopen(url) as response:
            assert b"map3d.js?v=changed" in response.read()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
