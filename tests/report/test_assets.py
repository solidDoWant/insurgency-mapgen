"""The asset version: it follows the files, and every page and `/api/progress` carry it."""

import json
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import assets, live, site
from tests.report.test_core_run import _exam
from tests.report.test_core_run import _run as core_folder
from tests.report.test_live import _get, _json

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


@pytest.fixture
def run(tmp_path: Path) -> Path:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    return folder


def _serve(folder: Path) -> Iterator[tuple[live.LiveServer, str]]:
    server = live.make_server(folder, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def served(run: Path) -> Iterator[tuple[live.LiveServer, str]]:
    yield from _serve(run)


def test_the_version_changes_when_a_file_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "player.js"
    script.write_text("one", encoding="utf-8")
    monkeypatch.setattr(assets, "FILES", (script,))
    first = assets.version()
    assert assets.version() == first
    script.write_text("another", encoding="utf-8")
    assert assets.version() != first


def test_the_static_site_asks_for_versioned_assets_that_exist(run: Path, tmp_path: Path) -> None:
    track = [[0.0, 0.0, 0.0]] * 5
    document = {"step": 4000, "time_step": 0.1, "bot": [track], "target_track": [track], "route_points": [track]}
    (run / "replays" / "step-00004000.json").write_text(json.dumps({**document, "hits": [[0] * 5]}), encoding="utf-8")
    written = site.write_site(run, tmp_path / "site")
    page = (tmp_path / "site" / "player.html").read_text(encoding="utf-8")
    for name in ("site.css", "site.js", "player.js"):
        assert f'"{name}?v={assets.version()}"' in page
        assert tmp_path / "site" / name in written
    assert 'data-has-3d="no"' in page


def test_the_live_pages_and_progress_carry_the_version(
    served: tuple[live.LiveServer, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, url = served
    version = assets.version()
    assert _json(url + "/api/progress")["asset_version"] == version
    assert f'"live.js?v={version}"' in _get(url + "/index.html")[1].decode()
    assert _get(url + f"/live.js?v={version}")[0] == 200
    before = server.cache.revision
    monkeypatch.setattr(assets, "version", lambda: "changed")
    server.cache.refresh()
    assert server.cache.revision != before
    assert _json(url + "/api/progress")["asset_version"] == "changed"
    assert '"live.js?v=changed"' in _get(url + "/index.html")[1].decode()


def test_the_list_of_levels_is_polled_and_not_reloaded(tmp_path: Path) -> None:
    parent = tmp_path / "runs"
    core_folder(parent / "l0")
    for server, url in _serve(parent):
        assert server.levels
        page = _get(url + "/index.html")[1].decode()
        assert 'http-equiv="refresh"' not in page
        assert "data-levels" in page
        assert f'"live.js?v={assets.version()}"' in page
        first = _json(url + "/api/levels")
        assert first["levels"] == ["l0"]
        assert f'data-revision="{first["revision"]}"' in page
        _exam(parent, True)
        assert _json(url + "/api/levels")["revision"] != first["revision"]
