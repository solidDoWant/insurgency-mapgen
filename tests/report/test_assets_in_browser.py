"""The open dashboard in a headless browser: the reload note, recovery, pages without 3D and missing nodes."""

import json
import re
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import assets, live, site
from mapgen.report.headless_browser import Browser, Page, find_browser, launch

pytestmark = pytest.mark.browser

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"
ERRORS = '<script>window.errors=[];addEventListener("error",function(e){errors.push(e.message)})</script>'


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.fixture
def run(tmp_path: Path) -> Path:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    document = {
        "step": 4000,
        "time_step": 0.1,
        "bot": [[[t * 10.0, 0.0, 0.0] for t in range(20)]],
        "target_track": [[[400.0, 0.0, 0.0] for _ in range(20)]],
        "route_points": [[[400.0, 0.0, 0.0] for _ in range(20)]],
        "hits": [[0] * 20],
    }
    (folder / "replays" / "step-00004000.json").write_text(json.dumps(document), encoding="utf-8")
    return folder


@pytest.fixture
def url(run: Path) -> Iterator[str]:
    server = live.make_server(run, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


def _wait(page: Page, expression: str) -> bool:
    for _ in range(12):
        page.settle(1000)
        if page.evaluate(expression):
            return True
    return False


def test_a_changed_asset_version_shows_a_reload_note(
    browser: Browser, url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with browser.open(f"{url}/checkpoints.html", 1280, 800) as page:
        page.settle(4000)
        assert page.evaluate("document.getElementById('live-reload') === null")
        monkeypatch.setattr(assets, "version", lambda: "changed")
        assert _wait(page, "!!document.getElementById('live-reload')")
        page.settle(4000)  # the redraw of the page keeps the note, and there is one
        assert page.count("#live-reload") == 1


@pytest.mark.parametrize("name", ["metrics.html", "checkpoints.html"])
def test_the_failure_note_goes_after_a_poll_works_again(browser: Browser, url: str, name: str) -> None:
    with browser.open(f"{url}/{name}", 1280, 800) as page:
        page.evaluate("window.realFetch = fetch; window.fetch = () => Promise.reject(new Error('down'))")
        assert _wait(page, "!!document.getElementById('live-failed')")
        page.evaluate("window.fetch = window.realFetch")
        assert _wait(page, "!document.getElementById('live-failed')")


def test_a_replay_page_without_maps_offers_2d_only_and_asks_for_no_3d_file(
    browser: Browser, url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing: list[str] = []
    real = live._Handler._missing

    def record(handler: live._Handler) -> None:
        missing.append(handler.path)
        real(handler)

    monkeypatch.setattr(live._Handler, "_missing", record)
    with browser.open(f"{url}/player.html", 1440, 900) as page:
        page.settle(1500)
        assert page.evaluate("document.getElementById('view3d').getAttribute('src')") is None
        assert page.evaluate("document.getElementById('stage').dataset.mode") == "2d"
        assert page.evaluate("document.getElementById('mode-3d').disabled")
        assert page.evaluate("document.getElementById('mode-both').disabled")
    assert missing == []


def test_a_replay_page_with_missing_nodes_throws_nothing(browser: Browser, run: Path, tmp_path: Path) -> None:
    site.write_site(run, tmp_path / "site")
    path = tmp_path / "site" / "player.html"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r' id="(?!player"|player-data")', ' data-gone="', text)
    path.write_text(text.replace("<head>", f"<head>{ERRORS}", 1), encoding="utf-8")
    with browser.open(path.as_uri(), 1440, 900) as page:
        page.evaluate("window.playerKey(' ')")
        page.settle(1500)
        for key in (".", "End", "Home", ">", "c", "n"):
            page.evaluate(f"window.playerKey({json.dumps(key)})")
        page.settle(500)
        assert page.evaluate("window.errors") == []
