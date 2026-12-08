"""The 3D viewer in a headless browser, on a made-up map. Skips when no browser is installed."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import live, map3d, site
from mapgen.report.headless_browser import Browser, find_browser, launch
from tests.report.map3d_fixture import write_export

pytestmark = pytest.mark.browser

RUN = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.fixture(scope="module")
def viewer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("map3d")
    write_export(root / "export")
    map3d.write_viewer(root / "export", root / "viewer")
    return root / "viewer" / map3d.PAGE


def test_the_geometry_and_areas_draw(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        assert page.evaluate("map3d.state().meshFaces") == 4
        assert page.evaluate("map3d.state().areaCount") == 4
        assert page.evaluate("map3d.state().edgeCounts.ladder") == 1


def test_clicking_an_area_highlights_the_areas_it_sees(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        page.evaluate(
            "(() => { const p = map3d.screenOf(0); const c = document.querySelector('#view canvas');"
            "c.dispatchEvent(new MouseEvent('click', {clientX: p.x, clientY: p.y, bubbles: true})); })()"
        )
        assert page.evaluate("map3d.state().area") == 0
        assert page.evaluate("map3d.state().visibleCount") == 1
        assert page.evaluate("map3d.seenFlags()") == [False, True, False, False]


def test_the_ray_to_a_clicked_target_says_blocked_by_the_wall(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        page.evaluate("map3d.pickArea(0)")
        page.evaluate("map3d.pickTarget(3)")
        assert page.evaluate("map3d.state().rayResult") == {"blocked": True, "matrix": False}
        page.evaluate("map3d.pickTarget(1)")
        assert page.evaluate("map3d.state().rayResult") == {"blocked": False, "matrix": True}


def _reach_the_viewer(browser: Browser, url: str) -> None:
    with browser.open(url, 1440, 900) as page:
        page.settle()
        page.click("header.top nav a[href='map3d.html']")
        page.settle(1500)
        assert page.evaluate("location.pathname.endsWith('map3d.html')")
        assert page.evaluate("map3d.state().meshFaces") == 4
        assert page.evaluate("map3d.state().areaCount") == 4
        page.click("a[href='index.html']")
        page.settle()
        assert page.evaluate("location.pathname.endsWith('index.html')")


def test_the_viewer_opens_from_the_site(browser: Browser, tmp_path: Path) -> None:
    write_export(tmp_path / "export")
    site.write_site(RUN, tmp_path / "site", maps_dir=tmp_path / "export")
    _reach_the_viewer(browser, (tmp_path / "site" / "index.html").as_uri())


def test_the_viewer_opens_from_the_live_server(browser: Browser, tmp_path: Path) -> None:
    write_export(tmp_path / "export")
    server = live.make_server(RUN, 0, maps_dir=tmp_path / "export")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _reach_the_viewer(browser, f"http://127.0.0.1:{server.server_address[1]}/index.html")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
