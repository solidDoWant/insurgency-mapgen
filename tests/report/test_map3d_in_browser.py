"""The 3D viewer in a headless browser, on a made-up map. Skips when no browser is installed."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import map3d
from mapgen.report.headless_browser import Browser, find_browser, launch
from tests.report.map3d_fixture import write_export

pytestmark = pytest.mark.browser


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


def test_the_props_switch_hides_the_prop_faces(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        assert page.evaluate("map3d.state().propFaces") == 1
        assert page.evaluate("map3d.propsShown()") is True
        page.evaluate(
            "(() => { const b = document.getElementById('show-props'); b.checked = false;"
            "b.dispatchEvent(new Event('change')); })()"
        )
        assert page.evaluate("map3d.propsShown()") is False
        assert page.evaluate("map3d.worldShown()") is True
