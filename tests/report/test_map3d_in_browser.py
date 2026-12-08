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


@pytest.fixture(scope="module")
def viewer_with_regions(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("map3d-regions")
    write_export(root / "export")
    requests = [map3d.RegionRequest(0, "synthetic_map", 10), map3d.RegionRequest(1, "synthetic_map", 11)]
    map3d.write_viewer(root / "export", root / "viewer", requests)
    return root / "viewer" / map3d.PAGE


def test_the_regions_of_an_episode_are_outlined_with_their_anchors(browser: Browser, viewer_with_regions: Path) -> None:
    with browser.open(viewer_with_regions.as_uri(), 1280, 800) as page:
        page.settle()
        assert page.evaluate("map3d.state().regions") == [
            {"level": 0, "anchor": 10, "areaCount": 4, "anchorIndex": 0},
            {"level": 1, "anchor": 11, "areaCount": 4, "anchorIndex": 1},
        ]
        # four sides for each of the four areas, once for each region
        assert page.evaluate("map3d.regionSegments()") == [16, 16]
        assert page.evaluate("map3d.regionVisible()") is True
        page.click("#show-regions")
        assert page.evaluate("map3d.regionVisible()") is False


def test_a_map_without_regions_draws_no_outline(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        assert page.evaluate("map3d.state().regions") == []
        assert page.evaluate("map3d.regionSegments()") == []


def test_the_outline_follows_the_sides_of_each_area(browser: Browser, viewer_with_regions: Path) -> None:
    with browser.open(viewer_with_regions.as_uri(), 1280, 800) as page:
        page.settle()
        outline = page.evaluate("map3d.regionOutline(0)")
        # the first area (centre x = 0, half side 45): its first side runs from corner (-45, -45) to (45, -45)
        assert outline[:6] == [-45, -45, 2, 45, -45, 2]
        # its second side runs on to corner (45, 45), so the sides join into a loop
        assert outline[6:12] == [45, -45, 2, 45, 45, 2]
