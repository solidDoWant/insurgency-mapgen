"""The layout of the replay player in a real browser: the timeline, the side panel, the card and the menus."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report.headless_browser import Browser, Page, find_browser, launch
from tests.report.test_map3d_in_browser import _player_page

pytestmark = pytest.mark.browser

HEIGHT_OF = "document.querySelector('{}').getBoundingClientRect().height"
FRAME = "Number(document.getElementById('scrub').value)"


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as running:
        yield running


def _seek(page: Page, frame: int) -> None:
    page.evaluate(
        f"(() => {{ const s = document.getElementById('scrub'); s.value = '{frame}';"
        "s.dispatchEvent(new Event('input')); })()"
    )


def _key(page: Page, selector: str, key: str) -> None:
    page.evaluate(
        f"(() => {{ const e = document.querySelector('{selector}'); e.focus();"
        f"e.dispatchEvent(new KeyboardEvent('keydown', {{key: '{key}', bubbles: true, cancelable: true}})); }})()"
    )


def test_each_mark_lies_at_its_frame_at_every_width(browser: Browser, tmp_path: Path) -> None:
    url = _player_page(tmp_path).as_uri()
    # The middle of the thumb: half its width short of the ends of the slider.
    offsets = (
        "(() => { const s = document.getElementById('scrub').getBoundingClientRect(), thumb = 14;"
        "return Array.from(document.querySelectorAll('#event-marks .ev'), e => { const r = e.getBoundingClientRect();"
        "const at = Number(e.dataset.frame) / Number(document.getElementById('scrub').max);"
        "return Math.abs(r.x + r.width / 2 - (s.x + thumb / 2 + at * (s.width - thumb))); }); })()"
    )
    for width, height in ((1440, 900), (1920, 1080), (700, 900)):
        with browser.open(url, width, height) as page:
            page.settle(1500)
            found = page.evaluate(offsets)
            assert len(found) == 3
            assert max(found) < 0.6, width
            page.click("#drawer-toggle")  # nothing moves when the room beside the views changes
            assert max(page.evaluate(offsets)) < 0.6, width
            page.click("#event-marks .capture")
            line = "document.getElementById('playhead').getBoundingClientRect()"
            mark = "document.querySelector('#event-marks .capture').getBoundingClientRect()"
            assert abs(page.evaluate(f"{line}.x + 1 - {mark}.x - {mark}.width / 2")) < 0.6


def test_the_timeline_works_from_the_keyboard(browser: Browser, tmp_path: Path) -> None:
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(1500)
        for key, frame in (("ArrowRight", 10), ("ArrowRight", 20), ("ArrowLeft", 10), ("End", 29), ("Home", 0)):
            _key(page, "#scrub", key)
            assert page.evaluate(FRAME) == frame
        _key(page, "#scrub", "n")
        assert page.evaluate("document.getElementById('scrub').getAttribute('aria-valuetext')") == "frame 10, 1.0 s"
        # After a click on a mark the timeline has the focus, so Space plays.
        page.click("#event-marks .capture")
        assert page.evaluate("document.activeElement.id") == "scrub"
        _key(page, "#scrub", " ")
        assert page.text("#play") == "Pause"


def test_the_side_panel_has_three_tabs_and_gives_its_room_to_the_views(browser: Browser, tmp_path: Path) -> None:
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(1500)
        shown = "Array.from(document.querySelectorAll('.tab-panel'), p => p.hidden ? '' : p.id).join('')"
        assert page.evaluate(shown) == "match-panel"
        page.click("#tab-events")
        assert page.evaluate(shown) == "event-log"
        _key(page, "#tab-events", "ArrowRight")
        assert page.evaluate(shown) == "inspector"
        assert page.evaluate("document.activeElement.id") == "tab-inspector"
        assert page.evaluate(FRAME) == 0  # the arrow moved the tab, not the timeline
        width = "document.getElementById('canvas-a').width"
        page.click("#mode-2d")
        page.settle(200)
        before = page.evaluate(width)
        page.click("#drawer-toggle")
        page.settle(200)
        assert page.count("#side") == 0
        assert page.evaluate(width) > before + 200  # the map is drawn again in the wider box
        page.click("#roster-a button:nth-child(1)")
        page.click("#card-inspect")  # opens the panel at the inspector
        assert page.count("#side") == 1
        assert page.evaluate(shown) == "inspector"


def test_the_card_keeps_its_height_and_its_buttons_show_what_is_on(browser: Browser, tmp_path: Path) -> None:
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(4000)
        stage = page.evaluate(HEIGHT_OF.format("#stage"))
        page.click("#roster-d button:nth-child(2)")
        heights = []
        for frame in (0, 9, 10, 29):  # this player dies at frame 10
            _seek(page, frame)
            heights.append(page.evaluate(HEIGHT_OF.format("#bot-card")))
        assert page.text("#card-stance") == "dead"
        page.click("#roster-a button:nth-child(1)")
        heights.append(page.evaluate(HEIGHT_OF.format("#bot-card")))
        assert heights[0] > 0
        assert len(set(heights)) == 1
        assert page.evaluate(HEIGHT_OF.format("#stage")) == stage
        assert page.count("#card-model") == 1
        pressed = "document.querySelector('{}').getAttribute('aria-pressed')"
        assert page.evaluate(pressed.format("[data-card=follow]")) == "true"
        page.click("[data-card=eye]")
        assert page.evaluate(pressed.format("[data-card=eye]")) == "true"
        page.click("[data-card=eye]")
        assert page.evaluate(pressed.format("[data-cam=free]")) == "true"
        page.click("#card-path")
        assert page.evaluate("document.getElementById('path-set').value") == "none"
        assert page.evaluate(pressed.format("#card-path")) == "false"
        page.click("#card-close")
        assert page.count("#bot-card") == 0


def test_one_menu_of_the_dock_is_open_at_a_time_and_escape_closes_it(browser: Browser, tmp_path: Path) -> None:
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(1500)
        opened = "Array.from(document.querySelectorAll('details.pop[open]'), d => d.id).join()"
        stage = page.evaluate(HEIGHT_OF.format("#stage"))
        assert page.evaluate(opened) == ""
        page.click("#legend summary")
        page.settle(100)
        assert page.evaluate(opened) == "legend"
        assert page.evaluate("document.querySelector('#legend .pop-body').getBoundingClientRect().top") > 0
        assert page.evaluate(HEIGHT_OF.format("#stage")) == stage  # it lies over the views
        page.click("#layer-tools summary")
        page.settle(100)
        assert page.evaluate(opened) == "layer-tools"
        _key(page, "#layer-tools summary", "Escape")
        assert page.evaluate(opened) == ""
