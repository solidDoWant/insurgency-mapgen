"""The replay player stops on the frame an episode ended at, unless asked to play past it."""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import site
from mapgen.report.headless_browser import Browser, Page, find_browser, launch
from tests.report.test_player import FIXTURE, TICKS, _set_end, _write_steps

pytestmark = pytest.mark.browser

END = 16


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.fixture
def player_page(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    _write_steps(run, (4000,))
    _set_end(run, 4000, {"tick": END, "kind": "goal"})
    out = tmp_path / "site"
    site.write_site(run, out)
    return out / "player.html"


def _play_fast(page: Page, past_end: bool) -> None:
    page.evaluate(f"document.getElementById('past-end').checked = {json.dumps(past_end)}")
    page.evaluate("document.getElementById('speed').value = '4'")
    page.click("#play")
    page.settle(3000)


def test_playback_stops_on_the_end_frame_and_marks_it(browser: Browser, player_page: Path) -> None:
    with browser.open(player_page.as_uri() + "?a=4000&episode=0", 1440, 900) as page:
        _play_fast(page, False)
        assert page.evaluate("document.getElementById('scrub').value") == str(END)
        assert page.text("#play") == "Play"
        assert f"goal reached, episode over at frame {END}" in page.text("#end-note")
        assert "goal reached, episode over" in page.text("#frame-text")
        assert page.evaluate("document.getElementById('end-strip').hidden") is False


def test_playing_past_the_end_reaches_the_last_frame(browser: Browser, player_page: Path) -> None:
    with browser.open(player_page.as_uri() + "?a=4000&episode=0", 1440, 900) as page:
        _play_fast(page, True)
        assert page.evaluate("document.getElementById('scrub').value") == str(TICKS - 1)


def test_a_replay_of_two_bots_opens_at_the_tick_of_its_address_and_has_no_log(
    browser: Browser, player_page: Path
) -> None:
    for query, frame, picked in (("&tick=5&bot=1", "5", "1"), ("&tick=9999&bot=2", str(TICKS - 1), "")):
        with browser.open(player_page.as_uri() + "?a=4000&episode=0" + query, 1440, 900) as page:
            page.settle(1500)
            assert page.evaluate("document.getElementById('scrub').value") == frame
            assert page.evaluate("document.getElementById('pick-bot').value") == picked
            page.click("#tab-events")
            assert page.count("#log-filter") == 0
            assert page.text("#log-note").startswith("This replay has no list of events.")
