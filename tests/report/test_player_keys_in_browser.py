"""The keys of the replay player and their window, the overflow of its pages, and links to the second checkpoint."""

import json
import re
import string
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import copy as texts
from mapgen.report.headless_browser import Browser, Page, find_browser, launch
from tests.report.test_map3d_in_browser import _player_page

pytestmark = pytest.mark.browser

OPEN = "document.getElementById('keys-help').open"
FOCUS = "document.activeElement.id"
CODES = {"Escape": 27, "Tab": 9, "?": 191}


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as running:
        yield running


def _real_key(page: Page, key: str) -> None:
    """A key press from outside the page, so the browser does its own part too."""
    more = {"text": key} if len(key) == 1 else {}
    for kind in ("keyDown", "keyUp"):
        params = {"type": kind, "key": key, "windowsVirtualKeyCode": CODES[key], **(more if kind == "keyDown" else {})}
        page._browser.call("Input.dispatchKeyEvent", params, page._session)
    page.settle(200)


def _click_at(page: Page, x: int, y: int) -> None:
    for kind in ("mousePressed", "mouseReleased"):
        params = {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1}
        page._browser.call("Input.dispatchMouseEvent", params, page._session)
    page.settle(200)


def test_the_player_handles_the_keys_of_the_list_and_no_others(browser: Browser, tmp_path: Path) -> None:
    listed = texts.shortcut_keys()
    others = {*string.ascii_lowercase, *string.digits, *string.punctuation, " ", "enter", "tab", "escape", "delete"}
    others |= {"arrowup", "arrowdown", "pageup", "pagedown", "backspace", "insert", *(f"f{n}" for n in range(1, 13))}
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(2000)
        # The window of keys takes the other keys while it is open, so it is closed after each one.
        handled = page.evaluate(
            f"{json.dumps(sorted({*others, *listed}))}.filter(k => {{ const did = playerKey(k);"
            " document.getElementById('keys-help').close(); return did; })"
        )
        assert set(handled) == set(listed)
        shown = page.evaluate("Array.from(document.querySelectorAll('#keys-help kbd'), k => k.textContent)")
    assert shown == [s.shown for _title, group in texts.SHORTCUTS for s in group]


def test_what_the_window_shows_names_the_keys_of_the_list() -> None:
    names = {" ": "space", "arrowleft": "left", "arrowright": "right"}
    listed = [s for _title, group in texts.SHORTCUTS for s in group]
    for s in listed:
        shown = [s.shown] if len(s.shown) == 1 else re.split(", ", s.shown)
        if s.action == "tenth":
            shown = [str(n) for n in range(int(s.shown[0]), int(s.shown[-1]) + 1)]
        assert sorted(k.lower() for k in shown) == sorted(names.get(k, k) for k in s.keys)
    assert len(texts.shortcut_keys()) == sum(len(s.keys) for s in listed)  # no key does two things


def test_the_window_of_keys_opens_closes_and_gives_the_focus_back(browser: Browser, tmp_path: Path) -> None:
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(2000)
        page.evaluate("document.getElementById('play').focus()")
        for close in (lambda: _real_key(page, "Escape"), lambda: _real_key(page, "?"), lambda: _click_at(page, 8, 450)):
            _real_key(page, "?")
            assert page.evaluate(OPEN) is True
            assert page.evaluate("document.getElementById('keys-help').contains(document.activeElement)") is True
            for _ in range(3):
                _real_key(page, "Tab")
                assert (
                    page.evaluate(
                        "document.activeElement === document.body ||"
                        " document.getElementById('keys-help').contains(document.activeElement)"
                    )
                    is True
                )
            before = page.evaluate("document.getElementById('scrub').value")
            assert page.evaluate("playerKey('.')") is False  # the page below does not move
            assert page.evaluate("document.getElementById('scrub').value") == before
            close()
            assert page.evaluate(OPEN) is False
            assert page.evaluate(FOCUS) == "play"
        page.click("#keys-button")
        _click_at(page, 720, 450)  # inside
        assert page.evaluate(OPEN) is True
        page.click("#keys-close")
        assert page.evaluate(OPEN) is False


def test_the_window_of_keys_opens_from_the_3d_frame(browser: Browser, tmp_path: Path) -> None:
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(2500)
        page.evaluate("document.getElementById('view3d').focus()")
        assert page.evaluate(FOCUS) == "view3d"
        _real_key(page, "?")
        assert page.evaluate(OPEN) is True
        _real_key(page, "Escape")
        assert page.evaluate(OPEN) is False
        assert page.evaluate(FOCUS) == "view3d"


@pytest.mark.parametrize(("width", "height"), [(1440, 900), (1920, 1080)])
def test_no_part_of_the_player_is_wider_than_its_box(browser: Browser, tmp_path: Path, width: int, height: int) -> None:
    with browser.open(_player_page(tmp_path).as_uri(), width, height) as page:
        page.settle(2000)
        page.click("#keys-button")
        for part in ("html", "#keys-help", "#transport", "#player-top", "#side", "#log-filter"):
            assert page.evaluate(f"(e => e.scrollWidth <= e.clientWidth)(document.querySelector('{part}'))"), part


def _two_checkpoints(page: Path) -> str:
    """The page with a second checkpoint, whose replay is a copy of the first."""

    def twice(found: re.Match[str]) -> str:
        data = json.loads(found[2])
        data["checkpoints"].append({**data["checkpoints"][0], "step": 2})
        return found[1] + texts.embed(data) + found[3]

    text = re.sub(r'(id="player-data">)(.*?)(</script>)', twice, page.read_text(encoding="utf-8"), flags=re.S)
    page.write_text(text, encoding="utf-8")
    return page.as_uri()


@pytest.mark.parametrize(
    ("query", "side"),
    [
        ("?a=1&b=2&episode=0&tick=12&bot=9&side=b", "b"),
        ("?a=1&b=2&episode=0&tick=12&bot=9", "a"),
        ("?a=1&episode=0&tick=12&bot=9&side=b", "a"),  # no second checkpoint
    ],
)
def test_a_link_picks_a_player_of_the_second_checkpoint(
    browser: Browser, tmp_path: Path, query: str, side: str
) -> None:
    with browser.open(_two_checkpoints(_player_page(tmp_path)) + query, 1440, 900) as page:
        page.settle(2500)
        assert page.evaluate("document.getElementById('pick-side').value") == side
        assert page.evaluate("document.getElementById('scrub').value") == "12"
        assert page.text("#card-id") == "D1"
        page.evaluate("playerKey('.')")
        page.settle(700)
        address = page.evaluate("Object.fromEntries(new URLSearchParams(location.search))")
        assert (address["tick"], address["bot"], address.get("side")) == ("13", "9", "b" if side == "b" else None)
