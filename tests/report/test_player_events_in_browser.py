"""The event log of the replay player and the addresses that open a moment of a replay, in a real browser."""

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from mapgen.report import copy as texts
from mapgen.report.headless_browser import Browser, Page, find_browser, launch
from tests.report.test_map3d_in_browser import _player_page

pytestmark = pytest.mark.browser
WORDS = texts.PLAYER_JS

ROWS = "Array.from(document.querySelectorAll('#log-rows button'), b => b.textContent)"
FRAME = "Number(document.getElementById('scrub').value)"
PICKED = "Array.from(document.querySelectorAll('#roster [aria-pressed=true] .id'), n => n.textContent)"
ADDRESS = "Object.fromEntries(new URLSearchParams(location.search))"
NOTE = "document.getElementById('load-note').hidden ? '' : document.getElementById('load-note').textContent"


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as running:
        yield running


def _event(kind: str, tick: int, bot: int, **more: int) -> dict[str, object]:
    return {"type": kind, "tick": tick, "bot": bot, **more}


# The page has the players 0 to 7 (A0 to A7, the model) and 8 to 15 (D0 to D7). It already holds a kill of D1 by A0 at
# tick 10 and a capture at tick 20.
CASES: dict[str, tuple[Sequence[dict[str, object]], list[str]]] = {
    "the damage of the killer is part of the kill, that of another player is not": (
        [_event("hit", 5, 8), _event("hit", 5, 1), _event("kill", 5, 8, victim=1), _event("death", 5, 1, killer=8)],
        ["A1 did damage", "D0 killed A1"],
    ),
    "one kill event stands for two deaths": (
        [_event("kill", 5, 2), _event("death", 5, 8, killer=2), _event("death", 5, 10, killer=2)],
        ["A2 killed D0", "A2 killed D2"],
    ),
    "two kills of one player in one frame": (
        [
            _event("kill", 5, 2, victim=8),
            _event("kill", 5, 2, victim=10),
            _event("death", 5, 8, killer=2),
            _event("death", 5, 10, killer=2),
        ],
        ["A2 killed D0", "A2 killed D2"],
    ),
    "two players kill each other": (
        [
            _event("kill", 5, 2, victim=8),
            _event("kill", 5, 8, victim=2),
            _event("death", 5, 2, killer=8),
            _event("death", 5, 8, killer=2),
        ],
        ["A2 killed D0", "D0 killed A2"],
    ),
    "several kills that the replay does not match": (
        [_event("kill", 5, 2), _event("kill", 5, 7), _event("death", 5, 9), _event("death", 5, 15)],
        ["A2 killed a player", "A7 killed a player", "D1 died, killer unknown", "D7 died, killer unknown"],
    ),
    "a matched and an unmatched kill of one player in one frame": (
        [
            _event("kill", 5, 2, victim=8),
            _event("kill", 5, 2),
            _event("death", 5, 8, killer=2),
            _event("death", 5, 10),
            _event("death", 5, 3),
        ],
        ["A2 killed D0", "A2 killed a player", "D2 died, killer unknown", "A3 died, killer unknown"],
    ),
    "only one of the two events names the other player": (
        [_event("kill", 5, 2, victim=8), _event("death", 5, 8), _event("death", 6, 3, killer=9)],
        ["A2 killed D0", "D1 killed A3"],
    ),
    "a death without a killer": ([_event("death", 5, 7)], ["A7 died, killer unknown"]),
    "a team kill": (
        [_event("kill", 5, 2, victim=3), _event("death", 5, 3, killer=2)],
        ["A2 killed A3TK"],
    ),
    "a suicide is no team kill": (
        [_event("kill", 5, 2, victim=2), _event("death", 5, 2, killer=2)],
        ["A2 killed itself"],
    ),
    "damage without a kill, twice in one frame": (
        [_event("hit", 5, 2), _event("hit", 5, 2)],
        ["A2 did damage \u00d72"],
    ),
    "a kill and its death in two ticks are not joined": (
        [_event("kill", 5, 2, victim=8), _event("death", 6, 8)],
        ["A2 killed D0", "D0 died, killer unknown"],
    ),
    "a player that is not in the list": ([_event("kill", 5, 2, victim=99)], ["A2 killed a player"]),
}


@pytest.mark.parametrize("name", CASES)
def test_a_kill_and_its_death_are_one_row_and_one_mark(browser: Browser, tmp_path: Path, name: str) -> None:
    events, expected = CASES[name]
    with browser.open(_player_page(tmp_path, more_events=events).as_uri(), 1440, 900) as page:
        page.settle(1500)
        rows = [r.split(" s", 1)[1] for r in page.evaluate(ROWS)]
        assert rows == [*expected, "A0 killed D1", "Objective A captured"]
        # A mark for each row but the damage.
        assert page.count("#event-marks .ev") == len([r for r in rows if "damage" not in r])
        titles = page.evaluate("Array.from(document.querySelectorAll('#event-marks .ev'), m => m.title).join('\\n')")
        for row in rows:
            assert "damage" in row or row.removesuffix("TK") in titles
        assert ("(team kill)" in titles) == (name == "a team kill")


def test_the_filters_of_the_log(browser: Browser, tmp_path: Path) -> None:
    more = [
        _event("reload", 4, 1), _event("hit", 6, 9), _event("kill", 12, 10, victim=11),
        _event("death", 12, 11, killer=10),
        _event("death", 14, 3), _event("switch", 15, 12),
    ]  # fmt: skip
    kill, damage, mate = "1.0 sA0 killed D1", "0.6 sD1 did damage", "1.2 sD2 killed D3TK"
    died, capture = "1.4 sA3 died, killer unknown", "2.0 sObjective A captured"
    reload, switch = "0.4 sA1 started a reload", "1.5 sD4 switched to m4a1"
    with browser.open(_player_page(tmp_path, more_events=more).as_uri(), 1440, 900) as page:
        page.settle(1500)
        page.click("#tab-events")
        assert page.evaluate(ROWS) == [reload, damage, kill, mate, died, switch, capture]
        for name, expected in (
            ("combat", [damage, kill, mate, died]),
            ("objectives", [capture]),
            ("model", [reload, kill, died, capture]),
            ("tk", [mate]),
            ("selected", []),
        ):
            page.click(f"[data-filter={name}]")
            assert page.evaluate(ROWS) == expected, name
            pressed = "Array.from(document.querySelectorAll('#log-filter [aria-pressed=true]'), b => b.dataset.filter)"
            assert page.evaluate(pressed) == [name]
        assert page.text("#log-note") == "Pick a player to see its events."
        page.evaluate("playerKey(']')")  # the list follows the pick
        assert page.evaluate(ROWS) == [kill]
        page.evaluate("playerKey(']')")
        assert page.evaluate(ROWS) == [reload]
        page.click("[data-filter=combat]")
        page.click("[data-log=shot]")
        page.click("[data-log=hit]")
        assert page.evaluate(ROWS) == ["0.3 sA0 fired", kill, mate, died]


def test_the_team_kill_filter_says_what_the_replay_leaves_open(browser: Browser, tmp_path: Path) -> None:
    for number, (more, expected) in enumerate((
        ([], WORDS["log_no_team_kill"]),
        ([_event("death", 14, 3)], WORDS["log_open_death"]),
    )):  # fmt: skip
        folder = tmp_path / str(number)
        folder.mkdir()
        with browser.open(_player_page(folder, more_events=more).as_uri(), 1440, 900) as page:
            page.settle(1500)
            page.click("#tab-events")
            page.click("[data-filter=tk]")
            assert page.text("#log-note") == expected


def _open(browser: Browser, page: Path, query: str) -> Iterator[Page]:
    with browser.open(page.as_uri() + query, 1440, 900) as opened:
        opened.settle(2000)
        yield opened


@pytest.mark.parametrize(
    ("query", "expected", "note"),
    [
        ("", (0, []), ""),
        ("?a=1", (0, []), ""),
        ("?a=1&episode=0", (0, []), ""),
        ("?a=1&episode=0&tick=12&bot=9", (12, ["D1"]), ""),
        ("?tick=12", (12, []), ""),
        ("?a=1&episode=0&tick=0&bot=0", (0, ["A0"]), ""),
        ("?a=1&episode=0&tick=99999&bot=2", (29, ["A2"]), ""),
        ("?a=1&episode=0&tick=-4&bot=2", (0, ["A2"]), ""),
        ("?a=1&episode=0&tick=x&bot=2", (0, ["A2"]), ""),
        ("?a=1&episode=0&tick=12&bot=16", (12, []), WORDS["link_no_player"]),
        ("?a=1&episode=0&tick=12&bot=<img src=q onerror=window.bad=1>", (12, []), WORDS["link_no_player"]),
        (
            "?a=7&episode=0&tick=12&bot=2",
            (0, []),
            WORDS["link_no_step"].format(step=1, episode=0),
        ),
        ("?a=1&episode=5&tick=12&bot=2", (0, []), WORDS["link_no_episode"].format(step=1, episode=0)),
        ("?a=1&b=7&episode=0&tick=12&bot=2", (12, ["A2"]), WORDS["link_no_second"]),
        ("?a=1&episode=0&tick=12&bot=2&map=no_such_map", (12, ["A2"]), ""),
    ],
)
def test_an_address_opens_a_moment_and_a_wrong_one_opens_the_page(
    browser: Browser, tmp_path: Path, query: str, expected: tuple[int, list[str]], note: str
) -> None:
    for page in _open(browser, _player_page(tmp_path), query.replace(" ", "%20")):
        assert (page.evaluate(FRAME), page.evaluate(PICKED)) == expected
        shown = page.evaluate(NOTE)
        assert shown.startswith(note) if note else shown == ""
        assert page.evaluate("window.bad === undefined && !document.querySelector('#player img')") is True
        assert page.evaluate("document.querySelectorAll('#roster button').length") == 16
        if note:
            page.click("#load-note button")
            assert page.evaluate(NOTE) == ""


def test_the_address_follows_the_page_but_not_while_it_plays(browser: Browser, tmp_path: Path) -> None:
    for page in _open(browser, _player_page(tmp_path), "?a=1&map=no_such_map"):
        page.evaluate("window.writes = 0; const old = history.replaceState.bind(history);"
                      "history.replaceState = (...a) => { window.writes += 1; old(...a); }; 0")  # fmt: skip
        page.evaluate("for (let i = 0; i < 12; i++) { playerKey('.'); } playerKey(']'); 0")
        page.settle(600)
        want = {"a": "1", "episode": "0", "tick": "12", "bot": "0", "map": "no_such_map"}
        assert page.evaluate(ADDRESS) == want
        assert page.evaluate("window.writes") == 1  # one for all the steps
        page.click("#play")
        page.settle(700)
        assert page.evaluate("window.writes") == 1
        page.click("#play")
        page.settle(600)
        assert page.evaluate("window.writes") == 2
        assert page.evaluate(ADDRESS)["tick"] == str(page.evaluate(FRAME))
        page.click("#card-close")
        page.evaluate("playerKey('Home')")
        page.settle(600)
        assert page.evaluate(ADDRESS) == {"a": "1", "episode": "0", "map": "no_such_map"}


def test_the_shots_of_a_burst_are_one_row(browser: Browser, tmp_path: Path) -> None:
    ticks = [2, 3, 4, 6, 12, 13]
    shots = [_event("shot", t, 1) for t in ticks] + [_event("shot", 3, 2)]
    with browser.open(_player_page(tmp_path, more_events=shots).as_uri(), 1440, 900) as page:
        page.settle(1500)
        page.click("#tab-events")
        page.click("[data-log=shot]")
        counts = page.evaluate(ROWS + ".map(t => t.split('\\u00d7')[1] || '1')")
        assert [n for n in counts if n != "1"] == ["4", "2"]  # the other rows are single shots
