"""The replay player in a headless browser. Skips when no browser is installed (CI has none); see
`tests/report/test_sweep_in_browser.py` for how to point at one."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import site
from mapgen.report.headless_browser import Browser, Page, find_browser, launch

pytestmark = pytest.mark.browser

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"
TICKS = 50


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.fixture(scope="module")
def player_page(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("player")
    run = root / "run"
    shutil.copytree(FIXTURE, run)
    document = {
        "step": 4000,
        "time_step": 0.1,
        "bot": [[[t * 10.0, t * 5.0, 0.0] for t in range(TICKS)]],
        "target_track": [[[400.0, 200.0, 0.0] for _ in range(TICKS)]],
        "route_points": [[[400.0, 200.0, 0.0] for _ in range(TICKS)]],
        "hits": [[0] * TICKS],
    }
    (run / "replays" / "step-00004000.json").write_text(json.dumps(document), encoding="utf-8")
    site.write_site(run, root / "site")
    return root / "site" / "player.html"


def test_play_advances_the_frame_without_touching_the_slider(browser: Browser, player_page: Path) -> None:
    with browser.open(player_page.as_uri(), 1440, 900) as page:
        assert page.evaluate("document.getElementById('scrub').value") == "0"
        page.click("#play")
        page.settle(1500)
        assert int(page.evaluate("document.getElementById('scrub').value")) > 0


SIGHT_TICKS = 6
BOT_X = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]  # the synthetic map has a wall at x = 150


@pytest.fixture(scope="module")
def player_with_3d(tmp_path_factory: pytest.TempPathFactory) -> str:
    from mapgen.report import map3d  # noqa: PLC0415
    from tests.report.map3d_fixture import write_export  # noqa: PLC0415

    root = tmp_path_factory.mktemp("player3d")
    run = root / "run"
    shutil.copytree(FIXTURE, run)
    document = {
        "step": 4000,
        "time_step": 0.1,
        "bot": [[[x, 0.0, 0.0] for x in BOT_X]],
        "target_track": [[[390.0, 0.0, 0.0] for _ in BOT_X]],
        "route_points": [[[390.0, 0.0, 0.0] for _ in BOT_X]],
        "hits": [[0, 0, 0, 0, 0, 1]],
    }
    (run / "replays" / "step-00004000.json").write_text(json.dumps(document), encoding="utf-8")
    site.write_site(run, root / "site")
    write_export(root / "export")
    map3d.write_viewer(root / "export", root / "viewer")
    viewer = (root / "viewer" / map3d.PAGE).as_uri()
    return f"{(root / 'site' / 'player.html').as_uri()}?viewer={viewer}"


def _scrub_to(page: Page, frame: int) -> None:
    page.evaluate(
        f"(() => {{ const s = document.getElementById('scrub'); s.value = '{frame}';"
        "s.dispatchEvent(new Event('input', {bubbles: true})); })()"
    )
    page.settle(400)


def test_the_3d_view_follows_the_scrubbed_frame_and_colours_the_sight_line(
    browser: Browser, player_with_3d: str
) -> None:
    with browser.open(player_with_3d, 1440, 900) as page:
        page.settle()
        page.click("#toggle-3d")
        page.settle(1500)
        for frame in range(SIGHT_TICKS):
            _scrub_to(page, frame)
            state = page.evaluate("window.view3dState")
            assert state["frame"] == frame
            assert state["eyes"][0][0] == BOT_X[frame]
            assert state["eyes"][0][2] == 64.0  # standing: eye 64 units above the floor
            assert state["sight"] == ("blocked" if BOT_X[frame] < 150 else "visible")
            assert state["hit"] == (frame == SIGHT_TICKS - 1)
        _scrub_to(page, 1)  # scrubbing back returns to the earlier picture
        assert page.evaluate("window.view3dState")["sight"] == "blocked"
        assert page.evaluate("window.view3dState")["eyes"][0][0] == BOT_X[1]


def test_the_3d_view_marks_the_bot_picked_in_the_inspector(browser: Browser, player_with_3d: str) -> None:
    with browser.open(player_with_3d, 1440, 900) as page:
        page.settle()
        page.click("#toggle-3d")
        page.settle(1500)
        assert page.evaluate("window.view3dState")["selected"] is None
        page.evaluate(
            "(() => { const s = document.getElementById('pick-bot'); s.value = '1';"
            "s.dispatchEvent(new Event('change', {bubbles: true})); })()"
        )
        page.settle(400)
        assert page.evaluate("window.view3dState")["selected"] == 1
