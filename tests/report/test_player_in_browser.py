"""The replay player in a headless browser. Skips when no browser is installed (CI has none); see
`tests/report/test_sweep_in_browser.py` for how to point at one."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import site
from mapgen.report.headless_browser import Browser, find_browser, launch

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
