"""Tests that run a built dashboard page in a headless browser.

They skip when no browser is installed (CI has none). Set `MAPGEN_BROWSER` to a Chromium binary, for example
`MAPGEN_BROWSER="$(scripts/dashboard-browser.sh)" uv run pytest -m browser`.
"""

import functools
import http.server
import json
import re
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import site
from mapgen.report.headless_browser import Browser, find_browser, launch
from mapgen.report.site_charts import Series, line_chart

pytestmark = pytest.mark.browser

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


@pytest.fixture(scope="session")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.fixture(scope="session")
def built_site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("site")
    site.write_site(FIXTURE, out)
    return out


def test_the_theme_button_changes_its_label_when_clicked(browser: Browser, built_site: Path) -> None:
    with browser.open((built_site / "index.html").as_uri(), 1440, 900) as page:
        assert page.text(".theme-toggle") == "Theme: auto"
        page.click(".theme-toggle")
        assert page.text(".theme-toggle") != "Theme: auto"


def test_the_checkpoints_page_draws_its_charts_with_script(browser: Browser, built_site: Path) -> None:
    with browser.open((built_site / "checkpoints.html").as_uri(), 1920, 1080) as page:
        assert page.count("svg") > 0


def test_show_all_brings_back_the_checkpoints_hidden_by_a_comparison(browser: Browser, built_site: Path) -> None:
    with browser.open((built_site / "checkpoints.html").as_uri(), 1920, 1080) as page:
        total = page.count(".ckpt")
        assert total > 2
        page.evaluate(
            "document.querySelectorAll('input.pick')[0].click(); document.querySelectorAll('input.pick')[1].click()"
        )
        page.settle()
        assert page.count(".ckpt") == 2
        page.click("#clear-picks")
        page.settle()
        assert page.count(".ckpt") == total
        assert page.evaluate("document.querySelectorAll('input.pick:checked').length") == 0


@pytest.mark.parametrize("width", [1440, 1920])
def test_stage_cards_on_the_overview_never_overlap_and_keep_their_label_on_one_line(
    browser: Browser, built_site: Path, width: int
) -> None:
    script = """(() => {
      const r = [...document.querySelectorAll('.tcard')].map(e => e.getBoundingClientRect());
      let overlaps = 0;
      for (let i = 0; i < r.length; i++) for (let j = i + 1; j < r.length; j++) {
        const a = r[i], b = r[j];
        if (a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1) overlaps++;
      }
      const lines = [...document.querySelectorAll('.facts dt')].filter(e => e.getClientRects()[0].height > 20).length;
      return [r.length, overlaps, lines, document.documentElement.scrollWidth <= window.innerWidth];
    })()"""
    with browser.open((built_site / "index.html").as_uri(), width, 900) as page:
        cards, overlaps, wrapped_labels, fits = page.evaluate(script)
        assert cards == 5
        assert overlaps == 0
        assert wrapped_labels == 0
        assert fits


def test_the_gap_chart_axis_starts_at_zero_for_positive_data_and_below_it_for_negative_data(
    browser: Browser, built_site: Path, tmp_path: Path
) -> None:
    ticks = (
        "[...document.querySelectorAll('figure[data-floor-zero] svg text')]"
        ".map(t => t.textContent).filter(t => t.endsWith('%') && !t.includes('.'))"
    )
    with browser.open((built_site / "checkpoints.html").as_uri(), 1440, 900) as page:
        assert page.evaluate(ticks)[0] == "0%"
    # a chart with a negative value keeps the axis below zero
    chart = line_chart("gap", [Series("hold", ((1.0, -10.0), (2.0, 5.0)))], [], floor_zero=True)
    shutil.copy(built_site / "site.css", tmp_path / "site.css")
    shutil.copy(built_site / "site.js", tmp_path / "site.js")
    (tmp_path / "chart.html").write_text(
        f'<link rel="stylesheet" href="site.css"><main>{chart}</main><script src="site.js"></script>', encoding="utf-8"
    )
    with browser.open((tmp_path / "chart.html").as_uri(), 1440, 900) as page:
        labels = page.evaluate("[...document.querySelectorAll('figure svg text')].map(t => t.textContent)")
        assert any(label[:1] in "-\u2212" and label[1:2].isdigit() for label in labels), labels


@pytest.fixture(scope="module")
def replay_site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The multi-stage run with an exam trajectory at each checkpoint, so the stage pages link to the player."""
    run = tmp_path_factory.mktemp("run") / "run"
    shutil.copytree(FIXTURE, run)
    ticks = range(20)
    for path in sorted((run / "replays").glob("step-*.episode-0.light.json")):
        step = int(path.name.split(".")[0][5:])
        document = {
            "step": step,
            "time_step": 0.1,
            "bot": [[[t * 10.0, 0.0, 0.0] for t in ticks]],
            "target_track": [[[100.0, 50.0, 0.0] for _ in ticks]],
            "route_points": [[[100.0, 0.0, 0.0] for _ in ticks]],
            "hits": [[0 for _ in ticks]],
        }
        (run / "replays" / f"step-{step:08d}.json").write_text(json.dumps(document), encoding="utf-8")
    out = tmp_path_factory.mktemp("replay-site")
    site.write_site(run, out)
    return out


@pytest.fixture(scope="module")
def served_site(replay_site: Path) -> Iterator[str]:

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

    handler = functools.partial(Quiet, directory=str(replay_site))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    thread.join()


def test_no_page_says_mock_up_and_every_replay_link_lands_on_the_player(
    browser: Browser, replay_site: Path, served_site: str
) -> None:
    for redirect in replay_site.glob("episode-*.html"):  # these send the reader on at once: read them as text
        assert "mock-up" not in redirect.read_text(encoding="utf-8").lower(), redirect.name
    pages = sorted(p.name for p in replay_site.glob("*.html") if not p.name.startswith("episode-"))
    assert len([p for p in pages if p.startswith("stage-")]) > 1
    links: set[tuple[str, str]] = set()
    for name in pages:
        with browser.open(f"{served_site}/{name}", 1440, 900) as page:
            assert "mock-up" not in page.evaluate("document.documentElement.innerText").lower(), name
            found = page.evaluate(
                "[...document.querySelectorAll('a[href], option[value]')]"
                ".map(e => e.getAttribute('href') || e.value).filter(h => /player|episode-/.test(h))"
            )
            links.update((name, href) for href in found)
    assert any(name.startswith("stage-") for name, _ in links)
    with browser.open(f"{served_site}/stage-level1-skill-choice.html", 1440, 900) as page:
        labels = page.evaluate("[...document.querySelectorAll('.replays a.btn')].map(a => a.textContent)")
        assert "download replay data" in labels
        assert not any(label.endswith(".json") for label in labels)
    for name, href in sorted(links):
        with browser.open(f"{served_site}/{href}", 1440, 900) as page:
            page.settle(1500)  # a redirect page may still be sending the reader on
            path, query = page.evaluate("[location.pathname, location.search]")
            assert path == "/player.html", (name, href)
            assert re.search(r"[?&]a=\d+", query), (name, href)
            assert "mock-up" not in page.evaluate("document.documentElement.innerText").lower()
            if "episode=" in href:
                assert re.search(r"episode=\d+", query), (name, href)
