"""The sweep pages in a headless browser: the overview, the sortable table and the comparison.

They skip when no browser is installed (CI has none). Set `MAPGEN_BROWSER` to a Chromium binary, for example
`MAPGEN_BROWSER="$(scripts/dashboard-browser.sh)" uv run pytest -m browser`.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from mapgen.report import sweep_site
from mapgen.report.headless_browser import Browser, find_browser, launch
from tests.report.sweep_fixture import make_sweep

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sweep")
    make_sweep(root / "src")
    sweep_sites = root / "site"
    sweep_site.write(root / "src", sweep_sites)
    return sweep_sites


def test_the_overview_draws_its_chart_and_fits_the_window(browser: Browser, built: Path) -> None:
    with browser.open((built / "index.html").as_uri(), 1440, 900) as page:
        assert page.count(".stat") == 5
        assert page.count("figure.chart svg circle.dot") == 5
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth") is True


def test_clicking_a_column_sorts_the_trials_table_both_ways(browser: Browser, built: Path) -> None:
    rows = "[...document.querySelectorAll('#trial-table tbody tr')].map(r => r.cells[1].textContent)"
    with browser.open((built / "trials.html").as_uri(), 1440, 900) as page:
        assert page.evaluate(rows) == [str(n) for n in range(8)]
        page.click("button.sort[data-col='3']")  # Score, ascending
        page.settle()
        ascending = page.evaluate(rows)
        page.click("button.sort[data-col='3']")
        page.settle()
        descending = page.evaluate(rows)
    assert descending[0] == "6"  # the best score
    assert ascending[:2] == ["0", "1"]
    assert ascending[-2:] == ["4", "7"]  # the failed and the running trial have no score and sort last
    assert descending[-2:] == ["4", "7"]


def test_ticked_trials_open_in_the_comparison_and_the_others_are_hidden(browser: Browser, built: Path) -> None:
    visible = (
        "[...document.querySelectorAll('#compare-table thead th[data-trial]')]"
        ".filter(e => e.getClientRects().length).map(e => e.textContent)"
    )
    with browser.open((built / "trials.html").as_uri(), 1440, 900) as page:
        page.evaluate(
            "document.querySelector(\"input[data-trial='1']\").click();"
            "document.querySelector(\"input[data-trial='3']\").click();"
            "document.querySelector(\"input[data-trial='6']\").click()"
        )
        page.settle()
        assert page.evaluate("document.getElementById('compare-link').getAttribute('href')") == "compare.html?t=1,3,6"
    with browser.open((built / "compare.html").as_uri() + "?t=1,3,6", 1440, 900) as page:
        assert page.evaluate(visible) == ["trial 1", "trial 3", "trial 6"]
        assert (
            page.evaluate(
                "[...document.querySelectorAll('polyline.trial-line')].filter(e => e.getClientRects().length).length"
            )
            == 3
        )
        page.evaluate("document.querySelector(\"#picks input[data-trial='3']\").click()")
        page.settle()
        assert page.evaluate(visible) == ["trial 1", "trial 6"]


NEGATIVE_SCORES = [-0.09, -0.33, -0.75, -1.17, -1.59, -0.5, -2.0, -0.2]

CLIPPED_TICKS = """
[...document.querySelectorAll('figure.chart svg.sweep-svg')].flatMap(svg => {
  const view = svg.viewBox.baseVal;
  return [...svg.querySelectorAll('text')].filter(t => {
    const b = t.getBBox();
    return b.x < -0.5 || b.x + b.width > view.width + 0.5;
  }).map(t => t.textContent);
})
"""


@pytest.fixture(scope="module")
def negative(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A sweep whose scores are all below zero, with 17 settings on every trial."""
    root = tmp_path_factory.mktemp("negative")
    make_sweep(root / "src", scores=NEGATIVE_SCORES)
    status = json.loads((root / "src" / "status.json").read_text())
    for t in status["trials"]:
        for i in range(14):
            t["settings"][f"setting_with_a_long_name_{i}"] = -1.4961234 * (i + 1) + t["number"]
    (root / "src" / "status.json").write_text(json.dumps(status))
    sweep_site.write(root / "src", root / "site")
    return root / "site"


@pytest.mark.parametrize("width", [1920, 1440])
@pytest.mark.parametrize("name", ["index.html", "charts.html", "compare.html"])
def test_every_chart_tick_label_is_fully_inside_its_chart_and_keeps_its_sign(
    browser: Browser, negative: Path, name: str, width: int
) -> None:
    with browser.open((negative / name).as_uri() + "?t=1,3", width, 900) as page:
        assert page.evaluate(CLIPPED_TICKS) == []
        ticks = page.evaluate(
            "[...document.querySelectorAll('figure.chart svg.sweep-svg text[text-anchor=end]')].map(t => t.textContent)"
        )
    assert ticks
    assert [t for t in ticks if t.startswith(".")] == []
    if name != "compare.html":  # the compare chart draws an exam metric, not the score
        assert sum(t.startswith("-") for t in ticks) >= 3


def test_a_chart_fills_the_width_of_its_card(browser: Browser, negative: Path) -> None:
    with browser.open((negative / "index.html").as_uri(), 1920, 900) as page:
        assert (
            page.evaluate(
                "(() => { const f = document.querySelector('figure.chart');"
                " return f.querySelector('svg').getBoundingClientRect().width / f.getBoundingClientRect().width })()"
            )
            > 0.85
        )


def test_the_trials_table_keeps_each_cell_on_one_line_and_pins_its_first_columns(
    browser: Browser, negative: Path
) -> None:
    wrapped = (
        "[...document.querySelectorAll('#trial-table th, #trial-table td')].filter(c => {"
        " const r = document.createRange(); r.selectNodeContents(c);"
        " return new Set([...r.getClientRects()].map(x => Math.round(x.top))).size > 1 }).map(c => c.textContent)"
    )
    pinned = (
        "(() => { const box = document.querySelector('.trial-scroll'); box.scrollLeft = box.scrollWidth;"
        " const cell = document.querySelector('#trial-table tbody tr td:nth-child(4)').getBoundingClientRect();"
        " return [box.scrollWidth > box.clientWidth, cell.left >= box.getBoundingClientRect().left,"
        " cell.right <= box.getBoundingClientRect().right] })()"
    )
    with browser.open((negative / "trials.html").as_uri(), 1920, 900) as page:
        assert page.evaluate(wrapped) == []
        assert page.evaluate(pinned) == [True, True, True]
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth") is True


class _Recorder(SimpleHTTPRequestHandler):
    seen: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        self.seen.append(self.path.split("?")[0])
        super().do_GET()

    def log_message(self, format: str, *args: object) -> None:
        pass


def test_a_static_site_does_not_ask_for_a_revision(browser: Browser, built: Path) -> None:
    seen: list[str] = []
    handler = type("Handler", (_Recorder,), {"seen": seen})
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(handler, directory=str(built)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with browser.open(f"http://127.0.0.1:{server.server_address[1]}/index.html", 1440, 900) as page:
            page.settle(4000)
            assert page.count(".stat") == 5
    finally:
        server.shutdown()
        server.server_close()
    assert "/index.html" in seen
    assert "/api/revision" not in seen
