"""The sweep pages in a headless browser: the overview, the sortable table and the comparison.

They skip when no browser is installed (CI has none). Set `MAPGEN_BROWSER` to a Chromium binary, for example
`MAPGEN_BROWSER="$(scripts/dashboard-browser.sh)" uv run pytest -m browser`.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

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
