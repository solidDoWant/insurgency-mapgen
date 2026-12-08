"""Tests that run a built dashboard page in a headless browser.

They skip when no browser is installed (CI has none). Set `MAPGEN_BROWSER` to a Chromium binary, for example
`MAPGEN_BROWSER="$(scripts/dashboard-browser.sh)" uv run pytest -m browser`.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import site
from mapgen.report.headless_browser import Browser, find_browser, launch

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
