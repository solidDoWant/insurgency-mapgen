"""The live dashboard in a headless browser: pages other than the index update without a reload."""

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import live
from mapgen.report.headless_browser import Browser, Page, find_browser, launch
from tests.report.test_live import CONFIG, _row, _timing
from tests.report.test_stage_verdicts import NAME, _tie_exam

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[Path, str]]:
    run = tmp_path / "run"
    (run / "replays").mkdir(parents=True)
    (run / "config.yaml").write_text(CONFIG, encoding="utf-8")
    (run / "metrics.jsonl").write_text(_row(10, bc_loss=2.0) + _row(20, entropy=1.5), encoding="utf-8")
    (run / "timing.jsonl").write_text(_timing(10, 1000.0) + _timing(20, 1100.0), encoding="utf-8")
    server = live.make_server(run, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield run, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


def _wait(page: Page, expression: str) -> bool:
    for _ in range(12):
        page.settle(1000)
        if page.evaluate(expression):
            return True
    return False


@pytest.mark.parametrize("name", ["checkpoints.html", f"stage-{NAME}.html"])
def test_a_page_other_than_the_index_shows_a_new_exam_without_a_reload(
    browser: Browser, served: tuple[Path, str], name: str
) -> None:
    run, url = served
    with browser.open(f"{url}/{name}", 1280, 800) as page:
        page.evaluate("window.__same = 1")
        first = page.evaluate("document.querySelector('main').getAttribute('data-revision')")
        assert first
        (run / "exams.json").write_text(json.dumps({"exams": [_tie_exam()]}), encoding="utf-8")
        assert _wait(page, f"document.querySelector('main').getAttribute('data-revision') !== '{first}'")
        assert page.evaluate("window.__same") == 1


def test_a_new_metrics_line_does_not_redraw_or_scroll_a_page(browser: Browser, served: tuple[Path, str]) -> None:
    run, url = served
    with browser.open(f"{url}/checkpoints.html", 1280, 800) as page:
        first = page.evaluate("document.querySelector('main').getAttribute('data-revision')")
        page.evaluate("document.body.style.minHeight = '6000px'; window.scrollTo(0, 400); window.scrollY")
        page.evaluate("document.querySelector('main').dataset.mark = 'kept'")
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(_row(30, entropy=1.4))
        page.settle(7000)
        assert page.evaluate("window.scrollY") == 400
        assert page.evaluate("document.querySelector('main').dataset.mark") == "kept"
        assert page.evaluate("document.querySelector('main').getAttribute('data-revision')") == first


def test_scroll_position_survives_a_redraw(browser: Browser, served: tuple[Path, str]) -> None:
    run, url = served
    with browser.open(f"{url}/checkpoints.html", 1280, 800) as page:
        first = page.evaluate("document.querySelector('main').getAttribute('data-revision')")
        page.evaluate("document.body.style.minHeight = '6000px'; window.scrollTo(0, 400)")
        (run / "exams.json").write_text(json.dumps({"exams": [_tie_exam()]}), encoding="utf-8")
        assert _wait(page, f"document.querySelector('main').getAttribute('data-revision') !== '{first}'")
        assert page.evaluate("window.scrollY") == 400


def test_charts_stay_drawn_when_a_refresh_returns_a_page_without_them(
    browser: Browser, served: tuple[Path, str]
) -> None:
    _run, url = served
    with browser.open(f"{url}/stage-{NAME}.html", 1280, 800) as page:
        drawn = page.evaluate(
            "document.querySelector('main').insertAdjacentHTML('beforeend', '<figure class=\"chart\"></figure>');"
            "document.querySelectorAll('main figure.chart').length"
        )
        assert drawn > 0
        # The next refresh gets a page with a new revision and no charts, as a half-read run folder would give.
        page.evaluate(
            "const real = window.fetch; window.fetch = (u, o) => String(u).includes('/api/') ? real(u, o) : "
            "Promise.resolve(new Response('<main data-revision=\"broken\"><p>empty</p></main>'))"
        )
        assert _wait(page, "document.getElementById('live-failed') !== null")
        assert page.evaluate("document.querySelectorAll('main figure.chart').length") == drawn


def test_a_refresh_draws_the_charts_of_the_new_page(browser: Browser, served: tuple[Path, str]) -> None:
    # The server sends charts as figures with a values table and site.js draws them; a refresh that put the
    # server's HTML in place without drawing them would leave empty figures (and, before, never refreshed).
    run, url = served
    exams = [_tie_exam() | {"step": step} for step in (4500, 5000, 5500)]
    (run / "exams.json").write_text(json.dumps({"exams": exams[:2]}), encoding="utf-8")
    drawn = "Array.from(document.querySelectorAll('main figure.chart[data-kind]')).filter(f => f.querySelector('svg'))"
    with browser.open(f"{url}/stage-{NAME}.html", 1280, 800) as page:
        page.evaluate("window.__same = 1")
        first = page.evaluate("document.querySelector('main').getAttribute('data-revision')")
        assert _wait(page, f"{drawn}.length > 0")
        (run / "exams.json").write_text(json.dumps({"exams": exams}), encoding="utf-8")
        assert _wait(page, f"document.querySelector('main').getAttribute('data-revision') !== '{first}'")
        assert page.evaluate("document.getElementById('live-failed')") is None
        assert _wait(page, f"{drawn}.length === document.querySelectorAll('main figure.chart[data-kind]').length")
        assert page.evaluate("window.__same") == 1


def test_times_show_in_the_browser_time_zone_with_utc_in_the_tooltip(
    browser: Browser, served: tuple[Path, str]
) -> None:
    run, url = served
    # 2023-01-15 12:00 UTC is 21:00 in Tokyo and 07:00 in New York.
    stamp = 1673784000.0
    (run / "heartbeat.json").write_text(
        json.dumps({"schema": 1, "time": stamp, "state": "stopped", "reason": "stopped by hand"}), encoding="utf-8"
    )
    for zone, hour in (("Asia/Tokyo", "9:00 PM"), ("America/New_York", "7:00 AM")):
        with browser.open(f"{url}/", 1280, 800, timezone=zone) as page:
            shown = page.text('[data-field="state"]')
            assert hour in shown
            assert "UTC" not in shown
            title = page.evaluate("document.querySelector('[data-field=state]').title")
            assert "2023-01-15 12:00 UTC" in title


@pytest.mark.parametrize(
    ("phase", "part", "step", "label"),
    [
        ("setup", "hull links", 0, "setting up (after hull links), 0 s"),
        ("training", None, 10, "training"),
        ("stopping", None, 10, "stopping"),
        ("exam", None, 20, "exam at checkpoint 20"),
        ("retention", None, 20, "retention exam"),
    ],
)
@pytest.mark.parametrize("name", ["index.html", f"stage-{NAME}.html"])
def test_a_running_stage_shows_what_it_is_doing(
    browser: Browser, served: tuple[Path, str], *, name: str, phase: str, part: str | None, step: int, label: str
) -> None:
    run, url = served
    now = time.time()
    with browser.open(f"{url}/{name}", 1280, 800) as page:
        (run / "stages.json").write_text(json.dumps({"stages": {NAME: {"state": "training"}}}), encoding="utf-8")
        beat = {"schema": 1, "state": "running", "time": now, "pid": 1, "phase": "ppo", "step": step, "reason": None}
        (run / "heartbeat.json").write_text(json.dumps(beat), encoding="utf-8")
        document = {"schema": 1, "stage": NAME, "phase": phase, "part": part, "step": step, "started_at": now}
        (run / "phase.json").write_text(json.dumps(document), encoding="utf-8")
        shown = "((document.querySelector('.badge.training') || {}).textContent || '')"
        assert _wait(page, f"{shown}.replace(/^(.*, )\\d+ s$/, '$10 s') === '▶ training: {label}'")


def test_a_phase_with_no_running_trainer_shows_no_phase(browser: Browser, served: tuple[Path, str]) -> None:
    run, url = served
    old = time.time() - 600
    with browser.open(f"{url}/stage-{NAME}.html", 1280, 800) as page:
        (run / "stages.json").write_text(json.dumps({"stages": {NAME: {"state": "training"}}}), encoding="utf-8")
        beat = {"schema": 1, "state": "running", "time": old, "pid": 1, "phase": "ppo", "step": 5, "reason": None}
        (run / "heartbeat.json").write_text(json.dumps(beat), encoding="utf-8")
        document = {"schema": 1, "stage": NAME, "phase": "training", "part": None, "step": 5, "started_at": old}
        (run / "phase.json").write_text(json.dumps(document), encoding="utf-8")
        assert _wait(page, "document.querySelector('.badge').textContent.includes('paused')")
        assert "training:" not in page.evaluate("document.querySelector('.badge').textContent")


def test_a_setting_up_stage_shows_the_time_since_it_began(browser: Browser, served: tuple[Path, str]) -> None:
    run, url = served
    now = time.time()
    with browser.open(f"{url}/stage-{NAME}.html", 1280, 800) as page:
        (run / "stages.json").write_text(json.dumps({"stages": {NAME: {"state": "training"}}}), encoding="utf-8")
        beat = {"schema": 1, "state": "running", "time": now, "pid": 1, "phase": "ppo", "step": 0, "reason": None}
        (run / "heartbeat.json").write_text(json.dumps(beat), encoding="utf-8")
        document = {"schema": 1, "stage": NAME, "phase": "setup", "part": None, "step": 0, "started_at": now - 125}
        (run / "phase.json").write_text(json.dumps(document), encoding="utf-8")
        shown = "((document.querySelector('.badge.training') || {}).textContent || '')"
        assert _wait(page, f"/^▶ training: setting up, 2 min \\d\\d s$/.test({shown})")


def test_the_metrics_page_draws_with_the_chart_code_of_the_site(browser: Browser, served: tuple[Path, str]) -> None:
    _, url = served
    drawn = "document.querySelectorAll('#metric-charts figure.chart .plot svg').length"
    with browser.open(f"{url}/metrics.html", 1280, 800) as page:
        assert _wait(page, f"{drawn} === 2")
        assert page.evaluate("document.querySelector('#metric-charts figure .sub').textContent.startsWith('min ')")
        page.evaluate("document.querySelector('#metric-list input').click()")
        assert _wait(page, f"{drawn} === 1")
