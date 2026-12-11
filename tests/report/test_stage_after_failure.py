"""A stage shows its own state from `stages.json`, also when an earlier stage failed and the run went on."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import live, site
from mapgen.report.headless_browser import Browser, find_browser, launch
from mapgen.sim.curriculum import CURRICULUM, curriculum_json

AIM, SHOOT = "level0-2-aim", "level0-3-move-and-shoot"


def _run(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / "curriculum.json").write_text(json.dumps(curriculum_json(CURRICULUM)), encoding="utf-8")
    status = {
        "current": SHOOT,
        "step": 13750,
        "stages": {
            "level0-1-movement": {"state": "passed", "passed": True},
            AIM: {"state": "failed", "continued": True, "passed": False},
            SHOOT: {"state": "training"},
        },
    }
    (folder / "stages.json").write_text(json.dumps(status), encoding="utf-8")
    return folder


def _plain(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"<svg.*?</svg>", "", html, flags=re.S)))


def test_a_stage_that_trains_after_a_failed_stage_is_shown_as_training(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    pages = live.render_pages(folder, True)
    page = pages[f"stage-{SHOOT}.html"]
    assert 'aria-current="page" title="▶ training"' in page
    assert f"{SHOOT} · " in _plain(page)
    assert "▶ training" in _plain(pages["index.html"])


def test_a_stage_that_started_after_a_failed_stage_says_so(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    pages = live.render_pages(folder, True)
    note = f"started after {site.stage_title(AIM)} failed"
    assert note in _plain(pages[f"stage-{SHOOT}.html"])
    assert note in _plain(pages["index.html"])
    assert "started after" not in _plain(pages[f"stage-{AIM}.html"])


def test_a_stage_after_a_passed_stage_has_no_started_after_note(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    status = json.loads((folder / "stages.json").read_text(encoding="utf-8"))
    status["stages"][AIM] = {"state": "passed", "passed": True}
    (folder / "stages.json").write_text(json.dumps(status), encoding="utf-8")
    assert "started after" not in _plain(live.render_pages(folder, True)["index.html"])


def test_the_live_pages_keep_updating_after_a_rebuild_raises_an_unexpected_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _run(tmp_path / "run")
    real = live.render_pages
    calls = {"n": 0}

    def flaky(path: Path, viewer: bool = False) -> dict[str, str]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyError("unexpected")
        return real(path, viewer)

    monkeypatch.setattr(live, "render_pages", flaky)
    cache = live.PageCache(folder)
    assert cache.error is not None
    cache.refresh()
    assert cache.error is None


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.mark.browser
def test_the_browser_shows_a_training_stage_after_a_failed_stage(browser: Browser, tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    server = live.make_server(folder, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with browser.open(f"http://127.0.0.1:{server.server_address[1]}/stage-{SHOOT}.html", 1280, 800) as page:
            title = page.evaluate("document.querySelector('.strip a[aria-current=page]').title")
            assert title == "▶ training"
            assert "started after" in page.evaluate("document.body.innerText")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
