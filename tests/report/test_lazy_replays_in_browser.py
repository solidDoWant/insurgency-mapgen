"""The live player loads one checkpoint at a time, and neither view draws while nothing changes."""

import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import live
from mapgen.report.headless_browser import Page
from tests.report.map3d_fixture import write_export
from tests.report.test_lazy_replays import run, write_step  # noqa: F401  (`run` is a fixture)
from tests.report.test_player_in_browser import Browser, browser  # noqa: F401  (`browser` is a fixture)

pytestmark = pytest.mark.browser

# Counts every call that paints: of the 2D canvases and of WebGL. Each frame has its own counter.
COUNT = """
window.paints = 0;
[[window.CanvasRenderingContext2D, ["fill", "stroke", "fillRect", "clearRect", "fillText", "drawImage"]],
 [window.WebGLRenderingContext, ["drawArrays", "drawElements", "clear"]],
 [window.WebGL2RenderingContext, ["drawArrays", "drawElements",
   "drawArraysInstanced", "drawElementsInstanced", "clear"]]
].forEach(function (pair) {
  pair[1].forEach(function (name) {
    var original = pair[0].prototype[name];
    pair[0].prototype[name] = function () { window.paints += 1; return original.apply(this, arguments); };
  });
});
"""
PICK = "const s = document.getElementById('pick-bot'); s.value = '1';"
PICK_BOT = f"(() => {{ {PICK} s.dispatchEvent(new Event('change')); }})()"
PAINTS = "[window.paints, document.getElementById('view3d').contentWindow.paints]"


@pytest.fixture
def url(run: Path, tmp_path: Path) -> Iterator[str]:  # noqa: F811
    write_export(tmp_path / "export")
    server = live.make_server(run, 0, maps_dir=tmp_path / "export", cache_dir=tmp_path / "cache")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/player.html"
    server.shutdown()
    server.server_close()
    thread.join()


def _asked(page: Page) -> list[str]:
    return page.evaluate(
        "performance.getEntriesByType('resource').map(e => new URL(e.name).pathname)"
        ".filter(p => p.startsWith('/api/replays/step-'))"
    )


def test_the_player_loads_only_the_chosen_step_and_learns_of_a_new_one(
    browser: Browser,  # noqa: F811
    run: Path,  # noqa: F811
    url: str,
) -> None:
    with browser.open(url, 1440, 900) as page:
        page.settle(2000)
        assert page.evaluate("document.getElementById('pick-a').options.length") == 2
        assert _asked(page) == ["/api/replays/step-4000.json"]
        assert page.evaluate("document.getElementById('load-note').hidden") is True
        write_step(run, 5000)
        page.settle(5000)
        assert page.evaluate("document.getElementById('pick-a').options.length") == 3
        assert _asked(page) == ["/api/replays/step-4000.json"]
        page.evaluate(
            "(() => { const s = document.getElementById('pick-a'); s.value = '4500';"
            "s.dispatchEvent(new Event('change')); })()"
        )
        page.settle(1000)
        assert "Step 4500" in page.evaluate("document.getElementById('title-a').textContent")


def test_a_deep_link_waits_for_its_step_and_survives_a_missing_one(
    browser: Browser,  # noqa: F811
    url: str,
) -> None:
    frame = "[document.getElementById('scrub').value, document.getElementById('pick-bot').value]"
    # A step that is not the first of the list, and a replay of two bots.
    with browser.open(url + "?a=4500&episode=0&tick=3&bot=1", 1440, 900) as page:
        page.settle(3000)
        assert _asked(page) == ["/api/replays/step-4500.json"]
        assert page.evaluate(frame) == ["3", "1"]
        assert page.evaluate("location.search") == "?a=4500&episode=0&tick=3&bot=1"
    with browser.open(url + "?a=77&episode=0&tick=3&bot=1", 1440, 900) as page:
        page.settle(3000)
        assert page.evaluate(frame) == ["0", ""]
        assert "not here. This is step 4000, episode 0." in page.text("#load-note")
        assert page.evaluate("location.search") == "?a=4000&episode=0"


def _paints(page: Page) -> list[int]:
    page.settle(500)
    return page.evaluate(PAINTS)


def test_paused_views_draw_nothing_and_every_change_draws(
    browser: Browser,  # noqa: F811
    run: Path,  # noqa: F811
    url: str,
) -> None:
    viewer = "document.getElementById('view3d').contentWindow"
    with browser.open(url, 1440, 900) as page:
        page.settle(5000)
        page.evaluate(COUNT)
        page.evaluate(f"{viewer}.eval({json.dumps(COUNT)})")
        idle = _paints(page)
        page.settle(1500)
        assert _paints(page) == idle
        layers = page.evaluate("document.getElementById('canvas-a')._layerBuilds || 0")

        def both(action: str) -> None:
            before = _paints(page)
            page.evaluate(action)
            after = _paints(page)
            assert after[0] > before[0], action
            assert after[1] > before[1], action

        def only_3d(action: str) -> None:
            before = _paints(page)
            page.evaluate(action)
            assert _paints(page)[1] > before[1], action

        both("document.getElementById('forward').click()")
        # A new frame copies the cached ground, it does not draw it again.
        assert page.evaluate("document.getElementById('canvas-a')._layerBuilds || 0") == layers
        both("document.getElementById('layer-bot').click()")
        both(PICK_BOT)
        both("window.dispatchEvent(new Event('resize'))")
        only_3d("document.getElementById('view3d').style.width = '300px'")
        only_3d(f"{viewer}.map3d.setView(1.5, 0.5, 900)")
        only_3d(f"{viewer}.document.getElementById('show-mesh').click()")
        only_3d(f"{viewer}.map3d.load({viewer}.map3d.state().map)")
        before = _paints(page)
        write_step(run, 4000, x=100.0)  # the shown replay is written again
        page.settle(5000)
        after = _paints(page)
        assert after[0] > before[0]
        assert after[1] > before[1]
        idle = after
        page.settle(4000)  # a poll with nothing new
        assert _paints(page) == idle
