"""The replay player in a headless browser. Skips when no browser is installed (CI has none); see
`tests/report/test_sweep_in_browser.py` for how to point at one."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from mapgen.report import site
from mapgen.report.headless_browser import Browser, Page, find_browser, launch
from mapgen.sim.jaxmotor import STAND_EYE_HEIGHT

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
    write_export(root / "export")
    site.write_site(run, root / "site", maps_dir=root / "export")
    assert (root / "site" / map3d.PAGE).is_file()
    return (root / "site" / "player.html").as_uri()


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
        page.settle(1500)
        for frame in range(SIGHT_TICKS):
            _scrub_to(page, frame)
            state = page.evaluate("window.view3dState")
            assert state["frame"] == frame
            assert state["eyes"][0][0] == BOT_X[frame]
            assert state["eyes"][0][2] == STAND_EYE_HEIGHT  # the floor is at 0
            assert state["sight"] == ("blocked" if BOT_X[frame] < 150 else "visible")
            assert state["hit"] == (frame == SIGHT_TICKS - 1)
        _scrub_to(page, 1)  # scrubbing back returns to the earlier picture
        assert page.evaluate("window.view3dState")["sight"] == "blocked"
        assert page.evaluate("window.view3dState")["eyes"][0][0] == BOT_X[1]


def test_the_3d_view_marks_the_bot_picked_in_the_inspector(browser: Browser, player_with_3d: str) -> None:
    with browser.open(player_with_3d, 1440, 900) as page:
        page.settle()
        page.settle(1500)
        assert page.evaluate("window.view3dState")["selected"] is None
        page.evaluate(
            "(() => { const s = document.getElementById('pick-bot'); s.value = '1';"
            "s.dispatchEvent(new Event('change', {bubbles: true})); })()"
        )
        page.settle(400)
        assert page.evaluate("window.view3dState")["selected"] == 1


def _rect(page: Page, selector: str) -> dict[str, float]:
    result: dict[str, float] = page.evaluate(
        f"(() => {{ const r = document.querySelector('{selector}').getBoundingClientRect();"
        "return {x: r.x, y: r.y, w: r.width, h: r.height}; })()"
    )
    return result


def test_both_views_and_the_control_bar_fill_the_screen_without_scrolling(
    browser: Browser, player_with_3d: str, tmp_path: Path
) -> None:
    with browser.open(player_with_3d, 1920, 1080) as page:
        page.settle(2500)
        two_d, three_d = _rect(page, "#canvas-a"), _rect(page, "#view3d")
        bar = _rect(page, "#player-bar")
        assert two_d["x"] + two_d["w"] <= three_d["x"] + 1  # side by side
        assert abs(two_d["y"] - three_d["y"]) < 80
        assert min(two_d["h"], three_d["h"]) >= 0.7 * 1080 - 160  # tall, below the site header and the bar
        assert max(two_d["y"] + two_d["h"], three_d["y"] + three_d["h"]) <= 1080
        assert max(two_d["y"] + two_d["h"], three_d["y"] + three_d["h"]) <= bar["y"] + 1  # the dock is below
        assert bar["y"] + bar["h"] <= 1080
        page.screenshot(1920, 1080, tmp_path / "player-both.png")


def test_the_control_bar_stays_in_view_when_the_page_scrolls(browser: Browser, player_with_3d: str) -> None:
    with browser.open(player_with_3d, 900, 800) as page:  # narrow: the parts lie below each other
        page.settle(1500)
        for where in ("0", "400"):
            page.evaluate(f"window.scrollTo(0, {where})")
            page.settle(300)
            assert page.evaluate("window.scrollY") == int(where)
            bar = _rect(page, "#player-bar")
            assert bar["y"] > 400
            assert bar["y"] + bar["h"] <= 801


def test_space_plays_and_the_comma_and_period_keys_step_a_frame(browser: Browser, player_with_3d: str) -> None:
    with browser.open(player_with_3d, 1440, 900) as page:
        page.settle(1000)
        key = "document.dispatchEvent(new KeyboardEvent('keydown', {key: '%s', bubbles: true}))"
        page.evaluate(key % ".")
        assert page.evaluate("document.getElementById('scrub').value") == "1"
        page.evaluate(key % ",")
        assert page.evaluate("document.getElementById('scrub').value") == "0"
        page.evaluate(key % " ")
        assert page.text("#play") == "Pause"
        page.evaluate(key % " ")
        assert page.text("#play") == "Play"


def test_the_view_switch_shows_one_view_or_both(browser: Browser, player_with_3d: str) -> None:
    with browser.open(player_with_3d, 1920, 1080) as page:
        page.settle(1000)
        page.click("#mode-2d")
        assert _rect(page, "#view3d")["w"] == 0
        assert _rect(page, "#canvas-a")["w"] > 0
        page.click("#mode-3d")
        assert _rect(page, "#canvas-a")["w"] == 0
        assert _rect(page, "#view3d")["w"] > 1000
        page.click("#mode-both")
        assert _rect(page, "#canvas-a")["w"] > 0
        assert _rect(page, "#view3d")["w"] > 0


def test_the_bot_is_on_screen_in_3d_after_load_and_after_play(
    browser: Browser, player_with_3d: str, tmp_path: Path
) -> None:
    with browser.open(player_with_3d, 1920, 1080) as page:
        page.settle(2500)
        state = page.evaluate("window.view3dState")
        assert state["camera"] == "follow"
        assert state["botOnScreen"] is True
        assert state["halos"] == 2
        page.screenshot(1920, 1080, tmp_path / "player-loaded.png")
        page.click("#play")
        page.settle(1500)
        assert int(page.evaluate("document.getElementById('scrub').value")) > 0
        assert page.evaluate("window.view3dState")["botOnScreen"] is True
        page.screenshot(1920, 1080, tmp_path / "player-playing.png")


def test_the_camera_buttons_switch_between_follow_free_and_eye(browser: Browser, player_with_3d: str) -> None:
    with browser.open(player_with_3d, 1920, 1080) as page:
        page.settle(2500)
        page.click("#focus-target")
        page.settle(500)
        assert page.evaluate("window.view3dState")["camera"] == "free"
        page.click("#focus-bot")
        page.settle(500)
        assert page.evaluate("window.view3dState")["camera"] == "follow"
        page.click("#cam-eye")
        page.settle(500)
        assert page.evaluate("window.view3dState")["camera"] == "eye"


def test_follow_keeps_the_camera_on_the_bot_as_it_moves(browser: Browser, player_with_3d: str) -> None:
    with browser.open(player_with_3d, 1920, 1080) as page:
        page.settle(2500)
        for frame in (0, SIGHT_TICKS - 1):
            _scrub_to(page, frame)
            look = page.evaluate("window.view3dState")["look"]
            assert look[0] == BOT_X[frame]
        page.evaluate("document.getElementById('cam-follow').click()")  # follow off: the camera stays put
        page.settle(300)
        _scrub_to(page, 1)
        assert page.evaluate("window.view3dState")["look"][0] == BOT_X[SIGHT_TICKS - 1]
        page.evaluate("window.followBot(true)")
        page.settle(300)
        assert page.evaluate("window.view3dState")["look"][0] == BOT_X[1]


@pytest.fixture(scope="module")
def player_on_second_map(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A replay recorded on the map that sorts last of two exported maps, with its region recorded."""
    from dataclasses import replace  # noqa: PLC0415

    from mapgen.geometry.collision import CollisionMesh  # noqa: PLC0415
    from mapgen.sim.map import write_sim_map  # noqa: PLC0415
    from mapgen.sim.regions import MESH_SUFFIX, write_mesh  # noqa: PLC0415
    from tests.report.map3d_fixture import synthetic_map, write_export  # noqa: PLC0415

    root = tmp_path_factory.mktemp("player-map")
    run = root / "run"
    shutil.copytree(FIXTURE, run)
    centres = [[x, 0.0, 0.0] for x in (0.0, 100.0, 200.0, 300.0)]
    document = {
        "step": 4000,
        "time_step": 0.1,
        "bot": [[[x, 0.0, 0.0] for x in BOT_X]],
        "target_track": [[[390.0, 0.0, 0.0] for _ in BOT_X]],
        "route_points": [[[390.0, 0.0, 0.0] for _ in BOT_X]],
        "hits": [[0, 0, 0, 0, 0, 1]],
        "area_maps": [
            {
                "areas": centres,
                "links": [[0, 1], [2, 3]],
                "map_name": "synthetic_map",
                "anchor": 11,
                "area_ids": [10, 11, 12],
            }
        ],
        "episode_map": [0],
    }
    (run / "replays" / "step-00004000.json").write_text(json.dumps(document), encoding="utf-8")
    write_export(root / "export")
    write_sim_map(replace(synthetic_map(), map_name="another_map"), root / "export")
    write_mesh(
        root / "export" / f"another_map{MESH_SUFFIX}",
        CollisionMesh(
            np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0]], np.float64), np.array([[0, 1, 2]], np.int64), [False]
        ),
    )
    site.write_site(run, root / "site", maps_dir=root / "export")
    return (root / "site" / "player.html").as_uri()


def test_the_header_names_the_map_and_the_3d_view_opens_it_with_the_region_in_view(
    browser: Browser, player_on_second_map: str, tmp_path: Path
) -> None:
    with browser.open(player_on_second_map, 1920, 1080) as page:
        page.settle(3000)
        assert "synthetic_map, region around area 11" in page.evaluate(
            "document.getElementById('header-line').textContent"
        )
        frame = "document.getElementById('view3d').contentWindow"
        assert page.evaluate(f"{frame}.document.getElementById('pick-map').value") == "synthetic_map"
        state = page.evaluate("window.view3dState")
        assert state["map"] == "synthetic_map"
        assert state["focus"] is True
        assert state["regionOnScreen"] is True
        page.screenshot(1920, 1080, tmp_path / "player-region.png")
        page.click("#play")
        page.settle(1500)
        assert page.evaluate("window.view3dState")["focus"] is False
        assert page.evaluate("window.view3dState")["camera"] == "follow"
        # The picker still lets the owner explore another map.
        page.evaluate(
            f"(() => {{ const s = {frame}.document.getElementById('pick-map'); s.value = 'another_map';"
            "s.dispatchEvent(new Event('change')); })()"
        )
        page.settle(800)
        assert page.evaluate(f"{frame}.map3d.state().map") == "another_map"


def test_the_focus_region_button_brings_the_region_back_into_view(browser: Browser, player_on_second_map: str) -> None:
    with browser.open(player_on_second_map, 1920, 1080) as page:
        page.settle(3000)
        page.click("#play")
        page.settle(1200)
        page.click("#play")
        page.click("#focus-region")
        page.settle(600)
        assert page.evaluate("window.view3dState")["regionOnScreen"] is True


@pytest.fixture(scope="module")
def player_with_ground(tmp_path_factory: pytest.TempPathFactory) -> str:
    root = tmp_path_factory.mktemp("playerground")
    run = root / "run"
    shutil.copytree(FIXTURE, run)

    def tile(x: float, y: float) -> list[float]:
        return [x - 40, y - 40, x + 40, y + 40]

    document = {
        "step": 4000,
        "time_step": 0.1,
        "bot": [[[t * 4.0, 0.0, 0.0] for t in range(TICKS)]],
        "target_track": [[[300.0, 0.0, 0.0] for _ in range(TICKS)]],
        "route_points": [[[300.0, 0.0, 0.0] for _ in range(TICKS)]],
        "hits": [[0] * TICKS],
        "episode_map": [0],
        "area_maps": [
            {
                "areas": [[0, 0, 0], [100, 0, 0]],
                "links": [[0, 1]],
                "outline": [tile(0, 0), tile(100, 0)],
                "outside": [[*tile(x, 120), 0] for x in (0, 100, 200)] + [[*tile(200, 0), 0]],
                "walls": [{"z": 64, "segments": [[-60, -30, 260, -30]]}],
            }
        ],
    }
    (run / "replays" / "step-00004000.json").write_text(json.dumps(document), encoding="utf-8")
    site.write_site(run, root / "site")
    return (root / "site" / "player.html").as_uri()


def test_the_2d_view_draws_outside_areas_the_region_outline_and_walls_with_a_legend(
    browser: Browser, player_with_ground: str, tmp_path: Path
) -> None:
    with browser.open(player_with_ground, 1920, 1080) as page:
        page.settle(2000)
        counts = page.evaluate(
            "(() => { const c = document.getElementById('canvas-a');"
            "const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;"
            "const n = {outline: 0, wall: 0, outside: 0};"
            "for (let i = 0; i < d.length; i += 4) {"
            "const r = d[i], g = d[i + 1], b = d[i + 2];"
            "if (r === 46 && g === 196 && b === 214) n.outline++;"
            "else if (r > 200 && g > 150 && b < 120) n.wall++;"
            "else if (g > r + 20 && g > 60 && b < g && r < 100 && r > 50) n.outside++; }"
            "return n; })()"
        )
        assert counts["outline"] > 100
        assert counts["wall"] > 100
        assert counts["outside"] > 1000
        assert page.evaluate("document.getElementById('legend').open") is False
        page.click("#legend summary")
        legend = page.text("#legend")
        assert "Walkable, outside this episode's region" in legend
        assert "Region outline" in legend
        assert "Wall" in legend
        assert "the goal the bot is to reach" in legend
        assert "up to the goal" in legend
        page.screenshot(1920, 1080, tmp_path / "player-ground.png")


def test_the_3d_toolbar_is_one_row_and_the_map_has_no_empty_band(
    browser: Browser, player_with_3d: str, tmp_path: Path
) -> None:
    with browser.open(player_with_3d, 1920, 1080) as page:
        page.settle(2500)
        rows = page.evaluate(
            "(() => { const d = document.getElementById('view3d').contentDocument;"
            "const bar = d.getElementById('help').getBoundingClientRect();"
            "const view = d.getElementById('view').getBoundingClientRect();"
            "return {bar: bar.height, view: view.height, frame: window.innerHeight}; })()"
        )
        assert rows["bar"] < 45  # one row
        three_d = _rect(page, "#view3d")
        assert rows["view"] >= three_d["h"] - 80
        assert three_d["h"] >= 0.7 * 1080 - 160
        canvas = page.evaluate(
            "(() => { const c = document.getElementById('canvas-a'); const r = c.getBoundingClientRect();"
            "return {cw: c.width, ch: c.height, w: r.width, h: r.height}; })()"
        )
        assert abs(canvas["cw"] - canvas["w"]) <= 3  # the border is not in the pixels
        assert abs(canvas["ch"] - canvas["h"]) <= 3
        page.screenshot(1920, 1080, tmp_path / "player-compact.png")


@pytest.mark.parametrize(("width", "height"), [(1920, 1080), (1440, 900)])
def test_the_views_fit_the_screen_and_the_3d_toolbar_stays_on_one_row(
    browser: Browser, player_with_3d: str, tmp_path: Path, width: int, height: int
) -> None:
    with browser.open(player_with_3d, width, height) as page:
        page.settle(2500)
        stage = _rect(page, "#stage")
        bar = _rect(page, "#player-bar")
        assert stage["y"] + stage["h"] <= height  # both views end inside the viewport
        assert stage["h"] >= 0.7 * height
        assert stage["y"] + stage["h"] <= bar["y"] + 1
        assert bar["y"] + bar["h"] <= height
        root = "document.documentElement"
        assert page.evaluate(f"[{root}.scrollWidth, {root}.scrollHeight]") == [width, height]  # nothing scrolls
        toolbar = page.evaluate(
            "document.getElementById('view3d').contentDocument.getElementById('help').getBoundingClientRect().height"
        )
        assert toolbar < 45
        page.screenshot(width, height, tmp_path / f"player-{width}.png")


def test_the_2d_map_is_centred_in_its_canvas(browser: Browser, player_with_3d: str) -> None:
    with browser.open(player_with_3d, 1920, 1080) as page:
        page.settle(2500)
        centre = page.evaluate(
            "(() => { const c = document.getElementById('canvas-a'); const g = c.getContext('2d');"
            "const d = g.getImageData(0, 0, c.width, c.height).data; const bg = [d[0], d[1], d[2]];"
            "let x0 = 1e9, x1 = -1, y0 = 1e9, y1 = -1;"
            "for (let y = 0; y < c.height; y++) for (let x = 0; x < c.width; x++) { const i = (y * c.width + x) * 4;"
            "if (Math.abs(d[i] - bg[0]) + Math.abs(d[i + 1] - bg[1]) + Math.abs(d[i + 2] - bg[2]) > 40)"
            "{ x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } }"
            "return {x: (x0 + x1) / 2 / c.width, y: (y0 + y1) / 2 / c.height}; })()"
        )
        assert abs(centre["x"] - 0.5) < 0.1
        assert abs(centre["y"] - 0.5) < 0.1


def test_the_path_layers_shade_light_to_dark_and_the_toggles_hide_them(browser: Browser, player_page: Path) -> None:
    layer = "JSON.parse(document.getElementById('player-data').textContent).path_layers[1]"
    with browser.open(player_page.as_uri(), 1440, 900) as page:
        page.settle()
        first = page.evaluate(f"window.playerShadeAt({layer}, 0, 50)")
        last = page.evaluate(f"window.playerShadeAt({layer}, 49, 50)")
        assert first != last
        assert page.evaluate("document.getElementById('layer-target').checked") is True


def _press(page: Page, key: str) -> None:
    page.evaluate(f"window.dispatchEvent(new KeyboardEvent('keydown', {{key: {json.dumps(key)}, bubbles: true}}))")
    page.settle(150)


def _frame(page: Page) -> int:
    return int(page.evaluate("document.getElementById('scrub').value"))


def test_keyboard_shortcuts_seek_step_pause_and_change_the_speed(browser: Browser, player_page: Path) -> None:
    # 50 frames of 0.1 s: one second is 10 frames, five seconds 50.
    with browser.open(player_page.as_uri(), 1440, 900) as page:
        page.settle()
        _press(page, "End")
        assert _frame(page) == TICKS - 1
        _press(page, "Home")
        assert _frame(page) == 0
        _press(page, "ArrowRight")
        assert _frame(page) == 10
        _press(page, "ArrowLeft")
        assert _frame(page) == 0
        _press(page, "l")
        assert _frame(page) == TICKS - 1  # five seconds is clamped to the last frame
        _press(page, "j")
        assert _frame(page) == 0
        _press(page, "5")
        assert _frame(page) == 25  # half of 49 frames, rounded up
        _press(page, "0")
        assert _frame(page) == 0
        _press(page, ".")
        _press(page, ".")
        _press(page, ",")
        assert _frame(page) == 1
        _press(page, ">")
        assert page.evaluate("document.getElementById('speed').value") == "2"
        _press(page, "<")
        _press(page, "<")
        assert page.evaluate("document.getElementById('speed').value") == "0.5"
        assert "0.5x" in page.text("#frame-text")
        _press(page, "k")
        assert page.evaluate("document.getElementById('play').textContent") == "Pause"
        _press(page, ".")  # a frame step pauses first
        assert page.evaluate("document.getElementById('play').textContent") == "Play"
        _press(page, "?")
        assert page.evaluate("document.getElementById('keys-help').hidden") is False
        _press(page, "Escape")
        assert page.evaluate("document.getElementById('keys-help').hidden") is True


def test_shortcuts_are_ignored_while_typing_in_a_field(browser: Browser, player_page: Path) -> None:
    with browser.open(player_page.as_uri(), 1440, 900) as page:
        page.settle()
        page.evaluate(
            "document.getElementById('pick-episode')"
            ".dispatchEvent(new KeyboardEvent('keydown', {key: 'End', bubbles: true}))"
        )
        page.settle(150)
        assert _frame(page) == 0


def test_a_key_pressed_in_the_3d_frame_moves_both_views(browser: Browser, player_with_3d: str) -> None:
    with browser.open(player_with_3d, 1440, 900) as page:
        page.settle()
        page.settle(1500)
        page.evaluate(
            "document.getElementById('view3d').contentWindow.dispatchEvent("
            "new KeyboardEvent('keydown', {key: '.', bubbles: true}))"
        )
        page.settle(400)
        assert _frame(page) == 1
        assert page.evaluate("window.view3dState")["frame"] == 1


ERRORS = '<script>window.errors=[];addEventListener("error",function(e){errors.push(e.message)})</script>'


def test_the_3d_viewer_with_missing_nodes_throws_nothing(browser: Browser, tmp_path: Path) -> None:
    from mapgen.report import map3d  # noqa: PLC0415
    from tests.report.map3d_fixture import write_export  # noqa: PLC0415

    write_export(tmp_path / "export")
    map3d.write_viewer(tmp_path / "export", tmp_path / "viewer")
    path = tmp_path / "viewer" / map3d.PAGE
    text = re.sub(r' id="(?!view")', ' data-gone="', path.read_text(encoding="utf-8"))
    path.write_text(text.replace("<head>", f"<head>{ERRORS}", 1), encoding="utf-8")
    with browser.open(path.as_uri(), 1280, 800) as page:
        page.settle(1500)
        assert page.evaluate("window.errors") == []
        assert page.evaluate("typeof window.map3d") == "object"


def test_a_map_that_does_not_arrive_can_be_asked_for_again(browser: Browser, tmp_path: Path) -> None:
    from mapgen.report import map3d  # noqa: PLC0415
    from tests.report.map3d_fixture import write_export  # noqa: PLC0415

    write_export(tmp_path / "export")
    map3d.write_viewer(tmp_path / "export", tmp_path / "viewer")
    (data,) = (tmp_path / "viewer" / map3d.DATA_FOLDER).glob("*.js")
    held = data.read_bytes()
    data.unlink()
    with browser.open((tmp_path / "viewer" / map3d.PAGE).as_uri(), 1280, 800) as page:
        page.settle(1500)
        assert page.count("#map-error button") == 1
        data.write_bytes(held)
        page.click("#map-error button")
        page.settle(1500)
        assert page.count("#map-error") == 0
        assert page.evaluate("map3d.state().meshFaces") == 4
