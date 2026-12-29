"""What a replay with every player shows in 2D and 3D: name tags, paths, the objective, the spread and the eye view."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mapgen.report import map3d, player
from mapgen.report.headless_browser import Browser, Page, find_browser, launch
from tests.report.map3d_fixture import write_export
from tests.report.test_lazy_replays_in_browser import COUNT, PAINTS
from tests.report.test_map3d_in_browser import _core_episode, _player_page

pytestmark = pytest.mark.browser
SPREAD = {"name": "weapon_made_up", "clip": 30, "spread": 2}
INNER = "document.getElementById('view3d').contentWindow"
ATTACKERS = [f"A{k}" for k in range(8)]
DEFENDERS = [f"D{k}" for k in range(8)]


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no browser")
    with launch(binary) as found:
        yield found


def _says(page: Page, expression: str) -> Any:
    page.settle()
    return page.evaluate(f"view3dState && view3dState.{expression}")


def _key(page: Page, key: str) -> None:
    page.evaluate(f"document.body.dispatchEvent(new KeyboardEvent('keydown', {{key: '{key}', bubbles: true}}))")


def _choose_paths(page: Page, value: str) -> None:
    page.evaluate(
        "(() => { const s = document.getElementById('path-set'); s.value = '" + value + "';"
        "s.dispatchEvent(new Event('change')); })()"
    )


def _show(page: Page, episode: dict[str, object], frame: int, selected: int | None) -> dict[str, Any]:
    page.evaluate(f"window.postMessage({json.dumps(episode)}, '*')")
    page.evaluate(f"window.postMessage({{kind: 'frame', frame: {frame}, selected: {json.dumps(selected)}}}, '*')")
    page.settle()
    return page.evaluate("map3d.replayState()")


def _overlaps(boxes: list[dict[str, float]]) -> int:
    return sum(
        a["x"] < b["x"] + b["w"] - 0.01
        and b["x"] < a["x"] + a["w"] - 0.01
        and a["y"] < b["y"] + b["h"] - 0.01
        and b["y"] < a["y"] + a["h"] - 0.01
        for i, a in enumerate(boxes)
        for b in boxes[:i]
    )


@pytest.fixture(scope="module")
def viewer(tmp_path_factory: pytest.TempPathFactory) -> str:
    folder = tmp_path_factory.mktemp("clarity")
    write_export(folder / "export")
    map3d.write_viewer(folder / "export", folder / "viewer")
    return (folder / "viewer" / "map3d.html").as_uri()


def test_the_tags_name_the_stance_the_lean_and_the_reload(browser: Browser, viewer: str) -> None:
    episode: Any = _core_episode({"reload_kind": [1, 1]})
    episode["players"]["list"][0] |= {"lean": [-1, 1], "stance": [0, 1]}
    with browser.open(viewer, 1280, 800) as page:
        page.settle()
        assert _show(page, episode, 0, 0)["tags"] == ["A0 S L", "D0 P", "A1 S"]
        assert _show(page, episode, 1, 1)["tags"] == ["A0 C R", "D0 P RLD", "A1"]  # the last one is dead


@pytest.mark.parametrize(
    ("stage", "progress", "text"),
    [(0, 0, "A \u00b7 0%"), (0, 0.42, "A \u00b7 42%"), (0, 1, "A \u00b7 100%"), (1, 0, "A \u2713")],
)
def test_the_objective_tag_gives_the_share_taken(
    browser: Browser, viewer: str, stage: int, progress: float, text: str
) -> None:
    episode: Any = _core_episode({})
    episode["players"] |= {"stage": [stage] * 2, "progress": [progress] * 2}
    with browser.open(viewer, 1280, 800) as page:
        page.settle()
        assert _show(page, episode, 1, None)["objectives"] == [text]


def test_a_capture_and_a_new_replay_leave_no_geometry_behind(browser: Browser, viewer: str) -> None:
    episode: Any = _core_episode({})
    with browser.open(viewer, 1280, 800) as page:
        page.settle()
        counts = []
        for progress in ([0.1, 0.2], [0.1, 0.9], [0.3, 0.6]):
            episode["players"]["progress"] = progress
            _show(page, episode, 0, None)
            show_frame = "window.postMessage({kind: 'frame', frame: 1, selected: null}, '*')"
            page.evaluate(show_frame)
            page.settle()
            counts.append(page.evaluate("map3d.geometries()"))
        assert len(set(counts)) == 1


def test_names_of_players_close_together_do_not_cover_each_other(browser: Browser, tmp_path: Path) -> None:
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(4000)
        page.click("#roster-a button:nth-child(4)")
        page.settle()
        flat = page.evaluate("document.getElementById('canvas-a')._tags")
        assert len(flat) == 16
        assert _overlaps(flat) == 0
        assert flat[0]["text"] == "A3 S"  # the picked one has the first choice of place and says more
        solid = page.evaluate(f"{INNER}.map3d.tagBoxes()")
        assert len(solid) > 8
        assert _overlaps(solid) == 0


def test_the_paths_choice_draws_the_same_players_in_both_views(browser: Browser, tmp_path: Path) -> None:
    drawn = "[...new Set(document.getElementById('canvas-a')._pathPoints.map(p => p.name.split(' ')[0]))].sort()"
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(4000)
        page.click("#roster-d button:nth-child(3)")
        for choice, names in (
            ("none", []),
            ("selected", ["D2"]),
            ("model", ATTACKERS),
            ("attackers", ATTACKERS),
            ("defenders", DEFENDERS),
            ("all", ATTACKERS + DEFENDERS),
        ):
            _choose_paths(page, choice)
            assert page.evaluate(drawn) == names, choice
            assert _says(page, "paths") == names, choice
        colours = "[...document.querySelectorAll('#roster .id')].map(n => n.style.getPropertyValue('--path'))"
        assert len(set(page.evaluate(colours))) == 16
        # The paths are drawn once, and the button of the card brings the last choice back.
        builds = page.evaluate("document.getElementById('canvas-a')._pathBuilds")
        meshes = page.evaluate(f"{INNER}.map3d.geometries()")
        _key(page, ".")
        page.settle()
        assert page.evaluate("document.getElementById('canvas-a')._pathBuilds") == builds
        assert page.evaluate(f"{INNER}.map3d.geometries()") == meshes
        page.click("#card-path")
        assert _says(page, "paths") == []
        page.click("#card-path")
        assert len(_says(page, "paths")) == 16


def test_the_cone_button_and_the_switch_of_the_viewer_agree(browser: Browser, tmp_path: Path) -> None:
    pressed = "document.getElementById('card-cone').getAttribute('aria-pressed')"
    switch = f"{INNER}.document.getElementById('show-cone')"
    with browser.open(_player_page(tmp_path, SPREAD).as_uri(), 1440, 900) as page:
        page.settle(4000)
        page.click("#roster-a button:nth-child(1)")
        assert page.evaluate(pressed) == "false"
        page.click("#card-cone")
        assert _says(page, "cone")["spread"] == 2
        assert page.evaluate(f"[{switch}.checked, document.getElementById('canvas-a')._spread]") == [True, 2]
        page.evaluate(f"{switch}.click()")
        page.settle()
        assert page.evaluate(pressed) == "false"
        assert page.evaluate("document.getElementById('canvas-a')._spread") is None


def test_the_eye_view_has_an_overlay_clear_of_the_card(browser: Browser, tmp_path: Path) -> None:
    node = f"{INNER}.document.getElementById('ID')"
    with browser.open(_player_page(tmp_path, SPREAD).as_uri(), 1440, 900) as page:
        page.settle(4000)
        page.click("#mode-3d")
        page.click("#roster-a button:nth-child(1)")
        page.click("#card-cone")
        page.settle()
        assert page.evaluate(node.replace("ID", "eye-hud") + ".hidden") is True
        page.click("[data-card=eye]")
        page.settle()
        assert page.evaluate(node.replace("ID", "eye-hud") + ".hidden") is False
        assert page.evaluate(node.replace("ID", "eye-who") + ".textContent") == "A0"  # this replay has no health
        assert page.evaluate(node.replace("ID", "eye-state") + ".textContent") == "Standing"
        assert "spread 2\u00b0" in page.evaluate(node.replace("ID", "eye-gun") + ".textContent")
        assert page.evaluate(node.replace("ID", "eye-circle") + ".offsetWidth") > 10
        left = page.evaluate(
            "document.getElementById('view3d').getBoundingClientRect().left + "
            + node.replace("ID", "eye-panel")
            + ".getBoundingClientRect().left"
        )
        assert left > page.evaluate("document.getElementById('bot-card').getBoundingClientRect().right")


def test_the_new_keys_and_the_camera_behind_the_aim(browser: Browser, tmp_path: Path) -> None:
    pressed = "document.getElementById('cam-behind').getAttribute('aria-pressed')"
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(4000)
        _key(page, "m")
        assert _says(page, "selected") == 0
        _key(page, "m")
        assert _says(page, "selected") == 1
        page.click("#roster-a button:nth-child(8)")
        _key(page, "m")
        assert _says(page, "selected") == 0  # past the last player of the model comes the first
        page.click("#cam-behind")
        assert _says(page, "behind") is True
        assert _says(page, "look") == [-20, -20, player.EYE_HEIGHTS["stand"]]  # the eye of A0
        page.evaluate(
            f"(() => {{ const w = {INNER}, c = w.document.querySelector('#view canvas');"
            f"c.setPointerCapture = () => {{}};"
            f"const at = (type, x) => c.dispatchEvent(new w.PointerEvent(type, {{clientX: x, clientY: 300,"
            "bubbles: true})); at('pointerdown', 300); at('pointermove', 350); at('pointerup', 350); })()"
        )
        page.settle()
        assert page.evaluate(pressed) == "false"  # the hand turns the camera again
        _key(page, "o")
        assert _says(page, "camera") == "free"
        assert _says(page, "look") == [60, 0, 40]
        assert page.evaluate("document.getElementById('cam-behind').disabled") is True
        before = page.evaluate(f"{INNER}.map3d.cameraPosition()")
        _key(page, "r")
        page.settle()
        assert page.evaluate(f"{INNER}.map3d.cameraPosition()") != before


def test_an_old_replay_works_and_a_paused_view_paints_nothing(browser: Browser, tmp_path: Path) -> None:
    """The made-up players have no lean, health or ammunition, and their weapon no spread."""
    with browser.open(_player_page(tmp_path).as_uri(), 1440, 900) as page:
        page.settle(4000)
        page.click("#roster-a button:nth-child(1)")
        assert page.evaluate("document.getElementById('card-cone').disabled") is True
        _choose_paths(page, "all")
        page.click("[data-card=eye]")
        assert _says(page, "tags[0]") == "A0 S"
        page.evaluate(COUNT)
        page.evaluate(f"{INNER}.eval({json.dumps(COUNT)})")
        page.settle(500)
        idle = page.evaluate(PAINTS)
        page.settle(2000)
        assert page.evaluate(PAINTS) == idle
        _key(page, ".")
        page.settle(500)
        after = page.evaluate(PAINTS)
        assert after[0] > idle[0]
        assert after[1] > idle[1]
