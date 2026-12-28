"""The 3D viewer in a headless browser, on a made-up map. Skips when no browser is installed."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mapgen.geometry.collision import CollisionMesh
from mapgen.report import live, map3d, site
from mapgen.report.headless_browser import Browser, Page, find_browser, launch
from mapgen.sim.map import SimEdge, SimMap, visibility_matrix, write_sim_map
from mapgen.sim.regions import MESH_SUFFIX, write_mesh
from tests.report import map3d_fixture
from tests.report.map3d_fixture import synthetic_map, write_export
from tests.sim.support import stamp_export

pytestmark = pytest.mark.browser

RUN = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    binary = find_browser()
    if binary is None:
        pytest.skip("no headless browser: set MAPGEN_BROWSER to a Chromium binary (scripts/dashboard-browser.sh)")
    with launch(binary) as started:
        yield started


@pytest.fixture(scope="module")
def viewer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("map3d")
    write_export(root / "export")
    map3d.write_viewer(root / "export", root / "viewer")
    return root / "viewer" / map3d.PAGE


def test_the_geometry_and_areas_draw(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        assert page.evaluate("map3d.state().meshFaces") == 4
        assert page.evaluate("map3d.state().areaCount") == 4
        assert page.evaluate("map3d.state().edgeCounts.ladder") == 1


def _core_episode(extra: dict[str, object]) -> dict[str, object]:
    """The message of a replay that holds every player: one standing, one prone and reloading, one dead."""
    one = {"team": 2, "model": True, "track": [[0, 0, 0]] * 2, "yaw": [0, 0], "pitch": [0, 0],
           "stance": [0, 0], "alive": [1, 1], "shot": [0, 0]}  # fmt: skip
    players = [one, one | {"team": 3, "model": False, "stance": [2, 2]} | extra, one | {"alive": [1, 0]}]
    return {
        "kind": "episode", "map": map3d_fixture.NAME, "hasTarget": False, "paths": [], "dt": 0.1, "region": None,
        "eyeHeights": {"stand": 64, "crouch": 44, "prone": 16}, "hits": [0, 0], "fire": [0, 0],
        "bots": [{"points": [[0, 0, 0]] * 2, "look": []}] * 2,
        "players": {"attacking_team": 2, "outcome": "time ran out", "objectives": [[100, 0, 0, 50]], "stage": [0, 0],
                    "progress": [0, 0.5], "list": players, "events": []},
    }  # fmt: skip


@pytest.mark.parametrize(
    ("extra", "badge"),
    [
        ({}, ""),  # a replay from before health and ammunition: no badge, not a wrong one
        ({"clip": [0, 0], "clip_size": [30, 30], "reload_kind": [0, 0]}, "EMPTY"),
        ({"clip": [0, 0], "clip_size": [30, 30], "reload_kind": [1, 1]}, "RLD"),
    ],
)
def test_a_replay_with_every_player_names_them_and_shows_their_state(
    browser: Browser, viewer: Path, extra: dict[str, object], badge: str
) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        # A page with no frame is its own parent, so it can send itself what the player page sends.
        page.evaluate(f"window.postMessage({json.dumps(_core_episode(extra))}, '*')")
        page.evaluate("window.postMessage({kind: 'frame', frame: 1, selected: 1}, '*')")
        page.settle()
        state = page.evaluate("map3d.replayState()")
        assert state["ids"] == ["A0", "D0", "A1"]
        assert state["shapes"] == ["stand", "prone", "dead"]
        assert state["badges"] == ["", badge, ""]
        assert page.evaluate("document.getElementById('show-areas').checked") is False
        assert page.count("#focus-region") == 0
        assert "D0: prone" in page.text("#info")


def test_clicking_an_area_highlights_the_areas_it_sees(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        page.evaluate(
            "(() => { const p = map3d.screenOf(0); const c = document.querySelector('#view canvas');"
            "c.dispatchEvent(new MouseEvent('click', {clientX: p.x, clientY: p.y, bubbles: true})); })()"
        )
        assert page.evaluate("map3d.state().area") == 0
        assert page.evaluate("map3d.state().visibleCount") == 1
        assert page.evaluate("map3d.seenFlags()") == [False, True, False, False]


def test_the_ray_to_a_clicked_target_says_blocked_by_the_wall(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        page.evaluate("map3d.pickArea(0)")
        page.evaluate("map3d.pickTarget(3)")
        assert page.evaluate("map3d.state().rayResult") == {"blocked": True, "matrix": False}
        page.evaluate("map3d.pickTarget(1)")
        assert page.evaluate("map3d.state().rayResult") == {"blocked": False, "matrix": True}


def _reach_the_viewer(browser: Browser, url: str) -> None:
    with browser.open(url, 1440, 900) as page:
        page.settle()
        page.follow("header.top nav a[href='map3d.html']")
        assert page.evaluate("location.pathname.endsWith('map3d.html')")
        assert page.evaluate("map3d.state().meshFaces") == 4
        assert page.evaluate("map3d.state().areaCount") == 4
        page.follow("a[href='index.html']")
        assert page.evaluate("location.pathname.endsWith('index.html')")


def test_the_viewer_opens_from_the_site(browser: Browser, tmp_path: Path) -> None:
    write_export(tmp_path / "export")
    site.write_site(RUN, tmp_path / "site", maps_dir=tmp_path / "export")
    _reach_the_viewer(browser, (tmp_path / "site" / "index.html").as_uri())


def test_the_viewer_opens_from_the_live_server(browser: Browser, tmp_path: Path) -> None:
    write_export(tmp_path / "export")
    server = live.make_server(RUN, 0, maps_dir=tmp_path / "export")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _reach_the_viewer(browser, f"http://127.0.0.1:{server.server_address[1]}/index.html")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_the_props_switch_hides_the_prop_faces(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        assert page.evaluate("map3d.state().propFaces") == 1
        assert page.evaluate("map3d.propsShown()") is True
        page.evaluate(
            "(() => { const b = document.getElementById('show-props'); b.checked = false;"
            "b.dispatchEvent(new Event('change')); })()"
        )
        assert page.evaluate("map3d.propsShown()") is False
        assert page.evaluate("map3d.worldShown()") is True


@pytest.fixture(scope="module")
def viewer_with_regions(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("map3d-regions")
    write_export(root / "export")
    requests = [map3d.RegionRequest(0, "synthetic_map", 10), map3d.RegionRequest(1, "synthetic_map", 11)]
    map3d.write_viewer(root / "export", root / "viewer", requests)
    return root / "viewer" / map3d.PAGE


def test_the_regions_of_an_episode_are_outlined_with_their_anchors(browser: Browser, viewer_with_regions: Path) -> None:
    with browser.open(viewer_with_regions.as_uri(), 1280, 800) as page:
        page.settle()
        assert page.evaluate("map3d.state().regions") == [
            {"level": 0, "anchor": 10, "areaCount": 4, "anchorIndex": 0},
            {"level": 1, "anchor": 11, "areaCount": 4, "anchorIndex": 1},
        ]
        # four sides for each of the four areas, once for each region
        assert page.evaluate("map3d.regionSegments()") == [16, 16]
        assert page.evaluate("map3d.regionVisible()") is True
        page.click("#show-regions")
        assert page.evaluate("map3d.regionVisible()") is False


def test_a_map_without_regions_draws_no_outline(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        assert page.evaluate("map3d.state().regions") == []
        assert page.evaluate("map3d.regionSegments()") == []


def test_the_outline_follows_the_sides_of_each_area(browser: Browser, viewer_with_regions: Path) -> None:
    with browser.open(viewer_with_regions.as_uri(), 1280, 800) as page:
        page.settle()
        outline = page.evaluate("map3d.regionOutline(0)")
        # the first area (centre x = 0, half side 45): its first side runs from corner (-45, -45) to (45, -45)
        assert outline[:6] == [-45, -45, 2, 45, -45, 2]
        # its second side runs on to corner (45, 45), so the sides join into a loop
        assert outline[6:12] == [45, -45, 2, 45, 45, 2]


def _data_files_requested(page: Page) -> list[str]:
    names = page.evaluate("[...document.querySelectorAll('script[src]')].map(s => s.getAttribute('src'))")
    return sorted(str(n).removeprefix("map3d-data/") for n in names if str(n).startswith("map3d-data/"))


@pytest.fixture(scope="module")
def two_map_viewer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("map3d-two")
    write_export(root / "export")
    second = replace(synthetic_map(), map_name="second_map")
    write_sim_map(second, root / "export")
    stamp_export(root / "export", second.map_name)
    write_mesh(
        root / "export" / f"second_map{MESH_SUFFIX}",
        CollisionMesh(
            np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0]], np.float64), np.array([[0, 1, 2]], np.int64), [False]
        ),
    )
    map3d.write_viewer(root / "export", root / "viewer")
    return root / "viewer" / map3d.PAGE


def test_only_the_picked_maps_data_file_is_requested(browser: Browser, two_map_viewer: Path) -> None:
    with browser.open(two_map_viewer.as_uri(), 1280, 800) as page:
        page.settle()
        assert page.evaluate("map3d.state().map") == "second_map"
        assert _data_files_requested(page) == ["second_map.js"]
        page.evaluate(
            "(() => { const s = document.getElementById('pick-map'); s.value = 'synthetic_map';"
            "s.dispatchEvent(new Event('change')); })()"
        )
        page.settle()
        assert page.evaluate("map3d.state().map") == "synthetic_map"
        assert page.evaluate("map3d.state().meshFaces") == 4
        assert _data_files_requested(page) == ["second_map.js", "synthetic_map.js"]


def test_a_map_draws_in_a_fixed_small_number_of_calls(browser: Browser, viewer_with_regions: Path) -> None:
    with browser.open(viewer_with_regions.as_uri(), 1280, 800) as page:
        page.settle()
        # world, props, areas, five connection kinds at most, and three parts for each of the two regions
        assert 0 < page.evaluate("map3d.drawCalls()") <= 16


@pytest.fixture(scope="module")
def viewer_with_roof(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("map3d-roof")
    write_export(root / "export", roof=True)
    map3d.write_viewer(root / "export", root / "viewer")
    return root / "viewer" / map3d.PAGE


def _yellow_pixels(shot: Path) -> int:
    """The yellow pixels of the 3D view: the bars above and below it are cut off, as smoothed text has yellow edges."""
    with Image.open(shot) as image:
        raw = image.convert("RGB").crop((0, 40, image.width, image.height - 40)).tobytes()
    return sum(1 for r, g, b in zip(raw[0::3], raw[1::3], raw[2::3], strict=True) if r > 200 and g > 170 and b < 120)


def _look_down_at_area(page: Page) -> None:
    page.evaluate("map3d.pickArea(0)")
    page.evaluate("map3d.setView(0, 1.5, 400)")
    page.settle(300)


def test_the_picked_area_shows_through_a_roof_when_the_cut_is_on(
    browser: Browser, viewer_with_roof: Path, tmp_path: Path
) -> None:
    with browser.open(viewer_with_roof.as_uri(), 1280, 800) as page:
        page.settle()
        _look_down_at_area(page)
        assert page.evaluate("map3d.cutHeight()") == 72
        assert page.evaluate("map3d.cameraTarget()") == [0, 0, 0]
        page.screenshot(1280, 800, tmp_path / "cut.png")
        assert _yellow_pixels(tmp_path / "cut.png") > 500
        page.click("#cut-on")
        assert page.evaluate("map3d.cutHeight()") is None
        page.settle(300)
        page.screenshot(1280, 800, tmp_path / "roofed.png")
        assert _yellow_pixels(tmp_path / "roofed.png") == 0


def test_areas_on_top_draws_the_picked_area_through_the_roof(
    browser: Browser, viewer_with_roof: Path, tmp_path: Path
) -> None:
    with browser.open(viewer_with_roof.as_uri(), 1280, 800) as page:
        page.settle()
        _look_down_at_area(page)
        page.click("#cut-on")
        page.settle(300)
        page.screenshot(1280, 800, tmp_path / "hidden.png")
        assert _yellow_pixels(tmp_path / "hidden.png") == 0
        page.click("#areas-on-top")
        page.settle(300)
        page.screenshot(1280, 800, tmp_path / "top.png")
        assert _yellow_pixels(tmp_path / "top.png") > 500


def test_picking_an_area_moves_the_camera_to_it(browser: Browser, viewer: Path) -> None:
    with browser.open(viewer.as_uri(), 1280, 800) as page:
        page.settle()
        platform = [200, 0, map3d_fixture.PLATFORM_HEIGHT]
        assert page.evaluate("map3d.cameraTarget()") != platform
        page.evaluate("map3d.pickArea(2)")
        assert page.evaluate("map3d.cameraTarget()") == platform


def test_the_ray_agrees_with_the_matrix_when_only_a_corner_sample_sees_through(
    browser: Browser, tmp_path: Path
) -> None:
    # A half-width wall between areas 0 and 1 blocks the centre-to-centre ray, but the samples
    # halfway to the far corners see past it; the matrix links the pair, so the viewer must too.
    sim = map3d_fixture.synthetic_map()
    vertices = np.array([[50, -100, 0], [50, 10, 0], [50, 10, 200], [50, -100, 200]], np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    mesh = CollisionMesh(vertices, faces, [False, False])
    sim = sim.with_ray_visibility(mesh)
    assert sim.ray_visible(10, 11)
    assert not mesh.visible_many([[[0, 0, 64], [100, 0, 64]]])[0]
    write_sim_map(sim, tmp_path / "export")
    write_mesh(tmp_path / "export" / f"{map3d_fixture.NAME}{MESH_SUFFIX}", mesh)
    stamp_export(tmp_path / "export", map3d_fixture.NAME)
    map3d.write_viewer(tmp_path / "export", tmp_path / "viewer")
    with browser.open((tmp_path / "viewer" / map3d.PAGE).as_uri(), 1280, 800) as page:
        page.settle()
        page.evaluate("map3d.pickArea(0)")
        page.evaluate("map3d.pickTarget(1)")
        assert page.evaluate("map3d.state().rayResult") == {"blocked": False, "matrix": True}


def test_the_focus_region_button_frames_the_whole_region(
    browser: Browser, viewer_with_regions: Path, tmp_path: Path
) -> None:
    with browser.open(viewer_with_regions.as_uri(), 1920, 1080) as page:
        page.settle()
        page.evaluate("map3d.setView(0.8, 1.2, 40)")  # zoomed in on one spot, so the region is not in view
        assert page.evaluate("map3d.regionOnScreen()") is False
        page.click("#focus-region")
        page.settle(300)
        assert page.evaluate("map3d.regionOnScreen()") is True
        page.screenshot(1920, 1080, tmp_path / "focus-region.png")


def test_hide_outside_the_region_clips_the_ground_around_it(browser: Browser, viewer_with_regions: Path) -> None:
    with browser.open(viewer_with_regions.as_uri(), 1280, 800) as page:
        page.settle()
        page.click("#focus-region")
        before = page.evaluate("map3d.drawCalls()")
        assert before > 0
        assert page.evaluate("map3d.boxPlaneConstants()") == [1e9, 1e9, 1e9, 1e9]
        page.evaluate(
            "(() => { const b = document.getElementById('hide-outside'); b.checked = true;"
            "b.dispatchEvent(new Event('change')); })()"
        )
        constants = page.evaluate("map3d.boxPlaneConstants()")
        assert all(c < 1e8 for c in constants)


def _map_with_a_far_chain() -> SimMap:
    """The synthetic map plus two areas far beyond the region radius, joined to it and to each other."""
    base = synthetic_map()
    areas = base.areas + tuple(map3d_fixture._area(i) for i in (20, 21))
    ids = [a.id for a in areas]
    edges = base.edges + tuple(
        SimEdge(a, b, 100.0, 1.0, "walk") for a, b in ((base.areas[3].id, areas[4].id), (areas[4].id, areas[5].id))
    )
    visibility = visibility_matrix(ids, {i: [i] for i in ids})
    return replace(base, areas=areas, edges=edges, visibility=visibility, ray_visibility=visibility)


def test_hide_outside_the_region_hides_connections_with_both_ends_outside(
    browser: Browser, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(map3d_fixture, "synthetic_map", _map_with_a_far_chain)
    write_export(tmp_path / "export")
    map3d.write_viewer(tmp_path / "export", tmp_path / "viewer", [map3d.RegionRequest(0, "synthetic_map", 10)])
    with browser.open((tmp_path / "viewer" / map3d.PAGE).as_uri(), 1280, 800) as page:
        page.settle()
        page.click("#focus-region")
        shown = page.evaluate("map3d.edgeSegments().length")
        assert shown == 7
        page.evaluate(
            "(() => { const b = document.getElementById('hide-outside'); b.checked = true;"
            "b.dispatchEvent(new Event('change')); })()"
        )
        segments = page.evaluate("map3d.edgeSegments()")
        # the link from the region to the far area stays; the one between the two far areas goes
        assert len(segments) == 6
        assert all(min(s[0], s[3]) < 600 for s in segments)
        page.evaluate(
            "(() => { const b = document.getElementById('hide-outside'); b.checked = false;"
            "b.dispatchEvent(new Event('change')); })()"
        )
        assert page.evaluate("map3d.edgeSegments().length") == 7
