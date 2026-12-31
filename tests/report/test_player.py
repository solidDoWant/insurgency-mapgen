import itertools
import json
import re
import shutil
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mapgen.report import copy as texts
from mapgen.report import live, player, site
from mapgen.report.episode_schema import EpisodeSchemaError, validate_light

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"
TICKS = 50


def _write_steps(run: Path, steps: tuple[int, ...]) -> None:
    for step in steps:
        document = {
            "step": step,
            "time_step": 0.1,
            "bot": [[[t * 10.0 + k, t * 5.0, 0.0] for t in range(TICKS)] for k in range(2)],
            "target_track": [[[400.0, 200.0, 0.0] for _ in range(TICKS)] for _ in range(2)],
            "route_points": [[[400.0, 200.0, 0.0] for _ in range(TICKS)] for _ in range(2)],
            "hits": [[1 if t >= 40 else 0 for t in range(TICKS)], [0] * TICKS],
        }
        (run / "replays" / f"step-{step:08d}.json").write_text(json.dumps(document), encoding="utf-8")


@pytest.fixture
def run(tmp_path: Path) -> Path:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    _write_steps(folder, (4000, 4500))
    for step in (4000, 4500):  # the same episode seed at both checkpoints
        path = folder / "replays" / f"step-{step:08d}.episode-0.light.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["seed"] = 7
        path.write_text(json.dumps(record), encoding="utf-8")
    return folder


def _data(page: str) -> dict[str, Any]:
    match = re.search(r'<script type="application/json" id="player-data">(.*?)</script>', page, re.S)
    assert match is not None
    data: dict[str, Any] = json.loads(match.group(1))
    return data


def _page(run: Path, tmp_path: Path) -> str:
    out = tmp_path / "site"
    site.write_site(run, out)
    return (out / "player.html").read_text(encoding="utf-8")


def test_the_player_page_lists_both_checkpoints_with_the_same_seed(run: Path, tmp_path: Path) -> None:
    data = _data(_page(run, tmp_path))
    assert [c["step"] for c in data["checkpoints"]] == [4000, 4500]
    episodes = [c["episodes"][0] for c in data["checkpoints"]]
    assert [e["seed"] for e in episodes] == [7, 7]
    assert all(len(e["bot"]) == TICKS and len(e["aim"]) == TICKS for e in episodes)


def test_compare_mode_has_a_second_view_a_picker_and_one_clock(run: Path, tmp_path: Path) -> None:
    page = _page(run, tmp_path)
    for needle in ('id="canvas-a"', 'id="canvas-b"', 'id="pick-b"', 'id="scrub"', 'id="play"', 'id="speed"'):
        assert needle in page
    script = (Path(site.__file__).parent / "templates" / "site" / "player.js").read_text(encoding="utf-8")
    assert "innerHTML" not in script
    assert "http" not in script.replace("api/resim", "")


def test_the_score_of_an_episode_counts_its_hits(run: Path, tmp_path: Path) -> None:
    episode = _data(_page(run, tmp_path))["checkpoints"][0]["episodes"][0]
    assert episode["score"] == {"hits": 10, "first_hit": 40, "ticks": TICKS}


def test_every_exam_row_and_regression_marker_links_to_a_replay_that_loads(run: Path, tmp_path: Path) -> None:
    out = tmp_path / "site"
    site.write_site(run, out)
    steps = {c["step"] for c in _data((out / "player.html").read_text(encoding="utf-8"))["checkpoints"]}
    checkpoints = (out / "checkpoints.html").read_text(encoding="utf-8")
    overview = (out / "index.html").read_text(encoding="utf-8")
    for step in steps:
        card = re.search(rf'id="ckpt-{step}".*?</section>', checkpoints, re.S)
        assert card is not None
        assert f'href="player.html?a={step}"' in card.group(0)
    stages = "".join(p.read_text(encoding="utf-8") for p in out.glob("stage-*.html"))
    assert re.search(r'<details class="regression-list">.*?at step 4500.*?player\.html\?a=4500', stages, re.S)
    for target in re.findall(r'href="(player\.html\?a=(\d+))"', checkpoints + overview + stages):
        assert int(target[1]) in steps


def test_a_replay_outside_the_run_folder_is_neither_served_nor_linked(run: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text((run / "replays" / "step-00004500.json").read_text(encoding="utf-8"), encoding="utf-8")
    (run / "replays" / "step-00004500.json").unlink()
    (run / "replays" / "step-00004500.json").symlink_to(outside)
    out = tmp_path / "site"
    site.write_site(run, out)
    assert [c["step"] for c in _data((out / "player.html").read_text(encoding="utf-8"))["checkpoints"]] == [4000]
    assert "player.html?a=4500" not in (out / "index.html").read_text(encoding="utf-8")
    assert "player.html?a=4500" not in (out / "checkpoints.html").read_text(encoding="utf-8")


def test_text_from_the_folder_cannot_close_the_data_element(run: Path, tmp_path: Path) -> None:
    path = run / "replays" / "step-00004500.episode-0.light.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["commit"] = "</script><script>alert(1)</script>"
    path.write_text(json.dumps(record), encoding="utf-8")
    page = _page(run, tmp_path)
    assert "<script>alert" not in page
    assert page.count("</script>") == page.count("<script")


def test_an_episode_shows_only_the_fields_its_stage_declares(run: Path, tmp_path: Path) -> None:
    episode = _data(_page(run, tmp_path))["checkpoints"][0]["episodes"][0]
    assert episode["state"] == "ok"
    stages = json.loads((run / "curriculum.json").read_text(encoding="utf-8"))["stages"]
    declared = {stage["name"]: stage["fields"] for stage in stages}
    assert episode["full"]["fields"] == declared[episode["full"]["stage"]]
    for tick in episode["full"]["ticks"]:
        assert all(set(bot) == set(episode["full"]["fields"]) for bot in tick)


def test_each_timeline_mark_is_at_the_tick_of_its_event(run: Path, tmp_path: Path) -> None:
    episode = _data(_page(run, tmp_path))["checkpoints"][0]["episodes"][0]
    events = sorted((e["tick"], e["type"]) for e in episode["full"]["events"] if e["bot"] == 0)
    assert events
    assert [(m["frame"], m["type"]) for m in episode["marks"]["0"]] == events


def test_a_drifted_episode_is_not_embedded(run: Path, tmp_path: Path) -> None:
    path = run / "replays" / "step-00004500.episode-0.full.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["resim"]["status"] == "drifted"
    episodes = {c["step"]: c["episodes"][0] for c in _data(_page(run, tmp_path))["checkpoints"]}
    assert episodes[4500]["state"] == "drifted"
    assert episodes[4500]["full"] is None
    assert episodes[4500]["drift"] == document["resim"]["max_keyframe_error"]


def test_a_missing_checkpoint_says_it_cannot_be_rebuilt(run: Path, tmp_path: Path) -> None:
    (run / "replays" / "step-00004000.episode-0.full.json").unlink()
    (run / "checkpoints" / "step-00004000.ckpt").unlink()
    episodes = {c["step"]: c["episodes"][0] for c in _data(_page(run, tmp_path))["checkpoints"]}
    assert episodes[4000]["state"] == "cannot-rebuild"


def test_an_episode_without_output_is_built_on_demand(run: Path, tmp_path: Path) -> None:
    (run / "replays" / "step-00004000.episode-0.full.json").unlink()
    episodes = {c["step"]: c["episodes"][0] for c in _data(_page(run, tmp_path))["checkpoints"]}
    assert episodes[4000]["state"] == "not-built"


def test_the_page_is_the_same_bytes_twice(run: Path, tmp_path: Path) -> None:
    assert _page(run, tmp_path / "one") == _page(run, tmp_path / "two")


@pytest.fixture
def base_url(run: Path) -> Iterator[str]:
    server = live.make_server(run, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


def _get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_the_live_server_serves_the_player_and_its_script(base_url: str) -> None:
    status, page = _get(base_url + "/player.html?a=4000")
    assert status == 200
    assert b'data-rebuild="yes"' in page
    assert b'src="player.js?v=' in page
    assert _get(base_url + "/player.js")[0] == 200


def test_the_resim_endpoint_needs_a_step_and_an_episode(base_url: str) -> None:
    assert _get(base_url + "/api/resim")[0] == 400
    assert _get(base_url + "/api/resim?step=x&episode=0")[0] == 400


def test_the_resim_endpoint_reports_a_missing_light_record(base_url: str) -> None:
    status, body = _get(base_url + "/api/resim?step=4000&episode=9")
    assert status == 200
    assert json.loads(body)["state"] == "no-record"


def test_the_replay_steps_are_in_order(run: Path) -> None:
    assert player.replay_steps(run) == [4000, 4500]


def test_the_header_data_names_run_stage_checkpoint_task_and_result(run: Path, tmp_path: Path) -> None:
    page = _page(run, tmp_path)
    for needle in ('id="header-line"', 'id="header-task"', 'id="header-result"'):
        assert needle in page
    data = _data(page)
    assert data["run"] == "run"
    checkpoint = data["checkpoints"][0]
    assert checkpoint["step"] == 4000
    assert checkpoint["stage"] == "level1-skill-choice"
    assert "enemy" in checkpoint["task"]
    episode = checkpoint["episodes"][0]
    assert episode["score"]["hits"] == 10
    assert episode["goal_reached"] is False  # the bot ends at x=490, the route ends at x=400
    assert episode["return"] is None


@pytest.mark.parametrize(
    ("end_x", "reached"),
    [(400.0 + player.GOAL_RADIUS, True), (400.0 + player.GOAL_RADIUS + 1, False)],
)
def test_the_goal_is_reached_within_the_goal_radius_of_the_route_end(end_x: float, reached: bool) -> None:
    episode = {"bot": [[0.0, 0.0], [end_x, 200.0]], "route": [[400.0, 200.0]] * 2}
    assert player._goal_reached(episode) is reached


def test_the_return_of_an_episode_comes_from_the_trajectory_file(run: Path, tmp_path: Path) -> None:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["returns"] = [1.23456, 2.0]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert _data(_page(run, tmp_path))["checkpoints"][0]["episodes"][0]["return"] == 1.235


def test_the_legend_names_every_mark_the_map_draws(run: Path, tmp_path: Path) -> None:
    page = _page(run, tmp_path)
    legend = page[page.index('id="legend"') : page.index('id="keys-button"')]
    for name in ("Path taken", "Scripted path", "Aim line", "Target", "Start", "Goal", "Walkable terrain"):
        assert f"{name}:" in legend
    assert legend.count("title=") == len(texts.LEGEND)


def test_the_inspector_says_how_to_start_and_offers_no_dead_control_on_the_static_site(
    run: Path, tmp_path: Path
) -> None:
    page = _page(run, tmp_path)
    assert 'id="inspect-hint"' in page
    assert 'id="inspector-note"' in page
    assert 'data-rebuild="no"' in page
    assert 'id="rebuild"' not in page
    assert "--serve" in texts.PLAYER_JS["inspect_static"]  # the notice that replaces the re-simulate button


def test_the_live_page_has_the_resimulate_button(run: Path) -> None:
    from mapgen.report import site as site_module  # noqa: PLC0415

    page = site_module.player_page(site_module._load(run, run / "out", live=True), live=True)
    assert 'id="rebuild"' in page
    assert 'data-rebuild="yes"' in page


def test_the_static_page_only_asks_the_server_through_the_rebuild_button(run: Path, tmp_path: Path) -> None:
    script = (Path(site.__file__).parent / "templates" / "site" / "player.js").read_text(encoding="utf-8")
    assert script.count("api/resim") == 1
    assert "if (rebuild)" in script


def _movement_run(run: Path, stage: str) -> dict[str, Any]:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["stage"] = stage
    path.write_text(json.dumps(document), encoding="utf-8")
    return next(c for c in player.player_data(run)["checkpoints"] if c["step"] == 4000)


def test_a_movement_episode_has_a_goal_result_and_no_hits(run: Path) -> None:
    checkpoint = _movement_run(run, "level0-1-movement")
    episode = checkpoint["episodes"][0]
    assert checkpoint["kind"] == "movement"
    assert episode["score"] == {"hits": 0, "first_hit": None, "ticks": TICKS}
    assert sum(episode["hits"]) == 0
    assert episode["goal_reached"] is not None


def test_an_aim_episode_keeps_its_hits(run: Path) -> None:
    checkpoint = _movement_run(run, "level0-movement-aim")
    score = checkpoint["episodes"][0]["score"]
    assert (checkpoint["kind"], score["hits"], score["first_hit"]) == ("aim", 10, 40)


def test_the_player_script_words_a_movement_result_without_hits() -> None:
    script = (Path(player.__file__).parent / "templates" / "site" / player.SCRIPT).read_text(encoding="utf-8")
    assert 'view.ck.kind === "movement"' in script
    assert "T.no_goal" in script


def test_the_map_ground_of_the_replay_reaches_the_page(run: Path) -> None:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["area_maps"] = [
        {"areas": [[0, 0, 0], [100, 0, 64], [100, 100, 0]], "links": [[0, 1], [1, 2], [2, 9], [0, "x"]]}
    ]
    document["episode_map"] = [0, 0]
    path.write_text(json.dumps(document), encoding="utf-8")
    checkpoint = next(c for c in player.player_data(run)["checkpoints"] if c["step"] == 4000)
    assert checkpoint["maps"] == {
        "0": {
            "areas": [[0, 0, 0], [100, 0, 64], [100, 100, 0]],
            "links": [[0, 1], [1, 2]],
            "drops": [],
            "walls": [],
            "outside": [],
            "outline": [],
        }
    }
    assert [e["map"] for e in checkpoint["episodes"]] == ["0", "0"]


def test_a_replay_without_ground_has_no_maps_and_the_legend_does_not_say_walls_are_hidden(run: Path) -> None:
    checkpoint = next(c for c in player.player_data(run)["checkpoints"] if c["step"] == 4000)
    assert checkpoint["maps"] == {}
    assert all("not drawn" not in text for _, _, text in texts.LEGEND)


def test_stage_pages_label_the_raw_replay_file_as_a_download(run: Path, tmp_path: Path) -> None:
    out = tmp_path / "site"
    site.write_site(run, out)
    html = "".join(p.read_text(encoding="utf-8") for p in sorted(out.glob("stage-*.html")))
    assert ">Download JSON</a>" in html
    assert re.search(r">step-\d+\.json<", html) is None


def test_the_player_data_carries_the_height_of_each_point_for_the_3d_view(run: Path) -> None:
    document = json.loads((run / "replays" / "step-00004000.json").read_text(encoding="utf-8"))
    document["bot"][0] = [[t * 10.0, 0.0, 32.0 + t] for t in range(TICKS)]
    (run / "replays" / "step-00004000.json").write_text(json.dumps(document), encoding="utf-8")
    episode = player.player_data(run)["checkpoints"][0]["episodes"][0]
    assert episode["bot_z"] == [32.0 + t for t in range(TICKS)]
    assert episode["target_z"] == [0.0] * TICKS


def test_walls_and_drops_of_the_ground_reach_the_page_and_malformed_ones_are_dropped(run: Path) -> None:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["area_maps"] = [
        {
            "areas": [[0, 0, 0], [100, 0, 64]],
            "links": [[0, 1]],
            "drops": [[1, 0], [1, 5], "x"],
            "walls": [{"z": 70, "segments": [[0, 0, 5, 5], [1, 2, 3], [0, 0, "a", 1]]}, {"z": "high", "segments": []}],
        }
    ]
    path.write_text(json.dumps(document), encoding="utf-8")
    checkpoint = next(c for c in player.player_data(run)["checkpoints"] if c["step"] == 4000)
    assert checkpoint["maps"]["0"]["drops"] == [[1, 0]]
    assert checkpoint["maps"]["0"]["walls"] == [{"z": 70.0, "segments": [[0.0, 0.0, 5.0, 5.0]]}]


def test_outside_areas_and_outline_reach_the_page_and_malformed_rows_are_dropped(run: Path) -> None:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["area_maps"] = [
        {
            "areas": [[0, 0, 0], [100, 0, 64]],
            "links": [[0, 1]],
            "outside": [[200, 0, 300, 100, 5], [1, 2, 3], [0, 0, 1, 1, "z"]],
            "outline": [[-32, -32, 32, 32], [1, 2]],
        }
    ]
    path.write_text(json.dumps(document), encoding="utf-8")
    checkpoint = next(c for c in player.player_data(run)["checkpoints"] if c["step"] == 4000)
    assert checkpoint["maps"]["0"]["outside"] == [[200.0, 0.0, 300.0, 100.0, 5.0]]
    assert checkpoint["maps"]["0"]["outline"] == [[-32.0, -32.0, 32.0, 32.0]]


def test_the_page_is_a_strip_the_views_the_side_panel_and_a_dock(run: Path) -> None:
    body = player.page_body(run, live=False)
    places = [f'id="{name}"' for name in ("player-top", "mode-both", "stage", "views", "view3d", "side", "player-bar",
                                          "scrub", "play", "legend")]  # fmt: skip
    found = [body.index(place) for place in places]
    assert found == sorted(found)  # the strip, the views, the side panel, the dock


def test_the_legend_names_walls_drops_and_heights() -> None:
    assert {"wall", "drop", "height", "outside", "outline"} <= {css for css, _, _ in texts.LEGEND}


def test_an_episode_carries_its_source_map_and_anchor_and_old_records_say_unknown(run: Path) -> None:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["area_maps"] = [
        {
            "areas": [[0, 0, 0], [100, 0, 0]],
            "links": [[0, 1]],
            "map_name": "heights_coop",
            "anchor": 9709,
            "area_ids": [9709, 9710, 9710],
        },
        {"areas": [[0, 0, 0], [100, 0, 0]], "links": [[0, 1]]},
    ]
    document["episode_map"] = [0, 1]
    path.write_text(json.dumps(document), encoding="utf-8")
    checkpoint = next(c for c in player.player_data(run)["checkpoints"] if c["step"] == 4000)
    first, second = checkpoint["episodes"]
    assert (first["map_name"], first["anchor"]) == ("heights_coop", 9709)
    assert checkpoint["maps"]["0"]["area_ids"] == [9709, 9710]
    assert (second["map_name"], second["anchor"]) == (None, None)
    older = next(c for c in player.player_data(run)["checkpoints"] if c["step"] == 4500)
    assert [e["map_name"] for e in older["episodes"]] == [None, None]


def test_the_player_page_shows_no_viewer_parameter_hint(run: Path, tmp_path: Path) -> None:
    page = _page(run, tmp_path)
    assert "viewer=" not in re.sub(r"<script.*?</script>", "", page, flags=re.S)


def test_a_frame_between_keyframes_gets_the_recorded_per_tick_height(run: Path) -> None:
    path = run / "replays" / "step-00004000.episode-0.light.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert all(frame["tick"] % 10 == 0 for frame in record["keyframes"][:3])
    record["heights"] = [[32.0 + t % 7, 5.0 + t % 3] for t in range(TICKS)]
    path.write_text(json.dumps(record), encoding="utf-8")
    episode = player.player_data(run)["checkpoints"][0]["episodes"][0]
    assert episode["bot_z"][13] == 32.0 + 13 % 7
    assert episode["bot_z"] == [32.0 + t % 7 for t in range(TICKS)]
    assert episode["target_z"] == [5.0 + t % 3 for t in range(TICKS)]


def test_a_replay_without_heights_takes_the_height_from_the_floor_under_the_xy(run: Path) -> None:
    replay = run / "replays" / "step-00004000.json"
    document = json.loads(replay.read_text(encoding="utf-8"))
    document["bot"][0] = [[t * 10.0, 0.0] for t in range(TICKS)]
    document["episode_map"] = [0, 0]
    document["area_maps"] = [{"areas": [[0.0, 0.0, 10.0], [400.0, 0.0, 80.0]], "links": [[0, 1]]}]
    replay.write_text(json.dumps(document), encoding="utf-8")
    episode = player.player_data(run)["checkpoints"][0]["episodes"][0]
    assert episode["bot_z"][1] == 10.0
    assert episode["bot_z"][TICKS - 1] == 80.0


def test_the_view_and_sight_of_the_learner_reach_the_player_data(run: Path) -> None:
    path = run / "replays" / "step-00004000.episode-0.light.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["views"] = [[float(t), -1.5] for t in range(TICKS)]
    record["seen"] = [t % 2 for t in range(TICKS)]
    path.write_text(json.dumps(record), encoding="utf-8")
    episode = player.player_data(run)["checkpoints"][0]["episodes"][0]
    assert episode["view"][7] == [7.0, -1.5]
    assert episode["seen"][:4] == [0, 1, 0, 1]


def test_a_light_record_with_a_malformed_view_is_refused(run: Path) -> None:
    record = json.loads((run / "replays" / "step-00004000.episode-0.light.json").read_text(encoding="utf-8"))
    record["views"] = [[1.0] for _ in range(TICKS)]
    with pytest.raises(EpisodeSchemaError):
        validate_light(record)
    record["views"] = [[1.0, 2.0] for _ in range(TICKS)]
    record["seen"] = [2] * TICKS
    with pytest.raises(EpisodeSchemaError):
        validate_light(record)


def test_the_player_draws_the_aim_line_along_the_view_and_dashes_it_when_hidden() -> None:
    script = (Path(site.__file__).parent / "templates" / "site" / "player.js").read_text(encoding="utf-8")
    assert "v.ep.view" in script
    assert "setLineDash" in script


def _lightness(colour: str) -> float:
    """Relative luminance (Rec. 709 weights), the brightness a viewer sees."""
    r, g, b = (int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_every_path_layer_runs_dark_to_bright_with_a_large_change_and_its_own_colours(run: Path) -> None:
    layers = player.player_data(run)["path_layers"]
    assert [layer["key"] for layer in layers] == ["route", "bot", "target"]
    for layer in layers:
        lightness = [_lightness(c) for c in layer["ramp"]]
        assert all(a < b for a, b in itertools.pairwise(lightness))
        assert lightness[-1] - lightness[0] > 0.5
    for step in (0, player.RAMP_STEPS // 2, player.RAMP_STEPS - 1):
        assert len({layer["ramp"][step] for layer in layers}) == 3
    for first, second in itertools.combinations(layers, 2):
        assert first["ramp"][0] != second["ramp"][0]
        assert first["ramp"][-1] != second["ramp"][-1]


def test_the_legend_shows_each_path_ramp_from_its_first_to_its_last_colour(run: Path, tmp_path: Path) -> None:
    page = _page(run, tmp_path)
    for _key, stops in player.PATH_LAYERS:
        assert f"linear-gradient(90deg, {', '.join(stops)})" in page


def test_the_players_mark_direction_with_chevrons_spaced_by_distance_along_an_outlined_line() -> None:
    root = Path(site.__file__).parent / "templates" / "site"
    flat = (root / "player.js").read_text(encoding="utf-8")
    solid = (root / "map3d.js").read_text(encoding="utf-8")
    assert "CHEVRON_GAP" in flat
    assert "CHEVRON_GAP" in solid
    assert "tubeGeometry" in solid
    assert "LineSegments(ag" not in solid


def test_the_player_bar_toggles_each_path_layer_and_the_3d_list_does_too(run: Path, tmp_path: Path) -> None:
    page = _page(run, tmp_path)
    for key in ("route", "bot", "target"):
        assert f'id="layer-{key}"' in page
    from mapgen.report import map3d  # noqa: PLC0415

    root = map3d.page_html([])
    for key in ("route", "bot", "target"):
        assert f'id="show-path-{key}"' in root


def test_the_movement_view_draws_the_target() -> None:
    script = (Path(site.__file__).parent / "templates" / "site" / "player.js").read_text(encoding="utf-8")
    assert "g.fillRect(target[0] - 6" in script
    assert 'v.ck.kind !== "movement") { g.fillStyle = "#c33"' not in script


def _set_end(run: Path, step: int, end: dict[str, Any] | None) -> None:
    path = run / "replays" / f"step-{step:08d}.episode-0.light.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if end is None:
        record.pop("end", None)
    else:
        record["end"] = end
    path.write_text(json.dumps(record), encoding="utf-8")


def test_the_player_data_carries_the_frame_each_episode_ended_at(run: Path, tmp_path: Path) -> None:
    _set_end(run, 4000, {"tick": 16, "kind": "goal"})
    _set_end(run, 4500, None)
    episodes = [c["episodes"][0] for c in _data(_page(run, tmp_path))["checkpoints"]]
    assert episodes[0]["end"] == {"tick": 16, "kind": "goal"}
    assert episodes[1]["end"] is None


def test_the_player_page_has_the_end_mark_and_the_play_past_the_end_switch(run: Path, tmp_path: Path) -> None:
    page = _page(run, tmp_path)
    assert 'id="past-end"' in page
    assert 'id="end-strip"' in page
    script = (Path(site.__file__).parent / "templates" / "site" / "player.js").read_text(encoding="utf-8")
    assert "T.end_goal" in script
    assert "stopFrame()" in script


@pytest.mark.parametrize(
    ("end", "valid"),
    [
        ({"tick": 0, "kind": "goal"}, True),
        ({"tick": TICKS - 1, "kind": "time"}, True),
        ({"tick": TICKS, "kind": "goal"}, False),
        ({"tick": -1, "kind": "goal"}, False),
        ({"tick": 3, "kind": "crashed"}, False),
        ({"kind": "goal"}, False),
    ],
)
def test_a_light_record_accepts_only_an_end_inside_the_episode(run: Path, end: dict[str, Any], valid: bool) -> None:
    path = run / "replays" / "step-00004000.episode-0.light.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["end"] = end
    record["actions"] = record["actions"][:1] * TICKS
    record.pop("heights", None)
    record.pop("views", None)
    record.pop("seen", None)
    record["keyframes"] = []
    if valid:
        validate_light(record)
    else:
        with pytest.raises(EpisodeSchemaError):
            validate_light(record)


def test_an_aim_stage_name_reads_as_the_aim_task() -> None:
    assert player.task_text("level0-2-aim") == dict(texts.STAGE_TASKS)["aim"]


def test_the_page_marks_what_only_a_two_bot_replay_uses_and_has_a_match_banner(run: Path, tmp_path: Path) -> None:
    page = _page(run, tmp_path)
    for marked in ('<label data-old-only><input type="checkbox" id="past-end">', 'id="focus-region" data-old-only',
                   '<label data-old-only><input type="checkbox" id="layer-route"'):  # fmt: skip
        assert marked in page
    for css in player.OLD_ONLY_MARKS:
        assert re.search(rf'data-old-only><span class="swatch {css}"', page)
    assert 'id="match-banner" hidden' in page
    assert 'id="bot-card" hidden' in page


def test_the_player_page_offers_a_wall_slice_pin_that_follows_the_bot_by_default(run: Path, tmp_path: Path) -> None:
    page = _page(run, tmp_path)
    assert re.search(rf'<select id="wall-pin"><option value="follow">{texts.DOCK["walls_follow"]}</option>', page)


def test_the_player_script_labels_the_wall_slice_and_holds_it_near_a_boundary() -> None:
    script = (Path(player.__file__).parent / "templates" / "site" / "player.js").read_text(encoding="utf-8")
    assert "T.walls_at" in script
    assert "WALL_HYSTERESIS" in script
    assert "pickSlice(slices, z, view.wallSlice)" in script


def test_a_movement_episode_has_no_target_to_draw(run: Path) -> None:
    checkpoint = _movement_run(run, "level0-1-movement")
    assert [e["has_target"] for e in checkpoint["episodes"]] == [False, False]


def test_an_aim_episode_with_a_moving_target_draws_it(run: Path) -> None:
    checkpoint = _movement_run(run, "level0-movement-aim")
    assert [e["has_target"] for e in checkpoint["episodes"]] == [True, True]


def test_an_older_aim_replay_with_a_target_parked_on_the_start_hides_it(run: Path) -> None:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["stage"] = "level0-movement-aim"
    document["target_track"] = [[document["bot"][k][0]] * TICKS for k in range(2)]
    path.write_text(json.dumps(document), encoding="utf-8")
    episodes = next(c for c in player.player_data(run)["checkpoints"] if c["step"] == 4000)["episodes"]
    assert [e["has_target"] for e in episodes] == [False, False]


def _page_for(run: Path, tmp_path: Path, stage: str) -> tuple[str, str]:
    _movement_run(run, stage)
    page = _page(run, tmp_path)
    script = (Path(player.__file__).parent / "templates" / "site" / player.SCRIPT).read_text(encoding="utf-8")
    return page, script


def test_every_target_control_and_legend_mark_can_be_hidden_when_there_is_no_target(run: Path, tmp_path: Path) -> None:
    page, script = _page_for(run, tmp_path, "level0-1-movement")
    for marker in ('id="layer-target"', 'id="focus-target"'):
        tag = re.search(rf"<[^>]*{marker}[^>]*>", page)
        assert tag is not None
        assert "data-needs-target" in page[max(0, tag.start() - 60) : tag.end()]
    legend = re.search(r'id="legend">(.*?)</ul>', page, re.S)
    assert legend is not None
    marked = re.findall(r'<li[^>]*data-needs-target[^>]*><span class="swatch (\w+)"', legend.group(1))
    assert sorted(marked) == ["aim", "height", "hit", "target", "tpath"]
    assert "node.hidden = !any" in script
    assert "if (hasTarget && v.ep.aim[i])" in script
    assert 'layer.key !== "target" || targetShown' in script


def test_a_movement_episode_with_an_obstacle_target_draws_it(run: Path) -> None:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["target_obstacle"] = True
    path.write_text(json.dumps(document), encoding="utf-8")
    checkpoint = _movement_run(run, "level0-1-movement")
    assert [e["has_target"] for e in checkpoint["episodes"]] == [True, True]


def _episode_of(run: Path, tmp_path: Path) -> dict[str, Any]:
    episode: dict[str, Any] = _data(_page(run, tmp_path))["checkpoints"][0]["episodes"][0]
    return episode


def _with_route(run: Path, goals: list[list[float]] | None) -> None:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["route_points"] = [[[t * 10.0, t * 5.0, 0.0] for t in range(TICKS)] for _ in range(2)]
    if goals is not None:
        document["goals"] = goals
    path.write_text(json.dumps(document), encoding="utf-8")


def test_a_recorded_goal_mid_route_is_the_goal_and_ends_the_drawn_route(run: Path, tmp_path: Path) -> None:
    _with_route(run, [[300.0, 150.0, 0.0], [300.0, 150.0, 0.0]])
    episode = _episode_of(run, tmp_path)
    assert episode["goal"] == [300.0, 150.0]
    assert episode["route"][-1] == [300.0, 150.0]
    assert len(episode["route"]) == 31


def test_a_replay_without_a_recorded_goal_draws_the_whole_route(run: Path, tmp_path: Path) -> None:
    _with_route(run, None)
    episode = _episode_of(run, tmp_path)
    assert episode["goal"] is None
    assert len(episode["route"]) == TICKS


def test_a_route_that_comes_back_on_itself_is_cut_at_the_goal_tick(run: Path, tmp_path: Path) -> None:
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    # Out to x = 240 at tick 24, then back: x = 50 at tick 5 and again at tick 45.
    out_and_back = [[t * 10.0 if t <= 24 else 480.0 - t * 10.0, 0.0, 0.0] for t in range(TICKS)]
    document["route_points"] = [out_and_back, out_and_back]
    document["goals"] = [[50.0, 0.0, 0.0]] * 2
    document["goal_ticks"] = [45.0, 45.0]
    path.write_text(json.dumps(document), encoding="utf-8")
    route = _episode_of(run, tmp_path)["route"]
    assert len(route) == 47
    assert route[24] == [240.0, 0.0]
    assert route[-1] == [50.0, 0.0]


def test_goal_reached_is_the_recorded_answer_of_the_simulator(run: Path, tmp_path: Path) -> None:
    # The bot ends 190 units from this goal, so a radius check says no; the simulator says yes for episode 0.
    _with_route(run, [[300.0, 150.0, 0.0], [300.0, 150.0, 0.0]])
    path = run / "replays" / "step-00004000.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["goal_reached"] = [True, False]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert _episode_of(run, tmp_path)["goal_reached"] is True
    document["goal_reached"] = [False, False]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert _episode_of(run, tmp_path)["goal_reached"] is False


def test_goal_reached_falls_back_to_the_radius_without_a_recorded_goal(run: Path, tmp_path: Path) -> None:
    # The bot ends at x = 490 on a route that ends at x = 490.
    _with_route(run, None)
    assert _episode_of(run, tmp_path)["goal_reached"] is True


def test_core_replays_with_and_without_lean_both_load_cleanly(tmp_path: Path) -> None:
    from mapgen.report.episode_schema import CORE_FIELDS, CORE_LEGACY_FIELDS, FULL_SCHEMA, LIGHT_SCHEMA  # noqa: PLC0415

    for with_lean in (True, False):
        folder = tmp_path / ("with_lean" if with_lean else "without_lean")
        replays = folder / "replays"
        replays.mkdir(parents=True)
        entry: dict[str, Any] = {
            "team": 2,
            "model": True,
            "track": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            "yaw": [0.0, 0.0],
            "pitch": [0.0, 0.0],
            "stance": [0, 1],
            "alive": [1, 1],
            "shot": [0, 0],
        }
        if with_lean:
            entry["lean"] = [-0.8, 1.0]
        step_doc = {
            "time_step": 0.1,
            "stage": "core-level0",
            "bot": [[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]],
            "target_track": [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            "route_points": [[]],
            "hits": [[0, 0]],
            "returns": [1.0],
            "episode_map": [0],
            "area_maps": [],
            "players": [
                {
                    "attacking_team": 2,
                    "outcome": "time ran out",
                    "objectives": [[50.0, 0.0, 0.0, 40.0]],
                    "stage": [0, 0],
                    "progress": [0.0, 0.2],
                    "events": [],
                    "weapons": {},
                    "list": [entry],
                }
            ],
        }
        (replays / "step-00000001.json").write_text(json.dumps(step_doc), encoding="utf-8")
        light = {
            "schema": LIGHT_SCHEMA,
            "seed": 1,
            "episode": 0,
            "checkpoint_step": 1,
            "commit": "abc",
            "dt": 0.1,
            "bots": 1,
            "actions": [[0], [0]],
            "keyframes": [{"tick": 0, "positions": [[0.0, 0.0, 0.0]]}],
        }
        (replays / "step-00000001.episode-0.light.json").write_text(json.dumps(light), encoding="utf-8")
        fields = CORE_FIELDS if with_lean else CORE_LEGACY_FIELDS
        tick_row: dict[str, Any] = {
            "position": [0.0, 0.0, 0.0],
            "speed": 0.0,
            "stance": "stand",
            "health": 100.0,
            "magazine": 30,
            "reserve": 90,
            "alive": True,
            "aim": [0.0, 0.0],
        }
        if with_lean:
            tick_row["lean"] = -0.8
        full = {
            "schema": FULL_SCHEMA,
            "stage": "core-level0",
            "fields": list(fields),
            "ticks": [[tick_row], [tick_row]],
            "events": [],
            "resim": {"status": "ok", "max_keyframe_error": 0.0, "tolerance": 0.0},
        }
        (replays / "step-00000001.episode-0.full.json").write_text(json.dumps(full), encoding="utf-8")

        data = player.player_data(folder)
        assert data["fields"]["lean"] == ["state", "Lean"]
        ep = data["checkpoints"][0]["episodes"][0]
        assert ep["state"] == "ok"
        if with_lean:
            assert ep["players"]["list"][0]["lean"] == [-0.8, 1.0]
            assert ep["full"]["ticks"][0][0]["lean"] == -0.8
        else:
            assert "lean" not in ep["players"]["list"][0]
            assert "lean" not in ep["full"]["fields"]


def test_viewer_scripts_define_lean_handling_and_pass_syntax_check() -> None:
    import shutil as _shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    templates = Path(site.__file__).parent / "templates" / "site"
    map3d_js = (templates / "map3d.js").read_text(encoding="utf-8")
    player_js = (templates / "player.js").read_text(encoding="utf-8")
    assert "leanOffset" in map3d_js
    assert "item.upright.rotation.x = roll" in map3d_js
    assert "TEXT.lean_left" in map3d_js
    assert "TEXT.lean_right" in map3d_js
    assert "T.lean_left" in player_js
    assert "T.lean_right" in player_js
    assert "p.lean && typeof p.lean" in map3d_js
    assert "p.lean && typeof p.lean" in player_js
    node = _shutil.which("node")
    if node is not None:
        for script in (templates / "map3d.js", templates / "player.js"):
            result = subprocess.run([node, "--check", str(script)], capture_output=True, text=True, check=False)
            assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("time_step", "frame_count"), [(0.1, 601), (0.2, 301), (0.6, 301)])
def test_player_data_preserves_time_step_and_full_frame_count(
    tmp_path: Path, time_step: float, frame_count: int
) -> None:
    replays = tmp_path / "replays"
    replays.mkdir()
    track = [[float(t), 0.0, 0.0] for t in range(frame_count)]
    step_doc = {
        "time_step": time_step,
        "stage": "core-level1",
        "bot": [track],
        "target_track": [track],
        "route_points": [[]],
        "hits": [[0] * frame_count],
        "returns": [0.0],
        "episode_map": [0],
        "area_maps": [],
        "players": [
            {
                "attacking_team": 2,
                "outcome": "time ran out",
                "objectives": [[50.0, 0.0, 0.0, 40.0]],
                "stage": [0] * frame_count,
                "progress": [0.0] * frame_count,
                "events": [],
                "weapons": {},
                "list": [
                    {
                        "team": 2,
                        "model": True,
                        "track": track,
                        "yaw": [0.0] * frame_count,
                        "pitch": [0.0] * frame_count,
                        "stance": [0] * frame_count,
                        "alive": [1] * frame_count,
                        "shot": [0] * frame_count,
                    }
                ],
            }
        ],
    }
    (replays / "step-00000001.json").write_text(json.dumps(step_doc), encoding="utf-8")

    data = player.player_data(tmp_path)
    ckpt = data["checkpoints"][0]
    assert ckpt["dt"] == pytest.approx(time_step)
    assert len(ckpt["episodes"][0]["bot"]) == frame_count
    assert ckpt["episodes"][0]["score"]["ticks"] == frame_count


def test_map3d_player_models_match_measured_stance_hitboxes() -> None:
    map3d_js = (Path(site.__file__).parent / "templates" / "site" / "map3d.js").read_text(encoding="utf-8")
    assert "STANCE_HITBOX" in map3d_js
    assert "stanceHitbox" in map3d_js
    assert "sightsOf" in map3d_js
    for snippet in (
        "head: { r: 3.9, z0: 65, z1: 75 }",
        "chest: { r: 9.1, z0: 51, z1: 65 }",
        "stomach: { r: 9.5, z0: 35, z1: 51 }",
        "legs: { r: 7.0, z0: 0, z1: 35 }",
        "head: { r: 4.0, z0: 39, z1: 49 }",
        "chest: { r: 9.8, z0: 27, z1: 39 }",
        "stomach: { r: 11.8, z0: 13, z1: 27 }",
        "legs: { r: 11.0, z0: 0, z1: 13 }",
        "head: { r: 4.0, z0: 52, z1: 61 }",
        "chest: { r: 9.8, z0: 27, z1: 52 }",
        "head: { r: 3.7, z0: 15, z1: 21 }",
        "chest: { r: 12.1, z0: 7, z1: 15 }",
        "legs: { r: 26.4, z0: 0, z1: 7 }",
    ):
        assert snippet in map3d_js


def test_player_parses_typed_utility_and_defaults_legacy_ordnance_without_kind() -> None:
    one = {
        "team": 2,
        "model": True,
        "track": [[0.0, 0.0, 5.0], [10.0, 0.0, 5.0]],
        "yaw": [0.0, 90.0],
        "pitch": [0.0, 0.0],
        "stance": [0, 1],
        "alive": [1, 1],
        "shot": [0, 0],
        "directive_utility_kind": [0, 6],
    }
    block = {
        "attacking_team": 2,
        "outcome": "time ran out",
        "objectives": [[1.0, 2.0, 3.0, 4.0]],
        "stage": [0, 0],
        "progress": [0.0, 0.5],
        "list": [one],
        "ordnance": [
            [{"pos": [5.0, 6.0, 7.0]}],  # legacy entry without kind defaults to frag
            [{"kind": "gl_40mm_smoke", "pos": [8.0, 9.0, 10.0], "owner": 0}],
        ],
        "pickup_order": [None, {"status": "active", "item_kind": "grenade", "ordnance_kind": "c4", "pos": [1, 2, 3]}],
    }
    found = player._players([block], 0, 2)
    assert found is not None
    assert found["ordnance"][0][0]["kind"] == "frag"
    assert found["ordnance"][1][0]["kind"] == "gl_40mm_smoke"
    assert found["list"][0]["directive_utility_kind"] == [0, 6]
    assert found["pickup_order"][1]["ordnance_kind"] == "c4"

    # Both 2D and 3D player scripts define distinct styles for all 8 typed utility kinds.
    for js_name in ("player.js", "map3d.js"):
        src = (Path(site.__file__).parent / "templates" / "site" / js_name).read_text(encoding="utf-8")
        for kind in ("frag", "smoke", "flash", "incendiary", "c4", "rocket", "gl_40mm_he", "gl_40mm_smoke"):
            assert f"{kind}:" in src
