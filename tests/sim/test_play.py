"""`mapgen sim play`: the summary, the per-tick record and the replay, on the code-built corridor map."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import imageio_ffmpeg  # type: ignore[import-untyped]
import pytest
from PIL import Image

from mapgen.cli import main
from mapgen.sim import play
from mapgen.sim.map import write_sim_map
from mapgen.sim.workload import Scenario, WorkloadError, objective_scenario
from tests.sim.jax_support import corridor_map

SEED = 5
ROUNDS = 2


def _scenario() -> Scenario:
    return objective_scenario(corridor_map(), 2, 2, time_limit=30.0)


def test_the_replayed_round_matches_the_batch_summary() -> None:
    scenario = _scenario()
    summary = play.play(scenario, seed=SEED, rounds=ROUNDS)
    for r in range(ROUNDS):
        record = play.record_round(scenario, seed=SEED, round_index=r)
        row = summary["rounds"][r]
        assert record["round"] == row["round"] == r
        assert record["outcome"] == row["outcome"]
        assert record["ended_at"] == row["ended_at"]
        assert record["stages_done"] == row["stages_done"]
        assert record["alive_at_end"] == row["alive_at_end"]
        assert record["positions_at_end"] == row["positions_at_end"] == record["ticks"][-1]["positions"]
    assert len({json.dumps(row) for row in summary["rounds"]}) > 1


def test_the_same_seed_gives_the_same_summary_and_record_bytes(tmp_path: Path) -> None:
    scenario = _scenario()
    outputs = []
    for name in ("a", "b"):
        record = tmp_path / f"{name}.json"
        data = play.run(scenario, seed=SEED, rounds=ROUNDS, record=record, replay_rounds="0,1", replay=None)
        outputs.append((data, record.read_bytes()))
    assert outputs[0] == outputs[1]
    assert json.loads(outputs[0][1])["records"][1]["round"] == 1


def test_the_gif_has_one_frame_for_each_step_at_the_requested_size(tmp_path: Path) -> None:
    scenario = _scenario()
    gif = tmp_path / "out.gif"
    record = tmp_path / "rec.json"
    play.run(scenario, seed=SEED, rounds=2, replay=gif, record=record, size=200, step=7)
    ticks = len(json.loads(record.read_bytes())["records"][0]["ticks"])
    expected = len({*range(0, ticks, 7), ticks - 1})
    with Image.open(gif) as image:
        assert image.size[0] == 200
        assert image.size[1] % 2 == 0
        assert getattr(image, "n_frames", 0) == expected
    assert ticks > 7


def test_the_mp4_opens_with_the_requested_size(tmp_path: Path) -> None:
    try:
        imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError:
        pytest.skip("no ffmpeg binary is available (the CI image has none; the wheel's own binary is used locally)")
    video = tmp_path / "out.mp4"
    record = tmp_path / "rec.json"
    play.run(_scenario(), seed=SEED, rounds=1, replay=video, record=record, size=128, step=10)
    ticks = len(json.loads(record.read_bytes())["records"][0]["ticks"])
    reader = imageio.get_reader(str(video))
    frames = list(reader.iter_data())
    reader.close()
    assert len(frames) == len({*range(0, ticks, 10), ticks - 1})
    assert frames[0].shape[1] == 128
    assert frames[0].shape[0] % 2 == 0


@pytest.mark.parametrize("text", ["", "x", "-1", "3"])
def test_bad_replay_rounds_are_refused(text: str) -> None:
    with pytest.raises(WorkloadError):
        play.parse_rounds(text, 3)


def test_the_command_writes_summary_and_replay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = write_sim_map(corridor_map(), tmp_path)
    gif = tmp_path / "r.gif"
    out = tmp_path / "summary.json"
    code = main(
        [
            "sim",
            "play",
            str(target),
            "--rounds",
            "2",
            "--agents",
            "2",
            "--time-limit",
            "30",
            "--replay",
            str(gif),
            "--size",
            "100",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert json.loads(out.read_bytes())["schema"] == {"name": "sim_play", "version": 1}
    assert gif.stat().st_size > 0


def test_a_replay_file_with_another_suffix_is_refused(tmp_path: Path) -> None:
    with pytest.raises(WorkloadError):
        play.run(_scenario(), seed=1, rounds=1, replay=tmp_path / "x.avi")


def test_the_record_lists_each_death_at_the_tick_the_agent_stops_living() -> None:
    record = play.record_round(_scenario(), seed=SEED, round_index=0)
    ticks = record["ticks"]
    assert record["deaths"]
    for death in record["deaths"]:
        at = next(i for i, t in enumerate(ticks) if t["tick"] == death["tick"])
        assert ticks[at - 1]["alive"][death["agent"]]
        assert not ticks[at]["alive"][death["agent"]]


@functools.cache
def _record() -> dict[str, Any]:
    return play.record_round(_scenario(), seed=SEED, round_index=0)


def _frame() -> Image.Image:
    return play.draw_frames(_scenario().sim_map, _record(), size=400, step=1000)[0]


def test_a_wide_map_fills_the_frame_width_without_stretching() -> None:
    image = _frame()
    area = {play.AREA_FILL, play.AREA_EDGE}
    pixels = image.load()
    assert pixels is not None
    legend_top = image.size[1] - play.LEGEND_BAND
    points = [(x, y) for y in range(legend_top) for x in range(image.size[0]) if pixels[x, y] in area]
    width = max(x for x, _ in points) - min(x for x, _ in points) + 1
    depth = max(y for _, y in points) - min(y for _, y in points) + 1
    assert width >= 0.9 * image.size[0]
    assert width / depth == pytest.approx(10.0, rel=0.05)  # the map is ten times as wide as deep


def test_every_frame_shows_the_legend_colours() -> None:
    image = _frame()
    legend = image.crop((0, image.size[1] - play.LEGEND_BAND, image.size[0], image.size[1]))
    colours = {c for _, c in legend.getcolors(maxcolors=1 << 20) or []}
    for colour in (*play.TEAM_COLOURS, play.DEAD_COLOUR, *play.OBJECTIVE_COLOURS):
        assert colour in colours


def test_the_same_record_gives_the_same_pixels() -> None:
    assert _frame().tobytes() == _frame().tobytes()
