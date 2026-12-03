"""`mapgen sim play`: the summary, the per-tick record and the replay, on the code-built corridor map."""

from __future__ import annotations

import functools
import json
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import imageio_ffmpeg  # type: ignore[import-untyped]
import numpy as np
import pytest
from PIL import Image

from mapgen.cli import main
from mapgen.sim import play
from mapgen.sim.bench import measure, summary_block
from mapgen.sim.checkpoint import OUTCOMES
from mapgen.sim.map import write_sim_map
from mapgen.sim.workload import RoundResults, Scenario, WorkloadError, objective_scenario, summarize
from tests.sim.jax_support import corridor_map

SEED = 5
ROUNDS = 2


def _scenario() -> Scenario:
    return objective_scenario(corridor_map(), 2, 2, time_limit=30.0)


def test_the_replayed_round_matches_the_batch_rounds() -> None:
    scenario = _scenario()
    _, arrays = play.play(scenario, seed=SEED, rounds=ROUNDS)
    for r in range(ROUNDS):
        record = play.record_round(scenario, seed=SEED, round_index=r)
        assert record["round"] == r
        assert record["outcome"] == OUTCOMES[int(arrays["outcome"][r])]
        ended = arrays["ended_at"][r]
        assert record["ended_at"] == (None if np.isnan(ended) else round(float(ended), 3))
        assert record["stages_done"] == [None if np.isnan(t) else round(float(t), 3) for t in arrays["stage_done"][r]]
        assert record["alive_at_end"] == arrays["alive_at_end"][r].tolist()
        assert record["positions_at_end"] == record["ticks"][-1]["positions"]
        np.testing.assert_allclose(record["positions_at_end"], arrays["positions_at_end"][r], atol=0.06)
    assert len({arrays["positions_at_end"][r].tobytes() for r in range(ROUNDS)}) > 1


def test_the_summary_is_the_bench_summary_of_the_same_rounds_with_the_win_rate() -> None:
    scenario = _scenario()
    document, arrays = play.play(scenario, seed=SEED, rounds=ROUNDS)
    results = RoundResults(arrays["outcome"], arrays["ended_at"], arrays["stage_done"])
    assert document["summary"]["objectives_per_round"] == summarize(results).objectives_per_round
    assert document["summary"]["seconds_per_objective"] == summary_block(summarize(results))["seconds_per_objective"]
    wins = int((arrays["outcome"] == OUTCOMES.index("attackers_win")).sum())
    assert document["summary"]["attackers_win_rate"] == wins / ROUNDS
    assert document["schema"] == {"name": "sim_play", "version": 2}
    assert document["rounds"] == ROUNDS


def _seconds(rounds: int) -> float:
    start = time.perf_counter()
    play.play(_scenario(), seed=SEED, rounds=rounds)
    return time.perf_counter() - start


def test_play_costs_a_bounded_multiple_of_the_bench_time_for_the_same_rounds() -> None:
    rounds = 256
    # Each call compiles its own batch, so the cost of one round is the fixed part; the rest scales with rounds.
    fixed = _seconds(1)
    played = _seconds(rounds)
    record, _ = measure(_scenario(), "jax", seed=SEED, rounds=rounds, batch_size=rounds)
    assert played - fixed < 20 * record["seconds"] + 1.0


def test_the_same_seed_gives_the_same_summary_record_bytes_and_npz_arrays(tmp_path: Path) -> None:
    scenario = _scenario()
    outputs = []
    arrays = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        record = tmp_path / name / "rec.json"
        file = tmp_path / name / "rounds.npz"
        data = play.run(
            scenario, seed=SEED, rounds=ROUNDS, rounds_file=file, record=record, replay_rounds="0,1", replay=None
        )
        outputs.append((data, record.read_bytes()))
        with np.load(file) as loaded:
            arrays.append({k: loaded[k] for k in loaded.files})
    assert outputs[0] == outputs[1]
    assert json.loads(outputs[0][1])["records"][1]["round"] == 1
    assert sorted(arrays[0]) == ["alive_at_end", "ended_at", "outcome", "positions_at_end", "stage_done", "team"]
    assert sorted(arrays[0]) == sorted(arrays[1])
    for key in arrays[0]:
        np.testing.assert_array_equal(arrays[0][key], arrays[1][key])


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
    assert json.loads(out.read_bytes())["schema"] == {"name": "sim_play", "version": 2}
    assert (tmp_path / "summary.npz").stat().st_size > 0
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


def test_the_command_prints_the_time_of_each_phase_to_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = write_sim_map(corridor_map(), tmp_path)
    gif = tmp_path / "r.gif"
    args = ["sim", "play", str(target), "--rounds", "2", "--agents", "2", "--time-limit", "30", "--size", "100"]
    assert main([*args, "--replay", str(gif)]) == 0
    line = next(x for x in capsys.readouterr().err.splitlines() if x.startswith("play: "))
    for phase in ("device", "simulate", "summarise", "record", "render"):
        assert phase in line
    assert main(args) == 0
    plain = next(x for x in capsys.readouterr().err.splitlines() if x.startswith("play: "))
    assert "simulate" in plain
    assert "render" not in plain
    assert "record" not in plain
