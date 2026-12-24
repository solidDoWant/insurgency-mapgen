"""`mapgen sim play`: the summary, the round records and the replay, on the code-built corridor map."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import imageio_ffmpeg  # type: ignore[import-untyped]
import numpy as np
import pytest
from PIL import Image

from mapgen.cli import main
from mapgen.sim import play, render
from mapgen.sim import record as records
from mapgen.sim.bench import measure, summary_block
from mapgen.sim.checkpoint import OUTCOMES
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxBatch, clear_loop_cache
from mapgen.sim.map import write_sim_map
from mapgen.sim.sanity import SanitySettings
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import Level0Knobs
from mapgen.sim.workload import RoundResults, Scenario, WorkloadError, objective_scenario, summarize
from tests.sim.jax_support import corridor_map

FIXTURE_BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
SEED = 5
ROUNDS = 2


@functools.cache
def _default_play() -> tuple[dict[str, Any], dict[str, Any]]:
    """The plain batch of the corridor scenario, played once for the tests that only read its results."""
    document, arrays, _ = play.play(_scenario(), seed=SEED, rounds=ROUNDS)
    return document, arrays


def _scenario() -> Scenario:
    return objective_scenario(corridor_map(), 2, 2, time_limit=30.0)


def _run(folder: Path, record_rounds: str | None, rounds: int = ROUNDS) -> bytes:
    folder.mkdir(exist_ok=True)
    return play.run(
        _scenario(),
        seed=SEED,
        rounds=rounds,
        rounds_file=folder / "out.npz",
        record_rounds=record_rounds,
        record_base=folder / "out",
    )


def test_recording_rounds_leaves_the_round_results_unchanged(tmp_path: Path) -> None:
    _run(tmp_path / "plain", None, rounds=4)
    _run(tmp_path / "recorded", "0,3", rounds=4)
    assert not list((tmp_path / "plain").glob("out.round-*"))
    assert (tmp_path / "plain" / "out.npz").read_bytes() == (tmp_path / "recorded" / "out.npz").read_bytes()


def test_only_the_named_rounds_are_recorded_and_each_matches_its_round_result(tmp_path: Path) -> None:
    data = _run(tmp_path, "3,0", rounds=4)
    assert sorted(p.name for p in tmp_path.glob("out.round-*")) == ["out.round-0.npz", "out.round-3.npz"]
    assert json.loads(data)["record_files"] == ["out.round-0.npz", "out.round-3.npz"]
    with np.load(tmp_path / "out.npz") as loaded:
        results = {k: loaded[k] for k in loaded.files}
    stages = len(_scenario().sim_map.stages)
    ends = set()
    for r in (0, 3):
        record = records.read_record(tmp_path / f"out.round-{r}.npz")
        assert int(record["round"]) == r
        assert record["positions"].dtype == np.float16
        assert record["facing"].dtype == np.uint16
        end = round(float(results["ended_at"][r]) / TICK)
        assert int(record["ended_tick"]) == end
        assert len(record["stage"]) == len(record["alive"]) == end + 1
        assert OUTCOMES[int(record["outcome"])] == OUTCOMES[int(results["outcome"][r])]
        done = int(np.count_nonzero(~np.isnan(results["stage_done"][r])))
        assert int(record["stage"].max()) == min(done, stages - 1)
        assert record["alive"][-1].tolist() == results["alive_at_end"][r].tolist()
        np.testing.assert_allclose(record["positions"][-1], results["positions_at_end"][r], rtol=1e-3, atol=0.5)
        ends.add(record["positions"][-1].tobytes())
    assert len(ends) == 2


def test_a_batch_that_records_another_round_uses_the_compiled_loop_again() -> None:
    timings: dict[str, float] = {}
    _, _, first = play.play(_scenario(), seed=SEED, rounds=ROUNDS, record=(0,))
    _, arrays, second = play.play(_scenario(), seed=SEED, rounds=ROUNDS, record=(1,), timings=timings)
    assert timings["compile"] == 0.0
    assert (list(first), list(second)) == ([0], [1])
    for r, record in ((0, first[0]), (1, second[1])):
        np.testing.assert_allclose(record["positions"][-1], arrays["positions_at_end"][r], rtol=1e-3, atol=0.5)
    assert first[0]["positions"][-1].tobytes() != second[1]["positions"][-1].tobytes()
    # Another number of recorded rounds is another program.
    _, _, both = play.play(_scenario(), seed=SEED, rounds=ROUNDS, record=(0, 1))
    assert {r: record["positions"].tobytes() for r, record in both.items()} == {
        0: first[0]["positions"].tobytes(),
        1: second[1]["positions"].tobytes(),
    }


def test_a_record_file_of_another_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    records.write_npz(path, {"schema": np.asarray("sim_other"), "version": np.asarray(3, dtype=np.int16)})
    with pytest.raises(WorkloadError):
        records.read_record(path)


def _work(monkeypatch: pytest.MonkeyPatch, rounds: int, record: tuple[int, ...]) -> tuple[list[tuple[int, int]], int]:
    """What `play.play` makes the simulator do: the rounds and the loop passes of each batch it runs, and how many
    single ticks it steps from the host. Counts, not seconds: a busy machine does not change them."""
    batches: list[tuple[int, int]] = []
    steps = 0
    run, step = JaxBatch.run, JaxBatch.step

    def counted_run(self: JaxBatch, *args: Any, **kwargs: Any) -> Any:
        frames = run(self, *args, **kwargs)
        batches.append((len(self.alive), self.loop_passes))
        return frames

    def counted_step(self: JaxBatch, *args: Any, **kwargs: Any) -> Any:
        nonlocal steps
        steps += 1
        return step(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(JaxBatch, "run", counted_run)
        patch.setattr(JaxBatch, "step", counted_step)
        play.play(_scenario(), seed=SEED, rounds=rounds, record=record)
    return batches, steps


def test_play_runs_all_its_rounds_as_one_batch_that_ends_with_its_last_round(monkeypatch: pytest.MonkeyPatch) -> None:
    batches, steps = _work(monkeypatch, 4, ())
    _, arrays, _ = play.play(_scenario(), seed=SEED, rounds=4)
    assert batches == [(4, round(float(arrays["ended_at"].max()) / TICK))]
    assert steps == 0


def test_recording_a_few_rounds_plays_no_more_than_the_same_batch_without(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _work(monkeypatch, 4, (0, 3)) == _work(monkeypatch, 4, ())


def test_play_reports_the_bench_summary() -> None:
    rounds = 64
    document, arrays, _ = play.play(_scenario(), seed=SEED, rounds=rounds)
    results = RoundResults(arrays["outcome"], arrays["ended_at"], arrays["stage_done"])
    assert document["summary"]["objectives_per_round"] == summarize(results).objectives_per_round
    assert document["summary"]["seconds_per_objective"] == summary_block(summarize(results))["seconds_per_objective"]
    wins = int((arrays["outcome"] == OUTCOMES.index("attackers_win")).sum())
    assert document["summary"]["attackers_win_rate"] == wins / rounds
    assert document["schema"] == {"name": "sim_play", "version": 6}
    assert document["rounds"] == rounds


def test_the_same_seed_gives_the_same_summary_record_and_result_bytes(tmp_path: Path) -> None:
    outputs = []
    for name in ("a", "b"):
        data = _run(tmp_path / name, "1")
        files = sorted((tmp_path / name).iterdir())
        outputs.append((data, [(f.name, f.read_bytes()) for f in files]))
    assert outputs[0] == outputs[1]
    assert [name for name, _ in outputs[0][1]] == ["out.npz", "out.round-1.npz"]
    with np.load(tmp_path / "a" / "out.npz") as loaded:
        assert sorted(loaded.files) == [
            "alive_at_end",
            "ended_at",
            "flags",
            "outcome",
            "positions_at_end",
            "stage_done",
            "team",
        ]


def test_the_gif_has_one_frame_for_each_step_at_the_requested_size(tmp_path: Path) -> None:
    scenario = _scenario()
    gif = tmp_path / "out.gif"
    play.run(scenario, seed=SEED, rounds=2, replay=gif, record_base=tmp_path / "out", size=200, step=7)
    ticks = len(records.read_record(tmp_path / "out.round-0.npz")["stage"])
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
    play.run(_scenario(), seed=SEED, rounds=ROUNDS, replay=video, record_base=tmp_path / "out", size=128, step=10)
    ticks = len(records.read_record(tmp_path / "out.round-0.npz")["stage"])
    reader = imageio.get_reader(str(video))
    frames = list(reader.iter_data())
    reader.close()
    assert len(frames) == len({*range(0, ticks, 10), ticks - 1})
    assert frames[0].shape[1] == 128
    assert frames[0].shape[0] % 2 == 0


@pytest.mark.parametrize("text", ["", "x", "-1", "3"])
def test_bad_record_rounds_are_refused(text: str) -> None:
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
    assert json.loads(out.read_bytes())["schema"] == {"name": "sim_play", "version": 6}
    assert (tmp_path / "summary.npz").stat().st_size > 0
    assert (tmp_path / "summary.round-0.npz").stat().st_size > 0
    assert gif.stat().st_size > 0


def test_a_replay_file_with_another_suffix_is_refused(tmp_path: Path) -> None:
    with pytest.raises(WorkloadError):
        play.run(_scenario(), seed=1, rounds=1, replay=tmp_path / "x.avi")


@functools.cache
def _record() -> dict[str, Any]:
    return play.play(_scenario(), seed=SEED, rounds=ROUNDS, record=(0,))[2][0]


def _frame() -> Image.Image:
    return next(render.iter_frames(_scenario().sim_map, _record(), size=400, step=1000))


def test_a_wide_map_fills_the_frame_width_without_stretching() -> None:
    image = _frame()
    area = {render.AREA_FILL, render.AREA_EDGE}
    pixels = image.load()
    assert pixels is not None
    legend_top = image.size[1] - render.LEGEND_BAND
    points = [(x, y) for y in range(legend_top) for x in range(image.size[0]) if pixels[x, y] in area]
    width = max(x for x, _ in points) - min(x for x, _ in points) + 1
    depth = max(y for _, y in points) - min(y for _, y in points) + 1
    assert width >= 0.9 * image.size[0]
    assert width / depth == pytest.approx(10.0, rel=0.05)  # the map is ten times as wide as deep


def test_every_frame_shows_the_legend_colours() -> None:
    image = _frame()
    legend = image.crop((0, image.size[1] - render.LEGEND_BAND, image.size[0], image.size[1]))
    colours = {c for _, c in legend.getcolors(maxcolors=1 << 20) or []}
    for colour in (*render.TEAM_COLOURS, render.DEAD_COLOUR, *render.OBJECTIVE_COLOURS):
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
    for phase in ("device", "simulate", "compile", "run", "summarise", "record", "render"):
        assert phase in line


def test_play_splits_the_simulate_time_into_compile_and_run() -> None:
    clear_loop_cache()
    first: dict[str, float] = {}
    play.play(_scenario(), seed=SEED, rounds=ROUNDS, timings=first)
    again: dict[str, float] = {}
    play.play(_scenario(), seed=SEED + 1, rounds=ROUNDS, timings=again)
    for timings in (first, again):
        assert timings["compile"] + timings["run"] == pytest.approx(timings["simulate"])
        assert timings["run"] > 0.0
    assert first["compile"] > 0.0
    assert again["compile"] == 0.0


def test_bench_plays_the_rounds_play_plays() -> None:
    rounds = 4
    record, _ = measure(_scenario(), "jax", seed=SEED, rounds=rounds, batch_size=2)
    document, _, _ = play.play(_scenario(), seed=SEED, rounds=rounds)
    assert record["rounds"] == rounds
    assert record["summary"] == {k: document["summary"][k] for k in ("objectives_per_round", "seconds_per_objective")}


def test_play_rounds_plays_the_rounds_from_its_first_round_as_play_does() -> None:
    # On this map with three agents a side, rounds 0 and 1 end apart from rounds 2 and 3.
    scenario = objective_scenario(load_sim_map(FIXTURE_BSP), 3, 3, time_limit=60.0)
    _, arrays, _ = play.play(scenario, seed=SEED, rounds=2)
    first = play.play_rounds(scenario, seed=SEED, rounds=2, first_round=0)
    later = play.play_rounds(scenario, seed=SEED, rounds=2, first_round=2)
    np.testing.assert_array_equal(first.outcome, arrays["outcome"])
    np.testing.assert_array_equal(first.ended_at, arrays["ended_at"])
    np.testing.assert_array_equal(first.stage_done, arrays["stage_done"])
    assert not np.array_equal(later.ended_at, first.ended_at, equal_nan=True)


# In two against two the kills come in quick turns, so only a short stall flags several of these rounds.
STRICT = SanitySettings(stall_seconds=0.5, idle_seconds=1.0, camp_seconds=1.0)


def test_the_summary_carries_the_flags_and_a_normal_batch_is_not_suspect() -> None:
    document, arrays, records = play.play(_scenario(), seed=SEED, rounds=4, record_flagged_max=8)
    flags = document["flags"]
    assert flags["suspect"] is False
    assert flags["stall"] == {"rounds": 0, "share": 0.0, "round_ids": []}
    assert arrays["flags"].shape == (4, 4)
    assert records == {}


def test_a_suspect_batch_says_so_lists_its_rounds_and_records_the_first_flagged_ones(tmp_path: Path) -> None:
    data = play.run(
        _scenario(),
        seed=SEED,
        rounds=6,
        rounds_file=tmp_path / "out.npz",
        record_base=tmp_path / "out",
        sanity=STRICT,
        record_flagged_max=2,
    )
    document = json.loads(data)
    assert document["flags"]["suspect"] is True
    flagged = document["flags"]["stall"]["round_ids"]
    assert len(flagged) >= 3
    assert flagged == sorted(flagged)
    with np.load(tmp_path / "out.npz") as loaded:
        flags = loaded["flags"]
    first = np.flatnonzero(flags.any(axis=1))[:2].tolist()
    assert document["record_files"] == [f"out.round-{r}.npz" for r in first]
    record = records.read_record(tmp_path / f"out.round-{first[1]}.npz")
    assert record["flags"].any()
    assert record["flags"].tolist() == flags[first[1]].tolist()
    plain = play.run(_scenario(), seed=SEED, rounds=6, rounds_file=tmp_path / "p.npz", sanity=STRICT)
    assert json.loads(plain)["outcomes"] == document["outcomes"]
    assert (tmp_path / "p.npz").read_bytes() == (tmp_path / "out.npz").read_bytes()


def test_flagged_rounds_are_not_recorded_when_the_cap_is_zero(tmp_path: Path) -> None:
    data = play.run(_scenario(), seed=SEED, rounds=6, record_base=tmp_path / "out", sanity=STRICT, record_flagged_max=0)
    assert "record_files" not in json.loads(data)
    assert not list(tmp_path.glob("out.round-*"))


def test_the_replay_caption_names_the_flags_of_the_round(tmp_path: Path) -> None:
    def recorded(seconds: float) -> dict[str, Any]:
        """Round 0 with every limit at `seconds`."""
        limits = SanitySettings(stall_seconds=seconds, idle_seconds=seconds, camp_seconds=seconds)
        _, arrays, records = play.play(_scenario(), seed=SEED, rounds=1, record=(0,), sanity=limits)
        assert records[0]["flags"].tolist() == arrays["flags"][0].tolist()
        return records[0]

    # No round is as long as the first limit. With no time allowed, a bot that has not reacted yet stalls.
    assert not recorded(1e6)["flags"].any()
    assert recorded(0.0)["flags"][0]


def _play_command(folder: Path, *seed: str) -> tuple[bytes, bytes, str]:
    folder.mkdir()
    target = write_sim_map(corridor_map(), folder)
    out = folder / "play.json"
    args = ["sim", "play", str(target), "--rounds", "2", "--agents", "2", "--time-limit", "30", "--out", str(out)]
    assert main([*args, "--record-flagged-max", "0", *seed]) == 0
    return out.read_bytes(), out.with_suffix(".npz").read_bytes(), str(json.loads(out.read_bytes())["seed"])


def test_without_a_seed_the_command_draws_one_records_it_and_that_seed_plays_the_same_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    summary, rounds, seed = _play_command(tmp_path / "drawn")
    assert 0 <= int(seed) < 2**32
    assert f"play: seed {seed}; " in capsys.readouterr().err
    assert _play_command(tmp_path / "given", "--seed", seed) == (summary, rounds, seed)


def test_two_drawn_seeds_differ() -> None:
    # Equal draws from the system's entropy have a chance of 1 in 2**32.
    assert play.draw_seed() != play.draw_seed()


@pytest.mark.parametrize(("seed", "accepted"), [(0, True), (2**32 - 1, True), (2**32, False), (-1, False)])
def test_the_seed_must_fit_in_32_bits(seed: int, accepted: bool) -> None:
    if accepted:
        play.check_seed(seed)
    else:
        with pytest.raises(WorkloadError, match="seed"):
            play.check_seed(seed)


def test_the_command_refuses_a_seed_of_2_to_the_32(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = write_sim_map(corridor_map(), tmp_path)
    assert main(["sim", "play", str(target), "--rounds", "1", "--seed", str(2**32)]) == 1
    assert "the seed must be from 0 to 4294967295" in capsys.readouterr().err


def test_the_summary_records_each_agents_level0_knobs_and_repeats_byte_for_byte() -> None:
    base = _scenario()
    knobs = tuple(Level0Knobs(reaction_time=0.2 + 0.1 * i, aim_spread=1.0 + i, tracking_lag=0.05 * i) for i in range(4))
    scenario = replace(base, level0=knobs)
    first, _, _ = play.play(scenario, seed=SEED, rounds=ROUNDS)
    second, _, _ = play.play(scenario, seed=SEED, rounds=ROUNDS)
    assert json.dumps(first, sort_keys=True).encode() == json.dumps(second, sort_keys=True).encode()
    assert first["level0"] == [k.as_dict() for k in knobs]
    default = _default_play()[0]
    assert default["level0"] == [Level0Knobs(reaction_time=base.params.reaction_time).as_dict()] * 4


def test_no_agent_is_hit_before_its_reaction_time() -> None:
    slow = replace(_scenario(), level0=(Level0Knobs(reaction_time=1000.0),) * 4)
    _, arrays, _ = play.play(slow, seed=SEED, rounds=ROUNDS)
    fast = _default_play()[1]
    assert arrays["alive_at_end"].all()
    assert not fast["alive_at_end"].all()


def test_a_scenario_needs_knobs_for_every_agent_or_none() -> None:
    with pytest.raises(WorkloadError):
        replace(_scenario(), level0=(Level0Knobs(),))
