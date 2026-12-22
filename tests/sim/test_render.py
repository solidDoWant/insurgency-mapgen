"""`mapgen sim render`: frames equal the reference drawing, are repeatable, and `--all` renders a folder."""

from __future__ import annotations

import functools
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from mapgen.cli import main
from mapgen.sim import play, render
from mapgen.sim import record as records
from mapgen.sim.map import write_sim_map
from mapgen.sim.workload import objective_scenario
from tests.sim.jax_support import corridor_map
from tests.sim.reference_render import draw_frames

# One worker runs the module, so the plays its tests cache are made once.
pytestmark = pytest.mark.xdist_group("render")

SEED = 5


@functools.cache
def _recorded() -> tuple[Any, dict[str, Any]]:
    scenario = objective_scenario(corridor_map(), 3, 3, time_limit=60.0)
    # Round 0 is over within 2 s, too short to draw many frames. Round 1 lasts, and bots die in it.
    return scenario.sim_map, play.play(scenario, seed=SEED, rounds=2, record=(1,))[2][1]


def test_each_frame_equals_the_reference_drawing_of_its_tick() -> None:
    sim_map, record = _recorded()
    drawn = list(render.iter_frames(sim_map, record, size=300, step=10))
    reference = draw_frames(sim_map, record, size=300, step=10)
    assert len(drawn) == len(reference) > 3
    for a, b in zip(drawn, reference, strict=True):
        assert a.size == b.size
        assert a.tobytes() == b.tobytes()


def test_a_record_with_deaths_matches_the_reference_at_every_tick() -> None:
    sim_map, record = _recorded()
    assert (record["alive"][:-1] & ~record["alive"][1:]).any(), "the fixture round must have a death"
    drawn = list(render.iter_frames(sim_map, record, size=200, step=1))
    reference = draw_frames(sim_map, record, size=200, step=1)
    assert [f.tobytes() for f in drawn] == [f.tobytes() for f in reference]


def test_rendering_a_record_twice_gives_identical_frames() -> None:
    sim_map, record = _recorded()
    first = [f.tobytes() for f in render.iter_frames(sim_map, record, size=200, step=10)]
    assert first == [f.tobytes() for f in render.iter_frames(sim_map, record, size=200, step=10)]


def test_a_frame_takes_well_under_a_tenth_of_a_second_on_the_fixture_map() -> None:
    sim_map, record = _recorded()
    frames = frame_count = 0
    start = time.perf_counter()
    for _ in render.iter_frames(sim_map, record, size=1080, step=2):
        frames += 1
    elapsed = time.perf_counter() - start
    frame_count = frames
    assert frame_count > 10
    assert elapsed / frame_count < 0.1  # about 3 ms measured; the factor is generous for slow machines


def test_the_command_renders_every_record_of_a_folder(tmp_path: Path) -> None:
    sim_map, _ = _recorded()
    target = write_sim_map(sim_map, tmp_path)
    scenario = objective_scenario(sim_map, 3, 3, time_limit=60.0)
    play.run(
        scenario, seed=SEED, rounds=2, record_rounds="0,1", record_base=tmp_path / "out", rounds_file=tmp_path / "o.npz"
    )
    code = main(["sim", "render", "--map", str(target), "--all", str(tmp_path), "--size", "100", "--format", ".gif"])
    assert code == 0
    for n in (0, 1):
        video = tmp_path / f"out.round-{n}.gif"
        with Image.open(video) as image:
            ticks = len(records.read_record(records.record_path(tmp_path / "out", n))["stage"])
            assert getattr(image, "n_frames", 0) == len({*range(0, ticks, 5), ticks - 1})


def test_the_command_renders_named_records_into_one_video(tmp_path: Path) -> None:
    sim_map, _ = _recorded()
    target = write_sim_map(sim_map, tmp_path)
    play.run(
        objective_scenario(sim_map, 3, 3, time_limit=60.0),
        seed=SEED,
        rounds=2,
        record_rounds="0,1",
        record_base=tmp_path / "out",
    )
    records = [str(tmp_path / f"out.round-{n}.npz") for n in (0, 1)]
    video = tmp_path / "both.gif"
    assert main(["sim", "render", *records, "--map", str(target), "--out", str(video), "--size", "100"]) == 0
    assert video.stat().st_size > 0


def test_the_command_refuses_both_a_folder_and_a_record(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["sim", "render", "x.npz", "--map", "m.simmap.json", "--all", str(tmp_path)])
    assert code == 1
    assert "mapgen:" in capsys.readouterr().err


def test_an_empty_folder_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = write_sim_map(corridor_map(), tmp_path)
    assert main(["sim", "render", "--map", str(target), "--all", str(tmp_path)]) == 1
    assert "no record files" in capsys.readouterr().err
