"""Playing the fit maps of each team-size group together gives the rounds and losses of the per-map fit."""

from __future__ import annotations

import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import mapgen.sim.calibrate as calibrate_module
from mapgen.analyze.output import dumps
from mapgen.sim.calibrate import (
    FIT_SEED,
    PARAMETERS,
    MapInput,
    _prepare_many,
    fit_loss,
    grouped_chunk,
    load_inputs,
    play_grouped,
    simulate_many,
    team_groups,
)
from mapgen.sim.calibrate_timing import set_timing_command_buffers, time_grouped_fit
from mapgen.sim.jaxbatch import loop_bytes, next_power_of_two
from mapgen.sim.xlaflags import COMMAND_BUFFER_KINDS
from mapgen_trace.record import RoundRecord
from tests.sim.jax_support import corridor_map, wide_corridor_map
from tests.sim.test_calibrate import build, write_run

FIXTURE = Path(__file__).parent.parent / "fixtures" / "fixture_checkpoint"
SPREAD = {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}


@pytest.fixture
def room_for_every_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plans that size a grouped loop say that it needs nothing. The real ones compile the loop for 2 and for 4
    candidates, which a test that plays its whole population at once does not use. The tests of the sizes keep them."""
    monkeypatch.setattr(calibrate_module, "grouped_plan", lambda *args, **kwargs: 0)


@pytest.fixture(scope="module")
def fixture_maps(tmp_path_factory: pytest.TempPathFactory) -> list[MapInput]:
    """The checkpoint fixture map, a two-lane map and two corridors built in code, 2 against 2, and the two-lane map
    once more 3 against 2."""
    root = tmp_path_factory.mktemp("grouped")
    corpus, engine = root / "corpus", root / "engine"
    folder = corpus / FIXTURE.name
    folder.mkdir(parents=True)
    for suffix in (".bsp", ".nav", ".txt"):
        shutil.copy(FIXTURE / f"{FIXTURE.name}{suffix}", folder)
    for run in ("run-1", "run-2"):
        write_run(engine, FIXTURE.name, run, 2, capture=None, shift=0.0)
    checkpoint = load_inputs(engine, corpus, cache_dir=root / "cache")[0]
    lanes = build(root / "lanes")[1]
    larger = replace(lanes, name="lanes_three", attackers=3)
    # Two corridors of the same shapes and other geometry: their tables differ, so the loop stacks them.
    corridors = [
        replace(lanes, name=name, sim_map=replace(sim, map_name=name))
        for name, sim in (("corridor", corridor_map()), ("wide_corridor", wide_corridor_map()))
    ]
    return [checkpoint, larger, lanes, corridors[0], corridors[1]]


def _without_checkpoint(maps: list[MapInput]) -> list[MapInput]:
    """The built-in maps only: the checkpoint map is the slowest to play and adds no case the others lack."""
    return [m for m in maps if m.name != FIXTURE.name]


def _population() -> np.ndarray:
    return np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.9)])


def _bytes(records: list[list[RoundRecord]]) -> bytes:
    return dumps({"candidates": [[asdict(r) for r in rounds] for rounds in records]})


def test_the_fit_maps_are_grouped_by_their_team_sizes_in_the_fit_order(fixture_maps: list[MapInput]) -> None:
    groups = team_groups(fixture_maps)
    assert [teams for teams, _ in groups] == [(2, 2), (3, 2)]
    assert [m.name for m in groups[0][1]] == [m.name for i, m in enumerate(fixture_maps) if i != 1]
    assert [m.name for m in groups[1][1]] == [fixture_maps[1].name]


@pytest.mark.timeout(300)
@pytest.mark.usefixtures("room_for_every_candidate")
def test_each_map_of_a_grouped_loop_plays_the_rounds_it_plays_alone(fixture_maps: list[MapInput]) -> None:
    # Each loop and each map played alone compiles for seconds, so the other team size stays out of this test.
    fixture_maps = [m for m in _without_checkpoint(fixture_maps) if m.name != "lanes_three"]
    vectors = list(_population())
    programs: list[dict[str, object]] = []
    grouped = play_grouped(fixture_maps, vectors, rounds=1, seed=3, programs=programs)
    for m in fixture_maps:
        alone = simulate_many(m, vectors, rounds=1, seed=3)
        assert _bytes(grouped[m.name]) == _bytes(alone), m.name
    assert len({_bytes(grouped[m.name]) for m in fixture_maps}) >= 2
    # The corridors share a loop, so fewer loops play than maps, and every map is played once.
    played = [name for p in programs for name in p["maps"]]  # ty: ignore[not-iterable]
    assert sorted(played) == sorted(m.name for m in fixture_maps)
    assert len(programs) < len(fixture_maps)
    shared = {tuple(cast(list[str], p["maps"])) for p in programs}
    assert ("corridor", "wide_corridor") in shared
    for p in programs:
        for areas, padded in (s["areas"] for s in p["shapes"].values()):  # ty: ignore[missing-attribute]
            assert padded == next_power_of_two(areas)


@pytest.mark.usefixtures("room_for_every_candidate")
def test_the_grouped_fit_loss_is_identical_to_the_per_map_fit_loss(fixture_maps: list[MapInput]) -> None:
    fixture_maps = _without_checkpoint(fixture_maps)
    spreads = {m.name: SPREAD for m in fixture_maps}
    population = _population().T
    per_map = fit_loss(fixture_maps, spreads, rounds=1, seed=2, chunk=3, concurrency=1)(population)
    grouped = fit_loss(fixture_maps, spreads, rounds=1, seed=2, grouped=True)(population)
    assert per_map.tobytes() == grouped.tobytes()
    assert len(set(per_map.tolist())) == 2


@pytest.mark.usefixtures("room_for_every_candidate")
@pytest.mark.parametrize("fit_rounds", [1, 2])
def test_the_timing_reports_each_fit_rounds_value_its_loops_and_the_team_size_groups(
    fixture_maps: list[MapInput], fit_rounds: int
) -> None:
    maps = [m for m in fixture_maps if m.name in {"lanes_three", "corridor"}]
    document = time_grouped_fit(maps, fit_rounds=(fit_rounds,), population=1)
    assert document["schema"] == {"name": "sim-calibration-grouped-timing", "version": 2}
    assert document["team_size_groups"] == 2
    assert document["candidates"] == len(PARAMETERS)
    runs = cast(list[dict[str, Any]], document["runs"])
    assert [r["fit_rounds"] for r in runs] == [fit_rounds]
    for run in runs:
        assert run["loop_programs"] == 2
        assert [p["maps"] for p in run["programs"]] == [["lanes_three"], ["corridor"]]
        assert [p["rounds"] for p in run["programs"]] == [run["fit_rounds"]] * 2
        assert run["grouped_seconds"] > 0
        assert run["per_map_seconds"] is None


@pytest.mark.parametrize(
    ("existing", "enabled", "gpu", "expected"),
    [
        ("", True, False, ""),
        ("", True, True, f"--xla_gpu_enable_command_buffer={COMMAND_BUFFER_KINDS}"),
        ("", False, False, "--xla_gpu_enable_command_buffer="),
        ("", False, True, "--xla_gpu_enable_command_buffer="),
        ("--a=1", False, True, "--a=1 --xla_gpu_enable_command_buffer="),
        ("--xla_gpu_enable_command_buffer=FUSION", False, True, "--xla_gpu_enable_command_buffer=FUSION"),
        ("--xla_gpu_enable_command_buffer=FUSION", True, True, "--xla_gpu_enable_command_buffer=FUSION"),
    ],
)
def test_command_buffers_are_turned_off_only_when_asked_and_a_set_flag_is_kept(
    existing: str, enabled: bool, gpu: bool, expected: str
) -> None:
    environ = {"XLA_FLAGS": existing}
    assert set_timing_command_buffers(enabled, environ, gpu=gpu) == expected
    assert environ["XLA_FLAGS"] == expected


def _padded_plan(members: list[MapInput], vectors: list[np.ndarray], candidates: int) -> int:
    """The memory XLA plans for the loop that plays the first `candidates` vectors on each of `members`, on the
    padded shapes the grouped loops play."""
    batches = [
        p.batch
        for m in members
        for p in _prepare_many(m, vectors[:candidates], rounds=1, seed=FIT_SEED, bucket=next_power_of_two)
    ]
    return loop_bytes(batches)


def _five() -> list[np.ndarray]:
    return [np.array([lo + (hi - lo) * share for _, lo, hi in PARAMETERS]) for share in (0.1, 0.3, 0.5, 0.7, 0.9)]


@pytest.mark.timeout(300)
@pytest.mark.parametrize("offset", [-1, 0])
def test_a_grouped_loop_plays_the_largest_chunk_whose_padded_plan_fits_the_budget(
    fixture_maps: list[MapInput], offset: int
) -> None:
    maps = [m for m in fixture_maps if m.name == "corridor"]
    vectors = _five()
    # Just under the plan for 4 candidates, 2 candidates fit and 4 do not; at that plan, 4 fit.
    budget = _padded_plan(maps, vectors, 4) + offset
    programs: list[dict[str, object]] = []
    play_grouped(maps, vectors, rounds=1, seed=FIT_SEED, programs=programs, budget=lambda: budget)
    assert programs
    sizes = [5, 4, 2, 1]
    for p in programs:
        candidates = cast(int, p["candidates"])
        assert cast(int, p["planned_bytes"]) <= budget
        larger = sizes[sizes.index(candidates) - 1]
        assert _padded_plan(maps, vectors, larger) > budget, candidates


@pytest.mark.parametrize(("base", "each"), [(0, 100), (1000, 100), (5000, 7), (300, 1000)])
@pytest.mark.parametrize("population", [1, 2, 3, 5, 8, 20])
def test_a_grouped_chunk_fits_the_budget_and_the_next_size_does_not(base: int, each: int, population: int) -> None:
    def plan(n: int) -> int:
        return base + n * each

    sizes = [population] + [1 << k for k in range(6, -1, -1) if 1 << k < population]
    for free in range(0, plan(population) + 2 * each, max(each // 3, 1)):
        chunk = grouped_chunk(free, plan(2), plan(4), population)
        assert chunk in sizes
        if chunk > 1:
            assert plan(chunk) <= free
        if chunk < population:
            assert plan(sizes[sizes.index(chunk) - 1]) > free


def test_a_grouped_chunk_never_grows_past_the_previous_one() -> None:
    assert grouped_chunk(10**9, 200, 400, 20, previous=4) == 4


@pytest.mark.timeout(300)
def test_the_per_map_comparison_of_a_timing_run_is_sized_from_the_budget(
    fixture_maps: list[MapInput], capsys: pytest.CaptureFixture[str]
) -> None:
    maps = [m for m in fixture_maps if m.name == "corridor"]
    capsys.readouterr()
    document = time_grouped_fit(maps, fit_rounds=(1,), population=1, per_map=True, budget=lambda: 1)
    lines = [line for line in capsys.readouterr().err.splitlines() if "fit: corridor candidates" in line]
    assert cast(list[dict[str, Any]], document["runs"])[0]["per_map_seconds"] is not None
    assert len(lines) == len(PARAMETERS)
    assert all("(chunk of 1," in line for line in lines)
