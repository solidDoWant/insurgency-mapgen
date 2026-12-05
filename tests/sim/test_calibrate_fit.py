"""The calibration fit: chunking, memory budgets, parallel scoring and warm starts, on a map built in code."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

import mapgen.sim.calibrate as calibrate_module
from mapgen.analyze.output import dumps
from mapgen.sim.calibrate import (
    PARAMETERS,
    CalibrationError,
    MapInput,
    calibrate,
    fit_loss,
    load_engine_runs,
    next_estimate,
    simulate,
    simulate_many,
)
from mapgen.sim.jaxbatch import clear_loop_cache, loop_traces
from tests.sim.test_calibrate import FIT_CHUNK, NAMES, _candidates, build, write_run


def test_the_fit_reads_the_first_game_round_of_each_engine_round(tmp_path: Path) -> None:
    write_run(tmp_path, "m", "run-1", 1, capture=30.0, shift=0.0)
    path = tmp_path / "m" / "run-1" / "summary.json"
    document = json.loads(path.read_text())
    document["rounds"][0]["game_rounds"] = [
        {"minutes": 0.5, "captures": [{"stage": 0, "t": 20.0}]},
        {"minutes": 0.5, "captures": [{"stage": 0, "t": 4.0}]},
    ]
    path.write_text(json.dumps(document))
    runs, _, _ = load_engine_runs(tmp_path, "m", 1)
    record = runs[0].rounds[0]
    assert record.objective_seconds == (20.0,)


def _plugin_line(second: int, event: str) -> str:
    return f"L 12/02/2026 - 10:{second // 60:02d}:{second % 60:02d}: mapgen_telemetry {event}"


def _positions(second: int, t: float) -> list[str]:
    return [
        _plugin_line(second, f"pos uid={uid} team={team} x=50.0 y=100.0 z=0.0 t={t:.2f}")
        for uid, team in ((1, 2), (3, 3))
    ]


def _win(second: int, team: str) -> str:
    return f'L 12/02/2026 - 10:{second // 60:02d}:{second % 60:02d}: Team "#Team_{team}" triggered "Round_Win"'


def test_each_complete_game_round_of_the_server_log_is_a_round_of_its_own(tmp_path: Path) -> None:
    write_run(tmp_path, "m", "run-1", 1, capture=None, shift=0.0)
    folder = tmp_path / "m" / "run-1"
    # The game restarts once at map start. The attackers take two objectives and lose; the game restarts, they take
    # the first one and lose again; the game restarts and the time limit cuts the third game round off.
    log = [
        _plugin_line(0, "stage_start i=0"),
        _plugin_line(0, "stage_start i=0"),
        *_positions(2, 5.0),
        _plugin_line(10, "captured i=0 team=2 t=40.00"),
        _plugin_line(11, "stage_start i=1"),
        _plugin_line(30, "captured i=1 team=2 t=100.00"),
        _win(40, "Insurgent"),
        _plugin_line(45, "stage_start i=0"),
        *_positions(47, 5.0),
        _plugin_line(50, "captured i=0 team=2 t=20.00"),
        _win(60, "Insurgent"),
        _plugin_line(65, "stage_start i=0"),
        *_positions(67, 5.0),
        _plugin_line(70, "captured i=0 team=2 t=30.00"),
    ]
    (folder / "server-logs.log").write_text("\n".join(log) + "\n")
    path = folder / "summary.json"
    document = json.loads(path.read_text())
    document["rounds"][0].update(
        minutes=4.0,
        timescale=4,
        captures=[{"stage": 0, "t": 40.0}, {"stage": 1, "t": 100.0}, {"stage": 0, "t": 20.0}, {"stage": 0, "t": 30.0}],
    )
    path.write_text(json.dumps(document))
    runs, _, _ = load_engine_runs(tmp_path, "m", 3)
    # The first game round ended 40 wall seconds in at timescale 4, so its third objective was open for 160 - 100
    # game seconds; the second took one objective. The cut-off third game round is no sample.
    assert [r.objective_seconds for r in runs[0].rounds] == [(40.0, 60.0), (20.0,)]
    assert runs[0].rounds[0].censored_seconds == pytest.approx(60.0, abs=0.6)


def test_the_report_phase_logs_a_line_for_each_map_and_each_chunk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calibrate(
        build(tmp_path),
        rounds=5,
        fit_rounds=2,
        max_iterations=1,
        population=2,
        held_out=2,
        report_chunk=2,
        fit_chunk=FIT_CHUNK,
    )
    lines = capsys.readouterr().err.splitlines()
    for name in NAMES:
        assert sum(f"playing {name} " in line for line in lines) == 1
        for span in ("1-2", "3-4", "5-5"):
            assert sum(f"{name} rounds {span} of 5" in line for line in lines) == 1


def test_the_fit_loss_is_identical_for_any_fit_chunk_size(tmp_path: Path) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.5, 0.9)]).T

    def run(chunk: int) -> list[float]:
        return [float(v) for v in fit_loss(maps, spreads, rounds=2, seed=2, chunk=chunk)(population)]

    # The fit's search sees only these losses, so equal losses give the same report. Chunks of 1, of 2 (2 and 1)
    # and the whole population.
    assert run(1) == run(2) == run(3)


def test_a_short_last_batch_reuses_the_loop_of_the_full_batches_and_keeps_the_losses(tmp_path: Path) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.5, 0.9)]).T
    clear_loop_cache()
    before = loop_traces()
    # Batches of 2 and 1 candidates: the short one is filled up to 2.
    split_up = [float(v) for v in fit_loss(maps, spreads, rounds=2, seed=2, chunk=2)(population)]
    assert loop_traces() - before == len(maps)
    whole = [float(v) for v in fit_loss(maps, spreads, rounds=2, seed=2, chunk=3)(population)]
    assert split_up == whole
    assert len(set(whole)) == 3


def test_each_compile_of_the_fit_logs_a_line_before_and_after_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    clear_loop_cache()
    capsys.readouterr()
    fit_loss(maps, spreads, rounds=2, seed=2, chunk=2)(np.array(_candidates()).T)
    lines = [line.split("] ", 1)[1] for line in capsys.readouterr().err.splitlines()]
    compiles = [i for i, line in enumerate(lines) if line.startswith("calibrate: compiling ")]
    assert [lines[i] for i in compiles] == [f"calibrate: compiling {m.name}" for m in maps]
    # Compiles can run in parallel, so a map's line after its compile is the next one that names it.
    for i, m in zip(compiles, maps, strict=True):
        after = next(line for line in lines[i + 1 :] if line.startswith(f"calibrate: compiled {m.name} "))
        assert re.fullmatch(rf"calibrate: compiled {m.name} in \d+\.\ds(, peak RSS \d+ MiB)?", after)


def test_the_fit_sizes_each_chunk_from_the_budget_read_before_it_and_logs_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:2]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.3, 0.5, 0.7, 0.9)])
    # What the fit estimates for each candidate of the population, read before any batch is played.
    one = calibrate_module.candidate_estimate(maps[0], list(population), rounds=2, seed=2)
    reads: list[int] = []

    def budget() -> int:
        reads.append(1)
        return 2 * one + 1

    # Counts only the budget reads of the batches; compiling ahead reads it too.
    loss = fit_loss(maps, spreads, rounds=2, seed=2, budget=budget, compile_ahead=False)
    capsys.readouterr()
    loss(population.T)
    lines = [line for line in capsys.readouterr().err.splitlines() if f"fit: {maps[0].name} candidates" in line]
    spans = [line.split("candidates ")[1].split(" of 5")[0].split("-") for line in lines]
    assert spans[0] == ["1", "2"]
    assert [int(a) for a, _ in spans[1:]] == [int(b) + 1 for _, b in spans[:-1]]
    assert spans[-1][1] == "5"
    assert "chunk of 2" in lines[0]
    assert f"budget {(2 * one + 1) // 2**20} MiB" in lines[0]
    assert f"{one // 2**20} MiB per candidate estimated" in lines[0]
    assert len(reads) == len(lines)
    assert all("peak RSS " in line and line.endswith(" MiB") for line in lines)
    assert all(re.search(r"loop passes \d+, exact chunks \d+ \((\d+\.\d%|n/a)\), peak RSS", line) for line in lines)


@pytest.mark.parametrize(("candidates_held", "expected_first"), [(4, 4), (3, 2)])
def test_no_fit_batch_holds_more_candidates_than_the_budget_holds_at_the_estimate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], candidates_held: int, expected_first: int
) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.3, 0.5, 0.7, 0.9)])
    ones = {m.name: calibrate_module.candidate_estimate(m, list(population), rounds=2, seed=2) for m in maps}
    larger = max(ones, key=lambda name: ones[name])
    # Room for exactly `candidates_held` candidates of the larger map at its estimate, and not for one more.
    budget = candidates_held * ones[larger] + (ones[larger] - 1)
    loss = fit_loss(maps, spreads, rounds=2, seed=2, budget=lambda: budget)
    capsys.readouterr()
    loss(population.T)
    lines = [line for line in capsys.readouterr().err.splitlines() if " candidates " in line and "chunk of " in line]
    sizes = {
        m.name: [int(line.split("chunk of ")[1].split(",")[0]) for line in lines if f"fit: {m.name} " in line]
        for m in maps
    }
    # The larger map's first batch is what the budget holds, snapped down to a power of two; every batch of
    # every map is the whole population or a power of two, and holds no more than the budget holds.
    assert sizes[larger][0] == expected_first
    for name, taken in sizes.items():
        assert all(size == 5 or size & (size - 1) == 0 for size in taken)
        assert all(size <= max(1, budget // ones[name]) for size in taken)


def test_a_map_is_released_only_when_the_budget_cannot_also_hold_the_next_map(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array(_candidates()).T
    # The second map is not played yet when the first is scored, so it needs what XLA plans for its loop with
    # the population's estimate for each of its candidates.
    each = calibrate_module.candidate_estimate(maps[1], list(population.T), rounds=2, seed=2)
    needed = each * population.shape[1]

    def first_scored(budget: int) -> str:
        fit_loss(maps, spreads, rounds=2, seed=2, budget=lambda: budget)(population)
        lines = capsys.readouterr().err.splitlines()
        return next(line for line in lines if f"fit: {maps[0].name} scored, " in line)

    assert f"fit: {maps[0].name} scored, kept, " in first_scored(needed)
    assert f"fit: {maps[0].name} scored, released, " in first_scored(needed - 1)


def test_the_loss_is_identical_whether_each_map_is_released_or_kept(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array(_candidates()).T
    kept = fit_loss(maps, spreads, rounds=2, seed=2, chunk=2, budget=lambda: 2**60)(population)
    traces = loop_traces()
    again = fit_loss(maps, spreads, rounds=2, seed=2, chunk=2, budget=lambda: 2**60)(population)
    # With room for every map, their loops were kept and nothing compiled again.
    assert loop_traces() == traces
    released = fit_loss(maps, spreads, rounds=2, seed=2, chunk=2, budget=lambda: 1)(population)
    assert [float(v) for v in released] == [float(v) for v in kept] == [float(v) for v in again]
    # With no room, each map's loops were dropped after it, so the released run compiled them again.
    assert loop_traces() > traces
    lines = capsys.readouterr().err.splitlines()
    assert all(sum(f"fit: {m.name} scored, " in line and " MiB in use" in line for line in lines) == 3 for m in maps)


def test_the_fit_losses_are_identical_when_its_loops_are_compiled_ahead_in_parallel_or_when_they_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.5, 0.9)]).T
    clear_loop_cache()
    lazy = fit_loss(maps, spreads, rounds=2, seed=2, budget=lambda: 2**60, compile_ahead=False)(population)
    clear_loop_cache()
    jax.clear_caches()  # type: ignore[no-untyped-call]
    capsys.readouterr()
    ahead = fit_loss(maps, spreads, rounds=2, seed=2, budget=lambda: 2**60)(population)
    assert [float(v) for v in ahead] == [float(v) for v in lazy]
    assert len({float(v) for v in ahead}) == 3
    lines = [line.split("] ", 1)[1] for line in capsys.readouterr().err.splitlines()]
    first_played = next(i for i, line in enumerate(lines) if line.startswith("calibrate: fit: "))
    # Every map's loops (for one and two candidates, which give its estimate, and for its first batch) were
    # compiled before the first map played, and none when the maps ran. A map's loop of the same shapes as an
    # earlier one is not compiled again, so the count is a range.
    compiled = [i for i, line in enumerate(lines) if line.startswith("calibrate: compiled ")]
    assert 2 * len(maps) <= len(compiled) <= 3 * len(maps)
    assert all(i < first_played for i in compiled)
    assert any(line.startswith("calibrate: compile ahead: budget ") for line in lines[:first_played])


@pytest.mark.parametrize(
    ("cores", "budget", "needs", "expected"),
    [
        # The cores: two threads per map.
        (8, 2**60, [1, 1, 1, 1, 1, 1], 4),
        (9, 2**60, [1, 1, 1, 1, 1, 1], 4),
        (7, 2**60, [1, 1, 1, 1, 1, 1], 3),
        # The maps.
        (64, 2**60, [1, 1, 1], 3),
        # The memory, counted from the largest map: exactly the two largest fit, one byte less holds one.
        (64, 9 + 7, [3, 9, 7, 5], 2),
        (64, 9 + 7 - 1, [3, 9, 7, 5], 1),
        (64, 9 + 7 + 5, [3, 9, 7, 5], 3),
        # At least one, even when the largest map alone does not fit or a single core is left.
        (64, 1, [3, 9], 1),
        (1, 2**60, [1, 1], 1),
    ],
)
def test_the_fit_scores_as_many_maps_at_once_as_the_cores_the_maps_and_the_memory_allow(
    cores: int, budget: int, needs: list[int], expected: int
) -> None:
    chosen = calibrate_module.choose_fit_concurrency(cores=cores, map_threads=2, budget=budget, population_bytes=needs)
    assert chosen == expected


def _fit_run(
    maps: list[MapInput], concurrency: int | None, capsys: pytest.CaptureFixture[str]
) -> tuple[bytes, list[str]]:
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.5, 0.9)]).T
    capsys.readouterr()
    log = calibrate_module.FitLog()
    loss = fit_loss(maps, spreads, rounds=2, seed=2, chunk=2, budget=lambda: 2**60, log=log, concurrency=concurrency)
    values = loss(population)
    return values.tobytes(), [line.split("] ", 1)[1] for line in capsys.readouterr().err.splitlines()]


def test_the_fit_loss_and_its_log_are_identical_when_maps_are_scored_one_at_a_time_or_three_at_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:4]
    alone, alone_lines = _fit_run(maps, 1, capsys)
    together, together_lines = _fit_run(maps, 3, capsys)
    assert together == alone
    assert len(set(np.frombuffer(alone))) == 3

    def evaluations(lines: list[str]) -> list[str]:
        return [line.split(" in ")[0] for line in lines if line.startswith("calibrate: fit evaluation ")]

    assert evaluations(together_lines) == evaluations(alone_lines)
    assert len(evaluations(alone_lines)) == 3


def test_the_fit_logs_the_maps_it_scores_at_once_and_each_map_start_and_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:4]
    chosen_line = (
        r"calibrate: fit: scoring \d of 3 maps at once \(chosen; \d+ cores, 2 threads per map, "
        r"budget \d+ MiB, populations as estimate/measured, largest first \[\d+/-, \d+/-, \d+/-\] MiB\)"
    )
    for concurrency, expected in (
        (1, r"calibrate: fit: scoring 1 of 3 maps at once \(forced\)"),
        (3, r"calibrate: fit: scoring 3 of 3 maps at once \(forced\)"),
        (None, chosen_line),
    ):
        _, lines = _fit_run(maps, concurrency, capsys)
        chosen = [line for line in lines if line.startswith("calibrate: fit: scoring ")]
        assert len(chosen) == 1
        assert re.fullmatch(expected, chosen[0])
        for m in maps:
            started = lines.index(f"calibrate: fit: {m.name} started")
            ended = next(i for i, line in enumerate(lines) if line.startswith(f"calibrate: fit: {m.name} scored, "))
            assert lines.index(chosen[0]) < started < ended


def test_the_fit_refuses_to_score_fewer_than_one_map_at_a_time(tmp_path: Path) -> None:
    maps = build(tmp_path)[1:3]
    with pytest.raises(CalibrationError, match="at least one map"):
        fit_loss(maps, {}, rounds=2, seed=2, concurrency=0)


def test_the_calibrate_command_passes_the_maps_scored_at_once_to_the_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mapgen import cli  # noqa: PLC0415

    seen: dict[str, Any] = {}

    def fake_calibrate(inputs: Any, **options: Any) -> dict[str, object]:
        seen.update(options)
        raise CalibrationError("stop after the options were read")

    monkeypatch.setattr(cli, "load_inputs", lambda *_: [])
    monkeypatch.setattr(cli, "calibrate_maps", fake_calibrate)
    monkeypatch.setattr(cli, "set_parallel_codegen", lambda: None)
    engine = tmp_path / "engine"
    engine.mkdir()
    assert (
        cli.main(["sim", "calibrate", str(engine), "--out", str(tmp_path / "r.json"), "--fit-maps-at-once", "1"]) == 1
    )
    assert seen["fit_concurrency"] == 1
    assert cli.main(["sim", "calibrate", str(engine), "--out", str(tmp_path / "r.json")]) == 1
    assert seen["fit_concurrency"] is None


def test_the_routes_and_hold_tables_of_a_map_are_built_once_for_all_its_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mapgen.sim import jaxstock  # noqa: PLC0415
    from mapgen.sim.jaxscripted import attack_tables  # noqa: PLC0415

    item = build(tmp_path)[1]
    built = {"routes": 0, "holds": 0}
    real_routes, real_holds = attack_tables, jaxstock.stock_tables

    def routes(*args: Any) -> Any:
        built["routes"] += 1
        return real_routes(*args)

    def holds(*args: Any) -> Any:
        built["holds"] += 1
        return real_holds(*args)

    monkeypatch.setattr("mapgen.sim.jaxstock.attack_tables", routes)
    monkeypatch.setattr(jaxstock, "stock_tables", holds)
    jaxstock._tables_kept.clear()
    capsys.readouterr()
    candidates = _candidates()
    together = simulate_many(item, candidates, rounds=2, seed=3)
    simulate_many(item, candidates[:1], rounds=2, seed=3)
    assert built == {"routes": 1, "holds": 1}
    lines = capsys.readouterr().err
    assert re.search(r"calibrate: prepared 2 candidates of bravo in \d+\.\ds", lines)
    # The kept tables play the same rounds as tables built for the candidate alone.
    jaxstock._tables_kept.clear()
    alone = [simulate(item, vector, rounds=2, seed=3) for vector in candidates]
    assert [dumps({"records": [asdict(r) for r in records]}) for records in together] == [
        dumps({"records": [asdict(r) for r in records]}) for records in alone
    ]


def test_next_estimate_follows_the_measurement_times_the_margin_not_the_larger_plan() -> None:
    mib = 2**20
    # A plan of 959 MiB per candidate does not hold the estimate above 178 MiB measured, times 1.3.
    assert next_estimate(959 * mib, 178 * mib) == math.ceil(178 * mib * 1.3)
    # A batch under an earlier peak measures nothing: the estimate stays.
    assert next_estimate(500, 0) == 500


def test_fit_batches_are_sized_from_the_measured_memory_after_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:2]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array(
        [[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in np.linspace(0.05, 0.95, 20)]
    ).T
    plan, measured_each, budget = 125, 400, 2000
    # A fake plan of 125 B per candidate holds 16 of 20 candidates; a growth of 400 B per candidate (520 B with
    # the margin) holds 3 candidates, which snaps down to 2.
    monkeypatch.setattr(calibrate_module, "loop_bytes", lambda batches: plan * len(batches))
    monkeypatch.setattr(calibrate_module, "resident_bytes", lambda: 0)
    monkeypatch.setattr(calibrate_module, "peak_bytes", lambda: 0)
    sizes: list[int] = []
    real = calibrate_module._play_records

    def play(prepared):  # type: ignore[no-untyped-def]
        n = len(prepared)
        sizes.append(n)
        monkeypatch.setattr(calibrate_module, "peak_bytes", lambda: measured_each * n)
        return real(prepared)

    monkeypatch.setattr(calibrate_module, "_play_records", play)
    fit_loss(maps, spreads, rounds=2, seed=2, budget=lambda: budget, compile_ahead=False)(population)
    capsys.readouterr()
    # The first batch follows the plan (2000 // 125 = 16); the next follow the measurement (2000 // 520 = 3, so 2).
    assert sizes[0] == 16
    assert len(sizes) > 2
    assert sizes[1:] == [2] * (len(sizes) - 1)
    assert sum(sizes) == 20
