"""The rounds the benchmark times: determinism, and the benchmark report."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim.bench import SCHEMA_NAME, SCHEMA_VERSION, benchmark_bytes, default_sweep, live_ticks
from mapgen.sim.play import play, play_rounds
from mapgen.sim.settings import ROUND_SERVER
from mapgen.sim.workload import RoundResults, WorkloadError, objective_scenario
from tests.sim.jax_support import corridor_map, corridor_scenario


def _play(seed: int, rounds: int, first_round: int = 0) -> RoundResults:
    return play_rounds(corridor_scenario(), seed=seed, rounds=rounds, first_round=first_round)


def _bytes(seed: int) -> bytes:
    results = _play(seed, 16)
    return results.outcome.tobytes() + results.ended_at.tobytes() + results.stage_done.tobytes()


def test_the_same_seed_gives_byte_identical_results_and_another_seed_differs() -> None:
    assert _bytes(5) == _bytes(5)
    assert _bytes(5) != _bytes(6)


def test_the_benchmark_report_has_the_fields() -> None:
    for backend in ("jax",):
        document = json.loads(
            benchmark_bytes(corridor_scenario(time_limit=30.0), backend, seed=1, rounds=2, batch_size=1, sweep=[1, 2])
        )
        assert document["schema"] == {"name": SCHEMA_NAME, "version": SCHEMA_VERSION}
        assert document["backend"] == backend
        assert document["batch_size"] == 1
        assert document["rounds"] == 2
        assert document["threads"] >= 1
        assert isinstance(document["device"], str)
        assert {"python", "numpy", "jax", "jaxlib"} <= set(document["versions"])
        assert document["rounds_per_minute"] > 0
        assert math.isfinite(document["rounds_per_minute"])
        assert [run["batch_size"] for run in document["sweep"]] == [1, 2]
        assert all(run["rounds_per_minute"] > 0 for run in document["sweep"])


def test_the_gpu_backend_refuses_to_run_without_a_cuda_device() -> None:
    if jax.devices()[0].platform in ("gpu", "cuda"):
        pytest.skip("this machine has a CUDA device")
    with pytest.raises(WorkloadError, match="CUDA"):
        benchmark_bytes(corridor_scenario(time_limit=30.0), "gpu", seed=1, rounds=2, batch_size=2, sweep=[])


def test_small_sweep_batches_play_at_most_sixteen_batches() -> None:
    document = json.loads(
        benchmark_bytes(corridor_scenario(time_limit=10.0), "jax", seed=1, rounds=40, batch_size=40, sweep=[1, 2, 40])
    )
    assert [run["rounds"] for run in document["sweep"]] == [16, 32, 40]


def test_the_gpu_sweep_starts_at_large_batches() -> None:
    assert default_sweep("jax-gpu") == (256, 1024, 4096, 16384)
    assert default_sweep("jax") == (1, 4, 16, 64, 256, 1024)


def test_progress_goes_to_stderr_and_the_report_stays_on_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    data = benchmark_bytes(corridor_scenario(time_limit=10.0), "jax", seed=1, rounds=4, batch_size=2, sweep=[])
    captured = capsys.readouterr()
    assert "batch 2: 4/4 rounds" in captured.err
    assert captured.out == ""
    assert json.loads(data)["rounds"] == 4


def test_a_batch_gives_the_same_outcome_end_time_and_stage_times_as_smaller_batches() -> None:
    large, small = 24, 8
    whole = _play(3, large)
    # The scenario must play real rounds, or equal results would prove nothing.
    assert float(np.nanmax(whole.ended_at)) > 5.0
    assert np.isfinite(whole.stage_done).any()
    for first in range(0, large, small):
        part = _play(3, small, first)
        end = first + small
        assert np.array_equal(part.outcome, whole.outcome[first:end])
        assert np.array_equal(part.ended_at, whole.ended_at[first:end], equal_nan=True)
        assert np.array_equal(part.stage_done, whole.stage_done[first:end], equal_nan=True)


def test_every_sweep_entry_reports_its_summary_and_live_ticks() -> None:
    scenario = corridor_scenario()
    agents = 7
    for backend in ("jax",):
        document = json.loads(benchmark_bytes(scenario, backend, seed=2, rounds=4, batch_size=2, sweep=[2, 4]))
        for entry in (document, *document["sweep"]):
            assert entry["summary"] is not None
            assert 0.0 <= entry["summary"]["objectives_per_round"] <= 3.0
            rounds = entry["rounds"]
            # A live round has at least one tick, and none has more than the time limit allows.
            assert rounds <= entry["live_round_ticks"] <= rounds * 2400
            assert entry["loop_ticks"] <= entry["live_round_ticks"]
            expected = entry["live_round_ticks"] * agents / entry["seconds"]
            assert entry["agent_updates_per_second"] == pytest.approx(expected, rel=1e-3)


def test_live_ticks_count_each_round_until_it_ended() -> None:
    results = RoundResults(
        np.array([0, 1, 0]),
        np.array([0.3, 2.5, np.nan]),
        np.full((3, 1), np.nan),
    )
    assert live_ticks(results) == (28, 25)


def test_the_ported_round_clock_resets_at_each_capture() -> None:
    settings = replace(ROUND_SERVER, round_time=25.0)
    scenario = objective_scenario(corridor_map(), 4, 3, settings=settings)
    results = play_rounds(scenario, seed=3, rounds=16, first_round=0)
    on_time = results.outcome == 0
    last_capture = np.where(np.isnan(results.stage_done), 0.0, results.stage_done).max(axis=1)
    # A round that ends on time ends a full round time after its last capture (or the start).
    assert on_time.any()
    assert np.allclose(results.ended_at[on_time], last_capture[on_time] + 25.0, atol=0.15)
    # Some of them took an objective, so they ran past one round time.
    assert (results.ended_at[on_time] > 25.0 + 0.15).any()


def _dead_at_captures(capture_respawns: bool) -> tuple[dict[str, tuple[int, int]], dict[str, Any]]:
    """For each team, how many players were dead when a stage was taken and the round went on, and how many of them
    lived after that tick, over every round of the recorded game loop; and the arrays of the rounds."""
    settings = replace(ROUND_SERVER, round_time=120.0, capture_respawns=capture_respawns)
    scenario = objective_scenario(corridor_map(), 4, 3, settings=settings)
    _, arrays, records = play(scenario, seed=3, rounds=64, record=range(64))
    counts = {}
    for name, team in (("attackers", scenario.attackers), ("defenders", ~scenario.attackers)):
        dead = back = 0
        for record in records.values():
            alive = np.asarray(record["alive"], bool)[:, team]
            for tick in np.flatnonzero(np.diff(np.asarray(record["stage"], np.int64)) > 0):
                dead += int((~alive[tick]).sum())
                back += int((~alive[tick] & alive[tick + 1]).sum())
        counts[name] = (dead, back)
    return counts, arrays


def test_a_capture_brings_back_the_dead_and_a_wiped_attack_team_loses_the_ported_round() -> None:
    with_rule, on = _dead_at_captures(True)
    without_rule, off = _dead_at_captures(False)
    # Every player that is dead at a capture lives after it with the rule, and none without it.
    for team in ("attackers", "defenders"):
        dead, back = with_rule[team]
        assert dead > 0
        assert back == dead
        dead, back = without_rule[team]
        assert dead > 0
        assert back == 0
    # Nothing differs up to the first capture.
    first = (slice(None), 0)
    assert np.array_equal(on["stage_done"][first], off["stage_done"][first], equal_nan=True)
    # A lost round ends when the last attacker dies, not when the clock runs out.
    lost = off["outcome"] == 2
    assert lost.any()
    assert (off["ended_at"][lost] < 120.0).any()


def test_the_port_refuses_a_defender_pool_of_lives() -> None:
    settings = replace(ROUND_SERVER, respawn_mode="lives")
    with pytest.raises(WorkloadError, match="respawn mode"):
        objective_scenario(corridor_map(), 4, 3, settings=settings)
