"""The level-2 exam: the benchmark does not pass against itself, a stronger commander does, and bytes repeat."""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import time
from pathlib import Path
from typing import Any

import jax
import pytest

from mapgen.sim import level2exam, startup
from mapgen.sim.examcache import ScriptedReference
from mapgen.sim.inferbench import DEFAULT_BUDGET_MS
from mapgen.sim.jaxcache import drain_compiles
from mapgen.sim.level2env import (
    LEVEL2_STAGES,
    CommanderObs,
    Level2Config,
    Orders,
    no_orders,
    scripted_commander,
)
from mapgen.sim.map import SimMap
from mapgen.sim.settings import SETTING_RANGES
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
CONFIG = Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3)
# Six against one take the point in every round at every tier and skill. With even teams a cell of two rounds loses one
# by chance, and the rules that compare cells then judge that chance.
ONE_SIDED = dataclasses.replace(CONFIG, attackers=6, defenders=1)
BUDGET_OK = 0.5
# Long enough for the slowest capture time of the sweep: 60 s with one attacker in the zone.
EXAM_SECONDS = 90.0

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


@functools.cache
def _sim() -> SimMap:
    return load_world(BSP)


@pytest.fixture(autouse=True)
def _small_sweeps(monkeypatch: pytest.MonkeyPatch) -> None:
    """One numeric sweep and one switch keep the exam short; the cross cells stay whole."""
    monkeypatch.setattr(level2exam, "SWEEP_NUMERIC", ("capture_time",))
    monkeypatch.setattr(level2exam, "SETTING_SWITCHES", ("bm2_respawn",))


def _idle(sim: SimMap) -> Any:
    """A commander that gives no orders: the bots stay at their spawn."""

    def policy(obs: CommanderObs) -> Orders:
        players = obs.alive.shape[1]
        return jax.vmap(lambda _k: no_orders(players))(obs.key)

    return jax.jit(policy)


@functools.cache
def _exam(benchmark: str) -> bytes:
    sim = _sim()
    report = level2exam.run(
        scripted_commander(sim),
        maps={"fixture_checkpoint": sim},
        inference_p99_ms=BUDGET_OK,
        rounds=2,
        seconds=EXAM_SECONDS,
        config=ONE_SIDED if benchmark == "idle" else CONFIG,
        benchmark=_idle if benchmark == "idle" else scripted_commander,
    )
    return level2exam.report_bytes(report)


def _load(raw: bytes) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(raw)
    return document


@pytest.mark.xdist_group("level2_exam_scripted")
def test_the_scripted_commander_against_itself_does_not_pass() -> None:
    report = _load(_exam("scripted"))
    assert report["results"]["policy"] == report["results"]["benchmark"]
    assert not report["rules"]["beats_benchmark"]
    assert not report["passed"]


@pytest.mark.xdist_group("level2_exam_idle")
def test_a_commander_that_takes_objectives_a_benchmark_cannot_passes() -> None:
    report = _load(_exam("idle"))
    assert all(report["rules"].values()), report["rules"]
    assert report["passed"]


@pytest.mark.xdist_group("level2_exam_idle")
def test_a_commander_over_the_inference_budget_does_not_pass() -> None:
    # The budget rule reads only the played results and the p99, so the passing idle exam's results are judged again
    # with a p99 at the budget instead of playing a whole second exam.
    report = _load(_exam("idle"))
    assert report["inference"]["budget_ms"] == DEFAULT_BUDGET_MS
    results = report["results"]
    over = level2exam.pass_rules(results["policy"], results["benchmark"], DEFAULT_BUDGET_MS, DEFAULT_BUDGET_MS)
    assert not over["within_inference_budget"]
    assert not all(over.values())
    under = level2exam.pass_rules(results["policy"], results["benchmark"], BUDGET_OK, DEFAULT_BUDGET_MS)
    assert all(under.values())


@pytest.mark.xdist_group("level2_exam_scripted")
def test_the_exam_is_the_same_bytes_for_a_seed_and_carries_its_schema() -> None:
    report = _load(_exam("scripted"))
    assert report["schema"] == "level2_exam"
    assert report["schema_version"] == 2
    sim = _sim()

    def short() -> bytes:
        # Two short exams are as good a determinism check as a repeat of the long one, at half the time.
        return level2exam.report_bytes(
            level2exam.run(
                scripted_commander(sim),
                maps={"fixture_checkpoint": sim},
                inference_p99_ms=BUDGET_OK,
                rounds=1,
                seconds=15.0,
                config=CONFIG,
            )
        )

    assert short() == short()


def test_tiers_pin_every_knob_to_an_end_of_its_range() -> None:
    weak, mid, strong = (level2exam.tier_knobs(t) for t in level2exam.TIERS)
    assert (weak.max_groups, strong.max_groups) == (1.0, 4.0)
    assert (weak.sync, strong.sync) == (0.0, 1.0)
    assert (weak.replan_interval, strong.replan_interval) == (10.0, 1.0)
    assert weak.latency > mid.latency > strong.latency
    assert weak.history < mid.history < strong.history


def test_the_cells_cross_tiers_with_skills_and_sweep_both_ends_of_every_range() -> None:
    names = list(level2exam.cells(CONFIG))
    assert {"cross/weak/high", "cross/strong/low", "cross/mid/mixed"} <= set(names)
    assert {
        "sweep/capture_time/low",
        "sweep/capture_time/centre",
        "sweep/capture_time/high",
    } <= set(names)
    assert {"sweep/bm2_respawn/on", "sweep/bm2_respawn/off"} <= set(names)
    low = level2exam.cells(CONFIG)["sweep/capture_time/low"][2]
    high = level2exam.cells(CONFIG)["sweep/capture_time/high"][2]
    assert (low.capture_time, high.capture_time) == (
        SETTING_RANGES["capture_time"].low,
        SETTING_RANGES["capture_time"].high,
    )


def _results(success: dict[str, float]) -> dict[str, dict[str, float]]:
    return {n: {"objective_success": v, "win_rate": v} for n, v in success.items()}


def _flat(value: float, centre: float = 0.5) -> dict[str, float]:
    out = dict.fromkeys(level2exam.cells(CONFIG), value)
    out["sweep/capture_time/centre"] = centre
    return out


def test_the_numeric_rules_hold_at_their_limits_and_fail_one_step_over() -> None:
    bench = _results(_flat(0.5))
    margin = level2exam.BENCHMARK_MARGIN
    rules = level2exam.pass_rules(_results(_flat(0.5 + margin)), bench, 0.5, 2.0)
    assert rules["beats_benchmark"]
    assert not level2exam.pass_rules(_results(_flat(0.5 + margin - 0.01)), bench, 0.5, 2.0)["beats_benchmark"]

    # One cross cell under the benchmark by exactly the slack, then by more.
    flat = _flat(0.8)
    flat["cross/mid/mid"] = 0.5 - level2exam.CELL_SLACK
    assert level2exam.pass_rules(_results(flat), bench, 0.5, 2.0)["no_cell_worse_than_benchmark"]
    flat["cross/mid/mid"] = 0.5 - level2exam.CELL_SLACK - 0.01
    assert not level2exam.pass_rules(_results(flat), bench, 0.5, 2.0)["no_cell_worse_than_benchmark"]

    # A sweep end at exactly the floor of the centre, then under it.
    flat = _flat(0.8, centre=0.8)
    flat["sweep/capture_time/high"] = 0.8 * level2exam.SWEEP_FLOOR
    assert level2exam.pass_rules(_results(flat), bench, 0.5, 2.0)["no_collapse_across_settings"]
    flat["sweep/capture_time/high"] = 0.8 * level2exam.SWEEP_FLOOR - 0.01
    assert not level2exam.pass_rules(_results(flat), bench, 0.5, 2.0)["no_collapse_across_settings"]

    # The inference budget: under passes, at the budget fails.
    assert level2exam.pass_rules(_results(_flat(0.8)), bench, 1.99, 2.0)["within_inference_budget"]
    assert not level2exam.pass_rules(_results(_flat(0.8)), bench, 2.0, 2.0)["within_inference_budget"]


def test_results_must_rise_with_skill_and_with_the_commander_tier() -> None:
    bench = _results(_flat(0.5))
    flat = _flat(0.8)
    flat["cross/strong/low"] = 0.8 + level2exam.MONOTONE_SLACK
    assert level2exam.pass_rules(_results(flat), bench, 0.5, 2.0)["monotone_in_skill"]
    flat["cross/strong/low"] = 0.8 + level2exam.MONOTONE_SLACK + 0.01
    assert not level2exam.pass_rules(_results(flat), bench, 0.5, 2.0)["monotone_in_skill"]
    flat = _flat(0.8)
    flat["cross/weak/mid"] = 0.8 + level2exam.MONOTONE_SLACK + 0.01
    assert not level2exam.pass_rules(_results(flat), bench, 0.5, 2.0)["monotone_in_commander_tier"]


def test_a_cell_with_other_server_settings_compiles_nothing() -> None:
    sim = _sim()
    commander = scripted_commander(sim)
    config = dataclasses.replace(CONFIG, time_limit=20.0)
    centre = level2exam.centre_settings(config.settings)
    other = dataclasses.replace(centre, capture_time=21.0, speedup_rate=0.1, round_time=700.0)
    level2exam.play_cell(sim, config, commander, ("strong", "mid", centre), 3)
    drain_compiles()
    level2exam.play_cell(sim, config, commander, ("strong", "mid", other), 3)
    assert drain_compiles() == {}


def test_a_second_exam_of_the_same_setup_plays_no_benchmark_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = _sim()
    played: list[int] = []
    real = level2exam.play_cell

    def spy(*args: Any, **kwargs: Any) -> dict[str, float]:
        played.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(level2exam, "play_cell", spy)
    reference = ScriptedReference()
    cells = len(level2exam.cells(dataclasses.replace(CONFIG, rounds=1, time_limit=5.0)))

    def sit(seed: int) -> dict[str, Any]:
        return level2exam.run(
            scripted_commander(sim),
            maps={"fixture_checkpoint": sim},
            inference_p99_ms=BUDGET_OK,
            rounds=1,
            seconds=5.0,
            seed=seed,
            config=CONFIG,
            reference=reference,
        )

    first = sit(7)
    assert len(played) == 2 * cells
    played.clear()
    second = sit(7)
    assert len(played) == cells
    assert second["results"]["benchmark"] == first["results"]["benchmark"]
    played.clear()
    sit(8)
    assert len(played) == 2 * cells


@pytest.mark.xdist_group("level2_exam_scripted")
def test_the_exam_played_in_worker_processes_has_the_bytes_of_the_serial_exam() -> None:
    report = level2exam.run(
        None,
        policy_for=scripted_commander,
        maps={"fixture_checkpoint": _sim()},
        inference_p99_ms=BUDGET_OK,
        rounds=2,
        seconds=EXAM_SECONDS,
        config=CONFIG,
        workers=2,
    )
    assert level2exam.report_bytes(report) == _exam("scripted")


def _slow_first(i: int) -> tuple[int, int]:
    time.sleep(0.5 if i == 0 else 0.0)
    return i, os.getpid()


def test_jobs_come_back_in_job_order_whichever_worker_finishes_first() -> None:
    with level2exam._Jobs({}, 2) as jobs:
        out = jobs.play(_slow_first, [(i,) for i in range(4)], "test jobs")
    assert [i for i, _ in out] == [0, 1, 2, 3]
    assert os.getpid() not in {pid for _, pid in out}


def _backend() -> tuple[str, str | None]:
    return jax.default_backend(), os.environ.get("JAX_PLATFORMS")


def test_workers_run_on_the_cpu_and_the_environment_is_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "gpu_that_is_not_there")
    with level2exam._Jobs({}, 2) as jobs:
        out = jobs.play(_backend, [(), ()], "test jobs")
    assert out == [("cpu", "cpu")] * 2
    assert os.environ["JAX_PLATFORMS"] == "gpu_that_is_not_there"


def test_one_pool_serves_every_batch_of_jobs() -> None:
    with level2exam._Jobs({}, 2) as jobs:
        first = {pid for _, pid in jobs.play(_slow_first, [(i,) for i in range(4)], "a")}
        second = {pid for _, pid in jobs.play(_slow_first, [(i,) for i in range(4)], "b")}
    assert second <= first


def test_a_long_run_prints_a_progress_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(startup.Ticker, "INTERVAL", 0.0)
    with level2exam._Jobs({}, 1) as jobs:
        jobs.play(int, [("1",), ("2",), ("3",)], "exam cells played")
    assert "exam cells played: 1 of 3" in capsys.readouterr().err


def _two_maps() -> dict[str, SimMap]:
    return {"first": _sim(), "second": _sim()}


def test_two_maps_with_a_death_log_play_in_workers_with_the_serial_bytes() -> None:
    reports = [
        level2exam.report_bytes(
            level2exam.run(
                None,
                policy_for=scripted_commander,
                maps=_two_maps(),
                inference_p99_ms=BUDGET_OK,
                rounds=1,
                seconds=12.0,
                config=CONFIG,
                workers=workers,
            )
        )
        for workers in (1, 2)
    ]
    assert reports[0] == reports[1]
    assert "deaths" in _load(reports[0])


def test_the_defend_exam_played_in_workers_has_the_serial_bytes() -> None:
    scripted = scripted_commander
    reports = [
        level2exam.report_bytes(
            level2exam.run_defend(
                scripted,
                scripted,
                scripted,
                maps=_two_maps(),
                stage_index=2,
                rounds=1,
                seconds=8.0,
                config=dataclasses.replace(CONFIG, stage=LEVEL2_STAGES[2]),
                workers=workers,
            )
        )
        for workers in (1, 2)
    ]
    assert reports[0] == reports[1]
