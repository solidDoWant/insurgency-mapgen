"""Calibration on a map built in code and engine telemetry written in code."""

from __future__ import annotations

import gc
import json
import os
import re
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

import mapgen.sim.calibrate as calibrate_module
from mapgen.analyze.output import dumps
from mapgen.sim import jaxbatch
from mapgen.sim.calibrate import (
    HELD_OUT,
    PARAMETERS,
    SMALLEST_POPULATION,
    SPLIT_SEED,
    CalibrationError,
    MapInput,
    calibrate,
    distributions,
    emd,
    engine_round,
    fit_loss,
    generation_size,
    km_median,
    load_engine_runs,
    read_kills,
    simulate,
    simulate_many,
    split,
    tau,
    timing_path,
    warm_population,
    write_timing,
)
from mapgen.sim.jaxbatch import clear_loop_cache, loop_bytes, loop_traces
from mapgen.sim.jaxplay import play_together
from mapgen.sim.regions import CALIBRATION_HELD_OUT_MAPS
from mapgen_trace.record import RoundRecord
from tests.sim.support import OPEN_AIR
from tests.sim.test_scripted import two_route_map

NAMES = ("alpha", "bravo", "charlie", "delta")


_LOG_LINE = re.compile(r"\[\s*\d+\.\d+s\] (calibrate: .*)")


def fit_log_lines(stderr: str) -> list[str]:
    """The calibration's own log lines, without the time prefix.

    Other writers (JAX, XLA, the memory probe) can put lines on stderr too.
    """
    return [m.group(1) for line in stderr.splitlines() if (m := _LOG_LINE.fullmatch(line))]


def write_run(
    root: Path,
    name: str,
    run: str,
    rounds: int,
    *,
    capture: float | None,
    shift: float,
    rules: dict[str, Any] | None = None,
) -> None:
    folder = root / name / run
    folder.mkdir(parents=True)
    entries = []
    for index in range(1, rounds + 1):
        lines = []
        for uid, team, x0 in ((1, 2, 50.0), (2, 2, 60.0), (3, 3, 450.0), (4, 3, 440.0)):
            last = 6 if uid == 3 and index == 1 else 12
            for k in range(last):
                x = x0 + (shift + 25.0 * k if team == 2 else 0.0)
                lines.append({"area": None, "t": 5.0 * k, "team": team, "uid": uid, "x": round(x), "y": 100, "z": 0})
        (folder / f"telemetry-{index}.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n")
        kill = '"a<1><[U:1:1]><#Team_Security>" killed "b<2><BOT><#Team_Insurgent>" with "m4a1" at (%d, 100, 0)'
        log = f"L 12/02/2026 - 10:00:{index:02d}: {kill % (300 + index)}\n"
        (folder / ("server-logs.log" if index == 1 else f"server-logs-{index}.log")).write_text(log)
        entries.append({"minutes": 1.0, "captures": [] if capture is None else [{"stage": 0, "t": capture + index}]})
    (folder / "summary.json").write_text(json.dumps({"rounds": entries, **({"rules": rules} if rules else {})}))


def build(root: Path, names: tuple[str, ...] = NAMES) -> list[MapInput]:
    maps = []
    for i, name in enumerate(names):
        for run in ("run-1", "run-2"):
            write_run(root, name, run, 2, capture=None if i == 0 else 40.0 + 10 * i, shift=10.0 * i)
        runs, attackers, defenders = load_engine_runs(root, name, 1)
        maps.append(MapInput(name, replace(two_route_map(), map_name=name), OPEN_AIR, runs, 2, 2))
        assert (attackers, defenders) == (2, 2)
    return maps


# The smallest search: SciPy wants 5 candidates or more, and this is a number for each of the 3 parameters. Each
# candidate costs about 0.1 s to prepare, whatever it plays.
POPULATION = 2
# The fit plays them all in one batch, so a test that only needs a fit does not compile a one-candidate loop first to
# size the batch (the batch sizing tests do).
FIT_CHUNK = POPULATION * len(PARAMETERS)


def quick(maps: list[MapInput], **more: Any) -> Any:
    return calibrate(
        maps, rounds=3, fit_rounds=2, max_iterations=1, population=POPULATION, held_out=2, fit_chunk=FIT_CHUNK, **more
    )


def quick_fit(maps: list[MapInput]) -> dict[str, Any]:
    """The fit document a quick calibration hands out when its fit ends."""
    fits: list[dict[str, Any]] = []
    quick(maps, on_fit=fits.append)
    assert len(fits) == 1
    return fits[0]


@pytest.fixture(autouse=True)
def loops_outlive_a_clear() -> Iterator[None]:
    """Put back the compiled loops that a test dropped (`clear_loop_cache`), so the next test does not compile them
    again. A test that counts compiles clears them itself first. They go at the end of the module, or at the memory
    limit (`tests/conftest.py`)."""
    before = dict(jaxbatch._loops)
    yield
    for key, loop in before.items():
        if key not in jaxbatch._loops:
            jaxbatch.keep_loop(key, loop)


@pytest.fixture(scope="module")
def first_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[bytes, bytes]:
    """One calibration shared by the tests that only read it: the report and the fit file, as bytes, so that no test
    can change them for the next one."""
    fits: list[dict[str, Any]] = []
    report = quick(build(tmp_path_factory.mktemp("calibrate")), on_fit=fits.append)
    return dumps(report), dumps(fits[0])


@pytest.fixture
def report(first_run: tuple[bytes, bytes]) -> Any:
    return json.loads(first_run[0])


CONFIRMATION: dict[str, object] = {
    "reports": 1,
    "maps": [{"map": "alpha", "strategies": 2, "disagreements": []}],
}


@pytest.fixture(scope="module")
def second_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[bytes, dict[str, float]]:
    """The same calibration again, with a confirmation and with its time measured: the report as bytes, the times."""
    timing: dict[str, float] = {}
    maps = build(tmp_path_factory.mktemp("again"))
    return dumps(quick(maps, confirmation=CONFIRMATION, timing=timing)), timing


def _without_confirmation(report: bytes) -> bytes:
    return dumps({k: v for k, v in json.loads(report).items() if k != "confirmation"})


@pytest.mark.xdist_group("calibrate_report")
def test_calibrating_twice_with_the_same_seed_writes_identical_bytes(
    report: Any, first_run: tuple[bytes, bytes], second_run: tuple[bytes, dict[str, float]]
) -> None:
    # Maps without a capture and with captures, some of them held out: the fit, the held-out scoring and the report
    # writer all run.
    assert len(report["split"]["fit"]) == 2
    assert len(report["split"]["held_out"]) == 2
    assert _without_confirmation(second_run[0]) == first_run[0]


@pytest.mark.xdist_group("calibrate_report")
def test_the_report_records_its_inputs(report: Any) -> None:
    inputs = report["inputs"]
    assert inputs["maps"] == sorted(NAMES)
    assert all(len(runs) == 2 for runs in inputs["baselines"].values())
    assert len(inputs["simulator_model_version"]) == 64
    assert inputs["simulator_rules"]["profile"] == report["rules"]["profile"]


def test_a_distribution_has_zero_distance_to_itself(tmp_path: Path) -> None:
    pooled = [r for run in build(tmp_path)[1].runs for r in run.rounds]
    own = emd(distributions(pooled), distributions(pooled))
    assert set(own) == {"occupancy", "kills", "lifetimes", "objective_times", "objective_counts"}
    assert all(value == pytest.approx(0.0, abs=1e-9) for value in own.values())


def test_a_different_distribution_has_a_positive_distance(tmp_path: Path) -> None:
    maps = build(tmp_path)
    a = distributions(maps[0].runs[0].rounds)
    b = distributions(maps[3].runs[0].rounds)
    assert (emd(a, b)["occupancy"] or 0) > 0
    assert emd(a, b)["objective_times"] is None


@pytest.mark.xdist_group("calibrate_report")
def test_the_report_names_the_split_the_fit_and_every_map(report: Any) -> None:
    assert report["schema"] == {"name": "sim-calibration", "version": 9}
    assert report["split"]["fit"] == split(NAMES, 1, 2)[0]
    assert report["split"]["held_out"] == split(NAMES, 1, 2)[1]
    assert len(report["split"]["held_out"]) == 2
    assert [p["name"] for p in report["fit"]["parameters"]] == [p[0] for p in PARAMETERS]
    for name in NAMES:
        entry = report["maps"][name]
        assert set(entry["emd"]) == {
            "occupancy",
            "kills",
            "lifetimes",
            "objective_times",
            "objective_counts",
            "stuck_episodes",
        }
        assert entry["role"] == ("held_out" if name in report["split"]["held_out"] else "fit")
    assert set(report["rank_agreement"]) == {"objectives_per_round", "seconds_per_objective"}


def test_the_kaplan_meier_median_counts_an_untaken_objective_as_censored() -> None:
    taken = RoundRecord((), (), (), (10.0,), None)
    open_ = RoundRecord((), (), (), (), 100.0)
    # Three of four objectives taken early: the median is a taken time. One more censored does not move it past 10.
    assert km_median([taken, taken, taken, open_]) == 10.0
    assert km_median([taken, open_, open_, open_]) is None
    assert km_median([open_]) is None


def test_engine_rounds_turn_samples_into_lives_and_take_kills_from_the_log() -> None:
    samples = [(1, 0.0, 0.0, 0.0), (1, 5.0, 5.0, 5.0), (2, 9.0, 9.0, 0.0), (2, 90.0, 80.0, 60.0)]
    record = engine_round(samples, [30.0], 60.0, 2, kills=[(7.0, 8.0)])
    assert sorted(record.lives) == [10.0, 65.0]
    assert record.kills == ((7.0, 8.0),)
    assert record.objective_seconds == (30.0,)
    assert record.censored_seconds == 30.0


def test_kendall_tau_is_one_for_the_same_order_and_minus_one_for_the_reverse() -> None:
    assert tau([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)
    assert tau([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert tau([1.0], [1.0]) is None


def test_a_run_without_telemetry_is_refused(tmp_path: Path) -> None:
    write_run(tmp_path, "m", "run-1", 1, capture=30.0, shift=0.0)
    (tmp_path / "m" / "run-1" / "telemetry-1.jsonl").unlink()
    with pytest.raises(CalibrationError):
        load_engine_runs(tmp_path, "m", 1)


def test_the_command_writes_the_report_and_refuses_an_empty_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mapgen.cli import main  # noqa: PLC0415

    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["sim", "calibrate", str(empty), "--out", str(tmp_path / "r.json")]) == 1
    assert "no map folders" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()


def test_kill_locations_come_from_the_server_log_victims(tmp_path: Path) -> None:
    write_run(tmp_path, "m", "run-1", 2, capture=30.0, shift=0.0)
    runs, _, _ = load_engine_runs(tmp_path, "m", 1)
    assert [r.kills for r in runs[0].rounds] == [((301.0, 100.0),), ((302.0, 100.0),)]


def test_coarse_and_fine_cells_rank_two_different_occupancy_maps_in_the_same_order() -> None:
    def occupancy(centre_x: float) -> list[RoundRecord]:
        cells = tuple((centre_x + 40.0 * i, 100.0 + 30.0 * j) for i in range(8) for j in range(8))
        return [RoundRecord(cells, (), (), (), None)]

    base, near, far = occupancy(0.0), occupancy(300.0), occupancy(3000.0)
    for cell in (64.0, 256.0):
        close = emd(distributions(base, cell), distributions(near, cell), cell)["occupancy"]
        distant = emd(distributions(base, cell), distributions(far, cell), cell)["occupancy"]
        assert close is not None
        assert distant is not None
        assert close < distant


@pytest.mark.xdist_group("calibrate_report")
def test_the_report_header_records_the_fit_and_report_cell_sizes(report: Any) -> None:
    assert report["fit"]["cell"] == 256.0
    assert report["report_cell"] == 64.0
    assert report["fit"]["max_iterations"] == 1
    assert report["fit"]["population"] == POPULATION


@pytest.mark.xdist_group("calibrate_report")
def test_a_confirmation_is_carried_into_the_report_and_leaves_the_fit_unchanged(
    report: Any, second_run: tuple[bytes, dict[str, float]]
) -> None:
    with_it = json.loads(second_run[0])
    assert with_it["confirmation"] == CONFIRMATION
    assert "confirmation" not in report
    assert {k: v for k, v in with_it.items() if k != "confirmation"} == report


def _log_kill(second: int, x: float) -> str:
    return (
        f"L 11/30/2026 - 11:45:{second:02d}: "
        f'"BOT A<2><BOT><#Team_Insurgent>" killed "BOT B<3><BOT><#Team_Security>" '
        f'with "akm<9>" at ({x}, 5.5, -3.0)'
    )


def _log_win(second: int) -> str:
    return f'L 11/30/2026 - 11:45:{second:02d}: World triggered "Round_Win" (winner "#Team_Insurgent")'


def test_only_the_kills_before_the_first_round_end_are_read(tmp_path: Path) -> None:
    log = tmp_path / "server-logs.log"
    log.write_text("\n".join([_log_kill(1, 10.0), _log_kill(2, 20.0), _log_win(3), _log_kill(5, 30.0), _log_win(8)]))
    assert read_kills(log) == [(10.0, 5.5), (20.0, 5.5)]


def test_a_one_round_log_gives_all_its_kills(tmp_path: Path) -> None:
    log = tmp_path / "server-logs.log"
    log.write_text("\n".join([_log_kill(1, 10.0), _log_kill(2, 20.0), _log_win(3)]))
    assert read_kills(log) == [(10.0, 5.5), (20.0, 5.5)]
    log.write_text("\n".join([_log_kill(1, 10.0), _log_kill(2, 20.0)]))
    assert read_kills(log) == [(10.0, 5.5), (20.0, 5.5)]


MIDDLE = [(lo + hi) / 2 for _, lo, hi in PARAMETERS]


def _records_bytes(item: MapInput, vector: list[float], seed: int = 3) -> bytes:
    return dumps({"records": [asdict(r) for r in simulate(item, vector, rounds=4, seed=seed)]})


def test_simulating_twice_with_the_same_vector_and_seed_gives_identical_bytes(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    assert _records_bytes(item, MIDDLE) == _records_bytes(item, MIDDLE)


def test_two_vectors_simulate_one_after_the_other_with_one_compile(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    first = _records_bytes(item, MIDDLE)
    before = loop_traces()
    other = [lo + (hi - lo) * 0.25 for _, lo, hi in PARAMETERS]
    assert _records_bytes(item, other) != first
    assert loop_traces() == before


def _candidates() -> list[list[float]]:
    return [[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.9)]


def test_a_population_played_together_gives_each_vector_the_records_it_gets_alone(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    together = simulate_many(item, _candidates(), rounds=2, seed=3)
    alone = [simulate(item, vector, rounds=2, seed=3) for vector in _candidates()]
    assert [dumps({"records": [asdict(r) for r in records]}) for records in together] == [
        dumps({"records": [asdict(r) for r in records]}) for records in alone
    ]
    assert len({dumps({"records": [asdict(r) for r in records]}) for records in alone}) == 2


def test_candidates_played_together_share_one_copy_of_the_map_tables_and_match_their_own_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = build(tmp_path)[1]
    areas = len(item.sim_map.areas)
    copies: list[tuple[int, int]] = []

    def counting(prepared: Any) -> Any:
        gc.collect()
        live = jax.live_arrays()  # type: ignore[no-untyped-call]
        sight = [a for a in live if a.shape == (areas, areas) and a.dtype == bool]
        rows = len(prepared[0].policies.targets)
        # The number of edges of each walk: two bytes a value.
        walks = [a for a in live if a.shape in {(rows, areas), (2 * rows, areas)} and a.dtype == np.int16]
        copies.append((len(sight), len(walks)))
        return play_together(prepared)

    clear_loop_cache()
    monkeypatch.setattr(calibrate_module, "play_together", counting)
    together = simulate_many(item, [*_candidates(), MIDDLE], rounds=2, seed=3)
    clear_loop_cache()
    simulate_many(item, [MIDDLE], rounds=2, seed=3)
    monkeypatch.undo()
    # One sight matrix and one set of walk tables, whether one candidate plays or three.
    assert copies == [(1, 1), (1, 1)]
    alone = []
    for vector in [*_candidates(), MIDDLE]:
        jaxbatch._map_tables.clear()  # each plays on tables uploaded for it alone, in the loop compiled above
        jaxbatch._map_tables_owner.clear()
        alone.append(simulate(item, vector, rounds=2, seed=3))
    assert [dumps({"records": [asdict(r) for r in records]}) for records in together] == [
        dumps({"records": [asdict(r) for r in records]}) for records in alone
    ]


def test_the_batched_loss_equals_the_loss_of_each_candidate_scored_alone(tmp_path: Path) -> None:
    maps = build(tmp_path)[1:2]
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    loss = fit_loss(maps, spreads, rounds=2, seed=2)
    population = np.array(_candidates()).T
    batched = loss(population)
    alone = [float(loss(population[:, [k]])[0]) for k in range(population.shape[1])]
    assert batched.shape == (2,)
    assert [float(v) for v in batched] == alone
    assert len(set(alone)) == 2


@pytest.mark.xdist_group("calibrate_report")
def test_the_fit_wall_time_is_kept_out_of_the_report_and_written_beside_it(
    tmp_path: Path, first_run: tuple[bytes, bytes], second_run: tuple[bytes, dict[str, float]]
) -> None:
    timed, timing = second_run
    assert _without_confirmation(timed) == first_run[0]
    assert timing["fit_seconds"] > 0
    written = write_timing(timing, tmp_path / "out" / "calibration.json")
    assert written == timing_path(tmp_path / "out" / "calibration.json") == tmp_path / "out" / "calibration.timing.json"
    assert json.loads(written.read_text())["fit_seconds"] == pytest.approx(timing["fit_seconds"], abs=1e-5)


def test_the_simulated_defenders_follow_the_stock_defender_parameters(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    names = [name for name, _, _ in PARAMETERS]
    near, far = list(MIDDLE), list(MIDDLE)
    reaction, rate = names.index("defender_reaction"), names.index("defender_rate_scale")
    near[reaction], far[reaction] = 0.1, 1.5
    near[rate], far[rate] = 5.0, 0.2
    assert _records_bytes(item, near) != _records_bytes(item, far)


@pytest.mark.xdist_group("calibrate_report")
def test_the_report_header_names_the_stock_defender_policy_and_the_fit_cost(report: Any) -> None:
    assert report["defender_policy"] == "stock"
    cost = report["fit_cost"]
    assert cost["scripted_defenders_seconds_per_map"] > 0
    assert cost["stock_defenders_seconds_per_map"] > 0
    assert cost["full_fit_estimate_hours"] > 0


def test_a_vector_of_the_older_ten_parameters_is_refused(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    with pytest.raises(CalibrationError, match="3 values"):
        simulate(item, [1.0, 1.0, 0.3, 0.5, 0.5, 0.3, 1.0, 1000.0, 30.0, 0.3], rounds=1, seed=1)


def _recorded(**overrides: Any) -> dict[str, Any]:
    from dataclasses import asdict  # noqa: PLC0415

    from mapgen.build.rules import sent_rules  # noqa: PLC0415

    block = asdict(sent_rules(bots_per_team=6, round_minutes=15, director=False, wave_seconds=0))
    for name, value in overrides.items():
        block["rules"][name]["value"] = value
    return block


def test_a_baseline_played_under_the_simulator_rules_loads(tmp_path: Path) -> None:
    write_run(tmp_path, "m", "run-1", 1, capture=30.0, shift=0.0, rules=_recorded())
    runs, _, _ = load_engine_runs(tmp_path, "m", 1)
    assert runs[0].rules_recorded


@pytest.mark.parametrize("rule", ["counterattack_disabled", "reinforcement_waves", "bots_scale_with_players"])
def test_a_baseline_with_other_rules_is_refused_and_names_the_rule(tmp_path: Path, rule: str) -> None:
    other = not {"counterattack_disabled": True, "reinforcement_waves": False, "bots_scale_with_players": False}[rule]
    write_run(tmp_path, "m", "run-1", 1, capture=30.0, shift=0.0, rules=_recorded(**{rule: other}))
    with pytest.raises(CalibrationError, match=rule):
        load_engine_runs(tmp_path, "m", 1)


def test_a_baseline_of_another_profile_is_refused(tmp_path: Path) -> None:
    block = _recorded()
    block["profile"] = "owner-server"
    write_run(tmp_path, "m", "run-1", 1, capture=30.0, shift=0.0, rules=block)
    with pytest.raises(CalibrationError, match="profile"):
        load_engine_runs(tmp_path, "m", 1)


def test_a_summary_without_rules_loads_and_is_marked_unrecorded(tmp_path: Path) -> None:
    write_run(tmp_path, "m", "run-1", 1, capture=30.0, shift=0.0)
    runs, _, _ = load_engine_runs(tmp_path, "m", 1)
    assert not runs[0].rules_recorded


def test_the_summary_records_the_profile_and_each_rule_with_its_source() -> None:
    from mapgen.build.rules import RULE_NAMES, sent_rules  # noqa: PLC0415

    rules = sent_rules(bots_per_team=8, round_minutes=10, director=True, wave_seconds=90)
    assert rules.profile == "round-server"
    assert list(rules.rules) == list(RULE_NAMES)
    assert (rules.rules["bots_per_team"].value, rules.rules["bots_per_team"].source) == (8, "sent")
    assert rules.rules["round_seconds"].value == 600
    assert rules.rules["reinforcement_waves"].value is True
    assert rules.rules["wave_seconds"].value == 90
    assert rules.rules["counterattack_seconds"].source == "unset"
    off = sent_rules(bots_per_team=6, round_minutes=15, director=False, wave_seconds=90)
    assert (off.rules["reinforcement_waves"].value, off.rules["wave_seconds"].value) == (False, None)


@pytest.mark.xdist_group("calibrate_report")
def test_the_report_names_the_profile_and_the_rules_it_compared(report: Any) -> None:
    assert report["rules"]["profile"] == "round-server"
    assert report["rules"]["played"] == {
        "counterattack_disabled": True,
        "reinforcement_waves": False,
        "bots_scale_with_players": False,
    }
    assert report["rules"]["runs_without_recorded_rules"]


@pytest.mark.xdist_group("calibrate_report_saved_fit")
def test_a_suspect_baseline_is_left_out_of_the_fit_and_listed_with_its_reasons(tmp_path: Path, report: Any) -> None:
    maps = build(tmp_path)
    summary = tmp_path / "alpha" / "run-2" / "summary.json"
    document = json.loads(summary.read_text())
    summary.write_text(json.dumps({**document, "suspect": True, "suspect_reasons": ["stacked"]}))
    runs, _, _ = load_engine_runs(tmp_path, "alpha", 1)
    maps[0] = replace(maps[0], runs=runs)
    result = quick(maps, neutral=True)
    assert result["suspect_baselines"] == {"alpha": {"run-2": ["stacked"]}}
    assert result["maps"]["alpha"]["engine_rounds"] == 2
    assert len(result["maps"]["alpha"]["engine_runs"]) == 1
    assert result["suspect_baselines"] != report["suspect_baselines"]


def _team_win(team: str) -> str:
    return f'L 12/02/2026 - 10:05:00: Team "#Team_{team}" triggered "Round_Win"'


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        ([_team_win("Security")], "security"),
        ([_team_win("Insurgent")], "insurgent"),
        (['L 12/02/2026 - 10:00:01: World triggered "Game_Over"'], None),
    ],
)
def test_a_stored_baseline_gets_each_round_winner_from_its_server_log(
    tmp_path: Path, lines: list[str], expected: str | None
) -> None:
    write_run(tmp_path, "m", "run-1", 1, capture=30.0, shift=0.0)
    log = tmp_path / "m" / "run-1" / "server-logs.log"
    log.write_text(log.read_text() + "\n".join(lines) + "\n")
    runs, _, _ = load_engine_runs(tmp_path, "m", 1)
    assert runs[0].winners == (expected,)


def test_a_recorded_winner_is_kept_over_the_log(tmp_path: Path) -> None:
    write_run(tmp_path, "m", "run-1", 1, capture=30.0, shift=0.0)
    folder = tmp_path / "m" / "run-1"
    (folder / "server-logs.log").write_text(_team_win("Security") + "\n")
    summary = json.loads((folder / "summary.json").read_text())
    summary["rounds"][0]["winner"] = "insurgent"
    (folder / "summary.json").write_text(json.dumps(summary))
    runs, _, _ = load_engine_runs(tmp_path, "m", 1)
    assert runs[0].winners == ("insurgent",)


def test_an_old_baseline_in_which_the_attackers_win_fast_is_suspect_after_the_winners_are_read(tmp_path: Path) -> None:
    write_run(tmp_path, "m", "run-1", 2, capture=30.0, shift=0.0)
    folder = tmp_path / "m" / "run-1"
    for name in ("server-logs.log", "server-logs-2.log"):
        (folder / name).write_text(_team_win("Security") + "\n")
    summary = json.loads((folder / "summary.json").read_text())
    summary["round_minutes"] = 15
    (folder / "summary.json").write_text(json.dumps(summary))
    runs, _, _ = load_engine_runs(tmp_path, "m", 1)
    assert any("attackers won every round" in r for r in runs[0].suspect_reasons)
    # A defender win in one round clears the flag.
    (folder / "server-logs-2.log").write_text(_team_win("Insurgent") + "\n")
    runs, _, _ = load_engine_runs(tmp_path, "m", 1)
    assert runs[0].suspect_reasons == ()


@pytest.mark.xdist_group("calibrate_report_saved_fit")
def test_a_warm_start_twice_writes_identical_bytes(tmp_path: Path, report: Any) -> None:
    maps = build(tmp_path)
    first, second = (quick(maps, warm_start=report) for _ in range(2))
    assert dumps(first) == dumps(second)


def test_warm_candidates_start_at_the_previous_optimum_and_stay_inside_the_bounds() -> None:
    start = [(lo + hi) / 2 for _, lo, hi in PARAMETERS]
    candidates = warm_population(start, 10, seed=1)
    assert candidates.shape == (10, len(PARAMETERS))
    assert list(candidates[0]) == start
    for row in candidates:
        assert all(lo <= v <= hi for v, (_, lo, hi) in zip(row, PARAMETERS, strict=True))


def test_a_generation_never_has_fewer_candidates_than_scipy_takes() -> None:
    assert generation_size(1) == SMALLEST_POPULATION > len(PARAMETERS)
    assert generation_size(4) == 4 * len(PARAMETERS)


def _edited(report: Any, edit: Any) -> Any:
    copy = json.loads(dumps(report))
    edit(copy["fit"]["parameters"])
    return copy


@pytest.mark.xdist_group("calibrate_report")
@pytest.mark.parametrize(
    "edit",
    [
        lambda p: p.pop(),
        lambda p: p[0].__setitem__("fitted", p[0]["high"] + 1.0),
        lambda p: p[0].__setitem__("fitted", None),
        lambda p: p[0].__setitem__("name", "other"),
    ],
)
def test_a_warm_start_report_that_is_missing_or_out_of_bounds_is_an_error(
    tmp_path: Path, report: Any, edit: Any
) -> None:
    with pytest.raises(CalibrationError):
        calibrate(
            build(tmp_path), rounds=3, fit_rounds=2, held_out=2, warm_start=_edited(report, edit), fit_chunk=FIT_CHUNK
        )


@pytest.mark.xdist_group("calibrate_report_saved_fit")
def test_a_warm_start_value_on_its_bound_is_accepted(tmp_path: Path, report: Any) -> None:
    on_bound = _edited(report, lambda p: p[0].__setitem__("fitted", p[0]["high"]))
    quick(build(tmp_path), warm_start=on_bound)


def test_a_warm_start_from_something_that_is_not_a_report_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError):
        calibrate(build(tmp_path), warm_start=[1, 2])


@pytest.mark.xdist_group("calibrate_report_saved_fit")
def test_a_report_from_a_saved_fit_equals_the_report_of_a_full_run(
    tmp_path: Path, first_run: tuple[bytes, bytes]
) -> None:
    full, fit = first_run
    assert dumps(quick(build(tmp_path), fit_from=json.loads(fit))) == full


def test_the_command_reports_a_mismatched_fit_file_as_an_error_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mapgen.cli import main  # noqa: PLC0415

    fit = tmp_path / "fit.json"
    fit.write_text(
        json.dumps(
            {
                "schema": {"name": "sim-calibration-fit", "version": 1},
                "fit": {"parameters": [{"name": "x", "fitted": 1.0}]},
            }
        )
    )
    assert (
        main(
            [
                "sim",
                "calibrate",
                str(tmp_path),
                "--sim-backend",
                "legacy",
                "--fit-from",
                str(fit),
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
        == 1
    )
    assert "parameter list changed" in capsys.readouterr().err
    fit.write_text("{")
    assert (
        main(
            [
                "sim",
                "calibrate",
                str(tmp_path),
                "--sim-backend",
                "legacy",
                "--fit-from",
                str(fit),
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
        == 1
    )


@pytest.mark.parametrize(
    ("correction", "outside"), [(0.79, True), (0.8, False), (1.0, False), (1.25, False), (1.26, True)]
)
def test_the_report_flags_an_engagement_correction_outside_its_expected_range(correction: float, outside: bool) -> None:
    vector = calibrate_module.neutral_vector()
    vector[[n for n, _, _ in PARAMETERS].index("engagement_correction")] = correction
    entries = calibrate_module.parameter_entries(vector)
    entry = next(e for e in entries if e["name"] == "engagement_correction")
    assert entry["expected"] == [0.8, 1.25]
    assert entry["outside_expected"] is outside
    assert all("expected" not in e for e in entries if e is not entry)


def test_the_neutral_vector_is_inside_every_bound_and_names_the_documented_values() -> None:
    vector = dict(zip([n for n, _, _ in PARAMETERS], calibrate_module.neutral_vector(), strict=True))
    for name, low, high in PARAMETERS:
        assert low <= vector[name] <= high, name
    for name in ("engagement_correction", "defender_rate_scale"):
        assert vector[name] == 1.0
    assert vector["defender_reaction"] == 0.3


@pytest.mark.xdist_group("calibrate_report")
def test_a_neutral_report_uses_the_neutral_vector_runs_no_fit_and_says_so(tmp_path: Path) -> None:
    fits: list[dict[str, Any]] = []
    timing: dict[str, float] = {}
    neutral = calibrate(
        build(tmp_path), rounds=3, held_out=2, neutral=True, on_fit=fits.append, timing=timing, fit_chunk=FIT_CHUNK
    )
    assert fits == []
    assert timing["fit_seconds"] == 0.0
    fit: Any = neutral["fit"]
    assert fit["search"]["kind"] == "neutral"
    assert fit["iterations"] == 0
    assert [p["fitted"] for p in fit["parameters"]] == calibrate_module.neutral_vector()


def test_neutral_is_refused_with_a_fit_file_or_a_warm_start(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError):
        calibrate(build(tmp_path / "a"), neutral=True, fit_from={})
    with pytest.raises(CalibrationError):
        calibrate(build(tmp_path / "b"), neutral=True, warm_start={})


def test_the_command_refuses_neutral_with_a_fit_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from mapgen.cli import main  # noqa: PLC0415

    fit = tmp_path / "fit.json"
    fit.write_text("{}")
    args = ["sim", "calibrate", str(tmp_path), "--neutral", "--fit-from", str(fit), "--out", str(tmp_path / "r.json")]
    assert main(args) == 2
    assert "--neutral" in capsys.readouterr().err


MIB = 2**20


def _fit_two_generations(
    maps: list[MapInput],
    concurrency: int | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    growth: int = 4 * MIB,
) -> tuple[list[bytes], list[str]]:
    """Two populations scored on a fit whose memory readings are set by the test: XLA plans 100 MiB for a
    candidate, and the process's peak memory grows 4 MiB for each candidate of a map's batch."""
    monkeypatch.setattr(calibrate_module, "candidate_bytes", lambda *a, **k: 100 * MIB)
    monkeypatch.setattr(calibrate_module, "resident_bytes", lambda: 0)
    monkeypatch.setattr(calibrate_module, "loop_bytes", lambda batches: 100 * MIB * len(batches))
    monkeypatch.setattr(calibrate_module, "peak_bytes", lambda: growth * 3)
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.5, 0.9)]).T
    capsys.readouterr()
    loss = fit_loss(
        maps, spreads, rounds=2, seed=2, budget=lambda: 400 * MIB, concurrency=concurrency, compile_ahead=False
    )
    values = [loss(population).tobytes(), loss(population).tobytes()]
    lines = fit_log_lines(capsys.readouterr().err)
    return values, [line for line in lines if line.startswith("calibrate: fit: scoring ")]


def test_the_fit_scores_more_maps_at_once_once_the_measured_memory_fits_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:4]
    _, chosen = _fit_two_generations(maps, None, monkeypatch, capsys)
    cores = len(os.sched_getaffinity(0)) // calibrate_module.FIT_MAP_THREADS
    assert len(chosen) == 2
    # The estimates (300 MiB for a population) hold one map in the 400 MiB budget; the measure (4 MiB a candidate,
    # 3 candidates, with the margin) holds all three.
    assert "scoring 1 of 3 maps at once (chosen" in chosen[0]
    assert "[300/-, 300/-, 300/-] MiB" in chosen[0]
    assert f"scoring {min(3, cores)} of 3 maps at once (chosen" in chosen[1]
    assert "[15/15, 15/15, 15/15] MiB" in chosen[1]


def test_the_fit_loss_is_identical_when_the_maps_at_once_change_between_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:4]
    changing, _ = _fit_two_generations(maps, None, monkeypatch, capsys)
    alone, _ = _fit_two_generations(maps, 1, monkeypatch, capsys)
    assert changing == alone


def test_a_map_whose_batches_stay_under_an_earlier_peak_keeps_its_estimate_and_is_not_planned_at_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:4]
    _, chosen = _fit_two_generations(maps, None, monkeypatch, capsys, growth=0)
    assert "scoring 1 of 3 maps at once (chosen" in chosen[1]
    assert "[300/-, 300/-, 300/-] MiB" in chosen[1]


class _StandInGpu:
    """A device that reports its memory like a GPU: nothing in use before a batch, and a peak that the batches
    of three candidates grew by 9 MiB each."""

    def memory_stats(self) -> dict[str, int]:
        return {"bytes_in_use": 0, "peak_bytes_in_use": 9 * MIB * 3, "bytes_limit": 24 * 1024 * MIB}


def test_on_a_gpu_the_measured_memory_per_candidate_comes_from_the_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:3]
    # The process's resident memory would say 4 MiB a candidate; the device says 9 MiB.
    monkeypatch.setattr(jax, "devices", lambda *a, **k: [_StandInGpu()])
    _, chosen = _fit_two_generations(maps, None, monkeypatch, capsys)
    # 9 MiB measured, times the margin, for 3 candidates: 35 MiB for each map's population (4 MiB would give 15).
    assert "[35/35, 35/35] MiB" in chosen[1]


def test_the_estimate_for_a_population_is_the_plan_of_that_population_within_the_margin(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    vectors = [np.array([lo + (hi - lo) * share for _, lo, hi in PARAMETERS]) for share in (0.2, 0.5, 0.8)]
    plan = loop_bytes([p.batch for p in calibrate_module._prepare_many(item, vectors, rounds=2, seed=2)])
    estimate = calibrate_module.candidate_estimate(item, vectors, rounds=2, seed=2)
    assert plan <= estimate * len(vectors) <= calibrate_module.CONCURRENCY_SAFETY * plan


@pytest.mark.parametrize(
    ("free", "estimate", "expected"),
    [(100, 10, 10), (100, 9, 10), (99, 10, 8), (70, 10, 4), (30, 10, 2), (5, 10, 1), (100, 1, 10)],
)
def test_a_batch_holds_the_whole_population_or_a_power_of_two_of_candidates(
    free: int, estimate: int, expected: int
) -> None:
    assert calibrate_module.batch_size(free, estimate, 10) == expected


def test_a_batch_never_grows_past_the_map_s_previous_batch() -> None:
    assert calibrate_module.batch_size(1000, 10, 10, previous=4) == 4
    assert calibrate_module.batch_size(30, 10, 10, previous=4) == 2


def test_the_batch_sizes_of_a_map_take_few_values_as_the_estimate_changes() -> None:
    sizes = {calibrate_module.batch_size(1000, e, 10) for e in range(10, 400, 3)}
    assert sizes <= {1, 2, 4, 8, 10}


def test_two_evaluations_of_a_map_with_a_moving_estimate_compile_its_loop_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    maps = build(tmp_path)[1:2]
    monkeypatch.setattr(calibrate_module, "candidate_bytes", lambda *a, **k: 100 * MIB)
    monkeypatch.setattr(calibrate_module, "resident_bytes", lambda: 0)
    monkeypatch.setattr(calibrate_module, "loop_bytes", lambda batches: 100 * MIB * len(batches))
    # 40 MiB measured per candidate: the estimate falls from 100 to 52 MiB after the first batch, which at
    # this budget would grow the next batch from 3 candidates to 5.
    monkeypatch.setattr(calibrate_module, "peak_bytes", lambda: 40 * MIB * 3)
    spreads = {
        m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
        for m in maps
    }
    population = np.array(
        [[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.3, 0.5, 0.7, 0.9)]
    ).T
    clear_loop_cache()
    loss = fit_loss(maps, spreads, rounds=2, seed=2, budget=lambda: 300 * MIB, concurrency=1)
    loss(population)
    traces = loop_traces()
    loss(population)
    assert loop_traces() == traces


def test_buhriz_coop_is_left_out_of_the_fit_and_the_report(tmp_path: Path) -> None:
    maps = build(tmp_path)
    maps.append(replace(maps[0], name="buhriz_coop"))
    result = quick(maps, neutral=True)
    assert "buhriz_coop" not in result["split"]["fit"] + result["split"]["held_out"]
    assert "buhriz_coop" not in result["maps"]
    assert result["split"]["fit"]


def _summary_with_bots(tmp_path: Path, security: object, insurgent: object) -> Path:
    # The telemetry samples 2 attackers and 2 defenders; the summary says what the engine really ran.
    write_run(tmp_path, "m", "run-1", 1, capture=None, shift=0.0)
    folder = tmp_path / "m" / "run-1"
    summary = json.loads((folder / "summary.json").read_text())
    summary["rounds"][0].update({"security_bots": security, "insurgent_bots": insurgent})
    (folder / "summary.json").write_text(json.dumps(summary))
    return folder


def test_team_sizes_come_from_the_summary_not_the_sampled_players(tmp_path: Path) -> None:
    _summary_with_bots(tmp_path, 6, 5)
    _, attackers, defenders = load_engine_runs(tmp_path, "m", 1)
    assert (attackers, defenders) == (6, 5)


@pytest.mark.parametrize(("security", "insurgent"), [(None, None), (6, None), (0, 6), (True, 6), ("6", 6)])
def test_team_sizes_fall_back_to_the_telemetry_when_the_summary_has_no_usable_counts(
    tmp_path: Path, security: object, insurgent: object
) -> None:
    _summary_with_bots(tmp_path, security, insurgent)
    _, attackers, defenders = load_engine_runs(tmp_path, "m", 1)
    assert (attackers, defenders) == (2, 2)


def test_the_default_split_holds_out_the_pinned_maps_whatever_other_maps_exist() -> None:
    stock = sorted([*CALIBRATION_HELD_OUT_MAPS, "market_coop", "tell_coop", "contact_coop"])
    grown = sorted([*stock, "hard_rain", "the_sacrifice", "crash_course"])
    assert split(stock, SPLIT_SEED, HELD_OUT)[1] == sorted(CALIBRATION_HELD_OUT_MAPS)
    fit, held = split(grown, SPLIT_SEED, HELD_OUT)
    assert held == sorted(CALIBRATION_HELD_OUT_MAPS)
    assert fit == sorted(set(grown) - CALIBRATION_HELD_OUT_MAPS)
