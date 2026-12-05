"""Calibration on a map built in code and engine telemetry written in code."""

from __future__ import annotations

import gc
import json
import math
import os
import re
from dataclasses import asdict, replace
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
    distributions,
    emd,
    engine_round,
    fit_loss,
    km_median,
    load_engine_runs,
    next_estimate,
    read_fit,
    read_kills,
    simulate,
    simulate_many,
    split,
    tau,
    timing_path,
    warm_population,
    write_fit,
    write_timing,
)
from mapgen.sim.jaxbatch import clear_loop_cache, loop_bytes, loop_traces
from mapgen.sim.jaxplay import play_together
from mapgen_trace.record import RoundRecord
from tests.sim.support import OPEN_AIR
from tests.sim.test_scripted import two_route_map

NAMES = ("alpha", "bravo", "charlie", "delta")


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


def build(root: Path) -> list[MapInput]:
    maps = []
    for i, name in enumerate(NAMES):
        for run in ("run-1", "run-2"):
            write_run(root, name, run, 2, capture=None if i == 0 else 40.0 + 10 * i, shift=10.0 * i)
        runs, attackers, defenders = load_engine_runs(root, name, 1)
        maps.append(MapInput(name, replace(two_route_map(), map_name=name), OPEN_AIR, runs, 2, 2))
        assert (attackers, defenders) == (2, 2)
    return maps


# The fit plays this many candidates in a batch, so a test that only needs a fit does not compile a one-candidate
# loop first to size the batch (the batch sizing tests do).
FIT_CHUNK = 8


def quick(maps: list[MapInput], **more: Any) -> Any:
    return calibrate(
        maps, rounds=3, fit_rounds=2, max_iterations=1, population=2, held_out=2, fit_chunk=FIT_CHUNK, **more
    )


def quick_fit(maps: list[MapInput]) -> dict[str, Any]:
    """The fit document a quick calibration hands out when its fit ends."""
    fits: list[dict[str, Any]] = []
    quick(maps, on_fit=fits.append)
    assert len(fits) == 1
    return fits[0]


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """One calibration shared by the tests that only read the report."""
    return quick(build(tmp_path_factory.mktemp("calibrate")))


@pytest.mark.xdist_group("calibrate_report")
def test_calibrating_twice_with_the_same_seed_writes_identical_bytes(tmp_path: Path, report: Any) -> None:
    assert dumps(quick(build(tmp_path))) == dumps(report)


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
    assert set(own) == {"occupancy", "kills", "lifetimes", "objective_times"}
    assert all(value == pytest.approx(0.0, abs=1e-9) for value in own.values())


def test_a_different_distribution_has_a_positive_distance(tmp_path: Path) -> None:
    maps = build(tmp_path)
    a = distributions(maps[0].runs[0].rounds)
    b = distributions(maps[3].runs[0].rounds)
    assert (emd(a, b)["occupancy"] or 0) > 0
    assert emd(a, b)["objective_times"] is None


@pytest.mark.xdist_group("calibrate_report")
def test_the_report_names_the_split_the_fit_and_every_map(report: Any) -> None:
    assert report["schema"] == {"name": "sim-calibration", "version": 4}
    assert report["split"]["fit"] == split(NAMES, 1, 2)[0]
    assert report["split"]["held_out"] == split(NAMES, 1, 2)[1]
    assert len(report["split"]["held_out"]) == 2
    assert [p["name"] for p in report["fit"]["parameters"]] == [p[0] for p in PARAMETERS]
    for name in NAMES:
        entry = report["maps"][name]
        assert set(entry["emd"]) == {"occupancy", "kills", "lifetimes", "objective_times", "stuck_episodes"}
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
    assert report["fit"]["population"] == 2


@pytest.mark.xdist_group("calibrate_report")
def test_a_confirmation_is_carried_into_the_report_and_leaves_the_fit_unchanged(tmp_path: Path, report: Any) -> None:
    confirmation = {"reports": 1, "maps": [{"map": "alpha", "strategies": 2, "disagreements": []}]}
    with_it = calibrate(
        build(tmp_path),
        rounds=3,
        fit_rounds=2,
        max_iterations=1,
        population=2,
        held_out=2,
        confirmation=confirmation,
        fit_chunk=FIT_CHUNK,
    )
    assert with_it["confirmation"] == confirmation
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
        walks = [a for a in live if a.shape in {(rows, areas), (2 * rows, areas)} and a.dtype == np.int32]
        copies.append((len(sight), len(walks)))
        return play_together(prepared)

    clear_loop_cache()
    monkeypatch.setattr(calibrate_module, "play_together", counting)
    together = simulate_many(item, [*_candidates(), MIDDLE], rounds=2, seed=3)
    clear_loop_cache()
    simulate_many(item, [MIDDLE], rounds=2, seed=3)
    monkeypatch.undo()
    # One sight matrix and one set of walk tables, whether one candidate plays or three.
    assert copies[0][0] == 1
    assert copies[0][1] >= 1
    assert copies[0] == copies[1]
    alone = []
    for vector in [*_candidates(), MIDDLE]:
        clear_loop_cache()
        alone.append(simulate(item, vector, rounds=2, seed=3))
    assert [dumps({"records": [asdict(r) for r in records]}) for records in together] == [
        dumps({"records": [asdict(r) for r in records]}) for records in alone
    ]


def test_the_batched_loss_equals_the_loss_of_each_candidate_scored_alone(tmp_path: Path) -> None:
    maps = build(tmp_path)[1:2]
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
    loss = fit_loss(maps, spreads, rounds=2, seed=2)
    population = np.array(_candidates()).T
    batched = loss(population)
    alone = [float(loss(population[:, [k]])[0]) for k in range(population.shape[1])]
    assert batched.shape == (2,)
    assert [float(v) for v in batched] == alone
    assert len(set(alone)) == 2


@pytest.mark.xdist_group("calibrate_report")
def test_the_fit_wall_time_is_kept_out_of_the_report_and_written_beside_it(tmp_path: Path, report: Any) -> None:
    timing: dict[str, float] = {}
    document = calibrate(
        build(tmp_path),
        rounds=3,
        fit_rounds=2,
        max_iterations=1,
        population=2,
        held_out=2,
        timing=timing,
        fit_chunk=FIT_CHUNK,
    )
    assert dumps(document) == dumps(report)
    assert timing["fit_seconds"] > 0
    written = write_timing(timing, tmp_path / "out" / "calibration.json")
    assert written == timing_path(tmp_path / "out" / "calibration.json") == tmp_path / "out" / "calibration.timing.json"
    assert json.loads(written.read_text())["fit_seconds"] == pytest.approx(timing["fit_seconds"], abs=1e-5)


def test_the_simulated_defenders_follow_the_stock_defender_parameters(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    names = [name for name, _, _ in PARAMETERS]
    near, far = list(MIDDLE), list(MIDDLE)
    near[names.index("hold_scale")], far[names.index("hold_scale")] = 100.0, 4000.0
    near[names.index("hunt_chance")], far[names.index("hunt_chance")] = 0.0, 1.0
    assert _records_bytes(item, near) != _records_bytes(item, far)


@pytest.mark.xdist_group("calibrate_report")
def test_the_report_header_names_the_stock_defender_policy_and_the_fit_cost(report: Any) -> None:
    assert report["defender_policy"] == "stock"
    cost = report["fit_cost"]
    assert cost["scripted_defenders_seconds_per_map"] > 0
    assert cost["stock_defenders_seconds_per_map"] > 0
    assert cost["full_fit_estimate_hours"] > 0


def test_a_six_value_vector_is_refused(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    with pytest.raises(CalibrationError, match="10 values"):
        simulate(item, [1.0, 1.0, 0.3, 0.5, 0.5, 800.0], rounds=1, seed=1)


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


@pytest.mark.xdist_group("calibrate_report")
def test_a_suspect_baseline_is_left_out_of_the_fit_and_listed_with_its_reasons(tmp_path: Path, report: Any) -> None:
    maps = build(tmp_path)
    summary = tmp_path / "alpha" / "run-2" / "summary.json"
    document = json.loads(summary.read_text())
    summary.write_text(json.dumps({**document, "suspect": True, "suspect_reasons": ["stacked"]}))
    runs, _, _ = load_engine_runs(tmp_path, "alpha", 1)
    maps[0] = replace(maps[0], runs=runs)
    result = quick(maps)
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


def test_the_report_is_identical_for_any_report_chunk_size(tmp_path: Path) -> None:
    maps = build(tmp_path)

    def run(chunk: int) -> bytes:
        return dumps(
            calibrate(
                maps,
                rounds=5,
                fit_rounds=2,
                max_iterations=1,
                population=2,
                held_out=2,
                report_chunk=chunk,
                fit_chunk=FIT_CHUNK,
            )
        )

    assert run(2) == run(5)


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
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.5, 0.9)]).T

    def run(chunk: int) -> list[float]:
        return [float(v) for v in fit_loss(maps, spreads, rounds=2, seed=2, chunk=chunk)(population)]

    # The fit's search sees only these losses, so equal losses give the same report. Chunks of 1, of 2 (2 and 1)
    # and the whole population.
    assert run(1) == run(2) == run(3)


def test_a_short_last_batch_reuses_the_loop_of_the_full_batches_and_keeps_the_losses(tmp_path: Path) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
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
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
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
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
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


def test_no_fit_batch_holds_more_candidates_than_the_budget_holds_at_the_estimate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.3, 0.5, 0.7, 0.9)])
    ones = {m.name: calibrate_module.candidate_estimate(m, list(population), rounds=2, seed=2) for m in maps}
    # Room for exactly three candidates of the larger map at its estimate, and not for four.
    budget = 3 * max(ones.values()) + 1
    loss = fit_loss(maps, spreads, rounds=2, seed=2, budget=lambda: budget)
    capsys.readouterr()
    loss(population.T)
    lines = [line for line in capsys.readouterr().err.splitlines() if " candidates " in line and "chunk of " in line]
    sizes = {
        m.name: [int(line.split("chunk of ")[1].split(",")[0]) for line in lines if f"fit: {m.name} " in line]
        for m in maps
    }
    # Each map's first batch follows its estimate, and no batch holds more than the budget allows.
    assert all(s[0] == 3 for s in sizes.values())
    assert all(size <= 3 for s in sizes.values() for size in s)


def test_a_map_is_released_only_when_the_budget_cannot_also_hold_the_next_map(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = build(tmp_path)[1:3]
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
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
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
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
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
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


def _warm_report(maps: list[MapInput]) -> Any:
    return calibrate(maps, rounds=3, fit_rounds=2, max_iterations=2, population=2, held_out=2, fit_chunk=FIT_CHUNK)


def test_a_warm_start_reaches_the_loss_of_its_source_with_fewer_evaluations(tmp_path: Path) -> None:
    maps = build(tmp_path)
    source: Any = _warm_report(maps)
    warm: Any = calibrate(
        maps, rounds=3, fit_rounds=2, held_out=2, max_iterations=1, population=1, warm_start=source, fit_chunk=FIT_CHUNK
    )
    assert source["fit"]["search"]["kind"] == "global"
    assert warm["fit"]["search"]["kind"] == "warm"
    assert warm["fit"]["loss"] <= source["fit"]["loss"]
    assert warm["fit"]["search"]["evaluations"] < source["fit"]["search"]["evaluations"]
    assert warm["fit"]["search"]["source_inputs_sha256"]


@pytest.mark.xdist_group("calibrate_report")
def test_a_warm_start_twice_writes_identical_bytes(tmp_path: Path, report: Any) -> None:
    maps = build(tmp_path)
    first, second = (
        calibrate(maps, rounds=3, fit_rounds=2, held_out=2, max_iterations=1, warm_start=report, fit_chunk=FIT_CHUNK)
        for _ in range(2)
    )
    assert dumps(first) == dumps(second)


def test_warm_candidates_start_at_the_previous_optimum_and_stay_inside_the_bounds() -> None:
    start = [(lo + hi) / 2 for _, lo, hi in PARAMETERS]
    candidates = warm_population(start, 10, seed=1)
    assert candidates.shape == (10, len(PARAMETERS))
    assert list(candidates[0]) == start
    for row in candidates:
        assert all(lo <= v <= hi for v, (_, lo, hi) in zip(row, PARAMETERS, strict=True))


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


@pytest.mark.xdist_group("calibrate_report")
def test_a_warm_start_value_on_its_bound_is_accepted(tmp_path: Path, report: Any) -> None:
    on_bound = _edited(report, lambda p: p[0].__setitem__("fitted", p[0]["high"]))
    calibrate(
        build(tmp_path), rounds=3, fit_rounds=2, held_out=2, max_iterations=1, warm_start=on_bound, fit_chunk=FIT_CHUNK
    )


def test_a_warm_start_from_something_that_is_not_a_report_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError):
        calibrate(build(tmp_path), warm_start=[1, 2])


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
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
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
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
    population = np.array(
        [[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.3, 0.5, 0.7, 0.9)]
    ).T
    count = population.shape[1]
    plan, measured_each, budget = 1000, 100, 2000
    # A fake plan of 1000 B per candidate and a growth of 100 B per candidate in a budget of 2000 B.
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
    # The first batch follows the plan (2000 // 1000); the next follow the measurement (2000 // 130).
    assert sizes[0] == 2
    assert all(size == min(budget // math.ceil(measured_each * 1.3), count) for size in sizes[1:])


@pytest.mark.xdist_group("calibrate_report")
def test_the_fit_is_saved_before_the_report_and_survives_a_failing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = tmp_path / "out" / "calibration.fit.json"

    def broken(*args: Any, **kwargs: Any) -> Any:
        assert saved.is_file()
        raise MemoryError("report ran out of memory")

    monkeypatch.setattr(calibrate_module, "simulate", broken)
    with pytest.raises(MemoryError):
        quick(build(tmp_path / "maps"), on_fit=lambda fit: write_fit(fit, saved))
    assert read_fit(json.loads(saved.read_text()))["fit"]["parameters"][0]["name"] == PARAMETERS[0][0]
    assert not list(saved.parent.glob("*.tmp"))


@pytest.mark.xdist_group("calibrate_report")
def test_the_fit_file_has_identical_bytes_across_two_runs(tmp_path: Path) -> None:
    first = quick_fit(build(tmp_path / "a"))
    second = quick_fit(build(tmp_path / "b"))
    assert dumps(first) == dumps(second)
    assert first["schema"] == {"name": "sim-calibration-fit", "version": 1}


@pytest.mark.xdist_group("calibrate_report")
def test_a_report_from_a_saved_fit_equals_the_report_of_a_full_run(tmp_path: Path, report: Any) -> None:
    fit = json.loads(dumps(quick_fit(build(tmp_path / "a"))))
    maps = build(tmp_path / "b")
    assert dumps(quick(maps, fit_from=fit)) == dumps(report)


@pytest.mark.xdist_group("calibrate_report")
def test_a_fit_file_of_another_parameter_list_or_schema_version_is_refused(tmp_path: Path) -> None:
    fit = json.loads(dumps(quick_fit(build(tmp_path / "a"))))
    renamed = json.loads(json.dumps(fit))
    renamed["fit"]["parameters"][0]["name"] = "something_else"
    shorter = json.loads(json.dumps(fit))
    del shorter["fit"]["parameters"][-1]
    newer = {**fit, "schema": {"name": "sim-calibration-fit", "version": 2}}
    bad_files: list[Any] = [renamed, shorter, newer, {"schema": {"name": "sim-calibration", "version": 1}}, []]
    for bad in bad_files:
        with pytest.raises(CalibrationError):
            read_fit(bad)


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
    assert main(["sim", "calibrate", str(tmp_path), "--fit-from", str(fit), "--out", str(tmp_path / "r.json")]) == 1
    assert "parameter list changed" in capsys.readouterr().err
    fit.write_text("{")
    assert main(["sim", "calibrate", str(tmp_path), "--fit-from", str(fit), "--out", str(tmp_path / "r.json")]) == 1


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
    spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
    population = np.array([[lo + (hi - lo) * share for _, lo, hi in PARAMETERS] for share in (0.1, 0.5, 0.9)]).T
    capsys.readouterr()
    loss = fit_loss(maps, spreads, rounds=2, seed=2, budget=lambda: 400 * MIB, concurrency=concurrency)
    values = [loss(population).tobytes(), loss(population).tobytes()]
    lines = [line.split("] ", 1)[1] for line in capsys.readouterr().err.splitlines()]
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


def test_the_estimate_for_a_population_is_the_plan_of_that_population_within_the_margin(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    vectors = [np.array([lo + (hi - lo) * share for _, lo, hi in PARAMETERS]) for share in (0.2, 0.5, 0.8)]
    plan = loop_bytes([p.batch for p in calibrate_module._prepare_many(item, vectors, rounds=2, seed=2)])
    estimate = calibrate_module.candidate_estimate(item, vectors, rounds=2, seed=2)
    assert plan <= estimate * len(vectors) <= calibrate_module.CONCURRENCY_SAFETY * plan
