"""The engine/simulator comparison numbers, from traces and logs built in code."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.sim.calibrate import PARAMETERS, CalibrationError
from mapgen.sim.compare import (
    KillEvent,
    RoundTrace,
    Sample,
    compare,
    engine_input_stats,
    engine_kills,
    engine_traces,
    sim_traces,
    trace_metrics,
)
from tests.sim.test_calibrate import build

OBJ = (0.0, 0.0)


def s(t: float, uid: int, team: int, x: float, y: float) -> Sample:
    return Sample(t, uid, team, x, y, OBJ)


def trace() -> RoundTrace:
    samples = (
        s(5, 1, 2, 0, 0),
        s(10, 1, 2, 100, 0),  # attacker 1 moves 100
        s(15, 1, 2, 100, 25),  # and exactly 25 more: not standing still
        s(5, 2, 2, 50, 50),
        s(10, 2, 2, 50, 50),  # attacker 2 stands still
        s(5, 3, 3, 800, 0),  # exactly 800 from the objective: near
        s(5, 4, 3, 801, 0),  # 801: not near
    )
    kills = (KillEvent(30.0, 3, 2), KillEvent(20.0, 2, 3), KillEvent(40.0, 2, 2), KillEvent(50.0, 3, 2))
    return RoundTrace(samples, kills, 120.0, 1, 2)


def test_contact_deaths_and_kill_ratio() -> None:
    m = trace_metrics([trace()])
    assert m["first_contact_seconds_median"] == 20.0
    assert m["attacker_deaths_per_minute"] == 1.5
    assert m["attacker_kills_per_attacker_death"] == pytest.approx(1 / 3)  # 3 attacker deaths in 2 minutes
    assert m["defender_deaths_per_minute"] == 0.5
    assert m["attacker_kills_per_attacker_death"] == pytest.approx(1 / 3)
    assert m["team_kills_per_round"] == 1.0
    assert m["objectives_per_round"] == 1.0
    assert m["stuck_episodes_per_round"] == 2.0


def test_movement_counts_only_attackers_and_stillness() -> None:
    m = trace_metrics([trace()])
    # 125 units over two 5 s steps of attacker 1 and one of attacker 2: 15 s
    assert m["attacker_units_moved_per_minute"] == pytest.approx(125 / (15 / 60))
    assert m["attacker_still_share"] == pytest.approx(1 / 3)  # only the idle attacker; 25 units is not still


def test_defender_distance_and_the_800_boundary() -> None:
    m = trace_metrics([trace()])
    assert m["defender_share_within_800"] == 0.5
    assert m["defender_objective_distance_median"] == 800.5


def test_rounds_without_kills_leave_contact_empty() -> None:
    m = trace_metrics([RoundTrace((), (), 60.0, 0)])
    assert m["first_contact_seconds_median"] is None
    assert m["rounds_without_a_kill"] == 1.0
    assert m["attacker_kills_per_attacker_death"] is None


def test_engine_kill_times_come_from_position_lines_of_the_first_round(tmp_path: Path) -> None:
    log = tmp_path / "server-logs.log"
    kill = (
        'L 12/02/2026 - 22:00:{s:02d}: "BOT A<2><BOT><#Team_Insurgent>" killed '
        '"p<8><BOT><#Team_Security>" with "rpk<1>" at (1.0, 2.0, 3.0)'
    )
    pos = "L 12/02/2026 - 22:00:{s:02d}: mapgen_telemetry pos uid=4 team=3 x=1.0 y=1.0 z=1.0 t={t}"
    lines = [
        pos.format(s=10, t="5.00"),
        kill.format(s=15),
        pos.format(s=20, t="15.00"),
        'L 12/02/2026 - 22:00:21: Team "#Team_Insurgent" triggered "Round_Win"',
        kill.format(s=22),  # a later round: ignored
    ]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    kills = engine_kills(log, {"security": 2, "insurgent": 3})
    assert kills == [KillEvent(10.0, 3, 2, 1.0, 2.0)]


def test_puppet_input_shares(tmp_path: Path) -> None:
    head = "L 12/02/2026 - 22:00:00: mapgen_puppet input uid=8 move=point stance=stand "
    quiet = (
        head
        + "aim=none fire=0 usercmds=1 buttons=0 vel=1,1,0 angles=0.0,90.0 read_vel=0.0,0.0,0.0 read_angles=0.0,90.0 t=1"
    )
    busy = (
        head
        + "aim=enemy fire=1 usercmds=1 buttons=0 vel=1,1,0 angles=0.0,90.0 read_vel=5.0,0.0,0.0 "
        + "read_angles=10.0,90.0 t=1"
    )
    run = tmp_path
    (run / "server-logs.log").write_text(quiet + "\n" + busy + "\n", encoding="utf-8")
    stats = engine_input_stats(run)
    assert stats["input_lines"] == 2.0
    assert stats["fire_share"] == 0.5
    assert stats["aim_set_share"] == 0.5
    assert stats["read_velocity_nonzero_share"] == 0.5
    assert stats["read_angles_changed_share"] == 0.5


def test_the_active_objective_follows_the_captures(tmp_path: Path) -> None:
    summary = {"rounds": [{"captures": [{"t": 12.0}], "stuck_episodes": 0}]}
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    rows = [
        {"uid": 4, "team": 3, "x": 1, "y": 1, "z": 0, "t": 10.0},
        {"uid": 4, "team": 3, "x": 1, "y": 1, "z": 0, "t": 15.0},
    ]
    (tmp_path / "telemetry-1.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (tmp_path / "server-logs.log").write_text("", encoding="utf-8")
    (trace,) = engine_traces(tmp_path, [(100.0, 0.0), (0.0, 200.0)])
    assert [s.objective for s in trace.samples] == [(100.0, 0.0), (0.0, 200.0)]
    assert trace.objectives == 1


def test_the_simulator_side_plays_a_fitted_vector_with_the_stock_defenders(tmp_path: Path) -> None:
    item = build(tmp_path)[1]
    vector = [(lo + hi) / 2 for _, lo, hi in PARAMETERS]
    traces = sim_traces(item, vector, rounds=3, seed=2)
    assert {s.team for tr in traces for s in tr.samples} == {2, 3}
    assert all(k.killer_team != k.victim_team for tr in traces for k in tr.kills)
    document = compare([item], tmp_path, vector=vector, rounds=3, seed=2)
    assert document["defender_policy"] == "stock"
    assert document["parameters"] == vector


def test_a_vector_of_the_older_ten_parameters_is_refused_by_the_comparison(tmp_path: Path) -> None:
    refused = rf"has {len(PARAMETERS)} values \(.*\), not 10: run the calibration again"
    with pytest.raises(CalibrationError, match=refused):
        compare([], tmp_path, vector=[1.0, 1.0, 0.3, 0.5, 0.5, 0.3, 1.0, 1000.0, 30.0, 0.3])
