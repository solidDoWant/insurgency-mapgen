"""The per-stage comparison of engine and simulator rounds, from traces built in code."""

from __future__ import annotations

import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.compare import KillEvent, RoundTrace
from mapgen.sim.stage_compare import compare_traces, document_of, render_markdown, side_values

OBJECTIVES = [(0.0, 0.0), (1000.0, 0.0)]


def kill(t: float, victim: int, x: float, y: float = 0.0) -> KillEvent:
    return KillEvent(t, 5 - victim, victim, x, y)


# Attackers are team 2, defenders team 3. Stage 1 runs to 100 s, stage 2 from 100 s on.
ENGINE = [
    RoundTrace((), (kill(20, 2, 399), kill(30, 3, 5), kill(130, 2, 1000)), 200.0, 1, None, (100.0,), "time"),
    RoundTrace((), (kill(40, 2, 400), kill(150, 2, 1500)), 300.0, 2, None, (100.0, 250.0), "attackers_win"),
]
SIMULATOR = [
    RoundTrace((), (kill(10, 2, 100), kill(12, 2, 900)), 90.0, 0, None, (), "defenders_win"),
    RoundTrace((), (kill(40, 3, 0),), 120.0, 1, None, (50.0,), "attackers_win"),
]


def value(side: list[RoundTrace], scope: str, name: str) -> float | None:
    return side_values(side, OBJECTIVES)[scope][name]


def test_objectives_per_round_and_round_end_shares() -> None:
    assert value(ENGINE, "map", "objectives_per_round") == 1.5
    assert value(SIMULATOR, "map", "objectives_per_round") == 0.5
    assert value(ENGINE, "map", "round_end_time_share") == 0.5
    assert value(SIMULATOR, "map", "round_end_defenders_win_share") == 0.5


def test_first_kill_is_counted_from_the_stage_start() -> None:
    # Engine stage 1: first kills at 20 and 40 s. Stage 2 (from the 100 s capture): 130 and 150 give 30 and 50.
    assert value(ENGINE, "stage 1", "first_kill_seconds_median") == 30.0
    assert value(ENGINE, "stage 2", "first_kill_seconds_median") == 40.0
    assert value(SIMULATOR, "stage 2", "first_kill_seconds_median") is None  # no kill in stage 2


def test_kills_per_stage_count_each_team_over_the_rounds_that_reached_it() -> None:
    assert value(ENGINE, "stage 1", "attacker_deaths_per_round") == 1.0
    assert value(ENGINE, "stage 1", "defender_deaths_per_round") == 0.5
    assert value(ENGINE, "stage 2", "attacker_deaths_per_round") == 1.0
    assert value(SIMULATOR, "stage 2", "rounds_reaching_share") == 0.5
    assert value(SIMULATOR, "stage 2", "attacker_deaths_per_round") == 0.0


def test_attacker_deaths_are_binned_by_distance_to_the_active_objective() -> None:
    # 399 is under 400; 400 is in the next bin. Stage 2 deaths are measured from (1000, 0): 0 and 500.
    assert value(ENGINE, "stage 1", "attacker_deaths_per_round_at_0-400") == 0.5
    assert value(ENGINE, "stage 1", "attacker_deaths_per_round_at_400-800") == 0.5
    assert value(ENGINE, "stage 2", "attacker_deaths_per_round_at_0-400") == 0.5
    assert value(ENGINE, "stage 2", "attacker_deaths_per_round_at_400-800") == 0.5


def test_rows_sort_by_the_largest_difference_and_unmeasured_rows_come_last() -> None:
    rows = compare_traces(ENGINE, SIMULATOR, OBJECTIVES)["rows"]
    assert isinstance(rows, list)
    differences = [r["difference"] for r in rows if r["difference"] is not None]
    assert differences == sorted(differences, key=abs, reverse=True)
    nulls = [i for i, r in enumerate(rows) if r["difference"] is None]
    assert nulls == list(range(len(rows) - len(nulls), len(rows)))
    row = next(r for r in rows if (r["scope"], r["value"]) == ("map", "objectives_per_round"))
    assert (row["engine"], row["simulator"], row["difference"]) == (1.5, 0.5, -1.0)


def test_round_counts_compare_as_fractions_of_each_sides_rounds() -> None:
    def side(total: int, reaching: int) -> list[RoundTrace]:
        return [RoundTrace((), (), 10.0, 0, None, (5.0,) if i < reaching else (), "time") for i in range(total)]

    # Stage 2 is reached by 3 of 6 rounds and by 30 of 60: equal fractions, so no gap.
    rows = compare_traces(side(6, 3), side(60, 30), OBJECTIVES)["rows"]
    assert isinstance(rows, list)
    row = next(r for r in rows if (r["scope"], r["value"]) == ("stage 2", "rounds_reaching_share"))
    assert (row["engine"], row["simulator"], row["difference"]) == (0.5, 0.5, 0.0)
    assert (row["engine_count"], row["simulator_count"]) == (3, 30)
    # Unequal fractions (1/6 against 30/60) rank by the fractions: the gap is 1/3, not 29.
    rows = compare_traces(side(6, 1), side(60, 30), OBJECTIVES)["rows"]
    assert isinstance(rows, list)
    row = next(r for r in rows if (r["scope"], r["value"]) == ("stage 2", "rounds_reaching_share"))
    assert row["difference"] == pytest.approx(1 / 3)


def test_output_is_byte_identical_and_carries_the_schema_version() -> None:
    def build() -> tuple[bytes, str]:
        entry = {"name": "m", **compare_traces(ENGINE, SIMULATOR, OBJECTIVES)}
        document = document_of([entry], vector=[1.0], rounds=2, seed=1)
        return dumps(document), render_markdown(document, "m")

    first, second = build(), build()
    assert first == second
    assert b'"version": 2' in first[0]
    assert "not recorded" in first[1]
    assert "first_contact" in first[1]


@pytest.mark.parametrize("side", [[], ENGINE])
def test_empty_sides_give_no_numbers_instead_of_a_crash(side: list[RoundTrace]) -> None:
    rows = compare_traces(side, [], OBJECTIVES)["rows"]
    assert isinstance(rows, list)
    assert rows
