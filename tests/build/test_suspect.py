"""A stacked baseline is flagged as suspect."""

from __future__ import annotations

from mapgen.build.models import RoundResult
from mapgen.build.playtest import round_result
from mapgen.build.suspect import suspect_reasons


def rnd(kills: int, deaths: int, minutes: float, winner: str | None = "security", stages: int = 1) -> RoundResult:
    return RoundResult(
        minutes=minutes,
        end_reason="round_win",
        kills=kills + deaths,
        stuck_events=0,
        bots=8,
        security_kills=kills,
        security_deaths=deaths,
        winner=winner,
        stages_reached=stages,
    )


def test_a_normal_baseline_is_not_suspect() -> None:
    rounds = [rnd(10, 5, 12.0), rnd(8, 6, 14.0, winner="insurgent")]
    assert suspect_reasons(rounds, 15) == []


def test_a_kill_death_ratio_above_five_is_suspect_but_five_is_not() -> None:
    assert suspect_reasons([rnd(25, 5, 14.0, winner="insurgent")], 15) == []
    reasons = suspect_reasons([rnd(26, 5, 14.0, winner="insurgent")], 15)
    assert len(reasons) == 1
    assert "kill/death" in reasons[0]


def test_attackers_with_kills_and_no_deaths_are_suspect() -> None:
    assert suspect_reasons([rnd(3, 0, 14.0, winner="insurgent")], 15)


def test_winning_every_round_fast_is_suspect_but_one_slow_round_is_not() -> None:
    fast = [rnd(5, 5, 7.5), rnd(5, 5, 3.0)]
    reasons = suspect_reasons(fast, 15)
    assert len(reasons) == 1
    assert "won every round" in reasons[0]
    assert suspect_reasons([*fast, rnd(5, 5, 7.6)], 15) == []


def test_a_lost_round_stops_the_fast_win_rule() -> None:
    assert suspect_reasons([rnd(5, 5, 3.0), rnd(5, 5, 3.0, winner="insurgent")], 15) == []


def test_the_time_limit_grows_with_the_objectives_reached() -> None:
    assert suspect_reasons([rnd(5, 5, 20.0, stages=3)], 15)
    assert suspect_reasons([rnd(5, 5, 23.0, stages=3)], 15) == []


def test_round_result_counts_attacker_kills_deaths_and_winner() -> None:
    stamp = "L 05/01/2026 - 12:00:00: "

    def kill(killer_team: str, victim_team: str) -> str:
        return (
            f'{stamp}"a<5><BOT><#Team_{killer_team}>" killed "b<6><BOT><#Team_{victim_team}>" '
            'with "weapon_m4a1" at (1.0, 2.0, 3.0)'
        )

    lines = [
        kill("Security", "Insurgent"),
        kill("Security", "Insurgent"),
        kill("Insurgent", "Security"),
        kill("Security", "Security"),
        f'{stamp}Team "#Team_Security" triggered "Round_Win"',
    ]
    result = round_result(lines, lines, 1.0, "round_win")
    assert (result.security_kills, result.security_deaths, result.winner) == (2, 1, "security")
