"""Puppet stuck episodes: a puppet with a move command that does not move."""

from __future__ import annotations

from mapgen.build.playtest import round_result
from mapgen.build.puppet_stuck import MOVE_UNITS, WINDOW_SECONDS, count_puppet_stuck

STAMP = "L 01/02/2030 - 10:00:00: "


def inp(uid: int, t: float, move: str = "point") -> str:
    return (
        f"{STAMP}mapgen_puppet input uid={uid} move={move} stance=stand aim=none fire=0 "
        f"vel=0.0,0.0,0.0 read_vel=0.0,0.0,0.0 weapon=w clip=1 shots=0 sprint=0 t={t:.2f}"
    )


def pos(uid: int, t: float, x: float, y: float = 0.0) -> str:
    return f"{STAMP}mapgen_telemetry pos uid={uid} team=2 x={x} y={y} z=32.0 pitch=0.0 yaw=0.0 t={t:.2f}"


def killed(uid: int) -> str:
    return (
        f'{STAMP}"Killer<9><BOT><#Team_Insurgents>" killed "mapgen_puppet_1<{uid}><BOT><#Team_Security>" '
        'with "m4a1" at (1.0, 2.0, 3.0)'
    )


def second_by_second(uid: int, seconds: int, x_of_t, move: str = "point") -> list[str]:  # type: ignore[no-untyped-def]
    lines: list[str] = []
    for t in range(seconds + 1):
        lines.append(inp(uid, t, move))
        if t % 5 == 0:
            lines.append(pos(uid, t, x_of_t(t)))
    return lines


def test_a_puppet_that_stays_for_a_minute_is_one_episode_of_fifty_seconds() -> None:
    episodes, seconds = count_puppet_stuck(second_by_second(8, 60, lambda t: 100.0))
    assert episodes == 1
    assert seconds == 60 - WINDOW_SECONDS


def test_a_puppet_that_walks_is_not_stuck() -> None:
    assert count_puppet_stuck(second_by_second(8, 60, lambda t: 50.0 * t)) == (0, 0.0)


def test_a_puppet_that_stops_by_command_is_not_stuck() -> None:
    assert count_puppet_stuck(second_by_second(8, 60, lambda t: 100.0, move="stop")) == (0, 0.0)


def test_a_command_that_ends_the_move_ends_the_episode() -> None:
    lines = [*second_by_second(8, 30, lambda t: 100.0), inp(8, 31, "stop"), inp(8, 60, "stop")]
    assert count_puppet_stuck(lines) == (1, 31 - WINDOW_SECONDS)


def test_death_ends_the_episode() -> None:
    lines = [*second_by_second(8, 30, lambda t: 100.0), killed(8), pos(8, 60, 100.0)]
    assert count_puppet_stuck(lines) == (1, 30 - WINDOW_SECONDS)


def test_moving_exactly_the_limit_from_the_episode_start_ends_it() -> None:
    def x_of_t(t: int) -> float:
        return 0.0 if t < 40 else MOVE_UNITS + 100.0 * (t - 40)

    assert count_puppet_stuck(second_by_second(8, 60, x_of_t)) == (1, 30.0)

    def x_just_under(t: int) -> float:
        return 0.0 if t < 40 else MOVE_UNITS - 1 + 0.0 * t

    assert count_puppet_stuck(second_by_second(8, 60, x_just_under)) == (1, 50.0)


def test_puppets_are_counted_apart_and_other_players_are_ignored() -> None:
    lines = second_by_second(8, 60, lambda t: 0.0) + second_by_second(9, 60, lambda t: 80.0 * t)
    lines.append(pos(4, 60, 0.0))
    assert count_puppet_stuck(lines) == (1, 50.0)


def test_a_round_restart_closes_the_episode() -> None:
    lines = second_by_second(8, 30, lambda t: 0.0) + second_by_second(8, 30, lambda t: 80.0 * t)
    assert count_puppet_stuck(lines) == (1, 20.0)


def test_round_result_reports_puppet_values_apart_from_stuck_values() -> None:
    lines = second_by_second(8, 60, lambda t: 100.0)
    result = round_result(lines, lines, wall_minutes=1.0, end_reason="time")
    assert (result.puppet_stuck_episodes, result.puppet_stuck_seconds) == (1, 50.0)
    assert (result.stuck_events, result.stuck_episodes) == (0, 0)
    again = round_result(lines, lines, wall_minutes=1.0, end_reason="time")
    assert again == result


def test_round_result_without_puppets_has_zero_values() -> None:
    result = round_result([], [], wall_minutes=1.0, end_reason="time")
    assert (result.puppet_stuck_episodes, result.puppet_stuck_seconds) == (0, 0.0)


def test_a_move_of_the_limit_inside_the_window_is_not_stuck_and_one_unit_less_is() -> None:
    assert count_puppet_stuck(second_by_second(8, 10, lambda t: MOVE_UNITS * (t // 10)))[0] == 0
    assert count_puppet_stuck(second_by_second(8, 10, lambda t: (MOVE_UNITS - 1) * (t // 10)))[0] == 1
