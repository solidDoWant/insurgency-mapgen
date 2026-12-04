"""Stuck episodes: one count per bot's trouble spot, and the puppet left out."""

from __future__ import annotations

from mapgen.build.gate import check
from mapgen.build.playtest import LEADER_NAME, round_result
from mapgen.build.stuck import MOVE_UNITS, count_stuck_episodes

STAMP = "L 01/02/2030 - 10:00:00: "


def stuck(uid: int, x: float, y: float = 0.0, name: str = "BOT Will") -> str:
    return (
        f'{STAMP}"{name}<{uid}><BOT><#Team_Security>" stuck (position "{x} {y} 32.0") '
        '(duration "2.48") path_goal ( "1900.00 -1475.00 32.03" )'
    )


def pos(uid: int, x: float, y: float = 0.0) -> str:
    return f"{STAMP}mapgen_telemetry pos uid={uid} team=2 x={x} y={y} z=32.0 t=10.00"


def killed(uid: int) -> str:
    return (
        f'{STAMP}"Killer<9><BOT><#Team_Insurgents>" killed "BOT Will<{uid}><BOT><#Team_Security>" '
        'with "m4a1" at (1.0, 2.0, 3.0)'
    )


def test_one_line_is_one_episode() -> None:
    assert count_stuck_episodes([stuck(8, 0)]) == 1


def test_many_lines_while_the_bot_stays_are_one_episode() -> None:
    assert count_stuck_episodes([stuck(8, 0), stuck(8, 10), stuck(8, 63.5), pos(8, 20)]) == 1


def test_a_move_of_exactly_the_limit_ends_the_episode_and_one_unit_less_does_not() -> None:
    limit = float(MOVE_UNITS)
    assert count_stuck_episodes([stuck(8, 0), pos(8, limit), stuck(8, limit)]) == 2
    assert count_stuck_episodes([stuck(8, 0), pos(8, limit - 1), stuck(8, limit - 1)]) == 1


def test_a_stuck_line_far_from_the_start_is_a_new_episode() -> None:
    assert count_stuck_episodes([stuck(8, 0), stuck(8, 100), stuck(8, 110)]) == 2


def test_death_ends_the_episode() -> None:
    assert count_stuck_episodes([stuck(8, 0), killed(8), stuck(8, 0)]) == 2


def test_bots_are_counted_apart() -> None:
    assert count_stuck_episodes([stuck(8, 0), stuck(9, 0), stuck(8, 5), stuck(9, 5)]) == 2


def test_the_puppet_is_in_no_count() -> None:
    puppet = stuck(3, 0, name=LEADER_NAME)
    lines = [stuck(8, 0), puppet, puppet, killed(3)]
    result = round_result(lines, lines, wall_minutes=1.0, end_reason="time")
    assert (result.stuck_events, result.stuck_episodes) == (1, 1)
    entered = [
        f'{STAMP}"{LEADER_NAME}<3><BOT><>" entered the game',
        f'{STAMP}"{LEADER_NAME}<3><BOT><>" joined team "#Team_Security"',
        f'{STAMP}"BOT Will<8><BOT><>" entered the game',
        f'{STAMP}"BOT Will<8><BOT><>" joined team "#Team_Security"',
        f'{STAMP}"Killer<9><BOT><#Team_Insurgents>" killed "{LEADER_NAME}<3><BOT><#Team_Security>" '
        'with "m4a1" at (1.0, 2.0, 3.0)',
        pos(3, 0),
    ]
    both = round_result(entered, entered, wall_minutes=1.0, end_reason="time")
    assert both.bots == 1
    assert both.kills == 0


def summary(episodes: int | None) -> dict[str, object]:
    row: dict[str, object] = {"stuck_events": 90, "minutes": 15, "kills": 1, "bots": 12}
    if episodes is not None:
        row["stuck_episodes"] = episodes
    return {"timescale": 4, "rounds": [row] * 3}


def baseline(**extra: int) -> dict[str, object]:
    return {"timescale": 4, "stuck_events": 90, "bots": 12, "game_minutes": 45.0, **extra}


def test_gate_counts_episodes_when_build_and_baselines_have_them() -> None:
    result = check(summary(3), [baseline(stuck_episodes=54)] * 3)
    assert result.baseline_median == 54 / (12 * 45.0)
    assert result.rate == 9 / (12 * 45.0)


def test_gate_counts_lines_when_a_baseline_has_no_episodes() -> None:
    result = check(summary(3), [baseline(stuck_episodes=54), baseline(), baseline()])
    assert result.baseline_median == 90 / (12 * 45.0)
    assert result.rate == 270 / (12 * 45.0)


def test_gate_counts_lines_when_the_build_has_no_episodes() -> None:
    result = check(summary(None), [baseline(stuck_episodes=54)] * 3)
    assert result.rate == 270 / (12 * 45.0)


def timeline(uid: int, action: str, dist: float = 300.0) -> str:
    return f"{STAMP}mapgen_director bot_timeline bot={uid} action={action} dist={dist:.1f} has_target=1 t=5.00"


def test_an_escorting_bot_with_a_leader_has_no_episode() -> None:
    lines = [timeline(8, "CINSBotEscort"), stuck(8, 0), stuck(8, 10), pos(8, 500), stuck(8, 500)]
    assert count_stuck_episodes(lines) == 0


def test_stuck_lines_after_the_timeline_shows_another_action_count() -> None:
    lines = [timeline(8, "CINSBotEscort"), stuck(8, 0), timeline(8, "CINSBotCombat"), pos(8, 500), stuck(8, 500)]
    assert count_stuck_episodes(lines) == 1


def test_an_escort_sample_without_a_leader_does_not_leave_the_episode_out() -> None:
    assert count_stuck_episodes([timeline(8, "CINSBotEscort", -1.0), stuck(8, 0)]) == 1


def test_the_timeline_of_another_bot_does_not_leave_the_episode_out() -> None:
    assert count_stuck_episodes([timeline(9, "CINSBotEscort"), stuck(8, 0)]) == 1


def test_an_episode_that_began_before_the_escort_sample_still_counts() -> None:
    lines = [stuck(8, 0), timeline(8, "CINSBotEscort"), stuck(8, 10)]
    assert count_stuck_episodes(lines) == 1


def test_a_uid_of_thousands_of_digits_skips_the_line() -> None:
    huge = "9" * 5000
    line = f'L 12/01/2026 - 12:53:51: "BOT A<{huge}><BOT><#Team_Security>" stuck (position "1 2 3")'
    assert count_stuck_episodes([line, stuck(8, 0)]) == 1


def test_thousands_of_digits_in_the_other_line_kinds_are_skipped() -> None:
    huge = "9" * 5000
    stamp = "L 12/01/2026 - 12:53:51: "
    lines = [
        stuck(8, 0),
        f"{stamp}mapgen_director bot_timeline bot={huge} action=CINSBotEscort dist=5",
        f'{stamp}"A<1><BOT><#Team_Security>" killed "B<{huge}><BOT><#Team_Insurgent>"',
        f"{stamp}mapgen_telemetry pos uid={huge} team=2 x=0 y=0 z=0",
    ]
    assert count_stuck_episodes(lines) == 1


def test_round_minutes_come_from_the_log_stamps_not_from_when_the_console_was_read() -> None:
    lines = [
        "L 01/02/2030 - 10:00:00: Loading map",
        'L 01/02/2030 - 10:02:10: Team "#Team_Security" triggered "Round_Win"',
        "L 01/02/2030 - 10:03:10: Log file closed",
    ]
    result = round_result(lines, lines, wall_minutes=3.03, end_reason="round_win", timescale=4)
    assert result.wall_minutes == 2.17
    assert result.minutes == 8.67


def test_round_minutes_of_a_time_end_keep_the_measured_time() -> None:
    lines = ["L 01/02/2030 - 10:00:00: a", "L 01/02/2030 - 10:01:00: b"]
    assert round_result(lines, lines, wall_minutes=9.0, end_reason="time", timescale=2).minutes == 18.0


def test_round_minutes_fall_back_to_the_measured_time_without_stamps() -> None:
    assert round_result(["no stamp"], [], wall_minutes=1.5, end_reason="time", timescale=2).minutes == 3.0
