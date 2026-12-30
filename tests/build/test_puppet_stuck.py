"""Puppet stuck episodes: a puppet with a move command that does not move."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict

from mapgen.build.models import PuppetDoors, PuppetStuckEpisode
from mapgen.build.playtest import round_result
from mapgen.build.puppet_stuck import (
    MOVE_UNITS,
    NEAR_HEIGHT,
    NEAR_UNITS,
    WINDOW_SECONDS,
    Obstacle,
    count_puppet_stuck,
    read_puppet_lines,
)

STAMP = "L 01/02/2030 - 10:00:00: "


def inp(uid: int, t: float, move: str = "point") -> str:
    return (
        f"{STAMP}mapgen_puppet input uid={uid} move={move} stance=stand aim=none fire=0 "
        f"vel=0.0,0.0,0.0 read_vel=0.0,0.0,0.0 weapon=w clip=1 shots=0 sprint=0 t={t:.2f}"
    )


def intent(uid: int, t: float, vel: str) -> str:
    """The line of a puppet that runs an intent: ``move=`` is ``stop`` whatever the intent orders."""
    return inp(uid, t, "stop").replace(" vel=0.0,0.0,0.0 ", f" vel={vel} ")


def pos(uid: int, t: float, x: float, y: float = 0.0) -> str:
    return f"{STAMP}mapgen_telemetry pos uid={uid} team=2 x={x} y={y} z=32.0 pitch=0.0 yaw=0.0 t={t:.2f}"


def killed(uid: int) -> str:
    return (
        f'{STAMP}"Killer<9><BOT><#Team_Insurgents>" killed "mapgen_puppet_1<{uid}><BOT><#Team_Security>" '
        'with "m4a1" at (1.0, 2.0, 3.0)'
    )


def second_by_second(uid: int, seconds: int, x_of_t: Callable[[int], float], move: str = "point") -> list[str]:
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


def door_line(uid: int, ident: str, mode: str, open_s: float) -> str:
    return f"{STAMP}mapgen_puppet door uid={uid} {ident} mode={mode} open={open_s:.2f}"


def box(entity: int, kind: str, x0: float, x1: float, *, z0: float = 0.0, z1: float = 96.0) -> Obstacle:
    return Obstacle(entity, kind, (x0, -16.0, z0), (x1, 16.0, z1))


def stuck_at(x: float, obstacles: list[Obstacle]) -> list[PuppetStuckEpisode]:
    lines = second_by_second(8, 60, lambda t: x)
    return read_puppet_lines(lines, obstacles)[0]


def test_door_lines_are_counted_in_total_and_by_mode() -> None:
    lines = [
        door_line(8, "hammerid=41", "use", 1.5),
        door_line(9, "hammerid=41", "use", 1.7),
        door_line(8, "bsp=12", "touch", 0.9),
    ]
    _, _, doors = read_puppet_lines(lines)
    assert doors == PuppetDoors(total=3, modes={"touch": 1, "use": 2})
    assert read_puppet_lines([])[2] == PuppetDoors()


def test_a_malformed_door_line_is_not_counted() -> None:
    lines = [door_line(8, "foo=1", "use", 1.0), door_line(8, "hammerid=4", "use", float("inf"))]
    assert read_puppet_lines(lines)[2].total == 0


def test_a_stuck_episode_at_a_door_names_the_door() -> None:
    (episode,) = stuck_at(100.0, [box(7, "door", 110.0, 130.0)])
    assert (episode.entity, episode.kind, episode.uid) == (7, "door", 8)


def test_a_stuck_episode_at_a_window_names_the_window() -> None:
    (episode,) = stuck_at(100.0, [box(9, "window", 110.0, 130.0)])
    assert (episode.entity, episode.kind) == (9, "window")


def test_a_stuck_episode_away_from_doors_and_windows_names_none() -> None:
    (episode,) = stuck_at(100.0, [box(7, "door", 100.0 + NEAR_UNITS + 1, 400.0)])
    assert (episode.entity, episode.kind) == (None, None)


def test_the_floor_plan_distance_limit_is_included_and_one_unit_more_is_not() -> None:
    assert stuck_at(0.0, [box(7, "door", NEAR_UNITS, 300.0)])[0].entity == 7
    assert stuck_at(0.0, [box(7, "door", NEAR_UNITS + 1, 300.0)])[0].entity is None


def test_the_height_limit_is_included_and_one_unit_more_is_not() -> None:
    # The puppet's position lines are at z=32.
    assert stuck_at(0.0, [box(7, "door", 10.0, 50.0, z0=32 + NEAR_HEIGHT, z1=300.0)])[0].entity == 7
    assert stuck_at(0.0, [box(7, "door", 10.0, 50.0, z0=32 + NEAR_HEIGHT + 1, z1=300.0)])[0].entity is None
    assert stuck_at(0.0, [box(7, "door", 10.0, 50.0, z0=-300.0, z1=32 - NEAR_HEIGHT)])[0].entity == 7
    assert stuck_at(0.0, [box(7, "door", 10.0, 50.0, z0=-300.0, z1=32 - NEAR_HEIGHT - 1)])[0].entity is None


def test_the_nearest_box_wins() -> None:
    near, far = box(9, "door", 20.0, 40.0), box(3, "window", 50.0, 70.0)
    assert stuck_at(0.0, [far, near])[0].entity == 9


def test_the_lower_id_wins_a_tie() -> None:
    a, b = box(5, "door", 20.0, 40.0), box(4, "window", -40.0, -20.0)
    assert stuck_at(0.0, [a, b])[0].entity == 4
    assert stuck_at(0.0, [b, a])[0].entity == 4


def test_round_result_lists_episodes_and_doors_and_is_byte_identical() -> None:
    lines = [*second_by_second(8, 60, lambda t: 100.0), door_line(8, "hammerid=7", "use", 1.0)]
    obstacles = [box(7, "door", 110.0, 130.0)]
    first = round_result(lines, lines, 1.0, "time", obstacles=obstacles)
    second = round_result(lines, lines, 1.0, "time", obstacles=obstacles)
    assert json.dumps(asdict(first), sort_keys=True) == json.dumps(asdict(second), sort_keys=True)
    assert first.puppet_stuck == [
        PuppetStuckEpisode(uid=8, start=10.0, seconds=50.0, entity=7, kind="door", place=[100, 0, 32])
    ]
    assert first.puppet_doors == PuppetDoors(total=1, modes={"use": 1})


def test_the_door_states_line_gives_the_watched_doors_and_their_states() -> None:
    line = (
        "L 12/01/2026 - 10:00:00: mapgen_puppet door_states watched=7 hammerid=4 bsp=2 unnamed=1 "
        "closed=5 opening=0 open=1 closing=0 broken=1 t=3.25"
    )
    _, _, doors = read_puppet_lines([line])
    assert (doors.watched, doors.by_hammerid, doors.by_lump, doors.unnamed) == (7, 4, 2, 1)
    assert doors.states == {"closed": 5, "opening": 0, "open": 1, "closing": 0, "broken": 1}


def test_the_last_door_states_line_of_a_round_gives_the_states() -> None:
    start = (
        "L 12/01/2026 - 10:00:00: mapgen_puppet door_states watched=7 hammerid=7 bsp=0 unnamed=0 "
        "closed=7 opening=0 open=0 closing=0 broken=0 t=0.25"
    )
    end = (
        "L 12/01/2026 - 10:09:00: mapgen_puppet door_states watched=7 hammerid=7 bsp=0 unnamed=0 "
        "closed=4 opening=0 open=2 closing=0 broken=1 t=540.00"
    )
    _, _, doors = read_puppet_lines([start, end])
    assert doors.states == {"closed": 4, "opening": 0, "open": 2, "closing": 0, "broken": 1}


def test_a_log_without_a_door_states_line_leaves_the_watched_count_unset() -> None:
    _, _, doors = read_puppet_lines([])
    assert doors.watched is None
    assert doors.states is None


def test_an_intent_with_a_move_target_is_a_move_order_and_a_stand_order_is_not() -> None:
    lines: list[str] = []
    for t in range(61):
        # uid 8 pushes into a corner, uid 9 is ordered to stand, uid 10 walks.
        lines += [intent(8, t, "150.0,-60.0,0.0"), intent(9, t, "-0.0,0.0,0.0"), intent(10, t, "200.0,0.0,0.0")]
        if t % 5 == 0:
            lines += [pos(8, t, -100.4, 20.6), pos(9, t, 500.0), pos(10, t, 50.0 * t)]
    result = round_result(lines, lines, 1.0, "time")
    assert result.puppet_stuck is not None
    assert [e.uid for e in result.puppet_stuck] == [8]
    assert result.puppet_stuck_longest == PuppetStuckEpisode(uid=8, start=10.0, seconds=50.0, place=[-100, 21, 32])


def test_the_longest_episode_is_the_one_with_the_most_seconds() -> None:
    lines = second_by_second(8, 20, lambda t: 0.0) + second_by_second(9, 60, lambda t: 300.0)
    longest = round_result(lines, lines, 1.0, "time").puppet_stuck_longest
    assert longest is not None
    assert (longest.uid, longest.seconds, longest.place) == (9, 50.0, [300, 0, 32])
    assert round_result([], [], 1.0, "time").puppet_stuck_longest is None
