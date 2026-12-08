"""Each round's door summary comes from the round's own ``door_states`` line."""

from mapgen.build.playtest import door_states_by_round, log_epoch, round_result


def _stamp(second: int) -> str:
    return f"L 12/01/2026 - 10:00:{second:02d}: "


def _states(second: int, watched: int) -> str:
    return (
        f"{_stamp(second)}mapgen_puppet door_states watched={watched} hammerid=1 bsp=1 unnamed=0 "
        "closed=1 opening=0 open=0 closing=0 broken=0 t=1.00"
    )


def test_every_round_gets_its_own_door_states_line_even_when_it_is_logged_before_the_window() -> None:
    # The line comes before the window of its round starts, as the puppets spawn before the timing.
    lines = [
        _states(1, 5),
        f"{_stamp(12)}other",
        _states(21, 6),
        f"{_stamp(35)}other",
        _states(41, 7),
    ]
    windows = [(5.0, 15.0), (25.0, 38.0), (45.0, 55.0)]
    # Seconds are relative: map to epoch through the stamps.
    base = log_epoch(_stamp(0))
    assert base is not None
    windows = [(base + s, base + e) for s, e in windows]
    parts = door_states_by_round(lines, windows)
    assert [len(p) for p in parts] == [1, 1, 1]
    watched = []
    for part, window_lines in zip(parts, [[lines[1]], [lines[3]], []], strict=True):
        result = round_result(window_lines, lines, 1.0, "round_win", door_lines=part)
        assert result.puppet_doors is not None
        watched.append(result.puppet_doors.watched)
    assert watched == [5, 6, 7]
