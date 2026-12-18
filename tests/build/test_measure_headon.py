from pathlib import Path

import pytest

from mapgen.build.measure_headon import HeadonError, read_headon

PUPPET = Path(__file__).parent.parent / "fixtures" / "puppet"


def _lines(name: str) -> list[str]:
    return (PUPPET / name).read_text().splitlines()


def test_puppets_that_pass_with_no_recovery_slid_past() -> None:
    result = read_headon(_lines("headon_slid_past.txt"))
    assert result.outcome == "slid_past"
    assert result.min_distance == 20.0
    assert result.stuck_recoveries == 0
    assert result.ticks == 7
    # The four intervals that start within 64 units: 0.016 + 0.015 + 0.016 + 0.453.
    assert result.seconds_close == pytest.approx(0.5)


def test_puppets_that_pass_after_a_stuck_recovery_stepped_aside() -> None:
    result = read_headon(_lines("headon_stepped_aside.txt"))
    assert result.outcome == "stepped_aside"
    # The stuck line of a uid that is not one of the two puppets does not count.
    assert result.stuck_recoveries == 2
    assert result.min_distance == 32.0
    assert result.seconds_close == pytest.approx(2.5)


def test_puppets_that_never_pass_are_stuck() -> None:
    result = read_headon(_lines("headon_stuck.txt"))
    assert result.outcome == "stuck"
    assert result.seconds_close == pytest.approx(12.0)


def test_a_failed_step_gives_no_result() -> None:
    with pytest.raises(HeadonError, match="no_collision"):
        read_headon(_lines("headon_no_collision.txt"))


def test_lines_without_a_tick_give_no_result() -> None:
    with pytest.raises(HeadonError, match="no headon_tick"):
        read_headon(["mapgen_puppet stuck uid=2 side=1 x=0 y=0 z=0 t=1.0"])


def test_a_tick_with_a_bad_number_is_refused() -> None:
    line = "mapgen_puppet headon_tick uid=2 other=3 t=0 ax=nan ay=0 bx=1 by=0 distance=1"
    with pytest.raises(HeadonError):
        read_headon([line])


def test_the_result_is_the_same_for_the_same_lines() -> None:
    lines = _lines("headon_stepped_aside.txt")
    assert read_headon(lines).as_dict() == read_headon(lines).as_dict()
    assert read_headon(lines).as_dict() == read_headon(list(reversed(lines))).as_dict()
