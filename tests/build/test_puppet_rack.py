"""The puppets' weapon racks, read from the game log and counted in the round summary."""

from __future__ import annotations

import datetime
from dataclasses import asdict
from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.build.playtest import racks_by_round, round_result
from mapgen.build.puppet_rack import Rack, count_puppet_racks, read_racks

STAMP = "L 01/02/2030 - 10:00:00: "
ROUND_LOG = Path(__file__).parents[1] / "fixtures" / "puppet" / "round_log.txt"


def rack(uid: int, weapon: str, t: str) -> str:
    return f"{STAMP}mapgen_puppet rack uid={uid} weapon={weapon} t={t}"


def test_each_rack_line_gives_the_puppet_the_weapon_and_the_time() -> None:
    lines = ROUND_LOG.read_text().splitlines()
    assert read_racks(lines) == [
        Rack(uid=8, weapon="weapon_m4a1", t=2.75),
        Rack(uid=8, weapon="weapon_m9", t=4.1),
        Rack(uid=9, weapon="weapon_m590", t=2.69),
        Rack(uid=8, weapon="weapon_m4a1", t=201.25),
    ]


@pytest.mark.parametrize(
    "line",
    [
        rack(8, "weapon_m4a1", "-1.00"),
        rack(8, "weapon_m4a1", "nan"),
        rack(8, "weapon_m4a1", "inf"),
        rack(8, "weapon_m4a1", ""),
        rack(8, "", "1.00"),
        rack(8, "weapon/../m4a1", "1.00"),
        rack(8, "w" * 65, "1.00"),
        rack(12345678901, "weapon_m4a1", "1.00"),
        rack(-8, "weapon_m4a1", "1.00"),
        f"{STAMP}mapgen_puppet rack uid=8 t=1.00",
        f"{STAMP}mapgen_puppet rack uid=8 weapon=weapon_m4a1 t=1.00 extra",
        "mapgen_puppet rack uid=8 weapon=weapon_m4a1 t=1.00",
        f"{STAMP}mapgen_puppet input uid=8 move=point weapon=weapon_m4a1 t=1.00",
    ],
)
def test_a_malformed_rack_line_is_not_counted(line: str) -> None:
    assert read_racks([line]) == []


def test_a_weapon_name_of_64_characters_counts_and_one_of_65_does_not() -> None:
    assert count_puppet_racks([rack(8, "w" * 64, "1.00")]) == 1
    assert count_puppet_racks([rack(8, "w" * 65, "1.00")]) == 0


def test_round_result_counts_the_rack_lines_of_the_round() -> None:
    lines = ROUND_LOG.read_text().splitlines()
    result = round_result(lines, lines, wall_minutes=1.0, end_reason="time")
    assert result.puppet_racks == 4
    again = round_result(lines, lines, wall_minutes=1.0, end_reason="time")
    assert dumps(asdict(again)) == dumps(asdict(result))


def test_round_result_without_puppets_counts_no_racks() -> None:
    result = round_result([], [], wall_minutes=1.0, end_reason="time")
    assert result.puppet_racks == 0


def _at(time_of_day: str, text: str) -> str:
    return f"L 12/05/2026 - {time_of_day}: {text}"


def _epoch(time_of_day: str) -> float:
    h, m, s = (int(x) for x in time_of_day.split(":"))
    return datetime.datetime(2026, 12, 5, h, m, s).timestamp()


# A round's first spawn: the puppets rack their firearms before the worker starts timing the round.
FIRST_SPAWN_RACKS = [
    _at("14:30:49", "mapgen_puppet rack uid=8 weapon=weapon_mp5 t=1.37"),
    _at("14:30:49", "mapgen_puppet rack uid=13 weapon=weapon_m14 t=1.70"),
    _at("14:30:49", "mapgen_puppet rack uid=13 weapon=weapon_m9 t=1.71"),
    _at("14:30:50", "mapgen_puppet rack uid=11 weapon=weapon_m590 t=2.37"),
    _at("14:30:50", "mapgen_puppet rack uid=11 weapon=weapon_m9 t=2.39"),
    _at("14:30:50", "mapgen_puppet rack uid=10 weapon=weapon_m16a4 t=2.45"),
    _at("14:30:50", "mapgen_puppet rack uid=9 weapon=weapon_mk18 t=2.45"),
    _at("14:30:50", "mapgen_puppet rack uid=12 weapon=weapon_m16a4 t=2.45"),
    _at("14:30:50", "mapgen_puppet rack uid=9 weapon=weapon_m9 t=2.46"),
    _at("14:30:50", "mapgen_puppet rack uid=12 weapon=weapon_m9 t=2.46"),
    _at("14:30:50", "mapgen_puppet rack uid=12 weapon=weapon_m203_he t=2.48"),
]
RESPAWN_RACKS = [
    _at("14:32:14", "mapgen_puppet rack uid=8 weapon=weapon_mp5 t=292.03"),
    _at("14:32:15", "mapgen_puppet rack uid=10 weapon=weapon_m16a4 t=293.10"),
]


def test_the_racks_of_the_first_spawn_before_the_timed_round_count_for_that_round() -> None:
    lines = [*FIRST_SPAWN_RACKS, *RESPAWN_RACKS]
    window = (_epoch("14:31:04"), _epoch("14:35:04"))
    assert racks_by_round(lines, [window]) == [13]


def test_each_rack_goes_to_the_first_round_that_has_not_ended_and_none_after_the_last() -> None:
    lines = [
        *FIRST_SPAWN_RACKS,
        _at("14:35:04", "mapgen_puppet rack uid=8 weapon=weapon_mp5 t=480.00"),  # the first round's last second
        _at("14:35:05", "mapgen_puppet rack uid=8 weapon=weapon_mp5 t=1.20"),  # before the second round's timer
        _at("14:40:01", "mapgen_puppet rack uid=8 weapon=weapon_mp5 t=300.00"),  # after the last round
        "mapgen_puppet rack uid=8 weapon=weapon_mp5 t=1.00",  # no time stamp
    ]
    windows = [(_epoch("14:31:04"), _epoch("14:35:04")), (_epoch("14:35:20"), _epoch("14:40:00"))]
    assert racks_by_round(lines, windows) == [12, 1]
