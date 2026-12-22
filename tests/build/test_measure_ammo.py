"""The ammunition tries of the measurement puppet: full guns, dry reloads, held loads, kit reserves and pickups.
The lines are built from the plugin's own format strings and read into measure.json."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from mapgen.build import measure_ammo
from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
PREFIX = "L 12/22/2026 - 10:00:00: "
MAP = "fixture_measure"
KINDS = ("ammo_dry", "ammo_reload", "ammo_hold", "ammo_spares", "ammo_pickup")


def _source() -> str:
    return (SOURCEMOD / "mapgen_ammo.inc").read_text()


def _line(kind: str, *values: object) -> str:
    """The plugin's own ``kind`` line with these values, in the order its LogToGame call gives them."""
    formats = re.findall(rf'LogToGame\("(mapgen_puppet measure {kind} [^"]*)"', _source())
    assert len(formats) == 1, kind
    return PREFIX + str(formats[0]) % (MAP, 2, *values)


def _dry(weapon: str = "weapon_uzi", shots: int = 30, chambered_end: int = 0) -> str:
    return _line("ammo_dry", weapon, 30, 29, 1, shots, 0, chambered_end)


def _reload(seconds: float, chambered_before: int = 0) -> str:
    return _line("ammo_reload", "weapon_mp5", 0, chambered_before, seconds, seconds + 0.1, 29, 1)


def _function(source: str, name: str) -> str:
    """The body of the plugin function ``name``."""
    found = re.search(rf"^(?:void|bool|int|float) {name}\(.*?^}}", source, re.M | re.S)
    assert found is not None, name
    return found[0]


def _hold(press: str, last: float, shot: float) -> str:
    return _line("ammo_hold", "weapon_m590", press, 8, 9, last, 5.01, 5.5, shot, 8, 0)


def _stopped(clip: int = 0, chambered: int = 0, end: float = 1.125) -> str:
    """A load that the press stopped before a round was in: the gun is empty and never fires."""
    return _line("ammo_hold", "weapon_m40a1", "start", 5, 0, -1, 0.015, end, -1, clip, chambered)


def _spares(chambered: int = 1) -> str:
    return _line("ammo_spares", "weapon_toz", "sec_chest_rig", 1, 6, 6, 0, 18, 5, chambered, 18)


def _pickup(carried: str, loaded: int, before: str, after: str) -> str:
    return _line("ammo_pickup", "weapon_m4a1", carried, loaded, 12, 1, 90, before, 29 if loaded else 12, 1, after)


def _rows(lines: list[str], kind: str) -> list[dict[str, Any]]:
    rows = read_measurements(lines, {})[kind]
    assert isinstance(rows, list)
    return rows


def test_a_dry_gun_gives_its_shots_and_the_clip_and_chamber_of_every_try() -> None:
    (row,) = _rows([_dry(shots=30), _dry(shots=32), _dry(shots=31, chambered_end=-1)], "ammo_dry")
    assert row == {
        "weapon": "weapon_uzi",
        "tries": 3,
        "magazine": {"values": [30, 30, 30], "median": 30},
        "clip_start": {"values": [29, 29, 29], "median": 29},
        "shots": {"values": [30, 32, 31], "median": 31},
        "clip_end": {"values": [0, 0, 0], "median": 0},
        "chambered_start": {"values": [1, 1, 1], "median": 1},
        "chambered_end": {"values": [0, 0, None], "median": 0},
    }


def test_a_dry_reload_gives_the_median_time_and_shows_the_empty_chamber() -> None:
    (row,) = _rows([_reload(3.2), _reload(3.0), _reload(3.14)], "ammo_reload")
    assert row["seconds"] == {"values": [3.2, 3.0, 3.14], "median": 3.14}
    assert row["clip_before"]["values"] == [0, 0, 0]
    assert row["chambered_before"]["values"] == [0, 0, 0]
    assert row["chambered_after"]["median"] == 1


def test_a_held_load_gives_the_seconds_from_the_last_round_to_the_shot_for_each_press() -> None:
    lines = [_hold("start", 5.0, 0.75), _hold("full", 5.0, 5.75), _hold("full", 5.1, 5.6), _hold("full", -1, 5.6)]
    full, start = _rows(lines, "ammo_hold")
    assert (full["press"], start["press"]) == ("full", "start")
    assert full["last"] == {"values": [5.0, 5.1, None], "median": 5.05}
    assert full["after_last"] == {"values": [0.75, 0.5, None], "median": 0.625}
    # The shot stopped this load before the time given for its last round.
    assert start["after_last"]["values"] == [-4.25]


def test_a_load_that_the_press_stopped_before_its_first_round_gives_a_row_without_a_shot() -> None:
    (row,) = _rows([_stopped(), _stopped(chambered=-1)], "ammo_hold")
    assert (row["weapon"], row["press"], row["tries"]) == ("weapon_m40a1", "start", 2)
    assert row["loaded"] == {"values": [0, 0], "median": 0}
    assert row["end"] == {"values": [1.125, 1.125], "median": 1.125}
    for name in ("last", "shot", "after_last"):
        assert row[name] == {"values": [None, None], "median": None}


@pytest.mark.parametrize("line", [_stopped(clip=1), _stopped(chambered=1), _stopped(end=-1)])
def test_a_held_load_without_a_shot_is_refused_unless_the_load_ended_with_an_empty_gun(line: str) -> None:
    with pytest.raises(MeasureError, match="without a shot"):
        read_measurements([line], {})


def test_a_kit_reserve_gives_tube_chamber_and_reserve_at_the_hand_out_and_of_the_drawn_gun() -> None:
    (row,) = _rows([_spares()], "ammo_spares")
    assert row["vest"] == "sec_chest_rig"
    medians = {name: row[name]["median"] for name in row if name not in ("weapon", "vest", "tries")}
    assert medians == {
        "worn": 1,
        "magazine": 6,
        "clip_given": 6,
        "chambered_given": 0,
        "reserve_given": 18,
        "clip": 5,
        "chambered": 1,
        "reserve": 18,
    }


def test_a_pickup_gives_the_magazines_of_the_gun_before_and_after_the_reload_for_each_carried_gun() -> None:
    lines = [_pickup("weapon_mk18", 1, "30_30_30", "13_30_30"), _pickup("weapon_m249", 0, "none", "unreadable")]
    other, same = _rows(lines, "ammo_pickup")
    assert (other["carried"], other["loaded"]["values"], other["magazines_before"]) == ("weapon_m249", [0], [[]])
    assert other["magazines_after"] == [None]
    assert (same["carried"], same["loaded"]["values"]) == ("weapon_mk18", [1])
    assert same["magazines_before"] == [[30, 30, 30]]
    assert same["magazines_after"] == [[13, 30, 30]]


ONE_OF_EACH = [_dry(), _reload(3.0), _hold("full", 5.0, 5.7), _spares(), _pickup("weapon_mk18", 1, "30", "13")]


def test_the_ammunition_lines_add_only_their_own_sections_to_the_document() -> None:
    before = read_measurements([], {})
    after = read_measurements(ONE_OF_EACH, {})
    assert set(after) - set(before) == set(KINDS)
    assert {name: after[name] for name in before if name != "map"} == {
        name: before[name] for name in before if name != "map"
    }


def test_the_same_lines_give_the_same_bytes_and_rows_do_not_depend_on_the_order_of_the_weapons() -> None:
    assert to_json(read_measurements(ONE_OF_EACH, {})) == to_json(read_measurements(ONE_OF_EACH, {}))
    one, two = _dry("weapon_uzi"), _dry("weapon_m16a1")
    assert _rows([one, two], "ammo_dry") == _rows([two, one], "ammo_dry")


@pytest.mark.parametrize(
    ("line", "old", "new", "message"),
    [
        (_dry(), "shots=30", "shots=-1", "shots must be a whole number"),
        (_dry(), "shots=30", "shots=1001", "shots must be a whole number"),
        (_dry(), "chambered_end=0", "chambered_end=2", "chambered_end must be"),
        (_reload(3.0), "seconds=3.000", "seconds=nan", "seconds must be"),
        (_reload(3.0), "seconds=3.000", "seconds=60.1", "seconds must be"),
        (_reload(3.0), "seconds=3.000", "seconds=x", "seconds is not a number"),
        (_hold("full", 5.0, 5.7), "press=full", "press=half", "press must be"),
        (_hold("full", 5.0, 5.7), "shot=5.700", "shot=-1", "without a shot"),
        (_pickup("weapon_mk18", 1, "30", "13"), "loaded=1", "loaded=2", "loaded must be"),
        (_pickup("weapon_mk18", 1, "30", "13"), "before=30", "before=" + "_".join(["30"] * 9), "more than 8"),
        (_pickup("weapon_mk18", 1, "30", "13"), "before=30", "before=30_x", "magazines_before must be"),
        (_dry(), " shots=30", "", "needs the fields"),
    ],
)
def test_a_line_with_a_bad_value_stops_the_read(line: str, old: str, new: str, message: str) -> None:
    assert old in line
    with pytest.raises(MeasureError, match=message):
        read_measurements([line.replace(old, new)], {})


def test_the_most_rounds_and_seconds_a_line_may_give_are_read() -> None:
    assert _rows([_dry(shots=1000)], "ammo_dry")[0]["shots"]["median"] == 1000
    assert _rows([_line("ammo_reload", "weapon_mp5", 0, 0, 60.0, 60.0, 29, 1)], "ammo_reload")[0]["seconds"][
        "median"
    ] == pytest.approx(60.0)


def test_a_step_line_of_each_ammunition_step_is_read_for_a_weapon_outside_the_class_table() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    listed = re.findall(r'"(\w+)"', names[1])
    first = re.search(r"#define MEASURE_STEP_AMMO (\d+)", measure)
    pickup = re.search(r"#define MEASURE_STEP_AMMO_PICKUP (\d+)", measure)
    assert first is not None
    assert pickup is not None
    inputs = {name: int(value) for name, value in re.findall(r"#define AMMO_(DRY|HOLD|SPARES) (\d+)", _source())}
    assert {name: listed[int(first[1]) + value] for name, value in inputs.items()} == {
        "DRY": "ammo_dry",
        "HOLD": "ammo_hold",
        "SPARES": "ammo_spares",
    }
    assert listed[int(pickup[1])] == "ammo_pickup"
    steps = [listed[int(first[1]) + value] for value in sorted(inputs.values())] + [listed[int(pickup[1])]]
    assert set(steps) <= set(STEP_NAMES)
    lines = [
        f"{PREFIX}mapgen_puppet measure step map={MAP} uid=2 name={step} weapon=weapon_uzi status=ok reason=none "
        "tries=3 failed=0"
        for step in steps
    ]
    rows = read_measurements(lines, {})["steps"]
    assert isinstance(rows, list)
    assert {row["name"] for row in rows} == set(steps)


def test_the_plugin_writes_the_presses_that_the_reader_knows() -> None:
    presses = re.search(r"char AMMO_PRESSES\[\]\[\] = \{([^}]*)\};", _source())
    assert presses is not None
    assert sorted(re.findall(r'"(\w+)"', presses[1])) == sorted(measure_ammo.PRESSES)


def test_every_ammunition_step_makes_three_tries() -> None:
    assert re.search(r"^#define AMMO_TRIES 3$", _source(), re.M)
    assert _source().count("i < AMMO_TRIES") == 2


def test_a_held_load_counts_the_round_in_the_chamber_as_a_round_that_went_in() -> None:
    hold = _function(_source(), "AmmoHoldAct")
    assert "int rounds = AmmoRounds(clip, chambered);" in hold
    assert "return clip + (chambered == 1 ? 1 : 0);" in _function(_source(), "AmmoRounds")
    assert "if (rounds > g_ammoLastRounds)" in hold
    assert "g_ammoLoaded += rounds - g_ammoLastRounds;" in hold


def test_an_early_press_that_leaves_an_empty_gun_writes_its_line_and_does_not_fail() -> None:
    act = _function(_source(), "AmmoAct")
    # A held load ends with the reload, also when no round is in the clip.
    assert "g_ammoEnd < 0.0 && (clip > 0 || g_tryVariant[t] == AMMO_HOLD)" in act
    hold = _function(_source(), "AmmoHoldAct")
    stopped = re.search(r"bool stopped = ([^;]*);", hold)
    assert stopped is not None
    assert set(re.split(r"\s*&&\s*", stopped[1])) == {
        "g_tryHeight[t] == AMMO_PRESS_START",
        "g_ammoEnd >= 0.0",
        "!InReload(weapon)",
        "rounds == 0",
        "elapsed - g_ammoEnd >= AMMO_QUIET_SECONDS",
    }
    line = hold.index("measure ammo_hold ")
    assert hold.index("if (g_measureFiredAt >= 0.0 || stopped)") < line < hold.index('"no_shot"')
    assert "g_measureFiredAt >= 0.0 ? g_measureFiredAt - g_measureSince : -1.0" in hold


def test_a_failed_dry_or_held_try_logs_the_state_of_its_gun() -> None:
    fail = _function(_source(), "AmmoFail")
    assert fail.index("measure_ammo_state ") < fail.index("MeasureFail(client, reason)")
    for name in ("AmmoAct", "AmmoHoldAct"):
        body = _function(_source(), name)
        assert set(re.findall(r'MeasureFail\(client, "(\w+)"\)', body)) <= {"weapon_gone"}
        assert "AmmoFail(client, weapon, " in body


def test_the_teammate_of_an_ammunition_pickup_drops_its_gun_before_it_dies() -> None:
    # The game keeps a gun of the secondary slot at a death, so the death alone gives no item.
    source = (SOURCEMOD / "mapgen_pickup.inc").read_text()
    act = _function(source, "PickupAct")
    release = act.index("PickupRelease(g_pickupTeammate, AmmoPickupTry(t))")
    assert release < act.index("ForcePlayerSuicide(g_pickupTeammate)")
    body = _function(source, "PickupRelease")
    assert re.search(r"if \(drop && weapon != -1\)\s*\{\s*SDKHooks_DropWeapon\(teammate, weapon,", body)
    # The line that says why a try has no item: the slot and the rounds of the gun at the death.
    assert re.search(r"measure_pickup_death uid=%d weapon=%s active=%s slot=%d clip=%d chambered=%d dropped=%d", body)
    assert "measure_pickup_no_drop " in _function(source, "PickupFindDrop")


def test_the_image_build_gets_the_ammunition_include() -> None:
    path = "images/builder/sourcemod/mapgen_ammo.inc"
    assert '#include "mapgen_ammo.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert path in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert f"!{path}" in (ROOT / ".dockerignore").read_text().splitlines()
