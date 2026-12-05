"""The door tries of the measurement puppet: the line they log reads as the reader's rows, and the doors,
stations and triggers of fixture_measure are where the tries expect them."""

import re
from pathlib import Path

from srctools import VMF, Keyvalues, Vec

from mapgen.build.measure import DOOR_CLASSES, STEP_NAMES, read_measurements

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"
# Half the width of a player's hull.
HALF_WIDTH = 16.0


def _door_source() -> str:
    return (SOURCEMOD / "mapgen_door.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _define(source: str, name: str) -> float:
    found = re.search(rf"#define {name} (\S+)", source)
    assert found is not None, name
    return float(found.group(1))


def _door_format() -> str:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure door [^"]*)"', _door_source())
    assert len(formats) == 1
    return str(formats[0])


def _fixture() -> VMF:
    return VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))


def test_the_plugin_s_door_lines_read_as_the_reader_s_door_rows() -> None:
    line = _door_format()
    lines = [
        line
        % ("fixture_measure", 7, "door_rotating_use", "func_door_rotating", "use", 1, "0.9000", "1.5000", 1, "3.9000"),
        line
        % ("fixture_measure", 7, "door_rotating_use", "func_door_rotating", "use", 1, "1.1000", "1.7000", 1, "4.1000"),
        line % ("fixture_measure", 7, "door_rotating_use", "func_door_rotating", "bump", 0, "-1", "-1", 0, "-1"),
        "mapgen_puppet measure step map=fixture_measure uid=7 name=door weapon=none status=ok reason=none"
        " tries=3 failed=0",
    ]
    document = read_measurements(lines, {})
    doors = document["door"]
    assert isinstance(doors, list)
    assert [(d["door"], d["input"], d["class"], d["tries"], d["opened"]) for d in doors] == [
        ("door_rotating_use", "bump", "func_door_rotating", 1, "no"),
        ("door_rotating_use", "use", "func_door_rotating", 2, "yes"),
    ]
    used = doors[1]
    assert (used["open_seconds"], used["pass_seconds"], used["closes"], used["close_seconds"]) == (1.0, 1.6, "yes", 4.0)
    assert document["steps"] == [
        {"name": "door", "weapon": None, "status": "ok", "reason": None, "tries": 3, "failed": 0}
    ]


def test_the_door_step_and_classes_are_the_reader_s() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    assert set(re.findall(r'"(\w+)"', names.group(1))) <= set(STEP_NAMES)
    assert '"door"' in names.group(1)
    assert "return MEASURE_STEP_DOOR;" in _function(measure, "MeasureStepOf")
    # A run that is not the wall or the aim-distance test adds the door tries.
    assert "GrenadeAddTries();\n        DoorAddTries();" in measure
    assert 'MeasureAdd(MEASURE_DOOR, origin, 0, input, "");' in _function(_door_source(), "DoorAddTries")
    classes = re.search(r"char MEASURE_DOOR_CLASSES\[\]\[\] = \{([^}]*)\};", _door_source())
    assert classes is not None
    assert set(re.findall(r'"(\w+)"', classes.group(1))) <= set(DOOR_CLASSES)
    inputs = re.search(r"char MEASURE_DOOR_INPUTS\[\]\[\] = \{([^}]*)\};", _door_source())
    assert inputs is not None
    assert re.findall(r'"(\w+)"', inputs.group(1)) == ["near", "bump", "use"]


def test_a_door_try_begins_at_a_closed_door_and_times_from_its_input() -> None:
    source = _door_source()
    # m_toggle_state: 0 fully open, 1 closed (Source SDK TOGGLE_STATE).
    assert (_define(source, "MEASURE_DOOR_AT_TOP"), _define(source, "MEASURE_DOOR_AT_BOTTOM")) == (0, 1)
    prepare = _function(source, "DoorPrepare")
    assert 'AcceptEntityInput(door, "Close");' in prepare
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    assert "ready = ready && DoorClosed();" in measure
    act = _function(source, "DoorAct")
    # The open time counts only once the input began, and the close only once the door stood open.
    assert "if (g_doorInputAt >= 0.0 && g_doorOpenAt < 0.0 && state == MEASURE_DOOR_AT_TOP)" in act
    assert "if (g_doorOpenAt >= 0.0 && g_doorClosedAt < 0.0 && state == MEASURE_DOOR_AT_BOTTOM)" in act
    # A use try's input is the press of use, not the walk to the door.
    press = act.index("buttons |= INS_USE;")
    assert act.index("g_doorInputAt = now;", press) - press < 120
    assert "#define INS_USE (1 << 6)" in source
    log = _function(source, "DoorLog")
    assert "g_doorOpenAt - g_doorInputAt" in log
    assert "g_doorPassAt - g_doorInputAt" in log
    assert "g_doorClosedAt - g_doorOpenAt" in log


def test_every_fixture_door_has_the_station_and_far_point_the_tries_use() -> None:
    vmf = _fixture()
    targets = {e["targetname"]: Vec.from_str(e["origin"]) for e in vmf.by_class["info_target"]}
    doors = [e for c in ("func_door", "func_door_rotating") for e in vmf.by_class[c]]
    assert len(doors) == 4
    reach = _define(_door_source(), "MEASURE_DOOR_REACH")
    past = _define(_door_source(), "MEASURE_DOOR_PAST")
    stop = _define(_door_source(), "MEASURE_DOOR_STOP")
    for door in doors:
        name = door["targetname"]
        station, far = targets[f"measure_door_{name}"], targets[f"measure_door_{name}_far"]
        # The tries walk along +x from the station through the doorway, halfway, to the far point.
        assert station.y == far.y
        assert station.x < far.x
        lo, hi = door.get_bbox()
        doorway = (station.x + far.x) / 2
        assert lo.x <= doorway <= hi.x
        assert lo.y < station.y < hi.y
        # A use try stops short of the door and passes it before it stops at the far point.
        assert station.x < doorway - reach
        assert doorway - reach + HALF_WIDTH < lo.x
        assert doorway + past + HALF_WIDTH > hi.x + HALF_WIDTH
        assert doorway + past < far.x - stop


def test_a_near_try_settles_out_of_reach_of_the_proximity_trigger() -> None:
    vmf = _fixture()
    targets = {e["targetname"]: Vec.from_str(e["origin"]) for e in vmf.by_class["info_target"]}
    back = _define(_door_source(), "MEASURE_DOOR_BACK")
    triggers = [t for t in vmf.by_class["trigger_multiple"] if any(o.input == "Open" for o in t.outputs)]
    assert triggers
    for trigger in triggers:
        (door,) = {o.target for o in trigger.outputs}
        station = targets[f"measure_door_{door}"]
        lo, hi = trigger.get_bbox()
        # The settle point is out of the trigger, the station within it.
        assert station.x - back + HALF_WIDTH < lo.x
        assert lo.x <= station.x <= hi.x
