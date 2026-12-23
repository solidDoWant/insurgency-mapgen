"""The puppet plugin's doors and windows: the door lines it logs read as the reader's door lines, and the
states, classes, request keys and answer keys it uses are the ones the brain and the inventory use."""

import json
import re

from mapgen.analyze.doors import BREAKABLE_BRUSH_CLASSES, DOOR_CLASSES, GLASS_SURFACE_CLASSES
from mapgen.build.puppet_protocol import (
    DOOR_STATES,
    WIRE_SCHEMA_VERSION,
    DoorMapEntry,
    WireCommand,
    read_request,
    write_response,
)
from mapgen.build.puppet_stuck import read_puppet_lines
from mapgen.sim.doors import PLAYER_MODES
from tests.build.puppet_source import SOURCEMOD, puppet_source

STAMP = "L 12/06/2026 - 10:00:00: "


def _doors_source() -> str:
    return (SOURCEMOD / "mapgen_door_state.inc").read_text()


def _strings(source: str, name: str) -> tuple[str, ...]:
    found = re.search(rf"char {name}\[\]\[\] = \{{([^}}]*)\}};", source)
    assert found is not None, name
    return tuple(re.findall(r'"([^"]*)"', found.group(1)))


def _function(source: str, name: str) -> str:
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _fill(fmt: str, uid: int, entity: int, mode: str, seconds: float) -> str:
    values = iter((uid, entity, mode, seconds))
    return re.sub(r"%(?:d|s|\.2f)", lambda m: f"{next(values):.2f}" if m.group(0) == "%.2f" else str(next(values)), fmt)


def test_the_door_lines_of_the_plugin_read_as_door_lines() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet door [^"]*)"', _doors_source())
    assert len(formats) == 2
    lines = [
        STAMP + _fill(fmt, 7, 4100 + i, mode, 1.5)
        for i, (fmt, mode) in enumerate(zip(formats, PLAYER_MODES, strict=True))
    ]
    doors = read_puppet_lines(lines)[2]
    assert doors.total == 2
    assert doors.modes == dict.fromkeys(PLAYER_MODES, 1)
    assert {re.search(r"(hammerid|bsp)=", line).group(1) for line in lines} == {"hammerid", "bsp"}  # ty: ignore[missing-union-attribute]


def test_the_plugin_names_the_opening_modes_of_the_inventory() -> None:
    assert sorted(_strings(_doors_source(), "WATCH_MODE_NAMES")) == sorted(PLAYER_MODES)


def test_the_plugin_reports_the_states_the_brain_reads() -> None:
    assert _strings(_doors_source(), "WATCH_STATE_NAMES") == DOOR_STATES


def test_the_plugin_watches_the_door_and_window_classes_of_the_inventory() -> None:
    watched = _strings(_doors_source(), "WATCH_CLASSES")
    assert sorted(watched) == sorted((*DOOR_CLASSES, *BREAKABLE_BRUSH_CLASSES, *GLASS_SURFACE_CLASSES))


def test_the_door_report_the_plugin_writes_is_a_request_the_brain_reads() -> None:
    body = _function(_doors_source(), "AddDoors")
    keys = re.findall(r'door\.Set\w+\("(\w+)"', body)
    assert sorted(keys) == ["hammerid", "lump", "state"]
    assert 'request.Set("doors", doors)' in body
    request = {
        "schema_version": WIRE_SCHEMA_VERSION,
        "skill": {"reaction_time": 0.3, "tracking_lag": 0.05, "turn_rate": 580.0},
        "team": 2,
        "time": 1.0,
        "observations": [],
        "doors": [{"hammerid": 12, "state": "opening"}, {"lump": 40, "state": "broken"}],
    }
    step = read_request(json.dumps(request).encode(), lambda position: 0)
    assert [(d.hammerid, d.lump, d.state) for d in step.doors] == [(12, None, "opening"), (None, 40, "broken")]


def test_the_plugin_reads_the_use_press_and_the_door_map_the_brain_writes() -> None:
    answer = json.loads(
        write_response(
            [WireCommand(player=12, move="stop", stance="stand", aim=None, fire=False, use=True)],
            [DoorMapEntry(40, (1.0, 2.0, 3.0))],
        )
    )
    assert answer["commands"][0]["use"] is True
    assert set(answer["door_map"][0]) == {"lump", "origin"}
    source = puppet_source()
    doors = _doors_source()
    assert 'command.GetBool("use")' in _function(source, "ApplyCommand")
    door_map = _function(doors, "WatchReadDoorMap")
    assert 'answer.Get("door_map")' in door_map
    assert 'entry.GetInt("lump")' in door_map
    assert 'ReadVector(entry, "origin", origin)' in door_map
    assert "WatchReadDoorMap(answer);" in _function(source, "OnAnswer")


def test_the_plugin_collects_reports_presses_and_times_the_doors_each_round() -> None:
    source = puppet_source()
    assert '#include "mapgen_door_state.inc"' in source
    assert "WatchCollect();" in _function(source, "Event_RoundStart")
    assert "AddDoors(request);" in _function(source, "Timer_Step")
    assert "buttons |= UseButtons(client, origin);" in _function(source, "OnPlayerRunCmd")
    assert "WatchFrame();" in _function(source, "OnGameFrame")
    assert "return INS_USE;" in _function(_doors_source(), "UseButtons")


def test_the_plugin_logs_the_door_states_while_the_round_runs() -> None:
    """A round can end with the server stopping and no round_end event, so a periodic line is the last one."""
    source = puppet_source()
    body = _function(source, "Timer_Cost").replace("\n    ", "\n")
    assert re.search(r"if \(g_roundLive && !g_watchStatesDue\)\s*\{\s*WatchLogStates\(\);", body)
