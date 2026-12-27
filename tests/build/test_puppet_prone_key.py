"""The game refuses to lie down while a player looks more than 10 degrees up, so a puppet that looks higher lowers its
view for the command that presses the prone key."""

import re
from pathlib import Path

DRIVE = (Path(__file__).resolve().parents[2] / "images" / "builder" / "sourcemod" / "mapgen_drive.inc").read_text()
REFUSED_ABOVE = -10.0


def test_the_pitch_of_a_command_that_lies_down_is_one_the_game_accepts() -> None:
    (pitch,) = re.findall(r"#define PRONE_PITCH (\S+)", DRIVE)
    assert REFUSED_ABOVE < float(pitch) <= 0.0


def test_the_view_is_lowered_before_the_player_gets_it_and_restored_in_the_next_command() -> None:
    body = DRIVE[DRIVE.index("public Action OnPlayerRunCmd(") :]
    steps = [
        "GetClientEyeAngles(client, view);",
        "view[0] = g_pronePitch[client];",
        "seen = view;",
        "PressProne(client, prone, wantProne);",
        "g_pronePitch[client] = view[0];",
        "view[0] = PRONE_PITCH;",
        "fire = false;\n    }\n    // A fake client's view",
        "TeleportEntity(client, NULL_VECTOR, view, NULL_VECTOR);",
        "angles = view;",
        "buttons |= INS_PRONE;",
    ]
    places = [body.index(step) for step in steps]
    assert places == sorted(places)


def test_a_puppet_on_its_way_down_does_not_press_again() -> None:
    (body,) = re.findall(r"\nbool PressProne\(.*?\)\n\{\n(.*?)\n\}\n", DRIVE, re.S)
    assert "wantProne && MeasureDesiredStance(client) == STANCE_PRONE" in body
    assert "!goesDown && !g_pronePressed[client]" in body
