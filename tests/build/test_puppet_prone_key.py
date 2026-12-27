"""The game refuses to lie down while a player looks more than 10 degrees up, as the simulator's core does, so a puppet
that looks higher does not press the prone key."""

import re
from pathlib import Path

from mapgen.sim.core.movement import MAX_PRONE_ENTER_PITCH

DRIVE = (Path(__file__).resolve().parents[2] / "images" / "builder" / "sourcemod" / "mapgen_drive.inc").read_text()
(PRESS_PRONE,) = re.findall(r"\nbool PressProne\(.*?\)\n\{\n(.*?)\n\}\n", DRIVE, re.S)


def test_the_plugin_has_the_limit_of_the_simulator() -> None:
    (limit,) = re.findall(r"#define MAX_PRONE_ENTER_PITCH (\S+)", DRIVE)
    assert float(limit) == MAX_PRONE_ENTER_PITCH


def test_a_puppet_that_looks_too_high_does_not_press_to_lie_down() -> None:
    # Up is negative in the game. Exactly the limit is allowed, and getting up has no limit.
    assert "bool looksTooHigh = wantProne && pitch < -MAX_PRONE_ENTER_PITCH;" in PRESS_PRONE
    assert "&& !looksTooHigh &&" in PRESS_PRONE


def test_the_limit_is_judged_on_the_view_that_the_command_gives_the_player() -> None:
    body = DRIVE[DRIVE.index("public Action OnPlayerRunCmd(") :]
    steps = [
        "bool throwing = ThrowStep(",
        "PressProne(client, prone, wantProne, view[0]);",
        "TeleportEntity(client, NULL_VECTOR, view, NULL_VECTOR);",
    ]
    places = [body.index(step) for step in steps]
    assert places == sorted(places)


def test_the_plugin_does_not_change_the_view_to_lie_down() -> None:
    body = DRIVE[DRIVE.index("public Action OnPlayerRunCmd(") : DRIVE.index("\nbool PressProne(")]
    assert re.findall(r"view\[0\] = ", body) == []


def test_a_puppet_on_its_way_down_does_not_press_again() -> None:
    assert "wantProne && MeasureDesiredStance(client) == STANCE_PRONE" in PRESS_PRONE
    assert "!goesDown &&" in PRESS_PRONE
    assert "!g_pronePressed[client]" in PRESS_PRONE


def test_a_prone_puppet_that_should_crouch_presses_the_crouch_key_and_not_the_prone_key() -> None:
    # The prone key takes a prone player all the way up, so the puppet would stand before it crouches.
    assert "bool crouchesUp = prone && g_stance[client] == STANCE_CROUCH;" in PRESS_PRONE
    assert "&& !crouchesUp &&" in PRESS_PRONE
    (press,) = re.findall(r"\nbool PressCrouch\(.*?\)\n\{\n(.*?)\n\}\n", DRIVE, re.S)
    # Every second command, as the game takes only a new press.
    assert "= prone && g_stance[client] == STANCE_CROUCH && !g_crouchPressed[client];" in press
    body = DRIVE[DRIVE.index("public Action OnPlayerRunCmd(") : DRIVE.index("\nbool PressProne(")]
    assert re.search(r"if \(pressCrouch\)\n    \{\n        buttons \|= INS_DUCK;\n    \}", body)


def test_the_command_that_presses_the_crouch_key_does_not_press_the_trigger() -> None:
    # The game drops the crouch key of a prone player that presses the trigger, so the puppet would never get up.
    body = DRIVE[DRIVE.index("public Action OnPlayerRunCmd(") : DRIVE.index("\nbool PressProne(")]
    steps = ["PressCrouch(client, prone);", "fire = fire && !pressCrouch;", "TriggerButtons(client, fire);"]
    places = [body.index(step) for step in steps]
    assert places == sorted(places)
