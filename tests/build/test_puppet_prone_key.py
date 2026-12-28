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


def _function(name: str) -> str:
    (body,) = re.findall(rf"\n(?:bool|int) {name}\(.*?\)\n\{{\n(.*?)\n\}}\n", DRIVE, re.S)
    return body


def test_a_prone_puppet_with_a_fire_order_does_not_crawl() -> None:
    # The game lowers the gun of a player that crawls, so a puppet that crawls on between two taps never fires.
    body = DRIVE[DRIVE.index("public Action OnPlayerRunCmd(") : DRIVE.index("\nbool PressProne(")]
    assert re.search(r"if \(FiresProne\(client, fire\)\)\n    \{\n        dx = 0\.0;\n        dy = 0\.0;\n    \}", body)
    # After the check that holds a shot for a teammate: then the key is up and the puppet may crawl. Before the guard
    # against a stuck puppet, which would take the stop for a wall.
    steps = [
        "CheckLineOfFire(client, eye, view, fire, dx, dy, scale);",
        "FiresProne(client, fire)",
        "GuardStuck(client,",
        "TriggerButtons(client, fire);",
    ]
    places = [body.index(step) for step in steps]
    assert places == sorted(places)


def test_a_prone_puppet_with_a_fire_order_lies_still_with_an_empty_gun_too() -> None:
    # The game's rule reads the attack key and the stance only. A crawling player can't start a reload.
    fires = _function("FiresProne")
    assert 'if (!fire || GetEntProp(client, Prop_Send, "m_iCurrentStance") != STANCE_PRONE)' in fires
    assert "return ActiveWeapon(client, clip) != -1;" in fires
    assert "LoadedRounds" not in fires
    assert "InReload" not in fires


def test_a_prone_puppet_keeps_the_trigger_down_until_the_gun_has_fired() -> None:
    held = _function("ProneTriggerHeld")
    assert "g_triggerDown[client] && g_roundsSincePress[client] == 0 && rounds > 0 && !InReload(weapon)" in held
    assert 'GetEntProp(client, Prop_Send, "m_iCurrentStance") == STANCE_PRONE' in held
    # The game works a pump only while the attack key is up, so a held key would end the fire after one shot.
    assert "&& MagazineChambered(weapon) != 0 &&" in held
    trigger = _function("TriggerButtons")
    hold = "else if (fire && ProneTriggerHeld(client, weapon, rounds))"
    assert re.search(re.escape(hold) + r"\n        \{\n            buttons \|= INS_ATTACK1;\n", trigger)
    # The tapping goes on after the shot, and an order to reload or an empty gun still comes first.
    tap = "else if (fire && !g_triggerDown[client] && CanFire(client, weapon))"
    places = [trigger.index(step) for step in ("ReloadPress(", "rounds == 0", hold, tap)]
    assert places == sorted(places)
