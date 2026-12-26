"""The orders for a puppet's body and gun (prone, lean, fire mode, weapon switch) reach the plugin."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import pytest
from srctools import Keyvalues

from mapgen.build.brain import PUPPET_SLOTS, PuppetBrain, aim_heights
from mapgen.build.puppet_protocol import PuppetStep, WireCommand, read_response, write_request, write_response
from mapgen.build.theater import WEAPON_SLOTS
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.intent import FIRE_MODES, OWN_MODE, PRIMITIVES, Intent, LightOrders
from mapgen.sim.jaxmotor import (
    FIRE_AUTO,
    FIRE_BURST,
    FIRE_SEMI,
    FIRE_WEAPON,
    LEAN_LEFT,
    LEAN_RIGHT,
    SLIDE_MIN_SPRINT,
    SLIDE_SECONDS,
    idle_intents,
)
from mapgen.sim.jaxscripted import JaxTeamPolicy
from mapgen.sim.launchers import TABLE_FILE, launcher_weapons
from mapgen.sim.map import SimMap
from mapgen.sim.policy import DECISION_STEP, Observation, PolicyFormatError, StageState
from tests.build.puppet_source import SOURCEMOD, puppet_source
from tests.sim.test_scripted import ATTACK, two_route_map


class _Orders:
    """A JAX policy factory whose every puppet gets the idle intent with `orders` in it, and `lights` beside it."""

    lights: LightOrders | None = None

    def __init__(self, **orders: float | bool | jax.Array) -> None:
        self.orders = orders

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        def fn(obs: object, state: object, params: object, key: object) -> tuple[object, object]:
            leaves = {
                name: value if isinstance(value, jax.Array) else jnp.full(PUPPET_SLOTS, value)
                for name, value in self.orders.items()
            }
            intents = idle_intents(PUPPET_SLOTS)._replace(**leaves)
            if self.lights is None:
                return intents, state
            return (intents, LightOrders(*(jnp.full(PUPPET_SLOTS, on) for on in self.lights))), state

        return JaxTeamPolicy(fn, lambda players, agents: jnp.zeros(()), None, seeds, intents=True)


def _command(**orders: float | bool | jax.Array) -> WireCommand:
    seen = Observation(time=0.1, player=7, position=(0.0, 0.0, 0.0), nav_area=0, view=(0.0, 0.0), health=100)
    brain = PuppetBrain(two_route_map(), _Orders(**orders), 7)
    (command,) = read_response(brain.handle(write_request(PuppetStep(ATTACK, 0.1, (seen,)))))
    return command


def test_the_brain_sends_the_orders_of_the_policy_in_the_intent() -> None:
    command = _command(prone=True, crouch=True, lean=LEAN_LEFT, fire_mode=FIRE_BURST, switch_to=1, switch=True)
    assert command.stance == "prone"
    assert command.intent is not None
    assert (command.intent.lean, command.intent.fire_mode) == (-1, "burst")
    assert command.intent.weapon_place == 1
    assert command.intent.switch
    other = _command(crouch=True, lean=LEAN_RIGHT, fire_mode=FIRE_WEAPON, prone=False)
    assert other.stance == "crouch"
    assert other.intent is not None
    assert (other.intent.lean, other.intent.fire_mode) == (1, OWN_MODE)
    assert other.intent.weapon_place is None


@pytest.mark.parametrize("place", [0, 1])
def test_the_brain_names_the_gun_and_not_only_a_change(place: int) -> None:
    """Two orders in two decisions in a row are two changes only when each says which gun it means."""
    command = _command(switch_to=place)
    assert command.intent is not None
    assert command.intent.to_dict()["weapon_place"] == place


@pytest.mark.parametrize("order", ["detonate", "plant", "take_back"])
def test_the_brain_passes_each_order_for_the_charge(order: str) -> None:
    asked, unasked = _command(**{order: True}), _command(**{order: False})
    assert asked.intent is not None
    assert unasked.intent is not None
    assert (getattr(asked.intent, order), getattr(unasked.intent, order)) == (True, False)


def test_the_places_of_the_wire_are_the_places_of_the_gun_list() -> None:
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    slots = {name: int(n) for name, n in re.findall(r"#define ORDER_SLOT_(\w+) (\d)", source)}
    assert [slots[slot.upper()] for slot in WEAPON_SLOTS[:2]] == [0, 1]


def test_the_brain_sends_a_slide_a_turn_of_the_view_and_the_heights_of_the_hit_group() -> None:
    turn = jnp.tile(jnp.asarray([3.0, -1.5]), (PUPPET_SLOTS, 1))
    command = _command(slide=True, view_change=turn, aim_group=HIT_GROUPS.index("head"))
    assert command.intent is not None
    assert command.intent.slide
    assert command.intent.view_change == (3.0, -1.5, 0.0)
    head, chest = command.intent.aim_heights, aim_heights(HIT_GROUPS.index("chest"))
    assert head is not None
    assert all(high > low for high, low in zip(head, chest, strict=True))
    assert head[0] > head[1] > head[2]


def test_a_hit_group_below_zero_leaves_the_aim_to_the_puppet() -> None:
    command = _command(aim_group=-1)
    assert command.intent is not None
    assert command.intent.aim_heights is None


def test_a_puppet_that_turns_its_own_view_keeps_its_aim_error() -> None:
    source = puppet_source()
    branch = source[source.index("if (g_orderTurns[client])") :]
    turning = branch[: branch.index("return aiming")]
    # The turn acts on the view without the error, and the error then lies on top of it.
    assert "OrderErrorOut(client, view);" in source[: source.index("if (g_orderTurns[client])")][-200:]
    assert turning.index("OrderTurnStep(") < turning.index("OrderErrorIn(client, g_intentAimError[client][0]")
    # The policy is told of the view that it ordered.
    observe = source[source.index("JSONObject Observe(") :]
    assert observe.index("OrderErrorOut(client, angles);") < observe.index('observation.Set("view"')


def test_the_brain_sends_the_bipod_and_an_order_without_it() -> None:
    down, up = _command(prone=True, bipod=True), _command(prone=True)
    assert down.intent is not None
    assert up.intent is not None
    assert (down.intent.bipod, up.intent.bipod) == (True, False)


@pytest.mark.parametrize(("siderail", "night_vision"), [(True, False), (False, True)])
def test_the_brain_sends_the_lights_that_the_policy_orders(siderail: bool, night_vision: bool) -> None:
    seen = Observation(time=0.1, player=7, position=(0.0, 0.0, 0.0), nav_area=0, view=(0.0, 0.0), health=100)
    policy = _Orders()
    policy.lights = LightOrders(siderail, night_vision)
    answer = PuppetBrain(two_route_map(), policy, 7).handle(write_request(PuppetStep(ATTACK, 0.1, (seen,))))
    wire = json.loads(answer)["commands"][0]["intent"]
    assert (wire.get("siderail", False), wire.get("night_vision", False)) == (siderail, night_vision)
    dark = _command().intent
    assert dark is not None
    assert (dark.siderail, dark.night_vision) == (False, False)


def _body(source: str, start: str) -> str:
    body = source[source.index(start) :]
    return body[: body.index("\n}\n")]


def test_the_light_key_is_pressed_only_for_a_gun_with_a_light_that_is_not_as_ordered() -> None:
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    key = _body(orders, "int OrderLightKey(")
    # In the game the same key takes out the launcher under the barrel of a gun without a light and a laser.
    without = key.index("if (!light && !SDKCall(g_orderHasLaser, gun))")
    state = key.index("bool on = SDKCall(light ? g_orderFlashlightOn : g_orderLaserOn, gun);")
    # While the hands are busy the game takes the key for the launcher, with a light on the gun too.
    busy = key.index('if (GetEntPropFloat(client, Prop_Send, "m_flNextAttack") > now)\n    {\n        return 0;')
    assert busy < without
    # The game reads the laser of the entity it is asked about: with the launcher in the hands that must be the gun.
    parent = key.index("int gun = parent > 0 ? parent : held;")
    assert key.index("int parent = SDKCall(g_orderParentWeapon, held);") < parent < without
    assert without < state < key.index("if (on == g_orderSwitch[client][ORDER_LIGHT])") < key.index("INS_SIDERAIL")
    assert key.count("return INS_SIDERAIL;") == 1
    # The key goes up again before the next press, so that the game takes that one as new.
    assert "g_orderSwitchAt[client][ORDER_LIGHT] = now + ORDER_SWITCH_WAIT;" in key
    games = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    signatures = games.find_key("Games").find_key("insurgency").find_key("Signatures")
    asked = set(re.findall(r'OrderWeaponCall\(conf, "([\w:]+)"', orders))
    assert len(asked) == 5
    assert asked <= {entry.real_name for entry in signatures}
    assert "OrdersPrepare(conf);" in puppet_source()


def test_the_goggles_are_found_by_the_class_of_the_game_and_not_by_the_name_of_an_item() -> None:
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    assert 'StrEqual(name, "CINSGearNVG")' in _body(orders, "int OrderGogglesFind(")
    assert '(GetEntProp(goggles, Prop_Send, "m_bEnabled") != 0) == ordered' in _body(orders, "int OrderGogglesKey(")
    assert "nightvision" not in orders


def test_no_light_goes_on_without_an_order() -> None:
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    # The answer sets both anew each time, and nothing else but the reset, to off, writes them.
    writes = re.findall(r"g_orderSwitch\[client\]\[(\w+)\] = (.*?);", orders)
    assert writes == [
        ("s", "false"),
        ("ORDER_LIGHT", 'intent.HasKey("siderail") && intent.GetBool("siderail")'),
        ("ORDER_GOGGLES", 'intent.HasKey("night_vision") && intent.GetBool("night_vision")'),
    ]
    command = puppet_source().split("public Action OnPlayerRunCmd(")[1]
    before = command[: command.index("buttons |= OrderLightKey(client);")]
    assert before.rstrip().rsplit("if (", 1)[1].startswith("!throwing)")


def test_the_brain_holds_the_aim_button_only_while_the_policy_does() -> None:
    raised, lowered, unasked = _command(sights=True), _command(sights=False), _command()
    assert raised.intent is not None
    assert lowered.intent is not None
    assert unasked.intent is not None
    assert (raised.intent.sights, lowered.intent.sights, unasked.intent.sights) == (True, False, False)


def test_the_aim_button_is_held_with_a_gun_only() -> None:
    """With a grenade in the hands the same button throws it underhand."""
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    key = orders[orders.index("int OrderAimKey(") :]
    key = key[: key.index("\n}\n")]
    assert "held == GetPlayerWeaponSlot(client, ORDER_SLOT_PRIMARY)" in key
    assert "held == GetPlayerWeaponSlot(client, ORDER_SLOT_SECONDARY)" in key
    assert "return gun || OrderIsLauncher(held) ? INS_AIM : 0;" in key
    # A sprint by order comes first: in the game a held aim button keeps it from starting.
    assert "(buttons & INS_SPRINT) != 0 || GetGameTime() < g_orderSlideUntil[client]" in key
    command = puppet_source().split("public Action OnPlayerRunCmd(")[1]
    assert command.index("OrderRunButtons(client") < command.index("OrderAimKey(client, buttons)")
    unarmed = command[: command.index("buttons |= OrderAimKey(client, buttons);")]
    assert unarmed.rstrip().rsplit("if (", 1)[1].startswith("!throwing)")


def test_the_brain_holds_the_jump_key_only_while_the_policy_does() -> None:
    pressed, released, unasked = _command(jump=True), _command(jump=False), _command()
    assert pressed.intent is not None
    assert released.intent is not None
    assert unasked.intent is not None
    assert (pressed.intent.jump, released.intent.jump, unasked.intent.jump) == (True, False, None)
    # The key without a press reaches the plugin too: it says that this policy jumps by itself.
    assert pressed.intent.to_dict()["jump"] is True
    assert released.intent.to_dict()["jump"] is False


def test_the_jump_key_goes_up_when_the_order_ends_or_the_brain_is_silent() -> None:
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    # Each answer sets it anew: an answer without the key lets go, so the game takes the next order as a new press.
    assert 'g_orderJump[client] = g_orderJumps[client] && intent.GetBool("jump");' in orders
    assert "return !prone && g_hasIntent[client] && g_orderJump[client] ? INS_JUMP : 0;" in orders
    source = puppet_source()
    stale = source[source.index("> STALE_SECONDS)") :]
    assert "g_orderJump[g_puppets[i]] = false;" in stale[: stale.index("DrawDecisionLag(")]
    # The command starts without the old buttons, and nobody else keeps the key down.
    command = source[source.index("public Action OnPlayerRunCmd(") :]
    assert command.index("buttons &= ~(") < command.index("buttons |= OrderJumpKey(client, prone || wantProne);")


def test_the_sprint_before_a_slide_counts_from_the_games_own_sprint() -> None:
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    run = orders[orders.index("int OrderRunButtons(") :]
    begins = run[: run.index("g_orderSprintSince[client] = now;")]
    assert 'GetEntProp(client, Prop_Send, "m_iPlayerFlags") & ORDER_SPRINT_FLAG) != 0' in begins
    assert "g_orderSlide[client] && g_orderSprintSince[client] >= 0.0 && now - g_orderSprintSince[client]" in run


def test_a_policy_that_can_jump_gets_no_jump_from_the_stuck_recovery() -> None:
    assert 'g_orderJumps[client] = intent.HasKey("jump");' in (SOURCEMOD / "mapgen_orders.inc").read_text()
    source = puppet_source()
    recovery = source[source.index("bool GuardStuck(") :]
    recovery = recovery[: recovery.index("return jump;")]
    assert re.findall(r"jump = (.*?);", recovery) == ["false", "!g_hasIntent[client] || !g_orderJumps[client]"]


def test_each_press_of_an_ordered_key_is_logged() -> None:
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    keys = re.search(r"ORDER_KEYS\[\] = \{(.*?)\}", orders, re.DOTALL)
    names = re.search(r"ORDER_KEY_NAMES\[\]\[\] = \{(.*?)\}", orders, re.DOTALL)
    count = re.search(r"#define ORDER_KEY_COUNT (\d+)", orders)
    assert keys is not None
    assert names is not None
    assert count is not None
    logged = dict(zip(re.findall(r'"(\w+)"', names[1]), re.findall(r"\w+", keys[1]), strict=True))
    assert len(logged) == int(count[1])
    source = puppet_source()
    command = source[source.index("public Action OnPlayerRunCmd(") :]
    cleared = re.search(r"buttons &= ~\((.*?)\);", command, re.DOTALL)
    assert cleared is not None
    # Walking keys have the input line and the trigger has the shot line.
    walking = {"INS_FORWARD", "INS_BACKWARD", "INS_LEFT", "INS_RIGHT", "INS_ATTACK1"}
    assert set(re.findall(r"INS_\w+", cleared[1])) - walking == set(logged.values()) - {"ORDER_SLIDE_KEY"}
    assert (logged["lean_left"], logged["lean_right"]) == ("INS_LEAN_LEFT", "INS_LEAN_RIGHT")
    # The log sees the command as the game gets it.
    assert command.rindex("buttons |=") < command.index("OrderLogKeys(client, buttons);")


def test_the_brain_sends_how_long_a_peek_stays_out() -> None:
    peek = PRIMITIVES.index("peek") + 1
    command = _command(primitive=peek, primitive_side=1, primitive_hold=1.5)
    assert command.intent is not None
    assert command.intent.primitive_hold == 1.5
    other = _command(primitive=peek + 1, primitive_side=1, primitive_hold=1.5)
    assert other.intent is not None
    assert other.intent.primitive_hold is None


def test_an_empty_launcher_is_put_away_and_every_launcher_is_known() -> None:
    names = {row.split("+")[0] for row in json.loads(TABLE_FILE.read_text(encoding="utf-8"))["launchers"]}
    assert set(launcher_weapons()) == names
    answer = json.loads(write_response([], launchers=launcher_weapons()))
    assert set(answer["launchers"]) == names
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    # The plugin has no launcher of its own: a new one of the theater comes with the brain's answer.
    assert not [name for name in names if name in source]
    assert 'answer.Get("launchers")' in source
    assert "OrderReadLaunchers(answer);" in puppet_source()
    # Every classname fits between its spaces.
    room = re.search(r"char g_orderLaunchers\[(\d+)\];", source)
    assert room is not None
    assert len(f" {' '.join(names)} ") < int(room[1])
    swap = source[source.index("bool OrderSwap") :]
    assert "THROW_LAUNCHER" not in swap  # it finds loaded launchers only
    assert "OrderIsLauncher(held)" in swap


def test_a_launcher_that_has_fired_is_put_away_without_a_wait() -> None:
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    swap = source[source.index("bool OrderSwap") :]
    swap = swap[: swap.index("\n}\n")]
    # The only wait for the weapon is that of a launcher which is not empty. In the game a change from gun to gun
    # stops a reload at once, as `mapgen.sim.jaxguns.switch_guns` does.
    assert swap.count("WeaponReady(") == 1
    assert "if ((launcher || OrderIsLauncher(held)) && !spent && !WeaponReady(held))" in swap
    assert "bool spent = OrderIsLauncher(held) && MeasureClip(held) == 0 && !InReload(held);" in swap


def test_the_brain_presses_use_only_while_the_policy_does() -> None:
    assert _command(use=True).use
    assert not _command(use=False).use
    assert not _command().use


def test_a_press_of_use_lasts_long_enough_and_takes_one_item() -> None:
    source = (SOURCEMOD / "mapgen_door_state.inc").read_text()
    commands = re.search(r"#define USE_PRESS_COMMANDS (\d+)", source)
    assert commands is not None
    # The game took an item no sooner than the second command of a press, and a door needs the key up before the
    # next answer.
    assert 2 < int(commands[1]) < DECISION_STEP * 64
    assert "UseOrder(client, command.HasKey" in puppet_source()
    buttons = source[source.index("int UseButtons(") :]
    assert buttons.index("g_useTaken[client] = true;") < buttons.index("return INS_USE;")
    assert "g_usePress[client] = press && !g_useTaken[client];" in source


def test_a_stage_without_slides_sends_none() -> None:
    command = _command(slide=True, slide_off=True)
    assert command.intent is not None
    assert not command.intent.slide


def test_an_intent_without_the_orders_has_none_of_their_keys() -> None:
    assert not {
        "bipod",
        "siderail",
        "night_vision",
        "jump",
        "sights",
        "primitive_hold",
        "slide",
        "view_change",
        "aim_heights",
        "prone",
        "lean",
        "fire_mode",
        "weapon_place",
        "switch",
    } & set(Intent().to_dict())


@pytest.mark.parametrize("bad", [{"lean": 2}, {"weapon_place": -1}, {"fire_mode": "slow"}, {"prone": 1}, {"jump": 1}])
def test_an_intent_with_a_wrong_order_is_refused(bad: dict[str, object]) -> None:
    with pytest.raises(PolicyFormatError):
        Intent.from_dict({**Intent().to_dict(), **bad})


def test_the_plugin_knows_the_names_of_the_fire_modes() -> None:
    assert [FIRE_MODES[mode] for mode in (FIRE_AUTO, FIRE_SEMI, FIRE_BURST)] == ["auto", "semi", "burst"]
    names = re.search(r"ORDER_MODES\[\]\[\] = \{(.*?)\}", (SOURCEMOD / "mapgen_orders.inc").read_text())
    assert names is not None
    # The game numbers its modes 0 semi, 1 burst, 2 full.
    assert re.findall(r'"(\w+)"', names.group(1)) == ["semi", "burst", "auto", OWN_MODE]


def test_a_puppet_goes_back_to_the_mode_its_gun_starts_in() -> None:
    """After single fire by order, the order for the gun's own mode ends the single fire; no order leaves it."""
    own, unasked = _command(fire_mode=FIRE_WEAPON), _command()
    assert own.intent is not None
    assert unasked.intent is not None
    assert (own.intent.fire_mode, unasked.intent.fire_mode) == (OWN_MODE, None)
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    assert "g_orderMode[client] == ORDER_MODE_OWN ? g_orderOwnMode[weapon] : g_orderMode[client];" in orders
    trigger = puppet_source().split("int TriggerButtons(")[1]
    # The mode is noted before the plugin can tap it away, and the guard against bursts has no say in an order.
    assert trigger.index("OrderNoteMode(weapon);") < trigger.index("OrderModeStep(")
    assert "g_orderMode[client] == ORDER_MODE_NONE && g_switchMode[client]" in trigger


def test_a_gun_without_the_mode_ends_in_its_own() -> None:
    """In the game an m4a1 in `auto` that is asked for `burst` goes to `semi` with one tap and back with the second."""
    taps = re.search(r"#define ORDER_MODE_TAPS (\d+)", (SOURCEMOD / "mapgen_orders.inc").read_text())
    assert taps is not None
    modes = ["semi", "auto"]
    assert modes[(modes.index("auto") + int(taps[1])) % len(modes)] == "auto"
    assert int(taps[1]) >= len(FIRE_MODES) - 1


def test_the_plugin_slides_after_the_same_sprint_and_for_the_same_time() -> None:
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    values = {name: float(v) for name, v in re.findall(r"#define (ORDER_SLIDE_\w+) ([\d.]+)", source)}
    assert values == {"ORDER_SLIDE_AFTER": SLIDE_MIN_SPRINT, "ORDER_SLIDE_SECONDS": SLIDE_SECONDS}


def test_a_switch_that_stands_for_many_answers_is_one_change() -> None:
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    # Done stays set while the order stands, so nothing swaps again; an answer without the order clears it.
    assert 'bool tube = intent.HasKey("switch") && intent.GetBool("switch");' in source
    assert "g_orderTubed[client] = tube && (g_orderTubed[client] || OrderSwap(client, ORDER_PLACE_LAUNCHER));" in source
    # The same for a place of the gun list, but another place is an order of its own without an answer in between.
    assert 'int place = intent.HasKey("weapon_place") ? intent.GetInt("weapon_place") : -1;' in source
    assert "if (place >= 0 && place != g_orderPlaced[client])" in source
    # An order waits for busy hands, also when the next answers do not repeat it.
    assert "g_orderPlaceWaits[client] >= 0 && OrderSwap(client, g_orderPlaceWaits[client])" in source
    assert source.count("OrderSwap(client,") == 2
