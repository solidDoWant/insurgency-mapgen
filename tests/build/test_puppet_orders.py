"""The orders for a puppet's body and gun (prone, lean, fire mode, weapon switch) reach the plugin."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import pytest

from mapgen.build.brain import PUPPET_SLOTS, PuppetBrain, aim_heights
from mapgen.build.puppet_protocol import PuppetStep, WireCommand, read_response, write_request
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.intent import FIRE_MODES, PRIMITIVES, Intent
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
from mapgen.sim.launchers import TABLE_FILE
from mapgen.sim.map import SimMap
from mapgen.sim.policy import DECISION_STEP, Observation, PolicyFormatError, StageState
from tests.build.puppet_source import SOURCEMOD, puppet_source
from tests.sim.test_scripted import ATTACK, two_route_map


class _Orders:
    """A JAX policy factory whose every puppet gets the idle intent with `orders` in it."""

    def __init__(self, **orders: float | bool | jax.Array) -> None:
        self.orders = orders

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        def fn(obs: object, state: object, params: object, key: object) -> tuple[object, object]:
            leaves = {
                name: value if isinstance(value, jax.Array) else jnp.full(PUPPET_SLOTS, value)
                for name, value in self.orders.items()
            }
            return idle_intents(PUPPET_SLOTS)._replace(**leaves), state

        return JaxTeamPolicy(fn, lambda players, agents: jnp.zeros(()), None, seeds, intents=True)


def _command(**orders: float | bool | jax.Array) -> WireCommand:
    seen = Observation(time=0.1, player=7, position=(0.0, 0.0, 0.0), nav_area=0, view=(0.0, 0.0), health=100)
    brain = PuppetBrain(two_route_map(), _Orders(**orders), 7)
    (command,) = read_response(brain.handle(write_request(PuppetStep(ATTACK, 0.1, (seen,)))))
    return command


def test_the_brain_sends_the_orders_of_the_policy_in_the_intent() -> None:
    command = _command(prone=True, crouch=True, lean=LEAN_LEFT, fire_mode=FIRE_BURST, weapon_switch=True, switch=True)
    assert command.stance == "prone"
    assert command.intent is not None
    assert (command.intent.lean, command.intent.fire_mode) == (-1, "burst")
    assert command.intent.weapon_switch
    assert command.intent.switch
    other = _command(crouch=True, lean=LEAN_RIGHT, fire_mode=FIRE_WEAPON, prone=False)
    assert other.stance == "crouch"
    assert other.intent is not None
    assert (other.intent.lean, other.intent.fire_mode) == (1, None)
    assert not other.intent.weapon_switch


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
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    known = re.search(r'ORDER_LAUNCHERS\[\] = "([^"]*)"', source)
    assert known is not None
    assert set(known[1].split()) == names
    swap = source[source.index("bool OrderSwap") :]
    assert "THROW_LAUNCHER" not in swap  # it finds loaded launchers only
    assert "OrderIsLauncher(held)" in swap


def test_a_launcher_that_has_fired_is_put_away_without_a_wait() -> None:
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    swap = source[source.index("bool OrderSwap") :]
    swap = swap[: swap.index("\n}\n")]
    # The only wait for the weapon is that of a weapon which is not an empty launcher.
    assert swap.count("WeaponReady(") == 1
    assert "if (!spent && !WeaponReady(held))" in swap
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
        "primitive_hold",
        "slide",
        "view_change",
        "aim_heights",
        "prone",
        "lean",
        "fire_mode",
        "weapon_switch",
        "switch",
    } & set(Intent().to_dict())


@pytest.mark.parametrize("bad", [{"lean": 2}, {"fire_mode": "slow"}, {"prone": 1}])
def test_an_intent_with_a_wrong_order_is_refused(bad: dict[str, object]) -> None:
    with pytest.raises(PolicyFormatError):
        Intent.from_dict({**Intent().to_dict(), **bad})


def test_the_plugin_knows_the_names_of_the_fire_modes() -> None:
    assert [FIRE_MODES[mode] for mode in (FIRE_AUTO, FIRE_SEMI, FIRE_BURST)] == ["auto", "semi", "burst"]
    names = re.search(r"ORDER_MODES\[\]\[\] = \{(.*?)\}", (SOURCEMOD / "mapgen_orders.inc").read_text())
    assert names is not None
    # The game numbers its modes 0 semi, 1 burst, 2 full.
    assert re.findall(r'"(\w+)"', names.group(1)) == ["semi", "burst", "auto"]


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


@pytest.mark.parametrize(("key", "done"), [("weapon_switch", "g_orderSwapped"), ("switch", "g_orderTubed")])
def test_a_switch_that_stands_for_many_answers_is_one_change(key: str, done: str) -> None:
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    flag = re.search(rf'bool (\w+) = intent\.HasKey\("{key}"\)', source)
    assert flag is not None
    # Done stays set while the order stands, so nothing swaps again; an answer without the order clears it.
    call = rf"\({done}\[client\] \|\| OrderSwap\(client, \w+\)\);"
    assert re.search(rf"{done}\[client\] = {flag[1]} && {call}", source)
    assert source.count("OrderSwap(client,") == 2
