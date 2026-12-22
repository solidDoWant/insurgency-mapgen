"""The orders for a puppet's body and gun (prone, lean, fire mode, weapon switch) reach the plugin."""

from __future__ import annotations

import re
from collections.abc import Sequence

import jax.numpy as jnp
import pytest

from mapgen.build.brain import PUPPET_SLOTS, PuppetBrain
from mapgen.build.puppet_protocol import PuppetStep, WireCommand, read_response, write_request
from mapgen.sim.intent import FIRE_MODES, Intent
from mapgen.sim.jaxmotor import FIRE_AUTO, FIRE_BURST, FIRE_SEMI, FIRE_WEAPON, LEAN_LEFT, LEAN_RIGHT, idle_intents
from mapgen.sim.jaxscripted import JaxTeamPolicy
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Observation, PolicyFormatError, StageState
from tests.build.puppet_source import SOURCEMOD
from tests.sim.test_scripted import ATTACK, two_route_map


class _Orders:
    """A JAX policy factory whose every puppet gets the idle intent with `orders` in it."""

    def __init__(self, **orders: int | bool) -> None:
        self.orders = orders

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        def fn(obs: object, state: object, params: object, key: object) -> tuple[object, object]:
            leaves = {name: jnp.full(PUPPET_SLOTS, value) for name, value in self.orders.items()}
            return idle_intents(PUPPET_SLOTS)._replace(**leaves), state

        return JaxTeamPolicy(fn, lambda players, agents: jnp.zeros(()), None, seeds, intents=True)


def _command(**orders: int | bool) -> WireCommand:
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


def test_an_intent_without_the_orders_has_none_of_their_keys() -> None:
    assert not {"prone", "lean", "fire_mode", "weapon_switch", "switch"} & set(Intent().to_dict())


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
