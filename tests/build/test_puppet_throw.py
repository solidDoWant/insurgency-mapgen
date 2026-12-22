"""The throw of a puppet: the brain sends the arcs of the simulator's thrower until the pin is out, and the plugin
throws the first one that nothing blocks."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build.brain import PUPPET_SLOTS, PuppetBrain
from mapgen.build.plugin_source import MAX_PLUGIN_FILES, SOURCE_NAME
from mapgen.build.puppet_protocol import (
    PuppetStep,
    WireCommand,
    read_request,
    read_response,
    write_request,
    write_response,
)
from mapgen.build.puppet_throw import (
    ARMED,
    DRAWING,
    FLOOR_MARGIN,
    LAUNCHER,
    REFUSED_AFTER,
    THROW_STATES,
    THROWN,
    ThrowOrders,
    WireThrow,
    wire_throw,
)
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim.explosive_use import FIRE_KINDS, KINDS
from mapgen.sim.explosives import ARC_SEGMENTS, LAND_HEIGHT, START_FORWARD
from mapgen.sim.intent import Intent
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.jaxscripted import JaxTeamPolicy
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Observation, PolicyFormatError, StageState
from tests.build.puppet_source import SOURCEMOD
from tests.sim.test_scripted import ATTACK, two_route_map

HERE, THERE = (100.0, 50.0, 0.0), (500.0, 350.0, 40.0)


@pytest.mark.parametrize("kind", THROWN)
def test_each_arc_passes_over_the_centre_of_the_area(kind: str) -> None:
    throw = wire_throw(kind, HERE, THERE)
    assert throw is not None
    assert len(throw.arcs) == 2
    low, high = throw.arcs
    assert low.pitch < high.pitch
    for arc in throw.arcs:
        yaw, pitch = math.radians(arc.yaw), math.radians(arc.pitch)
        way = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        end = np.array(HERE) + np.array([0.0, 0.0, EYE_HEIGHT]) + way * (START_FORWARD + throw.speed * arc.flight)
        end[2] -= throw.gravity * arc.flight**2 / 2
        assert end == pytest.approx(np.array(THERE) + np.array([0.0, 0.0, LAND_HEIGHT]), abs=0.5)


def test_a_target_out_of_reach_and_a_kind_the_plugin_does_not_know_give_no_throw() -> None:
    assert wire_throw("frag", HERE, (9000.0, 0.0, 0.0)) is None
    assert wire_throw(LAUNCHER, HERE, (9000.0, 0.0, 0.0)) is None
    assert wire_throw("c4", HERE, THERE) is None
    # A charge is placed, which the plugin does not do yet.
    assert {*KINDS, *FIRE_KINDS} - {*THROWN, LAUNCHER} <= {"c4"}


def test_a_rocket_goes_straight_at_the_middle_of_the_area() -> None:
    throw = wire_throw(LAUNCHER, HERE, THERE)
    assert throw is not None
    (line,) = throw.arcs
    assert throw.gravity == 0
    yaw, pitch = math.radians(line.yaw), math.radians(line.pitch)
    way = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    reach = START_FORWARD + throw.speed * line.flight + FLOOR_MARGIN
    assert np.array(HERE) + np.array([0.0, 0.0, EYE_HEIGHT]) + way * reach == pytest.approx(np.array(THERE), abs=0.5)


def _step(
    orders: ThrowOrders, time: float, state: str | None, area: int | None = 3, x: float = 0.0
) -> WireThrow | None:
    intent = Intent() if area is None else Intent(throw_kind="frag", throw_area=area)
    return orders.step(7, intent, state, time=time, position=(x, 0.0, 0.0), center=lambda _: THERE)


def test_an_order_is_sent_with_new_arcs_until_the_pin_is_out() -> None:
    orders = ThrowOrders()
    first = _step(orders, 0.0, None)
    second = _step(orders, 0.1, DRAWING, area=None, x=30.0)  # level 0 orders for one step; the puppet slid on
    assert first is not None
    assert second is not None
    assert first.arcs != second.arcs
    assert second == wire_throw("frag", (30.0, 0.0, 0.0), THERE)
    assert _step(orders, 0.2, ARMED, area=None) is None
    assert _step(orders, 3.0, None, area=None) is None


def test_an_order_that_stands_is_one_throw() -> None:
    orders = ThrowOrders()
    assert _step(orders, 0.0, None) is not None
    assert _step(orders, 0.1, ARMED) is None
    assert _step(orders, 3.0, None) is None
    assert _step(orders, 3.1, None, area=None) is None
    assert _step(orders, 3.2, None) is not None


def test_an_order_the_plugin_refuses_ends() -> None:
    orders = ThrowOrders()
    assert _step(orders, 0.0, None) is not None
    assert _step(orders, REFUSED_AFTER / 2, None) is not None
    assert _step(orders, REFUSED_AFTER + 0.1, None) is None


def test_a_throw_and_its_state_survive_the_wire() -> None:
    throw = wire_throw("smoke", HERE, THERE)
    command = WireCommand(7, "stop", "stand", None, False, throw=throw)
    assert read_response(write_response([command])) == [command]
    seen = Observation(time=1.0, player=7, position=HERE, nav_area=0, view=(0.0, 0.0), health=100)
    step = PuppetStep(ATTACK, 1.0, (seen, replace(seen, player=8)), throw_states=(None, DRAWING))
    assert read_request(write_request(step), lambda _: 0) == step
    with pytest.raises(PolicyFormatError, match=r"throw"):
        read_request(write_request(replace(step, throw_states=(None, "gone"))), lambda _: 0)


class _Throws:
    """A JAX policy factory whose every puppet orders a throw of `kind` on `area`."""

    def __init__(self, kind: int, area: int) -> None:
        self.kind, self.area = kind, area

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        def fn(obs: object, state: object, params: object, key: object) -> tuple[object, object]:
            kind, area = (jnp.full(PUPPET_SLOTS, v, jnp.int32) for v in (self.kind, self.area))
            return idle_intents(PUPPET_SLOTS)._replace(throw_kind=kind, throw_area=area), state

        return JaxTeamPolicy(fn, lambda players, agents: jnp.zeros(()), None, seeds, intents=True)


@pytest.mark.parametrize("kind", ["frag", "launcher", "incendiary"])
def test_the_brain_turns_an_ordered_throw_into_the_throw_of_the_command(kind: str) -> None:
    sim = two_route_map()
    nodes = sim.graph().nodes
    here, area = min(nodes), max(nodes)
    brain = PuppetBrain(sim, _Throws([*KINDS, *FIRE_KINDS].index(kind), area), 7)
    position = nodes[here]["position"]
    seen = Observation(time=0.1, player=7, position=position, nav_area=here, view=(0.0, 0.0), health=100)
    (command,) = read_response(brain.handle(write_request(PuppetStep(ATTACK, 0.1, (seen,)))))
    assert command.throw == wire_throw(kind, position, nodes[area]["position"])
    assert command.throw is not None
    assert command.intent is not None
    assert command.intent.throw_kind is None  # the plugin has no nav mesh to read the area with


def test_the_plugin_has_the_kinds_the_states_and_the_arc_check_of_the_brain() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    kinds = re.search(r"THROW_KINDS\[\]\[\] = \{(.*?)\}", source)
    assert kinds is not None
    assert re.findall(r'"(\w+)"', kinds.group(1)) == [*THROWN, LAUNCHER]
    assert f"#define THROW_FORWARD {START_FORWARD}\n" in source
    assert f"#define THROW_SEGMENTS {ARC_SEGMENTS}\n" in source
    for state in THROW_STATES:
        assert f'"{state}"' in source


def test_the_service_takes_an_upload_of_the_whole_plugin() -> None:
    assert sum(bool(SOURCE_NAME.fullmatch(p.name)) for p in SOURCEMOD.iterdir()) <= MAX_PLUGIN_FILES
