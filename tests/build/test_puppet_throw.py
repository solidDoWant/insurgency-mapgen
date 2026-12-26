"""The throw of a puppet: the brain sends the arcs of the simulator's thrower until the pin is out, and the plugin
throws the first one that nothing blocks."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build import puppet_throw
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
    ThrowArc,
    ThrowOrders,
    WireThrow,
    charges,
    launcher_to_fire,
    throwables,
    wire_throw,
)
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import theater_reads
from mapgen.sim.explosive_use import FIRE_KINDS, KINDS
from mapgen.sim.explosives import ARC_SEGMENTS, LAND_HEIGHT, START_FORWARD, explosive_facts
from mapgen.sim.grenadeenv import CHARGE_THROW_SPEED, PLANT_SECONDS, THROW_SPEED, TRIGGER_READY
from mapgen.sim.intent import Intent
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.jaxscripted import JaxTeamPolicy
from mapgen.sim.launcher_flight import RoundValues, round_values, row_of
from mapgen.sim.launchers import launcher_weapons, load_table
from mapgen.sim.level0order import TAKE_BACK_REACH
from mapgen.sim.map import SimMap
from mapgen.sim.policy import CarriedGun, GunCount, Observation, PolicyFormatError, StageState, Vec3
from tests.build.puppet_source import SOURCEMOD
from tests.sim.test_scripted import ATTACK, two_route_map

HERE, THERE = (100.0, 50.0, 0.0), (500.0, 350.0, 40.0)
# A charge is thrown much slower than a grenade, so it does not get as far as `THERE`.
NEAR = (220.0, 140.0, 0.0)


def _held(weapon: str, rounds: int = 1, spares: int = 0, under: bool = False) -> tuple[CarriedGun, ...]:
    """A rifle in the hands and the launcher `weapon`, as the plugin reports them."""
    rifle = CarriedGun("weapon_m4a1", GunCount(30, 3, 30, False, True), place=0, held=True)
    return rifle, CarriedGun(weapon, GunCount(rounds, spares, 1, False), under_barrel=under)


@pytest.mark.parametrize("kind", THROWN)
def test_each_arc_passes_over_the_centre_of_the_area(kind: str) -> None:
    there = NEAR if kind == "c4" else THERE
    throw = wire_throw(kind, HERE, there)
    assert throw is not None
    assert len(throw.arcs) == 2
    low, high = throw.arcs
    assert low.pitch < high.pitch
    for arc in throw.arcs:
        yaw, pitch = math.radians(arc.yaw), math.radians(arc.pitch)
        way = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        end = np.array(HERE) + np.array([0.0, 0.0, EYE_HEIGHT]) + way * (START_FORWARD + throw.speed * arc.flight)
        end[2] -= throw.gravity * arc.flight**2 / 2
        assert end == pytest.approx(np.array(there) + np.array([0.0, 0.0, LAND_HEIGHT]), abs=0.5)


def test_a_target_out_of_reach_and_a_kind_the_plugin_does_not_know_give_no_throw() -> None:
    assert wire_throw("frag", HERE, (9000.0, 0.0, 0.0)) is None
    assert wire_throw(LAUNCHER, HERE, (9000.0, 0.0, 0.0), _held("weapon_rpg7")) is None
    assert wire_throw("c4", HERE, THERE) is None
    # The plugin has no order for a bundle charge yet.
    assert {*KINDS, *FIRE_KINDS} == {*THROWN, LAUNCHER, "bundle"}


def test_a_charge_leaves_the_hand_at_its_own_speed_and_at_once() -> None:
    throw = wire_throw("c4", HERE, NEAR)
    assert throw is not None
    assert throw.speed == CHARGE_THROW_SPEED < THROW_SPEED
    assert {arc.cook for arc in throw.arcs} == {0.0}


def test_the_plugin_sets_off_only_a_charge_whose_blast_does_not_reach_the_puppet() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    radius = re.search(r"#define CHARGE_RADIUS ([\d.]+)", source)
    assert radius is not None
    assert float(radius[1]) == explosive_facts()["grenade_c4"]["radius"].value
    assert "if (charge == -1 || ChargeReaches(client, charge))" in source
    # The gun comes back when the trigger is ready, as in the simulator.
    assert f"#define CHARGE_READY_SECONDS {TRIGGER_READY}\n" in source
    # The game reports a charge as a thrown grenade too, and that must not end the throw with the gun in the hands.
    ends = source.index('ThrowEnd(client, "thrown");')
    guard = source[source.rindex("if (", 0, ends) : ends]
    assert guard.startswith("if (g_throwReleased[client] && g_throwKind[client] != THROW_CHARGE)")
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    assert 'if (intent.HasKey("detonate") && intent.GetBool("detonate"))' in orders
    # While a charge or its trigger is out no other order changes the weapon.
    assert "g_throwState[client] != THROW_NONE || ChargeBusy(client)" in orders


def test_the_plugin_plants_and_takes_back_a_charge_as_the_simulator_does() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    reach = re.search(r"#define TAKE_BACK_REACH ([\d.]+)", source)
    assert reach is not None
    assert float(reach[1]) == TAKE_BACK_REACH
    # One press lasts longer than the charge needs to come out.
    press = re.search(r"#define PLANT_PRESS_SECONDS ([\d.]+)", source)
    assert press is not None
    assert float(press[1]) > PLANT_SECONDS
    # The game says which charge sticks to a surface, and only one charge of a puppet can be out.
    plant = source[source.index("void PlantOrder(") : source.index("void TakeBackOrder(")]
    assert "g_throwAllowsPlant == null || !SDKCall(g_throwAllowsPlant, charge)" in plant
    prepare = (SOURCEMOD / "mapgen_orders.inc").read_text()
    assert 'g_throwAllowsPlant = OrderWeaponCall(conf, "CINSRemoteBase::AllowPlant");' in prepare
    games = (SOURCEMOD / "mapgen_director.games.txt").read_text()
    assert re.search(r'"CINSRemoteBase::AllowPlant"\s*\{[^}]*"@_ZNK14CINSRemoteBase10AllowPlantEv"', games)
    assert "ChargeOwned(client) != -1" in plant
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    for name, call in (("plant", "PlantOrder"), ("take_back", "TakeBackOrder")):
        asks = orders.index(f'if (intent.HasKey("{name}") && intent.GetBool("{name}"))')
        assert orders.index(f"{call}(client);") > asks
    # The use key goes to the game although the hands are free.
    drive = (SOURCEMOD / "mapgen_drive.inc").read_text()
    assert drive.index("    buttons |= throwButtons;") < drive.index("    if (throwing || triggering)")


def _flown(line: ThrowArc, v: RoundValues, floor: float) -> np.ndarray:
    """Where a round of `v` comes down on the height `floor`: flown in small steps, apart from the brain's formula."""
    yaw, pitch = math.radians(line.yaw), math.radians(line.pitch)
    way = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    at, speed, fall, step = np.array(HERE) + np.array([0.0, 0.0, EYE_HEIGHT]), v.start_speed, 0.0, 1e-4
    while at[2] > floor or fall < v.gravity * line.flight / 2:
        at = at + step * (way * speed - np.array([0.0, 0.0, fall]))
        speed += step * ((v.acceleration if speed < v.top_speed else 0.0) - v.drag)
        fall += step * v.gravity
    return at


@pytest.mark.parametrize("weapon", launcher_weapons())
@pytest.mark.parametrize("there", [(500.0, 350.0, 0.0), (-1500.0, 900.0, 40.0), (100.0, 3050.0, 20.0)])
def test_the_round_of_each_launcher_comes_down_on_the_middle_of_the_area(weapon: str, there: Vec3) -> None:
    throw = wire_throw(LAUNCHER, HERE, there, _held(weapon))
    assert throw is not None
    assert throw.weapon == weapon
    (line,) = throw.arcs
    values = round_values(next(r["entity"] for r in load_table().values() if r["weapon"] == weapon))
    # A flat line comes down far from where it is a little too high, so the height over the middle counts.
    end = _flown(line, values, there[2])
    slope = math.hypot(*(np.array(there[:2]) - HERE[:2])) / 64.0
    assert end[:2] == pytest.approx(np.array(there[:2]), abs=1.0 + 0.1 * slope)
    # The flight that the plugin checks ends `FLOOR_MARGIN` before that point, at its mean speed.
    yaw, pitch = math.radians(line.yaw), math.radians(line.pitch)
    way = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    last = np.array(HERE) + np.array([0.0, 0.0, EYE_HEIGHT]) + way * (START_FORWARD + throw.speed * line.flight)
    last[2] -= throw.gravity * line.flight**2 / 2
    assert np.linalg.norm(last - np.array(there)) == pytest.approx(FLOOR_MARGIN, abs=2.0)
    assert last[2] > there[2]


def test_a_launcher_of_a_new_theater_needs_no_code(monkeypatch: pytest.MonkeyPatch) -> None:
    old: dict[str, Any] = copy.deepcopy(load_table()[row_of("grenade_m203_he")])
    row: dict[str, Any] = {**old, "weapon": "weapon_new_tube", "entity": "grenade_new"}
    row["projectile"]["rocketstartspeed"]["value"] = 1000
    table = {**load_table(), "weapon_new_tube": row}
    monkeypatch.setattr("mapgen.build.puppet_throw.load_table", lambda: table)
    monkeypatch.setattr("mapgen.sim.launcher_flight.load_table", lambda: table)
    slow = wire_throw(LAUNCHER, HERE, THERE, _held("weapon_new_tube"))
    fast = wire_throw(LAUNCHER, HERE, THERE, _held("weapon_m203_he"))
    assert slow is not None
    assert fast is not None
    assert slow.weapon == "weapon_new_tube"
    assert slow.arcs[0].pitch > fast.arcs[0].pitch


def test_the_puppet_fires_its_own_launcher_before_the_one_under_its_gun() -> None:
    rifle, tube = _held("weapon_m203_he", under=True)
    _, rocket = _held("weapon_rpg7")
    assert launcher_to_fire((rifle, tube, rocket)) == "weapon_rpg7"
    spent = replace(rocket, count=GunCount(0, 0, 1, False))
    assert launcher_to_fire((rifle, tube, spent)) == "weapon_m203_he"
    # An empty one with a spare round reloads before the shot.
    assert launcher_to_fire(_held("weapon_m203_he", rounds=0, spares=2)) == "weapon_m203_he"
    assert launcher_to_fire(_held("weapon_m203_he", rounds=0)) is None
    assert launcher_to_fire((rifle,)) is None
    assert launcher_to_fire(None) is None
    assert wire_throw(LAUNCHER, HERE, THERE, (rifle,)) is None


def test_a_new_grenade_of_the_theater_is_thrown_without_a_change_of_the_code(monkeypatch: pytest.MonkeyPatch) -> None:
    items = copy.deepcopy(theater_reads.load_items())
    items["weapons"]["weapon_new"] = items["weapons"]["weapon_m67"]
    items["weapons"]["weapon_new_charge"] = {**items["weapons"]["weapon_c4_clicker"], "entity": "grenade_new_charge"}
    items["explosives"]["grenade_new_charge"] = items["explosives"]["grenade_c4"]
    monkeypatch.setattr(theater_reads, "load_items", lambda: items)
    monkeypatch.setattr(puppet_throw, "load_items", lambda: items)
    throwables.cache_clear()
    charges.cache_clear()
    try:
        assert [kind for kind, names in throwables().items() if "weapon_new" in names] == ["frag"]
        assert [kind for kind, names in throwables().items() if "weapon_new_charge" in names] == ["c4"]
        assert "grenade_new_charge" in charges()
    finally:
        monkeypatch.undo()
        throwables.cache_clear()
        charges.cache_clear()
    assert all(throwables().values())


def test_the_plugin_has_no_throwable_of_its_own_and_takes_those_of_the_answer() -> None:
    answer = json.loads(write_response([], throwables=throwables(), charges=charges()))
    assert answer["charges"] == list(charges())
    assert answer["throwables"] == {kind: list(names) for kind, names in throwables().items()}
    assert "throwables" not in json.loads(write_response([]))
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    names = {name for group in throwables().values() for name in group}
    assert not [name for name in (*names, *charges()) if name in source]
    kinds = re.search(r"char THROW_KINDS\[\]\[\] = \{(.*)\};", source)
    assert kinds is not None
    assert set(re.findall(r'"(\w+)"', kinds[1])) == {*throwables(), LAUNCHER}
    room = re.search(r"char g_throwClasses\[sizeof\(THROW_KINDS\)\]\[(\d+)\];", source)
    assert room is not None
    assert max(len(f" {' '.join(group)} ") for group in throwables().values()) < int(room[1])
    out = re.search(r"char g_throwCharges\[(\d+)\];", source)
    assert out is not None
    assert len(f" {' '.join(charges())} ") < int(out[1])
    assert "ThrowNamed(g_throwCharges, name)" in source[source.index("int ChargeOwned(") :]
    find = source[source.index("int ThrowFind(") : source.index("int ChargeOwned(")]
    assert "ThrowIsKind(name, kind) && MeasureReserve(client, weapon) > 0" in find
    assert "trigger = ThrowIsKind(name, THROW_CHARGE) ? weapon : -1;" in source
    # The names are there before the first order of the same answer.
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert puppet.index("    ThrowReadClasses(answer);") < puppet.index("ApplyCommand(command, field")


def test_the_plugin_fires_the_launcher_that_the_order_names() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    assert not any(weapon in source for weapon in launcher_weapons())
    read = source[source.index("bool ReadThrow(") : source.index("bool ThrowClear(")]
    assert 'order.GetString("weapon", launcher, sizeof(launcher))' in read
    assert "ThrowFind(client, kind, launcher)" in read
    # The game refuses a change to the weapon in the hands.
    assert "(held != weapon && MeasureSwitch(client, weapon) == -1)" in read
    # A launcher under the barrel that is out already gives the hands back to its gun.
    assert "g_throwOld[client] = EntIndexToEntRef(OrderGunOver(weapon));" in read
    step = source[source.index("bool ThrowStep(") :]
    assert step.index("INS_RELOAD : 0;") < step.index("buttons |= INS_ATTACK1;")
    assert "(g_throwKind[client] == THROW_LAUNCHER && MeasureClip(weapon) == 0)" in step
    # The round leaves along the view of the command before the press.
    assert step.index("- g_cmdAim[client][0]) > THROW_AIM_DEGREES") < step.index("g_throwState[client] = THROW_HOLD;")
    assert step.index("- g_cmdAim[client][1], 180.0)) > THROW_AIM_DEGREES") < step.index("= THROW_HOLD;")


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
    for throw in (wire_throw("smoke", HERE, THERE), wire_throw(LAUNCHER, HERE, THERE, _held("weapon_m203_he"))):
        assert throw is not None
        command = WireCommand(7, "stop", "stand", None, False, throw=throw)
        assert read_response(write_response([command])) == [command]
        assert ("weapon" in throw.to_dict()) == (throw.kind == LAUNCHER)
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


@pytest.mark.parametrize("kind", ["frag", "launcher", "incendiary", "c4"])
def test_the_brain_turns_an_ordered_throw_into_the_throw_of_the_command(kind: str) -> None:
    sim = two_route_map()
    nodes = sim.graph().nodes
    here = min(nodes)
    position = nodes[here]["position"]
    guns = _held("weapon_m203_he", under=True)
    # The last area that the kind reaches: a charge flies less far than a grenade.
    area = max(n for n in nodes if n != here and wire_throw(kind, position, nodes[n]["position"], guns) is not None)
    brain = PuppetBrain(sim, _Throws([*KINDS, *FIRE_KINDS].index(kind), area), 7)
    seen = Observation(time=0.1, player=7, position=position, nav_area=here, view=(0.0, 0.0), health=100, guns=guns)
    answer = brain.handle(write_request(PuppetStep(ATTACK, 0.1, (seen,))))
    assert kind in {*json.loads(answer)["throwables"], LAUNCHER}
    assert json.loads(answer)["charges"] == list(charges())
    (command,) = read_response(answer)
    assert command.throw == wire_throw(kind, position, nodes[area]["position"], guns)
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
