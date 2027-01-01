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
    ORDNANCE,
    REFUSED_AFTER,
    THROW_STATES,
    THROWN,
    ThrowArc,
    ThrowOrders,
    WireThrow,
    charges,
    launcher_rounds,
    launcher_to_fire,
    throwables,
    view_throw,
    wire_throw,
)
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import theater_reads
from mapgen.sim._jaxmotor_kinematics import idle_intents
from mapgen.sim.core import explosives as core_explosives
from mapgen.sim.core.explosives import DEFAULT_THROW_BUSY_SECONDS
from mapgen.sim.explosive_use import FIRE_KINDS, KINDS
from mapgen.sim.explosives import ARC_SEGMENTS, LAND_HEIGHT, START_FORWARD, explosive_facts
from mapgen.sim.grenadeenv import (
    CHARGE_RELEASE,
    CHARGE_THROW_SPEED,
    PLANT_SECONDS,
    THROW_SPEED,
    TRIGGER_READY,
)
from mapgen.sim.intent import LAUNCHER_ROUNDS, Intent
from mapgen.sim.jaxscripted import JaxTeamPolicy
from mapgen.sim.launcher_flight import RoundValues, round_values, row_of
from mapgen.sim.launchers import launcher_weapons, load_table
from mapgen.sim.level0order import TAKE_BACK_REACH
from mapgen.sim.map import SimMap
from mapgen.sim.policy import BodyState, CarriedGun, GunCount, Observation, PolicyFormatError, StageState, Vec3
from mapgen.sim.throwtimes import measurements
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
    assert "ThrowFind(client, kind, launcher, round)" in read
    # The game refuses a change to the weapon in the hands.
    assert "(held != weapon && MeasureSwitch(client, weapon) == -1)" in read
    # A launcher under the barrel that is out already gives the hands back to its gun.
    assert "g_throwOld[client] = EntIndexToEntRef(OrderGunOver(weapon));" in read
    step = source[source.index("bool ThrowStep(") :]
    assert step.index("INS_RELOAD : 0;") < step.index("buttons |= INS_ATTACK1;")
    assert "(g_throwKind[client] == THROW_LAUNCHER && MeasureClip(weapon) == 0)" in step
    # The round leaves along the view of the command before the press.
    press = step.index("= THROW_HOLD;", step.index("> THROW_STILL_SPEED"))
    assert step.index("- g_cmdAim[client][0]) > THROW_AIM_DEGREES") < press
    assert step.index("- g_cmdAim[client][1], 180.0)) > THROW_AIM_DEGREES") < press


def test_the_plugin_turns_a_launcher_to_an_ordered_view_once_it_is_ready() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    step = source[source.index("bool ThrowStep(") :]
    # The view turns once the launcher is drawn and loaded, and the press waits for it and for the command before.
    turns = step.index("g_throwTurns[client] = MeasureRackReady(client, weapon) && MeasureClip(weapon) > 0;")
    line = "ThrowViewOn(view, g_throwArc[client][0]) && ThrowViewOn(g_cmdAim[client], g_throwArc[client][0])"
    assert turns < step.index(line) < step.index("g_throwState[client] = THROW_HOLD;")
    aims = source[source.index("bool ThrowAims(") : source.index("float ThrowLeft(")]
    assert aims.index("return g_throwTurns[client];") < aims.index("THROW_AIM_SECONDS")
    # After the shot the view is free, and a spare round goes in before the old weapon comes back.
    shot = source[source.index("bool LauncherStep(") : source.index("bool ThrowViewOn(")]
    assert shot.index("g_throwTurns[client] = false;") < shot.index("INS_RELOAD") < shot.index('"fired"')
    # A launcher of its own goes before one under a barrel, as `launcher_to_fire` picks it.
    find = source[source.index("int ThrowFind(") : source.index("int ChargeOwned(")]
    assert "if (!OrderUnderBarrel(weapon))" in find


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


def test_a_held_underhand_order_and_the_time_held_survive_the_wire() -> None:
    plain = view_throw("frag", (30.0, -12.5, 0.0))
    # An order that says nothing of a hold reads as before.
    assert not {"hold", "underhand"} & plain.to_dict().keys()
    for hold, underhand in ((None, False), (True, True), (False, False)):
        command = WireCommand(7, "stop", "stand", None, False, throw=replace(plain, hold=hold, underhand=underhand))
        assert read_response(write_response([command])) == [command]
    seen = Observation(time=1.0, player=7, position=HERE, nav_area=0, view=(0.0, 0.0), health=100)
    step = PuppetStep(ATTACK, 1.0, (seen, replace(seen, player=8)), throw_states=(None, ARMED), throw_held=(None, 0.4))
    assert read_request(write_request(step), lambda _: 0) == step


def test_the_plugin_holds_a_grenade_until_no_answer_says_so_and_picks_the_button_at_the_start() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    read = source[source.index("bool ReadThrow(") : source.index("bool ThrowClear(")]
    # A command without a throw ends the hold, and one that says it lasts as long as a late answer is borne.
    assert read.index("g_throwHoldUntil[client] = 0.0;") < read.index('command.Get("throw")')
    assert "g_throwHoldUntil[client] = hold ? GetGameTime() + STALE_SECONDS : 0.0;" in read
    # A launcher and a charge know neither, a release starts no throw, and the button is set once, with the throw.
    assert "bool grenade = kind >= 0 && kind < THROW_CHARGE;" in read
    start = read[read.index("if (g_throwState[client] == THROW_NONE)") :]
    assert start.index("if (saysHold && !hold)") < start.index("ThrowFind(client, kind")
    assert source.count("g_throwUnder[client] = under;") == 1
    step = source[source.index("bool ThrowStep(") :]
    assert "ThrowHolds(client) || now - g_throwSince[client] < g_throwCook[client]" in step
    assert "return g_throwUnder[client] ? INS_BIPOD : INS_ATTACK1;" in source
    # The model keeps its view while it holds.
    aims = source[source.index("bool ThrowAims(") : source.index("float ThrowLeft(")]
    assert "g_throwPin[client] && !ThrowHolds(client)" in aims


class _Tosses:
    """A model whose every puppet orders a frag along `view`."""

    digest = "tosses"

    def __init__(self, view: Vec3) -> None:
        self.order, self.sim_map = Intent(throw_kind="frag", throw_view=view), two_route_map()

    def team(self, team: int) -> _Tosses:
        return self

    def restart(self) -> None:
        pass

    def intents(self, observations: Sequence[Observation], running: bool | None = None) -> list[Intent]:
        return [self.order for _ in observations]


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


def _toss(orders: ThrowOrders, time: float, state: str | None, view: Vec3 | None) -> WireThrow | None:
    intent = Intent() if view is None else Intent(throw_kind="frag", throw_view=view)
    return orders.step(7, intent, state, time=time, position=(0.0, 0.0, 0.0), center=lambda _: THERE)


def test_an_ordered_view_is_an_overhand_throw_along_it_without_a_cook() -> None:
    throw = view_throw("frag", (30.0, -12.5, 0.0))
    (arc,) = throw.arcs
    assert (throw.speed, throw.along_view) == (THROW_SPEED, True)
    assert (arc.yaw, arc.pitch, arc.cook, arc.flight) == (30.0, -12.5, 0.0, 0.0)


def test_a_charge_along_a_view_has_its_own_speed() -> None:
    assert view_throw("c4", (30.0, -12.5, 0.0)).speed == CHARGE_THROW_SPEED
    assert {view_throw(kind, (0.0, 0.0, 0.0)).speed for kind in THROWN if kind != "c4"} == {THROW_SPEED}


@pytest.mark.parametrize("kind", LAUNCHER_ROUNDS)
def test_a_launcher_along_a_view_is_ordered_by_its_round(kind: str) -> None:
    ahead: Vec3 = (30.0, -12.5, 0.0)
    intent = Intent(throw_kind=kind, throw_view=ahead)
    assert Intent.from_dict(json.loads(json.dumps(intent.to_dict())), "intent") == intent
    with pytest.raises(PolicyFormatError, match="is not one of"):
        Intent(throw_kind=kind, throw_area=3)
    orders = ThrowOrders()
    throw = orders.step(7, intent, None, time=0.0, position=(0.0, 0.0, 0.0), center=lambda _: THERE)
    assert throw == view_throw(kind, ahead)
    assert throw is not None
    assert (throw.kind, throw.round, throw.weapon, throw.along_view) == (LAUNCHER, kind, None, True)
    (arc,) = throw.arcs
    assert (arc.yaw, arc.pitch, arc.cook, arc.flight) == (30.0, -12.5, 0.0, 0.0)
    wire = throw.to_dict()
    assert (wire["round"], "weapon" in wire) == (kind, False)
    command = WireCommand(7, "stop", "stand", None, False, throw=throw)
    assert read_response(write_response([command])) == [command]
    # The one that runs gets no second order.
    assert orders.step(7, intent, DRAWING, time=0.1, position=(0.0, 0.0, 0.0), center=lambda _: THERE) is None


def test_the_plugin_names_the_rounds_as_the_brain_does() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    rounds = re.search(r"char THROW_ROUNDS\[\]\[\] = \{(.*)\};", source)
    assert rounds is not None
    assert tuple(name.strip('" ') for name in rounds[1].split(",")) == LAUNCHER_ROUNDS
    # They follow each other in the stock from `ORDNANCE_ROCKET` on.
    first = ORDNANCE.index(LAUNCHER_ROUNDS[0])
    assert ORDNANCE[first:] == LAUNCHER_ROUNDS


@pytest.mark.parametrize("kind", [LAUNCHER, "bundle"])
def test_a_view_order_of_no_throw_and_no_round_sends_nothing(kind: str) -> None:
    orders = ThrowOrders()
    intent = Intent(throw_kind=kind, throw_view=(0.0, 0.0, 0.0))
    assert orders.step(7, intent, None, time=0.0, position=(0.0, 0.0, 0.0), center=lambda _: THERE) is None


def test_a_request_gives_the_stock_of_each_ordnance_choice_of_a_model() -> None:
    # The choices and their order are those of core.
    ids = [getattr(core_explosives, f"ORD_{name.upper()}") for name in ORDNANCE]
    assert ids == list(range(1, core_explosives.NUM_ORD_KINDS))
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    assert f"#define ORDNANCE_KINDS {len(ORDNANCE)}\n" in source
    places = re.search(r"int THROW_ORDNANCE\[THROW_LAUNCHER\] = \{(.*)\};", source)
    assert places is not None
    # A molotov is an incendiary.
    names = ["incendiary" if kind == "fire" else kind for kind in THROWN]
    assert [int(place) for place in places[1].split(",")] == [ORDNANCE.index(name) for name in names]
    for define, name in (("ROCKET", "rocket"), ("ROUND", "gl_40mm"), ("SMOKE_ROUND", "gl_40mm_smoke")):
        assert f"#define ORDNANCE_{define} {ORDNANCE.index(name)}\n" in source
    # A request without the stock stays valid, and a stock of another length is refused.
    assert BodyState.from_dict({"frags": 1}).ordnance is None
    for wrong in ([1, 0], [0] * 7 + [-1]):
        with pytest.raises(PolicyFormatError, match="ordnance"):
            BodyState.from_dict({"ordnance": wrong})


def test_the_answer_tells_the_launchers_apart_by_what_they_fire() -> None:
    rounds = launcher_rounds()
    by_name = {row["weapon"]: row for row in load_table().values()}
    assert {by_name[w]["entity_class"] for w in rounds["rockets"]} == {"rocket"}
    assert {by_name[w]["entity_class"] for w in rounds["smoke_launchers"]} == {"grenade_smoke"}
    others = set(by_name) - set(rounds["rockets"]) - set(rounds["smoke_launchers"])
    assert others
    assert not any(by_name[w]["entity_class"] in ("rocket", "grenade_smoke") for w in others)
    answer = json.loads(write_response([], rounds=rounds))
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    for key, names in rounds.items():
        assert answer[key] == list(names)
        room = re.search(rf'ThrowKeepNames\(answer, "{key}", (\w+), sizeof', source)
        assert room is not None
        size = re.search(rf"char {room[1]}\[(\d+)\];", source)
        assert size is not None
        assert len(f" {' '.join(names)} ") < int(size[1])
    assert not [name for name in by_name if name in source]


def test_an_ordered_view_counts_for_as_long_as_it_stands() -> None:
    orders, ahead, left = ThrowOrders(), (0.0, 5.0, 0.0), (90.0, 5.0, 0.0)
    assert _toss(orders, 0.0, None, ahead) == view_throw("frag", ahead)
    assert _toss(orders, 0.1, None, left) == view_throw("frag", left)
    assert _toss(orders, 0.2, None, None) is None
    # A throw that runs keeps its direction.
    assert _toss(orders, 0.4, DRAWING, ahead) is None
    assert _toss(orders, 0.5, ARMED, ahead) is None
    assert _toss(orders, 3.0, None, ahead) == view_throw("frag", ahead)


def test_the_brain_sends_the_throw_of_a_model() -> None:
    ahead: Vec3 = (40.0, 10.0, 0.0)
    seen = Observation(time=0.1, player=7, position=(0.0, 0.0, 0.0), nav_area=0, view=(0.0, 0.0), health=100)
    request = write_request(PuppetStep(ATTACK, 0.1, (seen,)))
    (command,) = read_response(PuppetBrain(two_route_map(), _Tosses(ahead), 7).handle(request))
    assert command.throw == view_throw("frag", ahead)
    assert command.intent is not None
    assert command.intent.throw_view is None


def test_a_throw_along_the_view_and_its_intent_survive_their_json() -> None:
    intent = Intent(throw_kind="frag", throw_view=(1.0, 2.0, 0.0))
    assert Intent.from_dict(json.loads(json.dumps(intent.to_dict())), "intent") == intent
    with pytest.raises(PolicyFormatError, match="either throw_area or throw_view"):
        Intent(throw_kind="frag", throw_view=(1.0, 2.0, 0.0), throw_area=3)
    command = WireCommand(7, "stop", "stand", None, False, throw=view_throw("frag", (4.0, 0.0, 0.0)))
    assert read_response(write_response([command])) == [command]
    at_area = wire_throw("frag", (0.0, 0.0, 0.0), THERE)
    assert at_area is not None
    assert "along_view" not in at_area.to_dict()


def test_an_order_along_the_view_that_can_not_start_changes_nothing() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    read = source[source.index("bool ReadThrow(") : source.index("bool ThrowClear(")]
    empty = read.index("(g_throwLacks[client] && ThrowFind(client, kind, launcher, round) == -1)")
    assert empty < read.index("MeasureSwitch(client, weapon)") < read.index("= THROW_DRAW;")
    # An empty kit has one line a life.
    assert read.index("if (along && g_throwLacks[client])") < read.index("g_throwLacks[client] = along;")
    life = source[source.index("void ThrowSpawn(") : source.index("void ThrowReset(")]
    assert "g_throwLacks[client] = false;" in life
    plugin = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    spawn = plugin[plugin.index("void Event_PlayerSpawn(") : plugin.index("void Event_PlayerDeath(")]
    assert "        ThrowSpawn(client);\n" in spawn
    # An arc without a flight is not checked for walls.
    clear = source[source.index("bool ThrowClear(") :]
    assert clear.index("[index][3] <= 0.0)") < clear.index("TR_TraceRayFilterEx(")


def test_a_puppet_of_a_model_walks_during_its_throw_and_lets_go_on_the_line() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    step = source[source.index("bool ThrowStep(") :]
    # It presses before the checks of a thrower that stands still and upright.
    assert step.index("if (g_throwFree[client])") < step.index("> THROW_STILL_SPEED")
    # The model has the view until shortly before the release, and the button comes up only on the line.
    aims = source[source.index("bool ThrowAims(") : source.index("float ThrowLeft(")]
    assert "(!g_throwFree[client] || g_throwState[client] == THROW_LET_GO" in aims
    held = "g_throwPin[client] && !ThrowHolds(client) && GetGameTime() - g_throwSince[client] >= THROW_AIM_SECONDS"
    assert f"({held})" in aims
    assert "<= THROW_AIM_DEGREES && ThrowAims(client);" in step
    # The turn starts before the button may come up without a later release.
    aim = re.search(r"#define THROW_AIM_SECONDS ([\d.]+)", source)
    assert aim is not None
    assert float(aim[1]) < measurements()["weapon_f1"]["release"][0] - 0.13
    assert "if (!onLine || ThrowHolds(client) || now - g_throwSince[client] < g_throwCook[client])" in step
    # A charge has no pin, so its view turns this long after the press, well before it leaves the hand.
    assert "(charge && GetGameTime() - g_throwSince[client] >= THROW_CHARGE_AIM_SECONDS)" in aims
    charge = re.search(r"#define THROW_CHARGE_AIM_SECONDS ([\d.]+)", source)
    assert charge is not None
    assert float(charge[1]) <= CHARGE_RELEASE - 0.5
    drive = (SOURCEMOD / "mapgen_drive.inc").read_text()
    walks = drive[drive.index("    if (walks)\n") : drive.index("    else if (throwing)\n")]
    assert walks.index("if (ThrowAims(client))") < walks.index("view = seen;") < walks.index("fire = false;")
    # It stands only for a launcher that takes its round while prone.
    assert walks.count("dx = 0.0;") == 1 == walks.count("dy = 0.0;")
    still = 'ThrowLoads(client) && GetEntProp(client, Prop_Send, "m_iCurrentStance") == STANCE_PRONE'
    assert walks.index(f"if ({still})") < walks.index("dx = 0.0;")
    # The game refuses a throw in a sprint. The aim key and the bipod key are other throws.
    keys = drive[drive.index("bool walks = throwing && ThrowWalks(client);") :]
    run = keys.index("OrderRunButtons(client")
    assert "if (!throwing)\n" in keys[run - 200 : run]
    aim = keys.index("OrderBipodKey(client)")
    assert "if (!throwing)\n" in keys[aim - 60 : aim]
    assert "!prone && (!throwing || walks)" in keys


def test_a_prone_puppet_lies_still_while_its_launcher_takes_a_round() -> None:
    # The game starts no reload of a player who crawls.
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    loads = source[source.index("bool ThrowLoads(") : source.index("bool ThrowClear(")]
    assert "g_throwKind[client] != THROW_LAUNCHER" in loads
    assert "MeasureClip(weapon) == 0 && SpareMagazines(client, weapon) > 0" in loads


def test_the_plugin_reports_the_frags_and_the_rest_of_the_throw() -> None:
    source = (SOURCEMOD / "mapgen_throw.inc").read_text()
    # Measured. Core has less, and its input ends at 1.
    assert "#define THROW_BUSY_SECONDS 3.7\n" in source
    assert DEFAULT_THROW_BUSY_SECONDS <= 3.7
    kinds = source[source.index("char THROW_KINDS[][] = {") :]
    assert kinds.startswith('char THROW_KINDS[][] = {"frag"')
    assert "#define THROW_FRAG 0\n" in source
    assert 'body.SetInt("frags", counts[0]);' in source
    assert "GetGameTime() + THROW_BUSY_SECONDS;" in source
    life = source[source.index("void ThrowSpawn(") : source.index("void ThrowReset(")]
    assert "g_throwBusyUntil[client] = 0.0;" in life
    assert "    ThrowAddBody(body, client);\n" in (SOURCEMOD / "mapgen_body.inc").read_text()
    body = BodyState(frags=2, throw_left=1.5, ordnance=(2, 0, 0, 1, 1, 0, 6, 0))
    assert BodyState.from_dict(body.to_dict()) == body
