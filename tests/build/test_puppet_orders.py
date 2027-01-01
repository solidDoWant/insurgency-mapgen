"""The orders for a puppet's body and gun (prone, lean, fire mode, weapon switch) reach the plugin."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import fields, replace
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from srctools import Keyvalues

from mapgen.build.brain import PUPPET_SLOTS, PuppetBrain, aim_heights
from mapgen.build.puppet_level0 import AimKnobs
from mapgen.build.puppet_protocol import (
    PuppetStep,
    WireCommand,
    read_request,
    read_response,
    write_request,
    write_response,
)
from mapgen.build.theater import WEAPON_SLOTS
from mapgen.sim._jaxmotor_kinematics import (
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
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.deafness import BLAST_DELAY, BLAST_SECONDS, FLASH_ROWS, MUFFLED
from mapgen.sim.intent import FIRE_MODES, OWN_MODE, PRIMITIVES, Intent, LightOrders
from mapgen.sim.jaxguns import best_gun
from mapgen.sim.jaxscripted import JaxTeamPolicy
from mapgen.sim.launchers import TABLE_FILE, launcher_weapons
from mapgen.sim.map import SimMap
from mapgen.sim.policy import (
    DECISION_STEP,
    BodyState,
    CarriedGun,
    Contact,
    GunCount,
    ObjectiveState,
    Observation,
    PolicyFormatError,
    Shot,
    Sound,
    StageState,
    gun_to_take,
    team_observations,
    team_step,
)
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


def test_a_puppet_that_fires_along_its_view_needs_no_target_and_waits_for_none() -> None:
    source = puppet_source()
    orders = (SOURCEMOD / "mapgen_orders.inc").read_text()
    assert 'g_orderAlongView[client] = intent.HasKey("fire_along_view")' in _body(orders, "bool ReadOrders(")
    assert "g_orderAlongView[client] = false;" in _body(orders, "void OrdersReset(")
    # Without an aim target the view turns at once: only a target has a reaction time.
    read = _body(source, "bool ReadIntent(")
    drop = read.index("if (g_orderAlongView[client])\n    {\n        aimKind = AIM_NONE;")
    assert read.index("ReadOrders(intent, client)") < drop < read.index("g_intentAimKind[client] = aimKind;")
    run = _body(source, "bool RunIntent(")
    along = run.index("if (g_orderAlongView[client])\n        {\n            return g_intentFire[client];")
    assert run.index("OrderErrorIn(") < along < run.index("return aiming && g_intentFire[client]")
    # With no aim target the error still lies on the view that the bullets follow.
    assert run.index("if (aiming || g_orderAlongView[client])") < run.index("OrderErrorIn(") < along
    # A scripted puppet still needs an enemy in sight.
    assert run.count("g_intentFire[client] && kind == AIM_AGENT && EnemyInSight(") == 2


def test_no_teammate_holds_a_shot_along_the_view() -> None:
    source = puppet_source()
    check = _body(source, "void CheckLineOfFire(")
    begin = check.index("if (g_hasIntent[client] && g_orderAlongView[client])")
    end = check.index("return;", begin)
    # The branch leaves before every check of a teammate, and hands the order on as it came.
    assert end < check.index("if (other == 0 ||") < check.index("TeammateInLineOfFire(")
    assert "NoteViewLine(client, eye);" in check[begin:end]
    assert "fire = " not in check[begin:end]
    # The note is for the shot line only: it gets no order to change, and asks for no teammate.
    assert "void NoteViewLine(int client, const float eye[3])" in source
    note = _body(source, "void NoteViewLine(")
    assert "TeammateInLineOfFire(" not in note
    assert "g_muzzleHit[client] = GetClientUserId(hit);" in note


class _Model:
    """A trained model that gives every puppet the same order."""

    digest = "none"

    def __init__(self, order: Intent) -> None:
        self.sim_map, self._order = two_route_map(), order

    def team(self, team: int) -> _Model:
        return self

    def restart(self) -> None: ...

    def intents(self, observations: Sequence[Observation], running: bool | None = None) -> list[Intent]:
        return [self._order for _ in observations]


@pytest.mark.parametrize("along", [True, False])
def test_the_brain_lets_a_shot_along_the_view_go_with_nobody_in_sight(along: bool) -> None:
    model = _Model(Intent(fire=True, fire_along_view=along))
    seen = Observation(time=0.1, player=7, position=(0.0, 0.0, 0.0), nav_area=0, view=(0.0, 0.0), health=100)
    request = write_request(PuppetStep(ATTACK, 0.1, (seen,)))
    (command,) = read_response(PuppetBrain(model.sim_map, model, 7).handle(request))
    assert command.intent is not None
    assert (command.intent.fire, command.intent.fire_along_view) == (along, along)
    (command,) = read_response(PuppetBrain(model.sim_map, model, 7, fire=False).handle(request))
    assert command.intent is not None
    assert not command.intent.fire


def test_a_shot_along_the_view_has_the_aim_error_of_the_enemy_nearest_to_the_view() -> None:
    model = _Model(Intent(fire=True, fire_along_view=True))
    ahead, aside = Contact(20, (900.0, 0.0, 0.0)), Contact(21, (0.0, 300.0, 0.0))
    seen = Observation(
        time=0.1, player=7, position=(0.0, 0.0, 0.0), nav_area=0, view=(10.0, 0.0), health=100, enemies=(aside, ahead)
    )

    def error(o: Observation) -> tuple[float, float]:
        brain = PuppetBrain(model.sim_map, model, 7, knobs=AimKnobs(aim_spread=2.0))
        (command,) = read_response(brain.handle(write_request(PuppetStep(ATTACK, 0.1, (o,)))))
        return command.aim_error

    alone = error(replace(seen, enemies=(ahead,)))
    assert alone != (0.0, 0.0)
    assert error(seen) == alone
    assert error(replace(seen, view=(80.0, 0.0))) == error(replace(seen, enemies=(aside,))) != alone
    assert error(replace(seen, enemies=())) == (0.0, 0.0)


def test_the_plugin_reports_the_sounds_of_the_enemies() -> None:
    source = puppet_source()
    text = (SOURCEMOD / "mapgen_sound.inc").read_text()
    assert "    AddSounds(request);" in _body(source, "public Action Timer_Step(")
    assert 'SoundWeaponFire(GetClientOfUserId(event.GetInt("userid")));' in _body(source, "void Event_WeaponFire(")
    for event in ("void OnClientDisconnect(", "void Event_PlayerSpawn("):
        assert "    SoundForget(client);" in _body(source, event)
    fired = _body(text, "void SoundWeaponFire(")
    assert "MeasureMaxClip(weapon) <= 0" in fired
    assert "g_soundSilencer != null && SDKCall(g_soundSilencer, weapon)" in fired
    told = _body(text, "void AddSounds(")
    assert set(re.findall(r'sound\.Set\w*\("(\w+)"', told)) == {f.name for f in fields(Sound)}
    assert set(re.findall(r'gun\.Set\w*\("(\w+)"', told)) == {f.name for f in fields(Shot)}
    assert 'gun.SetFloat("age", age > 0.0 ? age : 0.0);' in told
    # A new shot is told once as new, also when its shooter is dead.
    assert "bool shot = fresh || (alive && age < SOUND_SHOT_SECONDS);" in told
    assert told.index("bool fresh = g_soundShotNew[client];") < told.index("g_soundShotNew[client] = false;")
    # Nobody in the air makes steps, and a fall is no speed over the ground.
    assert "(GetEntityFlags(client) & FL_ONGROUND) != 0" in told
    assert "velocity[2] = 0.0;" in told
    games = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    assert "@_ZNK10CINSWeapon11HasSilencerEv" in str(games)
    assert '"CINSWeapon::HasSilencer"' in _body(text, "void SoundPrepare(")


def test_the_plugin_reports_the_body_in_the_units_of_the_simulator() -> None:
    source = puppet_source()
    text = (SOURCEMOD / "mapgen_body.inc").read_text()
    assert "AddBody(observation, client);" in _body(source, "\nJSONObject Observe(")
    body = _body(text, "void AddBody(")
    assert "ThrowAddBody(body, client);" in body
    assert "AddSenses(body, client);" in body
    throws = _body((SOURCEMOD / "mapgen_throw.inc").read_text(), "void ThrowAddBody(")
    senses = _body(text, "void AddSenses(")
    assert "BodyAddHands(body, client, prone);" in body
    hands = _body(text, "void BodyAddHands(")
    reported = set(re.findall(r'body\.Set\w*\("(\w+)"', body + throws + senses + hands))
    # The laser is reported for a model that reads it. A reader without these fields passes over them.
    assert reported == {f.name for f in fields(BodyState)} | {"has_laser", "laser_on"}
    # The light is what the game says of the gun and its upgrades, and its switch is the game's, not the last order.
    assert "SDKCall(g_orderHasFlashlight, weapon)" in hands
    assert "light && SDKCall(g_orderFlashlightOn, weapon)" in hands
    # The laser is asked of the gun, also with the launcher under its barrel in the hands.
    assert "gun = parent > 0 ? parent : weapon;" in hands
    assert "gun != -1 && SDKCall(g_orderHasLaser, gun)" in hands
    assert "laser && SDKCall(g_orderLaserOn, gun)" in hands
    assert "g_orderSwitch" not in hands
    # In a switch the old weapon is put away first, and only the player's next attack says that the hands are busy.
    assert 'GetEntPropFloat(client, Prop_Send, "m_flNextAttack")' in hands
    assert "ready = attack > ready ? attack : ready;" in hands
    assert "g_bodySize[team]++;" in _body(text, "void BodyStep(")
    assert 'observation.SetInt("team_size", g_bodySize[PuppetTeam(client)]);' in _body(source, "\nJSONObject Observe(")
    # Measured: a lean to the right counts down to -1 in the game.
    assert 'Clamp(-GetEntPropFloat(client, Prop_Send, "m_flLean"), -1.0, 1.0)' in body
    assert "up ? changed : 1.0 - changed" in body
    assert "/ full, 0.0, 1.0)" in body
    # What the library lacks is left out, not sent as 0.
    for value, known in (("stamina", "g_bodyStaminaMax != null"), ("sights", "g_bodySightsTimer > 0")):
        assert body.index(f"if ({known}") < body.index(f'("{value}"')
    for value, known in (("blind", "g_bodyFlash > 0"), ("deaf", "g_bodyDeafens"), ("suppression", "level >= 0.0")):
        assert senses.index(f"if ({known}") < senses.index(f'("{value}"')
    objective = _body(source, "void AddObjective(")
    assert 'SetFloat("captured_fraction", BodyCapture(resource, active));' in objective
    assert 'bool counterattack = GameRules_GetProp("m_bCounterAttack") != 0;' in objective
    assert 'SetBool("counterattack", counterattack);' in objective
    assert 'SetBool("contested", BodyContested(resource, active));' in objective
    clocks = _body(text, "void BodyAddClocks(")
    said = set(re.findall(r'objective\.Set\w*\("(\w+)"', objective + clocks))
    assert said == {f.name for f in fields(ObjectiveState)}
    assert '"m_flLazyCapPerc", active)' in _body(text, "float BodyCapture(")

    games = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    names = {e.real_name for e in games.find_key("Games").find_key("insurgency").find_key("Signatures")}
    assert set(re.findall(r'SDKConf_Signature, "([^"]+)"', text)) <= names
    assert "g_VisibilityBlockers" in names


def test_a_solid_thing_that_hides_a_player_stops_the_sight_of_a_puppet() -> None:
    source = puppet_source()
    assert "MASK_VISIBLE, RayType_EndPoint, TraceSightBlockers)" in _body(source, "\nbool Sees(")
    blockers = _body(source, "\npublic bool TraceSightBlockers(")
    assert "if (entity == 0)" in blockers
    assert "entity <= MaxClients" in blockers
    # Told by the entity's properties, so a map's own classes and models are judged too.
    assert "Classname" not in blockers
    assert "ModelName" not in blockers
    for passed in ("m_ragAngles", "m_flNextPrimaryAttack", "m_bIsBroken", "m_Material", "EF_NODRAW"):
        assert passed in blockers


def test_smoke_hides_a_player_from_a_puppet_by_the_game_s_own_test() -> None:
    source = puppet_source()
    text = (SOURCEMOD / "mapgen_body.inc").read_text()
    assert "return !hit && !BodySmoke(from, to);" in _body(source, "\nbool Sees(")
    smoke = _body(text, "bool BodySmoke(")
    assert "GetVectorDistance(from, to) <= BODY_SMOKE_NEAR" in smoke
    # The symbol is a pointer to the list, read at each call: the game may make another list.
    assert "Address clouds = LoadFromAddress(g_bodySmokePointer, NumberType_Int32);" in smoke
    assert "return clouds != Address_Null && SDKCall(g_bodySmokeBlocks, clouds, from, to);" in smoke
    assert "#define BODY_SMOKE_NEAR 64.0" in text
    assert 'g_bodySmokePointer = conf.GetMemSig("g_VisibilityBlockers");' in _body(text, "void BodyPrepare(")
    games = (SOURCEMOD / "mapgen_director.games.txt").read_text()
    assert "@_ZN19CVisibilityBlockers24DoesLineIntersectBlockerERK6VectorS2_" in games


def test_the_plugin_reports_the_share_of_its_health_that_a_cache_has_left() -> None:
    objective = _body(puppet_source(), "void AddObjective(")
    assert objective.index("if (cacheHealth >= 0.0)") < objective.index('SetFloat("cache_health", cacheHealth);')
    share = _body((SOURCEMOD / "mapgen_body.inc").read_text(), "float BodyCacheHealth(")
    assert 'NearEntity("obj_weapon_cache", objective, CACHE_XY, CACHE_Z)' in share
    assert "Clamp(left / float(full), 0.0, 1.0)" in share
    assert share.index("return 1.0;") < share.index("CacheField(cache)") < share.index("return -1.0;")


@pytest.mark.parametrize("value", [-0.1, 1.1, True])
def test_a_wrong_health_of_a_cache_is_refused(value: object) -> None:
    objective = ObjectiveState(1, (4.0, 5.0, 6.0), 0.5, contested=False).to_dict()
    with pytest.raises(PolicyFormatError, match="cache_health"):
        ObjectiveState.from_dict({**objective, "cache_health": value})


def test_the_plugin_reports_a_flash_by_the_values_of_the_game() -> None:
    text = (SOURCEMOD / "mapgen_body.inc").read_text()
    # The game's own sum of what is left of the flash before.
    blind = _body(text, "float BodyBlind(")
    assert "float over = end - length + GetEntDataFloat(client, g_bodyFlash);" in blind
    # The game ends a flash with its timer, also before that sum is over.
    assert "if (over > end)\n    {\n        over = end;\n    }\n    float left = over - GetGameTime();" in blind
    rows = re.search(r"BODY_DEAF\[\]\[3\] = \{(.*)\};", text)
    assert rows is not None
    told = [tuple(map(float, row)) for row in re.findall(r"\{([\d.]+), ([\d.]+), ([\d.]+)\}", rows.group(1))]
    assert told == list(FLASH_ROWS)
    deafen = _body(text, "MRESReturn BodyDeafen(")
    assert "distance < BODY_DEAF[i][0]" in deafen
    assert "g_bodyDeafShare[client] = BODY_DEAF[i][2];" in deafen
    assert "    BodyForget(client);" in _body(puppet_source(), "void Event_PlayerSpawn(")
    games = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    game = games.find_key("Games").find_key("insurgency")
    assert "@_ZN10CINSPlayer6DeafenEf" in str(game.find_key("Signatures").find_key("CINSPlayer::Deafen"))
    detour = game.find_key("Functions").find_key("CINSPlayer::Deafen")
    assert (detour["this"], detour["return"]) == ("entity", "void")
    assert [e.find_key("type").value for e in detour.find_key("arguments")] == ["float"]


def test_the_plugin_reports_the_deafness_of_a_blast_by_the_game_s_own_call() -> None:
    text = (SOURCEMOD / "mapgen_body.inc").read_text()
    told = dict(re.findall(r"#define BODY_BLAST_(\w+) ([\d.]+)", text))
    assert {k: float(v) for k, v in told.items()} == {"DELAY": BLAST_DELAY, "SECONDS": BLAST_SECONDS, "SHARE": MUFFLED}
    # The hook is on the call that asks for the preset, so a fire, for which the game does not call it, is none.
    name = "CINSPlayer::QueueDeafnessEffect"
    prepare = _body(text, "void BodyPrepare(")
    assert f'DynamicDetour.FromConf(conf, "{name}")' in prepare
    assert "blast.Enable(Hook_Pre, BodyBlast)" in prepare
    games = Keyvalues.parse((SOURCEMOD / "mapgen_director.games.txt").read_text())
    game = games.find_key("Games").find_key("insurgency")
    assert "@_ZN10CINSPlayer19QueueDeafnessEffectEv" in str(game.find_key("Signatures").find_key(name))
    detour = game.find_key("Functions").find_key(name)
    assert (detour["this"], detour["return"]) == ("entity", "void")
    # The preset starts after its delay and takes the place of the one before.
    assert "g_bodyBlastAt[client] = GetGameTime() + BODY_BLAST_DELAY;" in _body(text, "MRESReturn BodyBlast(")
    starts = _body(text, "void BodyBlastStarts(")
    assert "g_bodyDeafUntil[client] = g_bodyBlastAt[client] + BODY_BLAST_SECONDS;" in starts
    assert "g_bodyDeafShare[client] = BODY_BLAST_SHARE;" in starts
    # What waits starts first, before another effect and before each report.
    for user, then in (("MRESReturn BodyBlast(", "BODY_BLAST_DELAY"), ("MRESReturn BodyDeafen(", "BODY_DEAF[i][1]")):
        assert _body(text, user).index("BodyBlastStarts(client);") < _body(text, user).index(then)
    senses = _body(text, "void AddSenses(")
    assert senses.index("BodyBlastStarts(client);") < senses.index("g_bodyDeafUntil[client]")
    assert 'body.SetFloat("deaf_share", left > 0.0 ? g_bodyDeafShare[client] : 1.0);' in senses
    assert "g_bodyBlastAt[client] = 0.0;" in _body(text, "void BodyForget(")


def test_a_contact_carries_its_stance() -> None:
    contacts = _body(puppet_source(), "void AddContacts(")
    assert 'contact.SetInt("stance", GetEntProp(other, Prop_Send, "m_iCurrentStance"));' in contacts
    enemies = (Contact(3, (1.0, 2.0, 3.0), 2), Contact(4, (4.0, 5.0, 6.0)))
    seen = Observation(0.1, 7, (0.0, 0.0, 0.0), 0, (0.0, 0.0), 100, enemies)
    (read,) = read_request(write_request(PuppetStep(ATTACK, 0.1, (seen,))), lambda _: 0).observations
    assert read.enemies == seen.enemies
    with pytest.raises(PolicyFormatError, match="stance"):
        Contact.from_dict({"id": 3, "position": [0, 0, 0], "stance": 3})


def test_a_request_carries_the_body_of_the_puppet_and_the_state_of_the_capture() -> None:
    body = BodyState((1.0, -2.0, 3.0), 2, on_ground=False, stamina=0.5, lean=-0.25, crouch_share=1.0, sights=0.75)
    body = replace(body, blind=2.5, deaf=1.5, deaf_share=0.5, suppression=0.25)
    objective = ObjectiveState(1, (4.0, 5.0, 6.0), 0.5, contested=False, counterattack=True, cache_health=0.25)
    seen = Observation(0.1, 7, (0.0, 0.0, 0.0), 0, (0.0, 0.0), 100, objective=objective, body=body)
    (read,) = read_request(write_request(PuppetStep(ATTACK, 0.1, (seen,))), lambda _: 0).observations
    assert (read.body, read.objective) == (body, objective)
    # A request may leave out each of them.
    part = replace(seen, body=BodyState(lean=1.0), objective=replace(objective, counterattack=None, cache_health=None))
    (read,) = read_request(write_request(PuppetStep(ATTACK, 0.1, (part,))), lambda _: 0).observations
    assert (read.body, read.objective) == (part.body, part.objective)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("stance", 3),
        ("stance", -1),
        ("on_ground", 1),
        ("stamina", 1.1),
        ("lean", -1.1),
        ("sights", -0.1),
        ("blind", -0.1),
        ("deaf", -0.1),
        ("deaf_share", 1.1),
        ("suppression", 1.1),
        ("velocity", [1.0]),
    ],
)
def test_a_body_that_no_puppet_can_have_is_refused(name: str, value: object) -> None:
    with pytest.raises(PolicyFormatError, match=name):
        BodyState.from_dict({name: value})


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
    # Five about the light of a gun, and whether a charge sticks to a surface.
    assert len(asked) == 6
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
    # The knife: one change for each order, as the launcher.
    assert 'bool knife = intent.HasKey("knife") && intent.GetBool("knife");' in source
    assert "g_orderKnifed[client] = knife && (g_orderKnifed[client] || OrderSwap(client, ORDER_PLACE_KNIFE));" in source
    assert source.count("OrderSwap(client,") == 3


SEEN = Observation(time=0.1, player=7, position=(0.0, 0.0, 0.0), nav_area=0, view=(0.0, 0.0), health=100)


def _gun(place: int, rounds: int, spares: int, held: bool = False, chambered: bool = False) -> CarriedGun:
    return CarriedGun(f"weapon_{place}", GunCount(rounds, spares, 30, False, chambered), place, held=held)


LAUNCHER = CarriedGun("weapon_m203_he", GunCount(1, 2, 1, False), under_barrel=True)


def test_the_guns_that_a_puppet_holds_reach_the_brain() -> None:
    guns = (_gun(0, 5, 0, held=True, chambered=True), LAUNCHER, _gun(1, 15, 2))
    body = write_request(PuppetStep(ATTACK, 0.1, (replace(SEEN, guns=guns), replace(SEEN, player=8, guns=()))))
    wire = [o.get("guns") for o in json.loads(body)["observations"]]
    assert wire[0][0] == {
        "weapon": "weapon_0",
        "place": 0,
        "under_barrel": False,
        "held": True,
        "pellets": 1,
        "rounds": 5,
        "chambered": True,
        "magazines": 0,
        "magazine_size": 30,
        "reloading": False,
    }
    assert wire[1] == []
    # A puppet that holds no gun is not one whose plugin lists none.
    assert [o.guns for o in read_request(body, lambda position: 0).observations] == [guns, ()]
    old = write_request(PuppetStep(ATTACK, 0.1, (SEEN,)))
    assert "guns" not in json.loads(old)["observations"][0]
    assert read_request(old, lambda position: 0).observations[0].guns is None


def test_the_melee_weapon_reaches_the_brain() -> None:
    seen = replace(SEEN, melee="held", enemies=(Contact(4, (1.0, 2.0, 3.0), melee=True),))
    body = write_request(PuppetStep(ATTACK, 0.1, (seen, SEEN)))
    held, unknown = read_request(body, lambda position: 0).observations
    assert (held.melee, held.enemies[0].melee) == ("held", True)
    assert unknown.melee is None
    assert "melee" not in json.loads(body)["observations"][1]


def test_a_gun_of_a_plugin_that_tells_no_pellets_fires_bullets() -> None:
    document = json.loads(write_request(PuppetStep(ATTACK, 0.1, (replace(SEEN, guns=(_gun(0, 5, 0),)),))))
    del document["observations"][0]["guns"][0]["pellets"]
    (seen,) = read_request(json.dumps(document).encode(), lambda position: 0).observations
    assert seen.guns == (_gun(0, 5, 0),)


@pytest.mark.parametrize(
    "bad",
    [
        {"weapon": 3},
        {"place": "0"},
        {"place": None},
        {"under_barrel": 1},
        {"held": "yes"},
        {"pellets": "9"},
        {"rounds": "5"},
    ],
)
def test_a_gun_with_a_wrong_value_is_refused(bad: dict[str, object]) -> None:
    document = json.loads(write_request(PuppetStep(ATTACK, 0.1, (replace(SEEN, guns=(_gun(0, 5, 0),)),))))
    document["observations"][0]["guns"][0].update(bad)
    with pytest.raises(PolicyFormatError, match=rf"guns\.{next(iter(bad))}"):
        read_request(json.dumps(document).encode(), lambda position: 0)


@pytest.mark.parametrize(
    ("guns", "place"),
    [
        ((_gun(0, 0, 0, held=True), _gun(1, 15, 2)), 1),  # the first is dry
        ((_gun(0, 0, 0, held=True, chambered=True), _gun(1, 15, 2)), -1),  # one round is left in the chamber
        ((_gun(0, 0, 1, held=True), _gun(1, 15, 2)), -1),  # a spare is left: that is a reload
        ((_gun(1, 15, 2, held=True), _gun(0, 5, 0)), 0),  # the order of the report does not matter
        ((_gun(0, 0, 0), _gun(1, 15, 2, held=True)), -1),  # in the hands already
        ((_gun(0, 0, 0, held=True), _gun(1, 0, 0)), -1),  # nothing has a round
        ((replace(LAUNCHER, held=True), _gun(0, 0, 0), _gun(1, 15, 2)), -1),  # the launcher's order ends by itself
        ((_gun(0, 0, 0), _gun(1, 15, 2)), -1),  # a grenade or nothing is in the hands
        ((_gun(0, 0, 0, held=True), LAUNCHER), -1),  # no place takes the launcher out
        ((_gun(0, 0, 0, held=True), _gun(-1, 30, 3), _gun(1, 15, 2)), 1),  # nor a second gun of one slot
        ((), -1),
    ],
)
def test_the_brain_takes_the_first_gun_with_a_round(guns: tuple[CarriedGun, ...], place: int) -> None:
    assert gun_to_take(guns) == place


@pytest.mark.parametrize("hand", [0, 1])
@pytest.mark.parametrize("clips", [(0, 0), (0, 9), (9, 0), (9, 9)])
@pytest.mark.parametrize("spares", [(0, 0), (2, 0), (0, 2)])
def test_a_puppet_and_a_bot_of_the_simulator_take_the_same_gun(
    hand: int, clips: tuple[int, int], spares: tuple[int, int]
) -> None:
    state = {
        "hand": jnp.asarray([hand]),
        "clip": jnp.asarray([clips[hand]]),
        "mags": jnp.asarray([[spares[hand]]]),
        "list_kit": jnp.asarray([[3, 5]]),
        "list_clip": jnp.asarray([clips]),
        "list_mags": jnp.asarray([[[n] for n in spares]]),
    }
    catalogue: Any = SimpleNamespace(melee=None)
    simulated = int(best_gun(catalogue, state)[0])
    guns = [_gun(p, clips[p], spares[p], held=p == hand) for p in (0, 1)]
    # -1 is no order, so the gun in the hands stays there.
    assert gun_to_take(guns) == (-1 if simulated == hand else simulated)


def test_a_policy_knows_the_gun_to_take_of_each_puppet_only_where_guns_are_listed() -> None:
    dry = replace(SEEN, player=0, guns=(_gun(0, 0, 0, held=True), _gun(1, 15, 2)))
    other = replace(SEEN, player=1)
    listed = team_step([[dry, other]], (0, 1), 4)
    assert listed.best_gun is not None
    assert listed.best_gun.tolist() == [[1, -1]]
    arrays = team_observations(listed)
    assert arrays.best_gun.tolist() == [[1, -1]]
    # No knife is in the hands, so no puppet runs at an enemy with one.
    assert arrays.swing_reach.tolist() == [[0.0, 0.0]]
    assert arrays.agent_area.shape == (1, 4)
    unlisted = team_step([[replace(SEEN, player=0), other]], (0, 1), 4)
    assert unlisted.best_gun is None
    assert team_observations(unlisted).best_gun is None


def test_the_plugin_lists_every_gun_of_the_game_s_own_list_at_each_step() -> None:
    source = puppet_source()
    assert "AddGuns(observation, client);" in _body(source, "\nJSONObject Observe(")
    guns = _body(source, "\nvoid AddGuns(")
    assert '"m_hMyWeapons", i)' in guns
    written = re.findall(r'gun\.Set\w+\("(\w+)"', _body(source, "\nJSONObject GunState(") + guns)
    assert sorted(written) == sorted(LAUNCHER.to_dict())
    # The same count for each gun, from the weapon itself and not from the one in the hands.
    assert "GunState(client, weapon)" in guns
    assert 'gun.SetInt("place", OrderPlaceOf(client, weapon));' in guns
    assert 'gun.SetBool("under_barrel", OrderUnderBarrel(weapon));' in guns
    assert 'gun.SetBool("held", weapon == held);' in guns
    assert 'gun.SetInt("pellets", PelletsOf(weapon));' in guns
    # No gun is known by its name.
    assert "weapon_" not in guns
    # An empty list is sent: the puppet holds no gun.
    assert guns.rstrip().endswith('observation.Set("guns", guns);\n    delete guns;')


def test_the_report_names_the_place_that_the_order_takes_out() -> None:
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    assert "OrderGunAt(client, place) == weapon" in _body(source, "\nint OrderPlaceOf(")
    assert "int to = OrderGunAt(client, place);" in _body(source, "\nbool OrderSwap(")


def test_a_launcher_under_the_barrel_never_stands_for_its_rifle() -> None:
    # In the game the launcher can come before its rifle in the slot that both share.
    source = (SOURCEMOD / "mapgen_orders.inc").read_text()
    slot = _body(source, "\nint OrderSlotGun(")
    assert "int over = weapon > 0 ? OrderGunOver(weapon) : -1;" in slot
    assert "return over > 0 ? over : weapon;" in slot
    assert "int primary = OrderSlotGun(client, ORDER_SLOT_PRIMARY);" in _body(source, "\nint OrderGunAt(")
