"""The damage tries of the measurement puppet: the lines they log read as the reader's rows, the tries aim
at the hit groups the reader names, at the target stations of the fixture, and the image ships them."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from srctools.keyvalues import Keyvalues
from srctools.vmf import VMF

from mapgen.build.measure import read_measurements
from mapgen.build.measure_damage import HIT_GROUPS

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURES = ROOT / "tests" / "fixtures" / "src"


def _source() -> str:
    return (SOURCEMOD / "mapgen_damage.inc").read_text()


def _format() -> str:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure damage [^"]*)"', _source())
    assert len(formats) == 1
    return str(formats[0])


def _array(name: str) -> list[str]:
    match = re.search(rf"{name}\[[^\]]*\](?:\[\])? = \{{([^;]*)\}};", _source())
    assert match is not None, name
    return re.findall(r'"?([\w.-]+)"?', match.group(1))


def test_the_plugin_s_damage_lines_read_as_the_reader_s_rows_with_a_mismatch_left_out() -> None:
    line = _format()
    lines = [
        line % ("fixture_measure", 7, "weapon_akm", "762x38_box", "none", "chest", "chest", 300, 60),
        line % ("fixture_measure", 7, "weapon_akm", "762x38_box", "none", "chest", "chest", 300, 62),
        line % ("fixture_measure", 7, "weapon_akm", "762x38_box", "none", "chest", "stomach", 300, 50),
        line % ("fixture_measure", 7, "weapon_akm", "762x38_box", "sec_light_armor", "head", "head", 3000, 100),
        "mapgen_puppet measure step map=fixture_measure uid=7 name=damage weapon=weapon_akm status=ok reason=none"
        " tries=2 failed=0",
    ]
    document = read_measurements(lines, {})
    rows = document["damage"]
    assert isinstance(rows, list)
    picked = [(r["armour"], r["hitgroup"], r["distance"], r["tries"], r["mismatches"], r["lost"]) for r in rows]
    assert picked == [("none", "chest", 300.0, 2, 1, 61.0), ("sec_light_armor", "head", 3000.0, 1, 0, 100.0)]
    assert document["steps"] == [
        {"name": "damage", "weapon": "weapon_akm", "status": "ok", "reason": None, "tries": 2, "failed": 0}
    ]


def test_each_planned_hit_group_is_a_reader_group_with_the_game_s_hit_group_number() -> None:
    names = _array("MEASURE_DAMAGE_GROUP_NAMES")
    ids = [int(i) for i in _array("MEASURE_DAMAGE_GROUP_IDS")]
    assert sorted(names) == sorted(HIT_GROUPS)
    # The game's numbers (insurgencydy.inc in tug2): 1 head, 2 chest, 3 stomach, 4 and 5 the left and
    # right arm, 6 and 7 the left and right leg.
    game = {"head": 1, "chest": 2, "stomach": 3, "leftarm": 4, "rightarm": 5, "leftleg": 6, "rightleg": 7}
    assert dict(zip(names, ids, strict=True)) == game


def test_the_default_distances_are_the_fixture_s_stations_on_the_lane_south_of_the_target() -> None:
    source = _source()
    default = re.search(r'CreateConVar\("mapgen_puppet_measure_damage_distances", "([\d,]+)"', source)
    assert default is not None
    distances = [int(d) for d in default.group(1).split(",")]
    assert distances == [300, 3000]
    fixture = VMF.parse(Keyvalues.parse((FIXTURES / "fixture_measure.vmf").read_text()))
    origins = {ent["targetname"]: ent.get_origin() for ent in fixture.entities if ent["targetname"]}
    target = origins["measure_damage_target"]
    for distance in distances:
        station = origins[f"measure_damage_{distance}"]
        assert (station.x, station.y, station.z) == (target.x, target.y - distance, target.z)
    assert 'MeasureStation("measure_damage_target", g_damageTarget)' in source
    assert "origin[1] -= float(g_damageDistance[d]);" in source


def test_the_plugin_s_shot_lines_read_as_hits_and_misses() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure damage_shot [^"]*)"', _source())
    assert len(formats) == 1
    line = formats[0]
    lines = [
        line % ("fixture_measure", 7, "weapon_toz", "buck", "none", "chest", 1400, 1, "hit", 5, 90),
        line % ("fixture_measure", 7, "weapon_toz", "buck", "none", "chest", 1400, 2, "miss", 0, 0),
    ]
    rows = read_measurements(lines, {})["damage_shots"]
    assert isinstance(rows, list)
    assert [(r["distance"], r["shots"], r["hits"], r["misses"], r["pellets"]) for r in rows] == [
        (1400.0, 2, 1, 1, [0, 5])
    ]


def test_the_game_s_events_of_each_bullet_reach_its_shot_line() -> None:
    source = _source()
    assert "SDKHook(g_damageVictim, SDKHook_TraceAttackPost, DamageTrace);" in source
    assert "DamageWeaponFire(GetClientOfUserId" in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    act = source[source.index("void DamageAct(") : source.index("void DamageHurt(")]
    # The line is written before the try moves to its next group, and a fixed shot count ignores hits.
    assert act.index("DamageLogShot(client, weapon);") < act.index("bool groupDone")
    assert "DamageFixedShots() ? g_damageShots >= g_measureDamageShots.IntValue" in act
    hurt = source[source.index("void DamageHurt(") :]
    assert hurt.index("g_damageLost += damage;") < hurt.index("if (g_damageHit)")


def test_the_target_s_health_and_armour_are_reset_for_each_bullet_and_each_try() -> None:
    source = _source()
    act = source[source.index("void DamageAct(") : source.index("void DamageHurt(")]
    # Each bullet starts from the same raised health, so no bullet kills the target.
    shot = act[act.index("if (!triggerDown && WeaponReady(weapon)") :]
    assert shot.index("DamageRaiseHealth();") < shot.index("buttons |= INS_ATTACK1;")
    # The maximum health goes up with the health, or the game takes the raised health back.
    raise_health = source[source.index("void DamageRaiseHealth(") : source.index("void DamageRestore(")]
    assert raise_health.index('"m_iMaxHealth", MEASURE_DAMAGE_HEALTH);') < raise_health.index(
        "SetEntityHealth(g_damageVictim, MEASURE_DAMAGE_HEALTH);"
    )
    # Each try takes all gear off before it puts on its own armour, and checks that it holds.
    target = source[source.index("bool DamageSetTarget(") : source.index("void DamagePlaceTarget(")]
    assert "if (!DamageDress(g_damageVictim, g_tryArmour[t], reason, sizeof(reason)))" in target
    order = ["SDKCall(g_removeAllGear, victim);", "DamageGiveGear(victim, armour);", "DamageWearsGear(victim)"]
    assert [target.index(step) for step in order] == sorted(target.index(step) for step in order)
    gamedata = (SOURCEMOD / "mapgen_director.games.txt").read_text()
    assert '"linux"\t\t"@_ZN10CINSPlayer13RemoveAllGearEv"' in gamedata


def test_the_line_caps_the_loss_at_the_spawn_health_and_names_the_traced_group() -> None:
    hurt = _source()[_source().index("void DamageHurt(") :]
    assert "#define MEASURE_DAMAGE_SPAWN_HEALTH 100\n" in _source()
    assert "if (lost > MEASURE_DAMAGE_SPAWN_HEALTH)" in hurt
    assert "MEASURE_DAMAGE_GROUP_NAMES[g_damageGroup],\n        MEASURE_DAMAGE_GROUP_NAMES[traced]" in hurt


def test_the_image_and_the_measurement_puppet_ship_the_damage_tries() -> None:
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert '#include "mapgen_damage.inc"' in puppet
    assert 'DamageHurt(victim, attacker, event.GetInt("hitgroup"), event.GetInt("dmg_health"));' in puppet
    assert "images/builder/sourcemod/mapgen_damage.inc" in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert "!images/builder/sourcemod/mapgen_damage.inc" in (ROOT / ".dockerignore").read_text().splitlines()
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    assert '"drop_limit", "damage", ' in measure
    assert "        DamageAddTries();\n" in measure


def _target() -> str:
    return _source()[_source().index("bool DamageSetTarget(") : _source().index("void DamagePlaceTarget(")]


def _code() -> str:
    """The plugin source without its comments."""
    return re.sub(r"//[^\n]*", "", _source())


def test_the_armour_check_reads_the_gear_the_target_wears_not_the_kit_it_bought() -> None:
    # The only sent m_EquippedGear is the bought kit of m_PlayerInventory: give_gear and RemoveAllGear
    # change the worn slots that CINSPlayer::GetGearInSlot reads, so a check of the sent array fails every
    # armour try, and emptying it fails none of them.
    assert "m_EquippedGear" not in _code()
    wears = _source()[_source().index("bool DamageWearsGear(") : _source().index("bool DamageSetTarget(")]
    assert "for (int i = 0; i < DAMAGE_GEAR_SLOTS; i++)" in wears
    assert "if (SDKCall(g_gearInSlot, client, i) != DAMAGE_NO_GEAR)" in wears
    # CINSPlayer::RemoveGear writes -1 into the slot it empties; 0 may be a gear id. RemoveAllGear walks
    # slots 0 to 6.
    assert "#define DAMAGE_NO_GEAR -1\n" in _source()
    assert "#define DAMAGE_GEAR_SLOTS 7\n" in _source()
    assert "g_removeAllGear == null || g_gearInSlot == null" in _target()


def test_the_worn_gear_call_takes_a_slot_and_gives_the_gear_id() -> None:
    prepare = _source()[_source().index("void DamagePrepare(") : _source().index("bool DamageKind(")]
    call = prepare[prepare.index('"CINSPlayer::GetGearInSlot"') :]
    assert "StartPrepSDKCall(SDKCall_Player);" in prepare
    assert "PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);" in call
    assert "PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);" in call
    assert "g_gearInSlot = EndPrepSDKCall();" in call
    gamedata = (SOURCEMOD / "mapgen_director.games.txt").read_text()
    entry = gamedata[gamedata.index('"CINSPlayer::GetGearInSlot"\n') :]
    # The non-const member: the const one mangles with K.
    assert entry.index('"linux"\t\t"@_ZN10CINSPlayer13GetGearInSlotEi"') < entry.index("}")


def test_give_gear_runs_for_the_target_with_the_flag_a_client_command_needs() -> None:
    source = _source()
    give = source[source.index("void DamageGiveGear(") : source.index("bool DamageSetTarget(")]
    # The server runs a command that a client sends only with FCVAR_GAMEDLL_FOR_REMOTE_CLIENTS, the bit
    # 1 << 10 that the game's inventory_* commands carry and give_gear does not.
    assert "#define DAMAGE_CLIENT_CAN_RUN (1 << 10)\n" in _source()
    steps = [
        'int flags = GetCommandFlags("give_gear");',
        'SetCommandFlags("give_gear", flags | DAMAGE_CLIENT_CAN_RUN);',
        'FakeClientCommand(client, "give_gear %s", name);',
        'SetCommandFlags("give_gear", flags);',
    ]
    assert [give.index(step) for step in steps] == sorted(give.index(step) for step in steps)
    target = _target()
    assert "if (!DamageDress(g_damageVictim, g_tryArmour[t], reason, sizeof(reason)))" in target
    assert target.index("DamageGiveGear(victim, armour);") < target.index("DamageWearsGear(victim)")


def test_the_loss_is_the_damage_the_game_reports_for_the_hit() -> None:
    hurt = _source()[_source().index("void DamageHurt(") :]
    assert "void DamageHurt(int victim, int attacker, int hitgroup, int damage)" in hurt
    assert "int lost = damage;" in hurt
    assert "GetClientHealth" not in hurt
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert 'DamageHurt(victim, attacker, event.GetInt("hitgroup"), event.GetInt("dmg_health"));' in puppet


def test_a_teammate_s_hit_counts_in_full_for_the_step_and_the_factor_is_put_back() -> None:
    # The damage and launcher steps share the setup, which each target try calls first.
    target = _target()
    assert target.index("DamageFriendlyFireOn(client);") < target.index("DamagePlaceTarget();")
    on = _source()[_source().index("void DamageFriendlyFireOn(") : _source().index("void DamageReset(")]
    setup = on[: on.index("LogToGame(")]
    assert "g_damageFriendlyScale = scale == null ? 1.0 : scale.FloatValue;" in setup
    assert "scale.FloatValue = 1.0;" in setup
    restore = _source()[_source().index("void DamageRestore(") : _source().index("void DamageAct(")]
    assert "scale.FloatValue = g_damageFriendlyScale;" in restore


def test_a_bullet_can_hurt_the_teammate_behind_a_wall_for_the_step_and_the_game_s_value_is_put_back() -> None:
    # With this cvar at 0, the game's default, a bullet that went through a wall does nothing to a teammate.
    on = _source()[_source().index("void DamageFriendlyFireOn(") : _source().index("void DamageReset(")]
    setup = on[: on.index("LogToGame(")]
    assert 'ConVar walls = FindConVar("bullet_ff_through_walls");' in setup
    saved = setup.find("g_damageFriendlyWalls = walls == null ? 0 : walls.IntValue;")
    assert 0 <= saved < setup.find("walls.IntValue = 1;")
    restore = _source()[_source().index("void DamageRestore(") : _source().index("void DamageAct(")]
    assert 'ConVar walls = FindConVar("bullet_ff_through_walls");' in restore
    assert "walls.IntValue = g_damageFriendlyWalls;" in restore


def test_the_plugin_s_wall_lines_read_as_one_row_for_each_wall() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure damage_wall [^"]*)"', _source())
    assert len(formats) == 1
    line = formats[0]
    start = ("fixture_measure", 7, "weapon_ak74", "545x39", "none", "chest")
    lines = [
        line % (*start, "chest", 200, 0, 0.0, 0.0, 1, "hit", 1, 60),
        line % (*start, "chest", 200, 4, 4.03, 26.1, 1, "hit", 1, 42),
        line % (*start, "none", 200, 12, 12.09, 26.1, 1, "miss", 0, 0),
    ]
    rows = read_measurements(lines, {})["damage_walls"]
    assert isinstance(rows, list)
    assert [(r["wall"], r["thickness"], r["gap"], r["hits"], r["lost"]) for r in rows] == [
        (0, 0.0, None, 1, 60.0),
        (4, 4.03, 26.1, 1, 42.0),
        (12, 12.09, 26.1, 0, 0.0),
    ]


def test_the_plugin_s_side_line_reads_as_the_side_row() -> None:
    (line,) = re.findall(r'LogToGame\("(mapgen_puppet measure damage_side [^"]*)"', _source())
    start = ("fixture_measure", 7, "weapon_ak74", "545x39", "none", "leftleg")
    lines = [
        line % (*start, "leftleg", 200, 90.0, 1, "hit", 1, 20),
        line % (*start, "none", 200, 90.0, 2, "miss", 0, 0),
    ]
    (row,) = read_measurements(lines, {})["damage_sides"]  # ty: ignore[not-iterable]
    assert (row["turned"], row["hits"], row["misses"], row["lost"]) == (90.0, 1, 1, 10.0)


@pytest.mark.parametrize("theater", ["stock", "tug"])
def test_the_side_try_aims_at_a_leg_that_only_the_side_view_of_a_prone_body_covers(theater: str) -> None:
    ahead, left, up = (float(v) for v in _array("MEASURE_DAMAGE_SIDE_AIM"))
    group = re.search(r"#define MEASURE_DAMAGE_SIDE_GROUP (\d+)\n", _source())
    assert group is not None
    assert _array("MEASURE_DAMAGE_GROUP_NAMES")[int(group.group(1))] == "leftleg"
    maps = json.loads((ROOT / "src" / "mapgen" / "sim" / "hit_groups" / f"{theater}.json").read_text())
    prone = maps["stances"]["prone"]

    def cells(view: str, across: float) -> set[str]:
        """The groups of the view's cells about `across` and `up`; a point outside the grid is a miss."""
        found = set()
        for row in prone[view]["rows"]:
            at = round((across - row["from"]) / prone[view]["step"])
            if abs(row["z"] - up) <= 1.0:
                found.add(row["cells"][at] if 0 <= at < len(row["cells"]) else maps["miss"])
        return found

    assert {maps["groups"][c] for c in cells("side", ahead)} == {"leftleg"}
    # A shooter in front of the target or behind it would aim this far to one side of its body.
    assert cells("front", ahead) == cells("front", -ahead) == {maps["miss"]}
    assert left > 0


def test_the_side_try_lays_the_target_prone_with_its_left_side_to_the_shooter() -> None:
    source = _source()
    assert "return DamageShooterYaw() - (DamageSideTry(g_measureTry) ? 90.0 : 0.0);" in source
    assert "return DamageSideTry(g_measureTry) ? STANCE_PRONE : 0;" in source
    assert "    DamageTargetButtons(client, buttons);\n" in (SOURCEMOD / "mapgen_measure.inc").read_text()
    act = source[source.index("void DamageAct(") : source.index("void DamageHurt(")]
    # No shot leaves before the target has the stance of the try and its pose has followed.
    wait = act.index('"m_iCurrentStance") != DamageTargetStance()')
    assert wait < act.index("g_damageGroupAt = now + MEASURE_DAMAGE_POSE;") < act.index("buttons |= INS_ATTACK1;")
    # It follows the wall tries of its weapon, at the station with no wall, and logs no line of the open damage.
    add = source[source.index("void DamageAddWallTries(") : source.index("void DamageAddTries(")]
    assert add.index("MEASURE_DAMAGE_WALL, weapon") < add.index('MeasureStation("measure_damage_wall_0", origin)')
    hurt = source[source.index("void DamageHurt(") :]
    side = hurt.index("if (DamageSideTry(g_measureTry))")
    assert side < hurt.index("return;", side) < hurt.index("LogToGame(")


def test_a_wall_try_logs_no_open_damage_line_and_measures_the_wall_on_the_bullet_s_line() -> None:
    source = _source()
    hurt = source[source.index("void DamageHurt(") :]
    # The open rows are compared with the theater, which knows nothing of the wall.
    wall = hurt.index("if (DamageWallTry(g_measureTry))")
    assert wall < hurt.index("return;", wall) < hurt.index("LogToGame(")
    assert hurt.index("g_damageLost += damage;") < wall
    trace = source[source.index("void DamageMeasureWall(") : source.index("void DamageLogShot(")]
    # One trace from the eye finds the near face, one back from the aim point the far face.
    assert "TR_TraceRayFilterEx(eye, aim, MASK_SHOT, RayType_EndPoint, TraceWorldOnly)" in trace
    assert "TR_TraceRayFilterEx(aim, eye, MASK_SHOT, RayType_EndPoint, TraceWorldOnly)" in trace


def test_the_wall_tries_stand_at_the_fixture_s_wall_stations_with_the_target_behind_the_wall() -> None:
    source = _source()
    walls = [int(w) for w in _array("MEASURE_DAMAGE_WALLS")]
    assert walls == [0, 4, 12]
    found = re.search(r"#define MEASURE_DAMAGE_WALL_DISTANCE (\d+)\n", source)
    assert found is not None
    distance = int(found.group(1))
    fixture = VMF.parse(Keyvalues.parse((FIXTURES / "fixture_measure.vmf").read_text()))
    origins = {ent["targetname"]: ent.get_origin() for ent in fixture.entities if ent["targetname"]}
    for wall in walls:
        station = origins[f"measure_damage_wall_{wall}"]
        # What stands between the shooter's eye and a chest at the target, along the shooter's line.
        between = [
            (low.y - station.y, high.y - low.y)
            for low, high in (s.get_bbox() for s in fixture.brushes)
            if low.x < station.x < high.x and low.z <= 50 and high.z >= 72
            if station.y < high.y and low.y < station.y + distance + 16
        ]
        # A player is 32 units wide, so the wall's face stands 10 units in front of its body.
        assert between == ([(26, wall)] if wall else [])
