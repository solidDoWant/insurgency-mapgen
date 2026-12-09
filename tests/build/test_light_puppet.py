"""The light tries of the measurement puppet: the line they log reads as the reader's rows, they are planned in
every lit room of the fixture, the engine check runs them on the one run with a stock bot, and each try moves
the bot into the room and times its first shot."""

import re
from pathlib import Path

from srctools import VMF, Keyvalues

from mapgen.build.engine_check import LIGHT_RUN, plan
from mapgen.build.measure import read_measurements
from mapgen.build.measure_light import STATIONS

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"


def _light_source() -> str:
    return (SOURCEMOD / "mapgen_light.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _names(source: str, name: str) -> list[str]:
    found = re.search(rf"char {name}\[\]\[\] = \{{([^}}]*)\}};", source)
    assert found is not None, name
    return re.findall(r'"(\w+)"', found.group(1))


def test_the_plugin_s_light_line_reads_as_one_row_per_room_with_a_no_shot_marker() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure light [^"]*)"', _light_source())
    assert len(formats) == 1
    light = str(formats[0])
    lines = [
        light % ("fixture_measure", 7, "dark", "near", 768.2, 30.0, -1.0),
        light % ("fixture_measure", 7, "medium", "near", 767.9, 30.0, 2.5),
        light % ("fixture_measure", 7, "bright", "near", 768.0, 30.0, 0.75),
        light % ("fixture_measure", 7, "dark", "near", 768.0, 30.0, 6.0),
        light % ("fixture_measure", 7, "dark", "far", 2400.0, 30.0, 9.5),
        "mapgen_puppet measure_bot uid=7 bot=3 team=3 alive=1",
        "mapgen_puppet measure step map=fixture_measure uid=7 name=light weapon=none status=ok reason=none"
        " tries=5 failed=0",
    ]
    document = read_measurements(lines, {})
    assert document["light"] == [
        {
            "area": "bright",
            "station": "near",
            "tries": 1,
            "shot": "yes",
            "shot_share": 1.0,
            "first_shot": 0.75,
            "distance": 768.0,
            "watch": 30.0,
        },
        {
            "area": "dark",
            "station": "far",
            "tries": 1,
            "shot": "yes",
            "shot_share": 1.0,
            "first_shot": 9.5,
            "distance": 2400.0,
            "watch": 30.0,
        },
        {
            "area": "dark",
            "station": "near",
            "tries": 2,
            "shot": "mixed",
            "shot_share": 0.5,
            "first_shot": 6.0,
            "distance": 768.0,
            "watch": 30.0,
        },
        {
            "area": "medium",
            "station": "near",
            "tries": 1,
            "shot": "yes",
            "shot_share": 1.0,
            "first_shot": 2.5,
            "distance": 768.0,
            "watch": 30.0,
        },
    ]


def test_the_light_step_is_planned_in_every_lit_room_and_runs_alone_with_one_stock_bot() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    listed = _names(measure, "MEASURE_STEP_NAMES")
    step = re.search(r"#define MEASURE_STEP_LIGHT (\d+)", measure)
    assert step is not None
    assert listed[int(step.group(1))] == "light"
    assert "return MEASURE_STEP_LIGHT;" in _function(measure, "MeasureStepOf")
    assert "LightAddTries();" in _function(measure, "MeasureBegin")
    assert "LightAct(client, now, map, uid);" in measure
    source = _light_source()
    areas = _names(source, "MEASURE_LIGHT_AREAS")
    assert sorted(areas) == ["bright", "dark", "medium"]
    stations = _names(source, "MEASURE_LIGHT_STATIONS")
    suffixes = _names(source, "MEASURE_LIGHT_STATION_SUFFIXES")
    # The station names are the reader's, and each names the bot station it stands for.
    assert sorted(stations) == list(STATIONS)
    assert dict(zip(stations, suffixes, strict=True)) == {"near": "_bot", "far": "_bot_far"}
    adds = _function(source, "LightAddTries")
    assert '"measure_light_%s%s"' in adds
    assert '"measure_light_%s"' in adds
    # Every station of every room is in the fixture.
    vmf = VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))
    targets = {ent["targetname"] for ent in vmf.by_class["info_target"]}
    assert {f"measure_light_{area}{end}" for area in areas for end in ("", *suffixes)} <= targets
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert '#include "mapgen_light.inc"' in puppet
    assert "images/builder/sourcemod/mapgen_light.inc" in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert "!images/builder/sourcemod/mapgen_light.inc" in (ROOT / ".dockerignore").read_text().splitlines()
    runs = [run for lane in plan({"weapon_m4a1": "rifle"}) for run in lane]
    planned = [
        run.name for run in runs if "light" in dict(run.convars).get("mapgen_puppet_measure_steps", "").split(",")
    ]
    assert planned == [LIGHT_RUN]
    (light_run,) = [run for run in runs if run.name == LIGHT_RUN]
    assert dict(light_run.convars)["mapgen_puppet_measure_steps"] == "light"
    assert light_run.bots == 1
    assert light_run.start_commands()[-1] == "ins_bot_add_t2 1"
    # No other run has a bot to shoot its puppets.
    assert [run.name for run in runs if run.bots] == [LIGHT_RUN]


def test_a_light_try_moves_the_bot_into_the_room_facing_the_puppet_and_times_its_first_shot() -> None:
    source = _light_source()
    find = _function(source, "LightFindBot")
    for check in ("IsFakeClient(client)", "!IsPuppet(client)", "GetClientTeam(client) == INSURGENT_TEAM"):
        assert check in find
    act = _function(source, "LightAct")
    assert 'MeasureFail(client, "no_bot");' in act
    # The puppet survives the bot's shots and the clock starts when the bot stands in the room.
    assert act.index("SetEntityHealth(client, MEASURE_LIGHT_HEALTH);") < act.index("TeleportEntity(bot")
    assert act.index("TeleportEntity(bot, g_lightBot[area][at], angles, still);") < act.index("g_lightStart = now;")
    assert "seconds = g_lightShot < 0.0 ? -1.0 : g_lightShot - g_lightStart;" in act
    fire = _function(source, "LightWeaponFire")
    assert "client != g_lightBotClient" in fire
    assert "g_lightShot >= 0.0" in fire
    event = _function((SOURCEMOD / "mapgen_puppet.sp").read_text(), "Event_WeaponFire")
    assert 'LightWeaponFire(GetClientOfUserId(event.GetInt("userid")));' in event


def test_the_light_tries_run_every_room_from_each_station_for_up_to_thirty_rounds() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    rounds = re.search(
        r'CreateConVar\("mapgen_puppet_measure_light_rounds", "(\d+)", "[^"]*", _, true, 1\.0, true, '
        r"float\(MEASURE_LIGHT_MAX_ROUNDS\)\)",
        measure,
    )
    assert rounds is not None
    most = re.search(r"#define MEASURE_LIGHT_MAX_ROUNDS (\d+)", measure)
    assert most is not None
    # The full measurement asks for 30 rounds; the engine check's gate run keeps the default of 3, which
    # fits its step limit.
    assert int(most.group(1)) == 30
    assert int(rounds.group(1)) == 3
    adds = _function(_light_source(), "LightAddTries")
    assert "int rounds = g_measureLightRounds.IntValue;" in adds
    assert "for (int round = 0; round < rounds; round++)" in adds
    assert 'MeasureAdd(MEASURE_LIGHT, station, 0, a * sizeof(MEASURE_LIGHT_STATIONS) + s, "");' in adds
    act = _function(_light_source(), "LightAct")
    assert "int area = g_tryVariant[t] / sizeof(MEASURE_LIGHT_STATIONS);" in act
    assert "int at = g_tryVariant[t] % sizeof(MEASURE_LIGHT_STATIONS);" in act
    assert "TeleportEntity(bot, g_lightBot[area][at], angles, still);" in act
