"""The grenade_bounce step of the measurement puppet: the tries are planned at each floor pad and the wall of
the fixture, the engine check runs them, and each tick of a thrown grenade is one parsable log line."""

import re
from itertools import pairwise
from pathlib import Path

from srctools import VMF, Keyvalues

from mapgen.build.engine_check import BOUNCE_THROWABLES, PICKUP_RUN, plan
from mapgen.build.measure import STEP_NAMES, read_measurements
from mapgen.build.measure_bounce import SURFACES as BOUNCE_LINE_SURFACES

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"


def _bounce_source() -> str:
    return (SOURCEMOD / "mapgen_bounce.inc").read_text()


def _function(source: str, name: str) -> str:
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _surfaces() -> list[str]:
    found = re.search(r"BOUNCE_SURFACES\[\]\[\] = \{([^}]*)\};", _bounce_source())
    assert found is not None
    return re.findall(r'"(\w+)"', found.group(1))


def test_the_bounce_line_has_every_tick_of_the_grenade_and_the_reader_of_measurements_leaves_it_alone() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet bounce [^"]*)"', _bounce_source())
    assert len(formats) == 1
    line = str(formats[0]) % ("fixture_measure", 7, "weapon_m67", "wood", 1, 12, 10.5, -20.25, 31.0, 0)
    fields = dict(pair.split("=") for pair in line.split()[2:])
    assert fields == {
        "map": "fixture_measure",
        "uid": "7",
        "item": "weapon_m67",
        "surface": "wood",
        "try": "1",
        "tick": "12",
        "x": "10.50",
        "y": "-20.25",
        "z": "31.00",
        "settled": "0",
    }
    step = (
        "mapgen_puppet measure step map=fixture_measure uid=7 name=grenade_bounce weapon=none status=ok"
        " reason=none tries=2 failed=0"
    )
    earlier = [
        str(formats[0]) % ("fixture_measure", 7, "weapon_m67", "wood", 1, tick, 10.5, -20.25, 31.0, 0)
        for tick in range(12)
    ]
    document = read_measurements([*earlier, line, step], {})
    steps = document["steps"]
    assert isinstance(steps, list)
    assert [row for row in steps if row["name"] == "grenade_bounce"] == [
        {"name": "grenade_bounce", "weapon": None, "status": "ok", "reason": None, "tries": 2, "failed": 0}
    ]


def test_the_bounce_step_is_wired_into_the_plugin_as_a_throw_try_of_the_drop_machinery() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    listed = re.findall(r'"(\w+)"', names.group(1))
    step = re.search(r"#define MEASURE_STEP_BOUNCE (\d+)", measure)
    assert step is not None
    assert listed[int(step.group(1))] == "grenade_bounce"
    assert "grenade_bounce" in STEP_NAMES
    assert "return MEASURE_STEP_BOUNCE;" in _function(measure, "MeasureStepOf")
    assert "DropAddTries();\n        BounceAddTries();" in measure
    pickup = (SOURCEMOD / "mapgen_pickup.inc").read_text()
    assert "BounceKind(kind)" in _function(pickup, "DropKind")
    assert "BounceKind(g_tryKind[t])" in _function(pickup, "DropThrowable")
    assert "BounceLog(map, uid, tick, origin, settled);" in _function(pickup, "DropLog")
    assert "return 0.0;" in _function(pickup, "DropYaw").split("DROP_SURFACES")[0]
    assert "!DropThrowable(t)" in _function(pickup, "DropAct")
    assert '#include "mapgen_bounce.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert "images/builder/sourcemod/mapgen_bounce.inc" in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert "!images/builder/sourcemod/mapgen_bounce.inc" in (ROOT / ".dockerignore").read_text().splitlines()


def test_the_fixture_has_a_station_on_its_own_pad_for_each_floor_surface_and_a_wall_ahead_of_the_last() -> None:
    surfaces = _surfaces()
    assert surfaces == ["concrete", "dirt", "wood", "metal", "wall"]
    vmf = VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))
    stations = {e["targetname"]: e.get_origin() for e in vmf.by_class["info_target"]}
    boxes = [(b.get_bbox(), {side.mat.lower() for side in b.sides}) for b in vmf.brushes]
    floors = []
    for surface in surfaces[:-1]:
        origin = stations[f"measure_bounce_{surface}"]
        under = [
            mats
            for (lo, hi), mats in boxes
            if lo.y < origin.y < hi.y and lo.x < origin.x < hi.x and hi.z == origin.z - 8
        ]
        assert len(under) == 1
        floors.append(under[0])
    assert len({tuple(sorted(mats)) for mats in floors}) == 4
    wall = stations["measure_bounce_wall"]
    ahead = [
        lo.x - wall.x for (lo, hi), _ in boxes if lo.y < wall.y < hi.y and lo.x > wall.x and hi.z >= 200 and lo.z <= 0
    ]
    assert min(ahead) == 260.0
    # The lanes are clear of one another: no station is within the half width of another lane.
    ys = sorted(origin.y for name, origin in stations.items() if name.startswith("measure_bounce_"))
    assert min(b - a for a, b in pairwise(ys)) >= 200


def test_the_pickup_run_of_the_engine_check_throws_each_bounce_throwable() -> None:
    runs = [run for lane in plan({"weapon_m4a1": "rifle"}) for run in lane]
    (pickup,) = [run for run in runs if run.name == PICKUP_RUN]
    convars = dict(pickup.convars)
    assert convars["mapgen_puppet_measure_steps"].split(",")[-1] == "grenade_bounce"
    assert convars["mapgen_puppet_measure_bounce"].split(",") == ["weapon_m67", "weapon_m18", "weapon_molotov"]
    assert list(BOUNCE_THROWABLES) == convars["mapgen_puppet_measure_bounce"].split(",")


def test_each_throwable_is_also_thrown_by_a_puppet_that_moves_across_the_throw() -> None:
    source = _bounce_source()
    defines = dict(re.findall(r'#define (BOUNCE_MOVE_\w+) "?(\w+)"?', source))
    # The variant names no surface of the list, so a moving try never reads as a still one.
    assert int(defines["BOUNCE_MOVE_VARIANT"]) == len(_surfaces())
    assert defines["BOUNCE_MOVE_NAME"] in BOUNCE_LINE_SURFACES
    assert defines["BOUNCE_MOVE_NAME"] not in _surfaces()
    adds = _function(source, "BounceAddTries")
    assert "BounceAddCase(station, BOUNCE_MOVE_SPEED, BOUNCE_MOVE_VARIANT, names[w]);" in adds
    assert "BounceAddCase(station, 0, s, names[w]);" in adds
    assert "== BOUNCE_MOVE_VARIANT ? 90.0 : 0.0" in _function(source, "BounceMoveTurn")
    hold = _function((SOURCEMOD / "mapgen_pickup.inc").read_text(), "DropHold")
    assert "DropYaw() + BounceMoveTurn(g_measureTry)" in hold
    vmf = VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))
    (station,) = [
        e.get_origin() for e in vmf.by_class["info_target"] if e["targetname"] == defines["BOUNCE_MOVE_STATION"]
    ]
    (pad,) = [
        (lo, hi)
        for lo, hi in (b.get_bbox() for b in vmf.brushes)
        if lo.x < station.x < hi.x and lo.y < station.y < hi.y and hi.z == station.z - 8
    ]
    # The engine's frag touches the floor on tick 27 of 64 a second, so the whole flight stays over the pad.
    sideways = int(defines["BOUNCE_MOVE_SPEED"]) * 27 / 64
    assert 40 < sideways < pad[1].y - station.y


def test_a_bounce_try_throws_with_one_fixed_spin_and_no_other_grenade_does() -> None:
    source = _bounce_source()
    # The game draws the second part from -1200 to 1200; the golden values come from a draw of 359.
    assert "#define BOUNCE_SPIN_FORWARD 600.0\n#define BOUNCE_SPIN_SIDE 359.0\n" in source
    spin = _function(source, "BounceSpin")
    assert "g_measureState != MEASURE_ACT || !BounceKind(g_tryKind[g_measureTry])" in spin
    # The detour goes in only when the run has throwables for this step, so a round never has it.
    assert source.count("detour.Enable(Hook_Pre, BounceSpin)") == 1
    assert "text[0] != '\\0' && !BounceHookSpin()" in _function(source, "BounceAddTries")
    # A try whose grenade kept the game's draw fails, so no such path becomes a value.
    pickup = (SOURCEMOD / "mapgen_pickup.inc").read_text()
    assert "!g_bounceSpun" in _function(pickup, "DropAct")
    name = "CBaseEntity::ApplyLocalAngularVelocityImpulse"
    assert (SOURCEMOD / "mapgen_director.games.txt").read_text().count(f'"{name}"') == 3
    assert f'DynamicDetour.FromConf(conf, "{name}")' in source
