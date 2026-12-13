"""The suppression tries of the measurement puppet: their lines read as the reader's rows, the tries cover
every planned golden value, the fixture has the points they use, and each try puts its target back."""

import json
import re
from pathlib import Path

from srctools import VMF, Keyvalues

from mapgen.build.engine_check import SUPPRESSION_WEAPON
from mapgen.build.measure import read_measurements

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"
GOLDEN = ROOT / "tests" / "fixtures" / "engine_golden.json"
# The game's near-miss radius: a bullet whose path stays farther from the eye adds nothing.
NEAR_MISS = 64.0


def _source() -> str:
    return (SOURCEMOD / "mapgen_measure_suppression.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _numbers(name: str) -> list[int]:
    found = re.search(rf"{name}\[\] = \{{([^}}]*)\}};", _source())
    assert found is not None, name
    return [int(value) for value in found.group(1).split(",")]


def _define(name: str) -> float:
    found = re.search(rf"#define {name} (-?[\d.]+)\n", _source())
    assert found is not None, name
    return float(found.group(1))


def _format(kind: str) -> str:
    formats = re.findall(rf'LogToGame\("(mapgen_puppet measure {kind} [^"]*)"', _source())
    assert len(formats) == 1, kind
    return str(formats[0])


def test_the_plugin_s_suppression_lines_read_as_the_reader_s_rows() -> None:
    rise, level, spread = _format("suppress"), _format("suppress_level"), _format("suppress_spread")
    sway = _format("suppress_sway")
    lines = [
        rise % ("fixture_measure", 7, "weapon_m4a1", "open", 16, 0.0, 47.8),
        rise % ("fixture_measure", 7, "weapon_m4a1", "wall", 16, 0.0, 0.0),
        level % ("fixture_measure", 7, 3, 0.0156, 47.8),
        level % ("fixture_measure", 7, 3, 1.0, 47.8),
        level % ("fixture_measure", 7, 3, 2.0, 0.0),
        spread % ("fixture_measure", 7, "weapon_m4a1", 50, 1.25),
        sway % ("fixture_measure", 7, "weapon_m4a1", 100, 9, 0.0, 3.0, 4.0),
        sway % ("fixture_measure", 7, "weapon_m4a1", 100, 9, 0.5, 0.0, 0.0),
        "mapgen_puppet measure step map=fixture_measure uid=7 name=suppression weapon=weapon_m4a1 status=ok"
        " reason=none tries=3 failed=0",
    ]
    document = read_measurements(lines, {})
    rows = document["suppression"]
    assert isinstance(rows, list)
    assert [(row["path"], row["distance"], row["rise"]) for row in rows] == [("open", 16.0, 47.8), ("wall", 16.0, 0.0)]
    assert document["suppression_decay"] == {"tries": 1, "hold": 1.0, "rate": 47.8}
    assert document["suppression_spread"] == [
        {"weapon": "weapon_m4a1", "level": 50.0, "shots": 1, "median": 1.25, "max": 1.25}
    ]
    assert document["suppression_sway"] == [
        {"weapon": "weapon_m4a1", "level": 100.0, "ticks": 2, "median": 2.5, "max": 5.0, "speed": 10.0}
    ]


def test_the_suppression_tries_cover_every_pending_suppression_value_of_the_golden_file() -> None:
    weapon = SUPPRESSION_WEAPON
    wall = _define("MEASURE_SUPPRESSION_WALL_MISS")
    names = {f"suppression.{weapon}.open.{float(d)}.rise" for d in _numbers("MEASURE_SUPPRESSION_DISTANCES")}
    names.add(f"suppression.{weapon}.wall.{wall}.rise")
    names |= {"suppression_decay.hold", "suppression_decay.rate"}
    names |= {
        f"suppression_spread.{weapon}.{float(level)}.{quantity}"
        for level in _numbers("MEASURE_SUPPRESSION_LEVELS")
        for quantity in ("median", "max")
    }
    names |= {
        f"suppression_sway.{weapon}.{float(level)}.{quantity}"
        for level in _numbers("MEASURE_SUPPRESSION_LEVELS")
        for quantity in ("median", "max", "speed")
    }
    golden = {entry["name"] for entry in json.loads(GOLDEN.read_text(encoding="utf-8"))["values"]}
    assert {name for name in golden if name.startswith("suppression")} == names
    # The decay tries are among the open tries.
    assert _define("MEASURE_SUPPRESSION_DECAY_DISTANCE") in _numbers("MEASURE_SUPPRESSION_DISTANCES")


def test_the_fixture_has_the_points_and_the_wall_that_the_suppression_tries_use() -> None:
    with FIXTURE.open(encoding="utf-8") as file:
        vmf = VMF.parse(Keyvalues.parse(file))
    targets = {ent["targetname"]: ent.get_origin() for ent in vmf.by_class["info_target"]}
    shooter, target = targets["measure_damage_300"], targets["measure_damage_target"]
    # An open try fires due north from the shooter's station moved east, so the path passes the target at
    # the miss distance.
    assert (shooter.x, shooter.z) == (target.x, target.z)
    assert shooter.y < target.y
    assert "measure_reload" in targets
    # A wall try fires due east from measure_fire_shooter through the fire-control wall. The target stands
    # past the wall's far face, so the path up to the wall stays outside the near-miss radius and the path
    # after it passes the eye at the planned miss.
    wall_shooter = targets["measure_fire_shooter"]
    walls = [solid.get_bbox() for solid in vmf.brushes if solid.get_bbox()[0].x < solid.get_bbox()[1].x == -240.0]
    face = _define("MEASURE_SUPPRESSION_WALL_FACE_X")
    near = [(lo, hi) for lo, hi in walls if lo.y < wall_shooter.y < hi.y and hi.x == face]
    assert near, "no wall across the line from measure_fire_shooter"
    lo, hi = near[0]
    assert wall_shooter.x < lo.x
    beyond, miss = _define("MEASURE_SUPPRESSION_WALL_BEYOND"), _define("MEASURE_SUPPRESSION_WALL_MISS")
    # The path runs at eye height (about 64 units above the station) through the wall.
    assert lo.z < wall_shooter.z + 64 < hi.z
    # The bullet enters the wall at its near face; the target's eye is farther than the radius from there.
    assert ((face + beyond - lo.x) ** 2 + miss**2) ** 0.5 > NEAR_MISS
    assert "measure_fire_shooter" in _source()


def test_each_suppression_try_makes_its_target_an_enemy_and_puts_it_back() -> None:
    source = _source()
    target = _function(source, "SuppressionSetTarget")
    assert target.index("g_suppressionTeam = GetEntProp") < target.index(
        'SetEntProp(g_suppressionTarget, Prop_Send, "m_iTeamNum", enemy)'
    )
    restore = _function(source, "SuppressionRestore")
    assert 'SetEntProp(g_suppressionTarget, Prop_Send, "m_iTeamNum", g_suppressionTeam)' in restore
    act = _function(source, "SuppressionAct")
    assert act.count("SuppressionRestore();") == 2
    assert act.index("SuppressionRestore();") < act.index("MeasureNext(client);", act.index("SuppressionRestore();"))
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    failed = _function(measure, "MeasureFail")
    assert failed.index("SuppressionRestore();") < failed.index("MeasureNext(client);")
    assert "SuppressionForgetRound();" in _function(measure, "MeasureReset")
    assert "SuppressionRestore();" in _function(source, "SuppressionForgetRound")


def test_the_level_is_read_only_after_its_field_falls_as_the_game_s_level_does() -> None:
    source = _source()
    act = _function(source, "SuppressionAct")
    assert act.index("SuppressionProbe(client, now)") < act.index("SuppressionSetTarget(client, t)")
    probe = _function(source, "SuppressionProbe")
    assert 'MeasureFail(client, "level_field");' in probe
    assert "level < MEASURE_SUPPRESSION_PROBE_LEVEL" in probe


def test_each_level_gets_a_sway_try_that_holds_the_level_and_fires_nothing() -> None:
    source = _source()
    tries = _function(source, "SuppressionAddTries")
    assert "MEASURE_SUPPRESSION_LEVELS[l], MEASURE_SUPPRESSION_SWAY, weapon" in tries
    act = _function(source, "SuppressionAct")
    assert act.index("SuppressionProbe(client, now)") < act.index("SuppressionSwayAct(client, now, map, uid);")
    sway = _function(source, "SuppressionSwayAct")
    assert sway.startswith("    int t = g_measureTry;\n    SuppressionSetLevel(client, float(g_tryHeight[t]));")
    assert "buttons" not in sway


def test_a_sway_angle_outside_its_bounds_or_with_a_roll_fails_the_try_instead_of_logging() -> None:
    sway = _function(_source(), "SuppressionSwayAct")
    assert "roll != 0.0" in sway
    assert sway.count("<= MEASURE_SUPPRESSION_SWAY_LIMIT") == 2
    assert sway.index('MeasureFail(client, "sway_field");') < sway.index("measure suppress_sway")
    assert 0.0 < _define("MEASURE_SUPPRESSION_SWAY_LIMIT") < 180.0


def test_the_image_builds_the_suppression_tries_into_the_plugin() -> None:
    assert '#include "mapgen_measure_suppression.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    dockerfile = (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert "images/builder/sourcemod/mapgen_measure_suppression.inc" in dockerfile
    ignore = (ROOT / ".dockerignore").read_text().splitlines()
    assert "!images/builder/sourcemod/mapgen_measure_suppression.inc" in ignore
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    assert '"cache", "suppression", "stance", "pickup_aim"};' in measure
    assert "SuppressionAddTries();" in measure
