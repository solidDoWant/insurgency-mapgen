"""The breakable tries of the measurement puppet: the line they log reads as the reader's rows, each try
breaks its own copy of the breakable and counts only the damage of its cause, and the copies of
fixture_measure have the stations the tries use."""

import re
from pathlib import Path

from srctools import VMF, Keyvalues, Vec

from mapgen.build.measure import BREAK_CAUSES, BREAKABLE_CLASSES, read_measurements

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"
# The height of a standing player's eye above its origin.
EYE_HEIGHT = 64.0


def _source() -> str:
    return (SOURCEMOD / "mapgen_breakable.inc").read_text()


def _measure() -> str:
    return (SOURCEMOD / "mapgen_measure.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _names(source: str, array: str) -> list[str]:
    found = re.search(rf"char {array}\[\]\[\] = \{{([^}}]*)\}};", source)
    assert found is not None, array
    return re.findall(r'"(\w+)"', found.group(1))


def test_the_plugin_s_breakable_lines_read_as_the_reader_s_breakable_rows() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure breakable [^"]*)"', _source())
    assert len(formats) == 1
    line = formats[0]
    blast = re.search(r'#define MEASURE_BREAK_BLAST_WEAPON "(\w+)"', _source())
    assert blast is not None
    crate = ("breakable_crate", "func_breakable")
    lines = [
        line % ("fixture_measure", 7, *crate, "bullet", "weapon_m4a1", 50, 80, 1),
        line % ("fixture_measure", 7, *crate, "explosive", blast.group(1), 50, 50, 1),
        line % ("fixture_measure", 7, *crate, "explosive", blast.group(1), 50, 1000, 0),
        "mapgen_puppet measure step map=fixture_measure uid=7 name=breakable weapon=weapon_m4a1 status=ok"
        " reason=none tries=1 failed=0",
        f"mapgen_puppet measure step map=fixture_measure uid=7 name=breakable weapon={blast.group(1)} status=ok"
        " reason=none tries=2 failed=0",
    ]
    document = read_measurements(lines, {"weapon_m4a1": "rifle"})
    rows = document["breakable"]
    assert isinstance(rows, list)
    assert [(r["cause"], r["tries"], r["broke"], r["health"], r["damage"]) for r in rows] == [
        ("bullet", 1, "yes", 50, 80.0),
        ("explosive", 2, "mixed", 50, 50.0),
    ]
    steps = document["steps"]
    assert isinstance(steps, list)
    assert sorted(s["weapon"] for s in steps) == ["blast", "weapon_m4a1"]


def test_the_breakable_step_causes_and_classes_are_the_reader_s() -> None:
    assert "breakable" in _names(_measure(), "MEASURE_STEP_NAMES")
    assert "return MEASURE_STEP_BREAKABLE;" in _function(_measure(), "MeasureStepOf")
    assert "BreakAddTries(firstWeapon);" in _measure()
    assert _names(_source(), "MEASURE_BREAK_CAUSES") == list(BREAK_CAUSES)
    assert set(_names(_source(), "MEASURE_BREAK_CLASSES")) == set(BREAKABLE_CLASSES)


def test_each_breakable_try_breaks_the_copy_at_its_own_station_without_spawning_one() -> None:
    source = _source()
    # The game's server exits when a point_template spawns a breakable again.
    assert "ForceSpawn" not in re.sub(r"//[^\n]*", "", source)
    assert '"Kill"' not in source
    add = _function(source, "BreakAddTries")
    # Try n of a name, counted over both causes, stands at station measure_<name>_<n>.
    assert '"measure_%s_%d", name, cause * MEASURE_BREAK_TRIES + i + 1' in add
    assert "if (!MeasureStation(station, origin))" in add
    nearest = _function(source, "BreakNearest")
    assert "GetVectorDistance(centre, g_tryStation[t])" in nearest
    assert "distance < bestDistance" in nearest
    prepare = _function(source, "BreakPrepare")
    assert "g_breakDamage = 0.0;" in prepare
    assert "g_break = INVALID_ENT_REFERENCE;" in prepare
    found = _function(source, "BreakFound")
    assert "int entity = BreakNearest();" in found
    assert 'GetEntProp(entity, Prop_Data, "m_iHealth")' in found
    measure = _measure()
    assert "BreakPrepare();" in measure
    assert "ready = ready && BreakFound();" in measure


def test_a_breakable_try_counts_only_its_own_cause_on_its_own_breakable_until_it_broke() -> None:
    count = _function(_source(), "BreakCount")
    assert "EntRefToEntIndex(g_break) != victim" in count
    assert "attacker != g_measureClient" in count
    assert "g_tryVariant[t] != cause" in count
    assert "(damagetype & wanted) == 0" in count
    act = _function(_source(), "BreakAct")
    assert act.index("if (BreakBroken())") < act.index("SDKHooks_TakeDamage(")
    blast = re.search(r"SDKHooks_TakeDamage\(([^;]*)\);", act)
    assert blast is not None
    # SDKHooks_TakeDamage bypasses the damage hooks unless its last argument is false.
    assert re.split(r",\s*", blast.group(1)) == [
        "EntRefToEntIndex(g_break)",
        "client",
        "client",
        "MEASURE_BREAK_BLAST_STEP",
        "DMG_BLAST",
        "-1",
        "NULL_VECTOR",
        "NULL_VECTOR",
        "false",
    ]
    broken = _function(_source(), "BreakBroken")
    # A func_breakable goes when it breaks; broken glass stays and sets m_bIsBroken.
    assert "if (entity == INVALID_ENT_REFERENCE)" in broken
    assert 'GetEntProp(entity, Prop_Send, "m_bIsBroken") != 0' in broken
    assert 'GetEntProp(entity, Prop_Data, "m_iHealth") <= 0' in broken


def test_breakable_damage_is_read_before_the_game_applies_it() -> None:
    source = _source()
    found = _function(source, "BreakFound")
    # Glass breaks its pane in TraceAttack and passes no bullet damage on to OnTakeDamage.
    assert "SDKHook(entity, SDKHook_TraceAttackPost, BreakBulletDamage);" in found
    # The hit that breaks a func_breakable never reaches OnTakeDamagePost.
    assert "SDKHook(entity, SDKHook_OnTakeDamage, BreakBlastDamage);" in found
    assert "OnTakeDamagePost" not in found
    bullet = _function(source, "BreakBulletDamage")
    assert "BreakCount(victim, attacker, damage, damagetype, MEASURE_BREAK_BULLET, MEASURE_BULLET_DAMAGE);" in bullet
    blast = _function(source, "BreakBlastDamage")
    assert "BreakCount(victim, attacker, damage, damagetype, MEASURE_BREAK_EXPLOSIVE, DMG_BLAST);" in blast


def _segment_hits(lo: Vec, hi: Vec, start: Vec, end: Vec) -> bool:
    """Whether the segment from `start` to `end` passes through the box from `lo` to `hi`."""
    low, high = 0.0, 1.0
    for axis in "xyz":
        a, d = start[axis], end[axis] - start[axis]
        if d == 0:
            if not lo[axis] < a < hi[axis]:
                return False
            continue
        t0, t1 = sorted(((lo[axis] - a) / d, (hi[axis] - a) / d))
        low, high = max(low, t0), min(high, t1)
    return low < high


def test_each_fixture_breakable_copy_has_a_station_with_a_clear_shot() -> None:
    vmf = VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))
    targets = {e["targetname"]: Vec.from_str(e["origin"]) for e in vmf.by_class["info_target"]}
    copies = [e for c in BREAKABLE_CLASSES for e in vmf.by_class[c] if e["targetname"].startswith("breakable_")]
    assert sorted({e["targetname"] for e in copies}) == ["breakable_crate", "breakable_window"]
    solids = [(s, None) for s in vmf.brushes] + [(s, e) for e in vmf.entities for s in e.solids]
    for name in ("breakable_crate", "breakable_window"):
        own = [e for e in copies if e["targetname"] == name]
        # One copy for each try: two bullet tries and two blast tries.
        stations = [targets[f"measure_{name}_{n}"] for n in range(1, 5)]
        assert len(own) == len(stations)
        for station in stations:
            entity = min(own, key=lambda e: ((e.get_bbox()[0] + e.get_bbox()[1]) / 2 - station).mag())
            lo, hi = entity.get_bbox()
            eye = Vec(station.x, station.y, station.z + EYE_HEIGHT)
            aim = (lo + hi) / 2
            # Nothing but the copy stands between the eye and its centre.
            for solid, owner in solids:
                if owner is entity:
                    continue
                s_lo, s_hi = solid.get_bbox()
                assert not _segment_hits(s_lo, s_hi, eye, aim), (name, owner and owner["targetname"])
