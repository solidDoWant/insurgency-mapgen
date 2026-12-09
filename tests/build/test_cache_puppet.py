"""The cache tries of the measurement puppet: the line they log reads as the reader's rows, the tries cover
every planned golden value, the fixture has the points they use, and each try starts from a new cache."""

import json
import re
from pathlib import Path

from srctools import VMF, Keyvalues

from mapgen.build.engine_check import CACHE_BLAST, CACHE_BULLET, CACHE_FIRE
from mapgen.build.measure import read_measurements

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"
GOLDEN = ROOT / "tests" / "fixtures" / "engine_golden.json"


def _source() -> str:
    return (SOURCEMOD / "mapgen_measure_cache.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _numbers(name: str) -> list[int]:
    found = re.search(rf"{name}\[\] = \{{([^}}]*)\}};", _source())
    assert found is not None, name
    return [int(value) for value in found.group(1).split(",")]


def test_the_plugin_s_cache_line_reads_as_the_reader_s_rows() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure cache [^"]*)"', _source())
    assert len(formats) == 1
    cache = str(formats[0])
    lines = [
        cache % ("fixture_measure", 7, "defender", "weapon_rpg7", "blast", 300, 8.0, 50.0, 50.0),
        cache % ("fixture_measure", 7, "defender", "weapon_rpg7", "blast", 300, 8.0, 50.0, 30.0),
        cache % ("fixture_measure", 7, "attacker", "weapon_m4a1", "bullet", 200, 2.0, 50.0, 0.0),
        "mapgen_puppet measure step map=fixture_measure uid=7 name=cache weapon=weapon_rpg7 status=ok reason=none"
        " tries=2 failed=0",
    ]
    document = read_measurements(lines, {})
    assert document["cache_health"] == {"value": 50.0, "tries": 3}
    rows = document["cache"]
    assert isinstance(rows, list)
    assert [(row["team"], row["weapon"], row["tries"], row["lost"], row["destroyed"]) for row in rows] == [
        ("attacker", "weapon_m4a1", 1, 0.0, "no"),
        ("defender", "weapon_rpg7", 2, 40.0, "mixed"),
    ]


def test_the_cache_tries_cover_every_pending_cache_value_of_the_golden_file() -> None:
    planned = {
        "blast": [pair.split("=")[0] for pair in CACHE_BLAST],
        "fire": [pair.split("=")[0] for pair in CACHE_FIRE],
        "bullet": list(CACHE_BULLET),
    }
    distances = {
        "blast": _numbers("MEASURE_CACHE_BLAST_DISTANCES"),
        "fire": _numbers("MEASURE_CACHE_FIRE_DISTANCES"),
        "bullet": _numbers("MEASURE_CACHE_BULLET_DISTANCES"),
    }
    names = {
        f"cache.{team}.{cause}.{weapon}.{float(distance)}.{quantity}"
        for team in ("attacker", "defender")
        for cause, weapons in planned.items()
        for weapon in weapons
        for distance in distances[cause]
        for quantity in ("lost", "destroyed")
    }
    golden = {entry["name"] for entry in json.loads(GOLDEN.read_text(encoding="utf-8"))["values"]}
    assert {name for name in golden if name.startswith("cache.")} == names


def test_the_fixture_has_the_points_and_the_wall_that_the_cache_tries_use() -> None:
    with FIXTURE.open(encoding="utf-8") as file:
        vmf = VMF.parse(Keyvalues.parse(file))
    targets = {ent["targetname"]: ent.get_origin() for ent in vmf.by_class["info_target"]}
    bang = targets["measure_flash_bang"]
    for distance in _numbers("MEASURE_CACHE_BULLET_DISTANCES"):
        station = targets[f"measure_flash_{distance}"]
        assert (station.x, station.y - bang.y) == (bang.x, distance)
    shelter = targets["measure_flash_1200_blocked"]
    # The puppet of a blast or fire try stands south of the cache, behind the wall across the lane, and
    # every blast and fire goes off north of the cache.
    assert shelter.y < bang.y
    assert min(_numbers("MEASURE_CACHE_BLAST_DISTANCES") + _numbers("MEASURE_CACHE_FIRE_DISTANCES")) > 0
    assert "measure_flash_1200_blocked" in _function(_source(), "CacheAddAt")


def test_each_cache_try_starts_from_a_new_cache_and_puts_the_cache_health_back() -> None:
    source = _source()
    act = _function(source, "CacheAct")
    assert act.index("CacheRemove();") < act.index("CacheCreate(reason, sizeof(reason))")
    create = _function(source, "CacheCreate")
    assert create.index("g_cacheHealthSaved = g_cacheHealth;") < create.index(
        "g_cacheHealthCvar.FloatValue = float(MEASURE_CACHE_HOLD);"
    )
    assert create.index("MEASURE_CACHE_HOLD);") < create.index('CreateEntityByName("obj_weapon_cache")')
    assert "CacheRestoreHealth();" in _function(source, "CacheRemove")
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    failed = _function(measure, "MeasureFail")
    assert failed.index("CacheRemove();") < failed.index("MeasureNext(client);")


def test_the_cache_line_caps_the_loss_at_the_cache_s_own_health() -> None:
    act = _function(_source(), "CacheAct")
    assert "lost = lost < 0.0 ? 0.0 : (lost > g_cacheHealth ? g_cacheHealth : lost);" in act
    assert act.index("lost = lost < 0.0") < act.index('"mapgen_puppet measure cache ')


def test_the_image_builds_the_cache_tries_into_the_plugin() -> None:
    assert '#include "mapgen_measure_cache.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert (
        "images/builder/sourcemod/mapgen_measure_cache.inc" in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    )
    assert "!images/builder/sourcemod/mapgen_measure_cache.inc" in (ROOT / ".dockerignore").read_text().splitlines()
