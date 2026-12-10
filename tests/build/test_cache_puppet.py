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


def _seating() -> str:
    return (SOURCEMOD / "mapgen_seating.inc").read_text()


def test_the_cache_health_is_the_float_that_the_cache_s_damage_takes_from() -> None:
    # obj_weapon_cache has no m_flHealth prop. Its health is an unnamed float that CBaseObject::SetHealth
    # writes 8 bytes before the datamap field m_OnDestroyed (0xc38); m_iInitialHealth is at 0xcf0
    # (server_srv.so, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483).
    source = _source()
    assert "m_flHealth" not in source
    assert re.search(r"#define CACHE_HEALTH_BEFORE_ON_DESTROYED 8\n", source)
    assert re.search(r"#define CACHE_ON_DESTROYED_OFFSET 0xc38\n", source)
    assert re.search(r"#define CACHE_INITIAL_HEALTH_OFFSET 0xcf0\n", source)
    field = _function(source, "CacheField")
    assert 'FindDataMapInfo(cache, "m_OnDestroyed")' in field
    assert "destroyed != CACHE_ON_DESTROYED_OFFSET" in field
    assert 'FindDataMapInfo(cache, "m_iInitialHealth") != CACHE_INITIAL_HEALTH_OFFSET' in field
    assert "GetEntDataFloat(cache, destroyed - CACHE_HEALTH_BEFORE_ON_DESTROYED)" in field
    create = _function(source, "CacheCreate")
    check = "CacheInitialHealth(cache) != MEASURE_CACHE_HOLD || CacheField(cache) != float(MEASURE_CACHE_HOLD)"
    assert check in create
    assert create.index(check) < create.index('"health_field"')


def test_a_measurement_run_with_only_insurgent_puppets_gets_a_security_puppet_and_measures_with_an_insurgent() -> None:
    # A co-op round stays in pregame while Security has no player, so the round of a run with only
    # Insurgent puppets would never start.
    wanted = _function(_seating(), "WantedOn")
    assert "if (security == 0 && g_insurgentCount.IntValue > 0 && Measuring())" in wanted
    assert wanted.index("security = 1;") < wanted.index("if (team == SECURITY_TEAM)")
    measurer = _function(_seating(), "MeasurePuppet")
    assert "bool insurgent = WantedOn(INSURGENT_TEAM) > 0;" in measurer
    assert "if (insurgent && g_puppetTeam[i] != INSURGENT_TEAM)" in measurer


def test_damage_that_reaches_the_cache_with_no_player_attacker_gets_the_measuring_puppet_as_attacker() -> None:
    # A created grenade or fire reaches the cache with no player attacker, so the cache would never judge
    # the puppet's team; a thrown one has its thrower as attacker.
    source = _source()
    probe = _function(source, "CacheProbeDamage")
    assert "if (!player && g_cacheCredit > 0" in probe
    assert probe.index("attacker = g_cacheCredit;") < probe.index("result = Plugin_Changed;")
    assert probe.rstrip().endswith("return result;")
    assert probe.index("attacker = g_cacheCredit;") < probe.index("g_cacheAttackerTeam = GetClientTeam(attacker);")
    act = _function(source, "CacheAct")
    assert act.index("g_cacheCredit = client;") < act.index("g_measureStep = 1;")
    assert "g_cacheCredit = 0;" in _function(source, "CacheRemove")
    assert "credited=%d traces=%d" in act


def test_a_launcher_round_is_fired_by_the_puppet_at_the_floor_north_of_the_cache() -> None:
    # A rocket that the plugin creates never arms and goes away as a dud.
    source = _source()
    rockets = [pair for pair in CACHE_BLAST if pair.split("=")[1].startswith("rocket_")]
    assert rockets
    fired = _function(source, "CacheFired")
    assert 'StrContains(g_cacheEntity[source], "rocket_") == 0' in fired
    assert "return g_tryKind[t] == MEASURE_CACHE && CacheFired(g_tryVariant[t]);" in source
    assert re.search(r'#define MEASURE_CACHE_ROCKET_STATION "measure_flash_1200"\n', source)
    add = _function(source, "CacheAddAt")
    assert add.index("CacheFired(source)") < add.index("MEASURE_CACHE_ROCKET_STATION")
    view = _function(source, "CacheView")
    assert "aim[1] += float(g_tryHeight[t]);" in view
    act = _function(source, "CacheAct")
    assert "if (!CacheFired(source) && !CacheSetOff(client, source, g_tryHeight[t]))" in act


def test_a_fired_try_presses_the_trigger_only_when_the_weapon_can_fire_until_its_clip_drops() -> None:
    act = _function(_source(), "CacheAct")
    fire = act[act.index("if (CacheFired(source) && g_measureStep == 1)") :]
    assert fire.index("clip < g_measureLastClip") < fire.index("g_measureStep = 2;")
    assert fire.index("MEASURE_CACHE_SHOT_WAIT") < fire.index('"not_fired"')
    assert "if (!triggerDown && WeaponReady(weapon) && !InReload(weapon))" in fire
    assert fire.index("WeaponReady(weapon)") < fire.index("buttons |= INS_ATTACK1;")


def test_the_running_cache_try_s_puppet_takes_no_damage() -> None:
    # A launcher round's blast reaches the puppet 600 units away; a dead Security puppet ends the round.
    source = _source()
    shelter = _function(source, "CacheShelter")
    assert shelter.index("if (victim != g_cacheCredit)") < shelter.index("return Plugin_Handled;")
    assert "damage = 0.0;" in shelter
    act = _function(source, "CacheAct")
    assert act.index("g_cacheCredit = client;") < act.index("SDKHook(client, SDKHook_OnTakeDamage, CacheShelter);")
    assert "g_cacheSheltered = 0;" in _function(source, "CacheForget")
    assert "CacheForget(client);" in _function((SOURCEMOD / "mapgen_puppet.sp").read_text(), "OnClientDisconnect")


def test_an_explosive_that_went_off_out_of_the_cache_s_reach_is_a_loss_and_not_a_failed_try() -> None:
    # An incendiary's entity stays while it burns, so "the entity is still there" does not mean that it
    # never went off; the game's grenade_detonate event of the try's explosive says it did.
    source = _source()
    detonated = _function(source, "CacheDetonated")
    assert "entity != EntRefToEntIndex(g_cacheExplosive)" in detonated
    assert "g_cacheDetonated = true;" in detonated
    assert "g_cacheDetonated = false;" in _function(source, "CacheSetOff")
    act = _function(source, "CacheAct")
    assert "detonated=%d" in act
    check = act[act.index('"no_detonation"') - 200 : act.index('"no_detonation"')]
    assert "!g_cacheDetonated" in check
    assert "EntRefToEntIndex(g_cacheExplosive) != INVALID_ENT_REFERENCE" not in check
    event = _function((SOURCEMOD / "mapgen_puppet.sp").read_text(), "Event_GrenadeDetonate")
    assert 'CacheDetonated(event.GetInt("entityid"));' in event
