"""The stock-fire tries of the measurement puppet: when a stock bot fires after it sees a player, and how far off.
The lines are built from the plugin's own format strings and read into measure.json."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from srctools import VMF, Keyvalues

from mapgen.build.bot_settings import BOT_SETTINGS, BOT_SETTINGS_FILE, settings_text
from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"
PREFIX = "L 12/22/2026 - 10:00:00: "
MAP = "fixture_measure"


def _source() -> str:
    return (SOURCEMOD / "mapgen_stock_fire.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _in_order(text: str, *parts: str) -> bool:
    """Whether `text` holds every part, each first found after the one before."""
    found = [text.find(part) for part in parts]
    return -1 not in found and found == sorted(found)


def _line(kind: str, *values: object) -> str:
    """The plugin's own ``kind`` line with these values, in the order its LogToGame call gives them."""
    formats = re.findall(rf'LogToGame\("(mapgen_puppet measure {kind} [^"]*)"', _source())
    assert len(formats) == 1, kind
    return PREFIX + str(formats[0]) % (MAP, 2, *values)


def _shot(
    number: int, shot: int, t: float, angle: float, source: str = "bullet", *, cell: tuple[str, int] = ("dark", 300)
) -> str:
    return _line("stock_fire_shot", *cell, number, shot, t, angle, source)


def _hit(number: int, hit: int, t: float, cell: tuple[str, int] = ("dark", 300)) -> str:
    return _line("stock_fire_hit", *cell, number, hit, t, 7.5)


def _end(
    number: int,
    sight: float,
    shots: int,
    hits: int,
    *,
    cell: tuple[str, int] = ("dark", 300),
    weapon: str = "weapon_akm",
) -> str:
    return _line("stock_fire", *cell, number, weapon, float(cell[1]), 10.0, sight, shots, hits)


def _setting(name: str, asked: str, value: str) -> str:
    return _line("stock_fire_setting", name, asked, value)


def _rows(lines: list[str]) -> list[dict[str, Any]]:
    rows = read_measurements(lines, {})["stock_fire"]
    assert isinstance(rows, list)
    return rows


# Two tries: the first fires three rounds, waits and fires two; the second fires one round.
TWO_TRIES = [
    _shot(1, 1, 0.9, 9.0),
    _shot(1, 2, 1.0, 5.0),
    _shot(1, 3, 1.1, 4.0),
    _hit(1, 1, 1.1),
    _shot(1, 4, 2.0, 1.0),
    _hit(1, 2, 2.1),
    _shot(1, 5, 2.1, 2.0),
    _end(1, 0.5, 5, 2),
    _shot(3, 1, 1.5, 3.0),
    _hit(3, 1, 1.5),
    _end(3, 1.5, 1, 1),
]


def test_the_first_shot_and_the_sight_are_medians_over_the_tries() -> None:
    (row,) = _rows(TWO_TRIES)
    assert (row["light"], row["range"], row["tries"], row["seen"], row["fired"]) == ("dark", 300, 2, 2, 2)
    assert row["first_shot"] == pytest.approx(1.2)
    assert row["sight"] == pytest.approx(1.0)
    assert row["weapons"] == ["weapon_akm"]


def test_each_second_since_sight_gives_its_median_angle_and_its_hits() -> None:
    (row,) = _rows(TWO_TRIES)
    seconds = row["seconds"]
    assert [one["second"] for one in seconds] == list(range(10))
    assert seconds[0] == {"second": 0, "shots": 1, "angle": 9.0, "hits": 0, "hits_per_try": 0.0}
    # The shots at 1.0, 1.1 and 1.5 s, from both tries.
    assert seconds[1] == {"second": 1, "shots": 3, "angle": 4.0, "hits": 2, "hits_per_try": 1.0}
    assert seconds[2] == {"second": 2, "shots": 2, "angle": 1.5, "hits": 1, "hits_per_try": 0.5}
    assert seconds[3] == {"second": 3, "shots": 0, "angle": None, "hits": 0, "hits_per_try": 0.0}


def test_the_hit_rate_is_over_the_watched_seconds_of_the_tries_that_saw_the_player() -> None:
    (row,) = _rows([*TWO_TRIES, _end(5, -1.0, 0, 0)])
    assert (row["tries"], row["seen"], row["fired"]) == (3, 2, 2)
    # 3 hits in two watches of 10 s; the try without a sight has no watch.
    assert (row["shots"], row["hits"], row["hits_per_second"]) == (6, 3, 0.15)
    assert row["sight"] == pytest.approx(1.0)


def test_shots_close_together_are_one_burst_and_the_pause_runs_to_the_next_one() -> None:
    (row,) = _rows(TWO_TRIES)
    # Bursts of 3, 2 and 1 rounds; the one pause runs from 1.1 to 2.0 s.
    assert (row["bursts"], row["burst_shots"], row["burst_pause"]) == (3, 2, 0.9)


@pytest.mark.parametrize(("gap", "bursts"), [(0.299, 1), (0.301, 2)])
def test_a_gap_of_three_tenths_of_a_second_ends_a_burst(gap: float, bursts: int) -> None:
    (row,) = _rows([_shot(1, 1, 1.0, 1.0), _shot(1, 2, 1.0 + gap, 1.0), _end(1, 0.5, 2, 0)])
    assert row["bursts"] == bursts


def test_a_burst_that_the_end_of_the_watch_cuts_does_not_count_for_the_burst_length() -> None:
    lines = [_shot(1, n, t, 1.0) for n, t in enumerate((1.0, 1.1, 1.2, 1.3, 9.9), start=1)]
    (row,) = _rows([*lines, _end(1, 0.5, 5, 0)])
    assert (row["bursts"], row["burst_shots"], row["burst_pause"]) == (2, 4, 8.6)


def test_a_bot_that_never_sees_or_never_fires_gives_nulls() -> None:
    far, near = ("bright", 2500), ("bright", 300)
    blind, still = _rows([_end(1, -1.0, 0, 0, cell=far), _end(2, 0.25, 0, 0, cell=near)])[::-1]
    assert (blind["range"], blind["seen"], blind["sight"], blind["hits_per_second"]) == (2500, 0, None, None)
    assert blind["seconds"][0]["hits_per_try"] is None
    assert (still["range"], still["seen"], still["fired"], still["hits_per_second"]) == (300, 1, 0, 0.0)
    assert (still["first_shot"], still["burst_shots"], still["burst_pause"]) == (None, None, None)


def test_a_shot_without_a_direction_counts_as_a_shot_and_not_for_the_angle() -> None:
    lines = [_shot(1, 1, 0.1, -1.0, "none"), _shot(1, 2, 0.2, 6.0, "muzzle"), _shot(1, 3, 0.3, 8.0)]
    (row,) = _rows([*lines, _end(1, 0.5, 3, 0)])
    assert row["seconds"][0]["shots"] == 3
    assert row["seconds"][0]["angle"] == pytest.approx(7.0)
    assert row["muzzle_angles"] == 1


def test_a_try_that_a_round_end_cut_short_is_left_out_and_lost_lines_are_counted() -> None:
    cut = [_shot(9, 1, 0.1, 90.0), _hit(9, 1, 0.1)]
    (row,) = _rows([*cut, *TWO_TRIES])
    assert (row["tries"], row["shots"], row["hits"], row["lost_lines"]) == (2, 6, 3, 0)
    (short,) = _rows([line for line in TWO_TRIES if "hit=2" not in line])
    assert short["lost_lines"] == 1


def test_every_light_and_range_has_its_own_row_in_a_fixed_order() -> None:
    cells = [("dark", 2500), ("bright", 1000), ("dark", 300), ("bright", 300)]
    lines = [_end(n, 0.5, 0, 0, cell=cell, weapon=f"weapon_{n}") for n, cell in enumerate(cells, start=1)]
    rows = _rows(lines)
    assert [(row["light"], row["range"], row["weapons"]) for row in rows] == [
        ("bright", 300, ["weapon_4"]),
        ("bright", 1000, ["weapon_2"]),
        ("dark", 300, ["weapon_3"]),
        ("dark", 2500, ["weapon_1"]),
    ]
    assert to_json(read_measurements(lines, {})) == to_json(read_measurements(lines[::-1], {}))


def test_a_run_without_the_step_has_no_stock_fire_section() -> None:
    assert not [name for name in read_measurements([], {}) if name.startswith("stock_fire")]


def test_the_document_records_the_value_the_game_holds_for_each_bot_setting() -> None:
    lines = [
        _setting("ins_bot_difficulty", "1", "1"),
        _setting("bot_recoil_multiplier", "0.3", "0.300000"),
        _setting("bot_attack_burst_maxtime", "3", "0.8"),
        _setting("bot_damage", "0.25", "missing"),
    ]
    document = read_measurements(lines, {})
    assert document["stock_fire_settings"] == [
        {"name": "bot_attack_burst_maxtime", "asked": 3.0, "value": 0.8, "kept": False},
        {"name": "bot_damage", "asked": 0.25, "value": None, "kept": False},
        {"name": "bot_recoil_multiplier", "asked": 0.3, "value": 0.3, "kept": True},
        {"name": "ins_bot_difficulty", "asked": 1.0, "value": 1.0, "kept": True},
    ]
    # A run whose tries all failed still says what its bot played with.
    assert "stock_fire" not in document
    # A round end starts the step again, and the plugin sets the same values again.
    assert to_json(read_measurements([*lines, *lines[::-1]], {})) == to_json(document)


def test_a_bot_setting_that_changes_in_the_run_stops_the_read() -> None:
    with pytest.raises(MeasureError, match="bot_damage has two values"):
        read_measurements([_setting("bot_damage", "0.25", "0.25"), _setting("bot_damage", "0.25", "1")], {})


def test_the_plugin_reads_each_setting_back_from_the_game_after_it_sets_it() -> None:
    apply = _function(_source(), "StockFireApplySettings")
    read = "setting.GetString(value, sizeof(value));"
    assert _in_order(apply, "setting.SetString(parts[1]);", read, "measure stock_fire_setting ")


@pytest.mark.parametrize(
    ("line", "old", "new", "message"),
    [
        (_shot(1, 1, 1.0, 5.0), "light=dark", "light=medium", "light must be"),
        (_shot(1, 1, 1.0, 5.0), "range=300", "range=0", "range must be"),
        (_shot(1, 1, 1.0, 5.0), "t=1.000", "t=60.001", "t must be"),
        (_shot(1, 1, 1.0, 5.0), "t=1.000", "t=nan", "t must be"),
        (_shot(1, 1, 1.0, 5.0), "angle=5.000", "angle=180.001", "angle must be"),
        (_shot(1, 1, 1.0, 5.0), "angle=5.000", "angle=wide", "angle is not a number"),
        (_shot(1, 1, 1.0, 5.0), "angle=5.000", "angle=-1", "only with the source none"),
        (_shot(1, 1, 1.0, 5.0), "source=bullet", "source=none", "only with the source none"),
        (_shot(1, 1, 1.0, 5.0), "source=bullet", "source=eye", "source must be"),
        (_shot(1, 1, 1.0, 5.0), " shot=1", "", "needs the fields"),
        (_hit(1, 1, 1.0), "damage=7.5", "damage=x", "damage is not a number"),
        (_setting("bot_damage", "0.25", "0.25"), "value=0.25", "value=none", "value is not a number"),
        (_setting("bot_damage", "0.25", "0.25"), "asked=0.25", "asked=-1", "asked must be"),
        (_end(1, 0.5, 0, 0), "watch=10.0", "watch=0", "watch must be above 0"),
        (_end(1, 0.5, 0, 0), "shots=0", "shots=-1", "shots must be"),
    ],
)
def test_a_line_with_a_bad_value_stops_the_read(line: str, old: str, new: str, message: str) -> None:
    assert old in line
    with pytest.raises(MeasureError, match=message):
        read_measurements([line.replace(old, new)], {})


def test_the_longest_time_and_the_widest_angle_a_line_may_give_are_read() -> None:
    line = _end(1, 0.5, 1, 0).replace("watch=10.0", "watch=60.0")
    (row,) = _rows([_shot(1, 1, 60.0, 180.0), line])
    assert (row["shots"], len(row["seconds"]), row["first_shot"]) == (1, 60, 60.0)


def test_a_try_that_ends_twice_stops_the_read() -> None:
    with pytest.raises(MeasureError, match="ends twice"):
        read_measurements([_end(1, 0.5, 0, 0), _end(1, 0.7, 0, 0)], {})


def test_the_step_is_planned_ten_times_at_each_range_in_the_dark_and_the_bright_room() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    step = re.search(r"#define MEASURE_STEP_STOCK_FIRE (\d+)", measure)
    assert names is not None
    assert step is not None
    assert re.findall(r'"(\w+)"', names[1])[int(step[1])] == "stock_fire"
    assert "stock_fire" in STEP_NAMES
    source = _source()
    assert re.search(r"^#define STOCK_FIRE_TRIES 10$", source, re.M)
    assert re.search(r"^#define STOCK_FIRE_WATCH 10\.0$", source, re.M)
    assert "int STOCK_FIRE_RANGES[] = {300, 1000, 2500};" in source
    assert 'char STOCK_FIRE_LIGHTS[][] = {"dark", "bright"};' in source
    line = f"{PREFIX}mapgen_puppet measure step map={MAP} uid=2 name=stock_fire weapon=none status=ok reason=none"
    rows = read_measurements([f"{line} tries=60 failed=0"], {})["steps"]
    assert isinstance(rows, list)
    assert [row["name"] for row in rows] == ["stock_fire"]


def test_the_longest_range_fits_between_the_walls_of_both_rooms() -> None:
    vmf = VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))
    at = {ent["targetname"]: [float(n) for n in ent["origin"].split()] for ent in vmf.by_class["info_target"]}
    for light in ("dark", "bright"):
        puppet, bot = at[f"measure_light_{light}"], at[f"measure_light_{light}_bot_far"]
        # The bot stands south of the puppet, on one line.
        assert puppet[0] == bot[0]
        past = (2500 - (puppet[1] - bot[1])) / 2
        ends = (bot[1] - past, puppet[1] + past)
        walls = [
            (box[0].y, box[1].y)
            for box in (solid.get_bbox() for solid in vmf.brushes)
            if box[0].x <= puppet[0] <= box[1].x and box[0].z <= 40 <= box[1].z
        ]
        # No wall stands closer than half a player's width (16 units) to either end or between them.
        assert not [wall for wall in walls if wall[1] > ends[0] - 16 and wall[0] < ends[1] + 16]


def test_the_puppet_gets_its_health_and_its_maximum_health_back_at_every_command() -> None:
    # The game takes a health above the maximum back: with the health alone, five hits killed the puppet.
    source = _source()
    assert "CombatHealth(client, STOCK_FIRE_HEALTH);" in _function(source, "StockFireKeepAlive")
    health = _function((SOURCEMOD / "mapgen_combat.inc").read_text(), "CombatHealth")
    assert _in_order(health, '"m_iMaxHealth", health', "SetEntityHealth(client, health);")
    assert _in_order(_function(source, "StockFireAct"), "StockFireKeepAlive(client);", "if (g_measureStep == 0)")


def test_the_step_goes_on_after_the_puppet_died_in_a_try() -> None:
    grenade = (SOURCEMOD / "mapgen_grenade.inc").read_text()
    assert _in_order(
        _function(grenade, "Timer_MeasureDied"),
        "ForceRespawnPuppet(client);",
        "g_stepAbort = !MeasureGoesOnAfterDeath(g_tryKind[g_measureTry]);",
        'MeasureFail(client, "died");',
    )
    goes_on = _function(grenade, "MeasureGoesOnAfterDeath")
    assert "return kind == MEASURE_STOCK_FIRE || kind == MEASURE_BOT_FIRE;" in goes_on


def test_the_bot_faces_the_player_until_it_sees_them_and_turns_as_it_likes_after() -> None:
    act = _function(_source(), "StockFireAct")
    waits = "else if (now - g_stockFireMoved < STOCK_FIRE_SIGHT_WAIT)"
    assert _in_order(act, "g_stockFireSight = now;", waits, "StockFireFace(g_stockFireBot, client);")
    assert act.count("StockFireFace(") == 1


def test_the_plugin_reads_the_settings_file_that_the_run_writes() -> None:
    found = re.search(r'#define STOCK_FIRE_SETTINGS_FILE "([^"]+)"', _source())
    most = re.search(r"#define STOCK_FIRE_MAX_SETTINGS (\d+)", _source())
    assert found is not None
    assert most is not None
    # The plugin's path is under addons/sourcemod.
    assert f"addons/sourcemod/{found[1]}" == BOT_SETTINGS_FILE
    lines = settings_text().splitlines()
    assert [tuple(line.split(" ")) for line in lines] == list(BOT_SETTINGS)
    assert len(lines) <= int(most[1])
    names = [name for name, _ in BOT_SETTINGS]
    assert len(set(names)) == len(names)
    assert all(re.fullmatch(r"[0-9.]+", value) and len(f"{name} {value}") < 64 for name, value in BOT_SETTINGS)


def test_the_run_plays_the_aim_penalty_and_bursts_of_the_owners_servers_at_normal_difficulty() -> None:
    settings = dict(BOT_SETTINGS)
    assert settings["ins_bot_difficulty"] == "1"
    assert {name: value for name, value in settings.items() if "aimpenalty" in name or "burst" in name} == {
        "bot_attack_aimpenalty_amt_close": "25",
        "bot_attack_aimpenalty_amt_far": "45",
        "bot_attack_aimpenalty_time_close": "0.85",
        "bot_attack_aimpenalty_time_far": "8",
        "bot_attack_aimpenalty_time_frac_dark": "1.6",
        "bot_attack_burst_maxtime": "3",
        "bot_attack_burst_mintime": "1",
    }


def test_the_plugin_ties_the_shots_the_hits_and_the_hold_to_the_try_s_bot() -> None:
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert 'StockFireWeaponFire(GetClientOfUserId(event.GetInt("userid")));' in _function(puppet, "Event_WeaponFire")
    bullet = _function((SOURCEMOD / "mapgen_bullet.inc").read_text(), "BulletDamage")
    # Before the return for an attacker that is not a puppet: a stock bot is none.
    assert _in_order(bullet, "StockFireHit(victim, attacker, damage);", "!IsPuppet(attacker)")
    drive = _function((SOURCEMOD / "mapgen_drive.inc").read_text(), "OnPlayerRunCmd")
    assert _in_order(drive, "StockFireHold(client, buttons, vel)", "!IsPuppet(client)")
    source = _source()
    for name in ("StockFireWeaponFire", "StockFireHit"):
        assert "!StockFireWatches(" in _function(source, name)
    # Each try has its own first sight: the bot is moved, forgets the player, and only then the wait starts.
    start = _function(source, "StockFireStart")
    moved, forgets = "TeleportEntity(bot, at, angles, still);", "SDKCall(g_forgetKnown, vision);"
    assert _in_order(start, moved, forgets, "g_stockFireMoved = now;")


def test_the_gamedata_has_every_call_of_the_step() -> None:
    gamedata = (SOURCEMOD / "mapgen_director.games.txt").read_text()
    calls = re.findall(r'SDKConf_Signature, "([^"]+)"', _function(_source(), "StockFirePrepare"))
    assert len(calls) == 4
    assert all(f'"{call}"' in gamedata for call in calls)
    assert "StockFirePrepare(conf);" in (SOURCEMOD / "mapgen_measure.inc").read_text()


def test_the_image_build_gets_the_stock_fire_include() -> None:
    path = "images/builder/sourcemod/mapgen_stock_fire.inc"
    assert '#include "mapgen_stock_fire.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert path in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert f"!{path}" in (ROOT / ".dockerignore").read_text().splitlines()
