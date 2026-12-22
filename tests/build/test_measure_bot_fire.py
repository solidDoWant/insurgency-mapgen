"""The bot-fire tries: the plugin's own lines read as rows, and the tries cover the planned cases in the open."""

import json
import re
from pathlib import Path

import pytest
from srctools import VMF, Keyvalues

from mapgen.build.bot_settings import BOT_SETTINGS_FILE
from mapgen.build.measure import MeasureError, read_measurements, to_json
from mapgen.build.measure_bot_fire import bursts
from mapgen.model.nav import load_nav

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURES = ROOT / "tests" / "fixtures"
MAP = "fixture_measure"
GUN = "weapon_akm"
STEP = f"mapgen_puppet measure step map={MAP} uid=7 name=bot_fire weapon={GUN} status=ok reason=none tries=2 failed=0"


def _source(name: str = "mapgen_bot_fire.inc") -> str:
    return (SOURCEMOD / name).read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _in_order(text: str, *parts: str) -> bool:
    """Whether `text` holds every part, each first found after the one before."""
    found = [text.find(part) for part in parts]
    return -1 not in found and found == sorted(found)


def _numbers(name: str) -> list[int]:
    found = re.search(rf"int {name}\[\] = \{{([^}}]*)\}};", _source())
    assert found is not None, name
    return [int(value) for value in found.group(1).split(",")]


def _define(name: str) -> str:
    found = re.search(rf"#define {name} (\S+)\n", _source())
    assert found is not None, name
    return found.group(1).strip('"')


def _format(kind: str, include: str = "mapgen_bot_fire.inc") -> str:
    formats = re.findall(rf'LogToGame\("(mapgen_puppet measure {kind} [^"]*)"', _source(include))
    assert len(formats) == 1, kind
    return str(formats[0])


def _try(
    level: int,
    shots: list[float],
    hits: int = 0,
    stances: tuple[int, int, int] = (3, 1, 0),
    *,
    distance: int = 500,
    moved: float = 0.5,
) -> list[str]:
    """The lines of one try, from the plugin's own formats."""
    lines = [_format("bot_shot") % (MAP, 7, n, at) for n, at in enumerate(shots, start=1)]
    case = (MAP, 7, GUN, 1, distance, level, 1, 60.0)
    seen = (2, 1, 501.0, moved, max(level - 0.5, 0.0), float(level))
    end = _format("bot_fire") % (*case, len(shots), hits, shots[0] if shots else -1.0, *stances, *seen)
    return [*lines, end]


def _rows(lines: list[str]) -> list[dict[str, object]]:
    rows = read_measurements([*lines, STEP], {})["bot_fire"]
    assert isinstance(rows, list)
    return rows


def test_the_plugin_s_lines_read_as_one_row_per_distance_and_level() -> None:
    lines = [
        # Two bursts, of 3 shots and of 1.
        *_try(0, [1.5, 1.6, 1.7, 3.0], hits=3),
        *_try(100, [], stances=(0, 1, 3)),
        # The same case again: one burst of 2 shots, and more of the time crouched.
        *_try(0, [2.5, 2.75], stances=(1, 3, 0), moved=4.0),
    ]
    calm, suppressed = _rows(lines)
    assert calm == {
        "weapon": GUN,
        "difficulty": 1,
        "distance": 500,
        "level": 0,
        "tries": 2,
        "watch": 120.0,
        "shots": 6,
        "per_second": 0.05,
        "hits": 3,
        "hit_share": 0.5,
        "first": {"values": [1.5, 2.5], "median": 2.0},
        "burst": {"count": 3, "shots": 2, "most": 3, "seconds": 0.2},
        "stance": {"stand": 0.5, "crouch": 0.5, "prone": 0.0},
        "reloads": 4,
        "others": 2,
        "eyes": 501.0,
        "moved": 4.0,
        "level_low": 0.0,
        "level_high": 0.0,
    }
    # A bot that never fired has no share of hits, no first shot and no burst.
    assert (suppressed["level"], suppressed["shots"], suppressed["per_second"]) == (100, 0, 0.0)
    assert suppressed["hit_share"] is None
    assert suppressed["first"] == {"values": [None], "median": None}
    assert suppressed["burst"] == {"count": 0, "shots": None, "most": None, "seconds": None}
    assert suppressed["stance"] == {"stand": 0.0, "crouch": 0.25, "prone": 0.75}
    assert (suppressed["level_low"], suppressed["level_high"]) == (99.5, 100.0)


def test_the_same_lines_give_the_same_bytes_and_the_rows_are_sorted() -> None:
    near, far = _try(50, [1.0], hits=1), _try(0, [2.0], distance=2000)
    documents = {to_json(read_measurements([*order, STEP], {})) for order in (near + far, far + near, near + far)}
    assert len(documents) == 1
    assert [(row["distance"], row["level"]) for row in json.loads(documents.pop())["bot_fire"]] == [
        (500, 50),
        (2000, 0),
    ]


def test_the_bot_settings_that_the_game_had_are_in_the_document() -> None:
    line = _format("bot_setting", "mapgen_stock_fire.inc")
    lines = [
        line % (MAP, 7, "bot_recoil_multiplier", "0.3", "0.8"),
        line % (MAP, 7, "bot_attack_aimpenalty_amt_far", "45", "45.0"),
        line % (MAP, 7, "bot_unknown", "2", "missing"),
    ]
    document = read_measurements([*lines, *_try(0, [1.0])], {})
    assert document.get("bot_fire_settings") == [
        {"name": "bot_attack_aimpenalty_amt_far", "asked": 45.0, "value": 45.0},
        {"name": "bot_recoil_multiplier", "asked": 0.3, "value": 0.8},
        {"name": "bot_unknown", "asked": 2.0, "value": None},
    ]
    with pytest.raises(MeasureError, match="value is not a number"):
        read_measurements([line % (MAP, 7, "bot_recoil_multiplier", "0.3", "fast")], {})


def test_the_settings_are_read_back_after_they_are_set_and_a_try_without_them_fails() -> None:
    # The stock-fire and the bot-fire tries share one function that sets and reads the settings.
    shared = _source("mapgen_stock_fire.inc")
    apply = _function(shared, "StockFireApplySettings")
    read = "setting.GetString(value, sizeof(value));"
    assert _in_order(apply, "setting.SetString(parts[1]);", read, "if (botFire)", "measure bot_setting ")
    # The bot-fire line is written after the read, and in place of the stock-fire line.
    own = apply.partition("if (botFire)")[2]
    assert _in_order(own, "measure bot_setting ", "continue;", "measure stock_fire_setting ")
    assert "g_stockFireSettings = count > 0 && missing == 0;" in apply
    # The plugin reads the file where the run writes it.
    assert f'#define STOCK_FIRE_SETTINGS_FILE "{BOT_SETTINGS_FILE.removeprefix("addons/sourcemod/")}"\n' in shared
    prepare = _function(_source(), "BotFirePrepare")
    assert "= StockFireApplySettings(true) && g_stockFireSettings ? BOT_SETTINGS_SET : BOT_SETTINGS_FAILED;" in prepare
    fails = 'BotFireFail(client, "bot_settings");'
    assert _in_order(prepare, "StockFireApplySettings(true)", fails, "BotFireSetDifficulty();")


def test_a_burst_ends_after_a_pause_longer_than_a_quarter_second() -> None:
    assert bursts([1.0, 1.25, 1.501]) == [[1.0, 1.25], [1.501]]
    assert bursts([]) == []


def test_the_shots_of_a_try_that_a_new_round_cut_off_count_for_no_case() -> None:
    cut = _try(0, [1.0, 1.1, 1.2])[:-1]
    (row,) = _rows([*cut, *_try(0, [4.0])])
    assert (row["shots"], row["tries"]) == (1, 1)
    (row,) = _rows([*cut, *_try(0, [])])
    assert (row["shots"], row["tries"]) == (0, 1)


def test_a_document_of_a_run_without_the_step_has_no_bot_fire_rows() -> None:
    assert not {"bot_fire", "bot_fire_settings"} & set(read_measurements([], {}))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("shots=2", "shots=3", "3 shots and 2 bot_shot lines"),
        ("hits=0", "hits=3", "3 hits of 2 shots"),
        ("first=1.000", "first=-1.000", "first must be -1 only without a shot"),
        ("difficulty=1", "difficulty=4", "difficulty must be a whole number from 0 to 3"),
        ("level=0", "level=101", "level must be a whole number from 0 to 100"),
        ("shot=2 ", "shot=3 ", "shot 3 at 1.1 seconds does not follow shot 1"),
        ("watch=60.0", "watch=0.0", "watch must be above 0"),
        ("first=1.000", "first=60.001", "first must be from 0 to 60.0"),
        ("hits=0 ", "", "a bot_fire line needs the fields"),
    ],
)
def test_a_line_that_cannot_be_true_is_refused(old: str, new: str, message: str) -> None:
    lines = "\n".join(_try(0, [1.0, 1.1]))
    assert old in lines
    with pytest.raises(MeasureError, match=message):
        read_measurements(lines.replace(old, new).split("\n"), {})


def test_every_distance_is_tried_at_every_level_for_a_minute_and_again_in_reverse_order() -> None:
    assert _numbers("BOT_FIRE_DISTANCES") == [500, 1000, 2000]
    assert _numbers("BOT_FIRE_LEVELS") == [0, 50, 100]
    assert float(_define("BOT_FIRE_WATCH")) == 60.0
    assert int(_define("BOT_FIRE_ROUNDS")) == 2
    adds = _function(_source(), "BotFireAddTries")
    assert "int cases = sizeof(BOT_FIRE_DISTANCES) * sizeof(BOT_FIRE_LEVELS);" in adds
    assert "int n = round % 2 == 0 ? i : cases - 1 - i;" in adds
    # One try with its rest fits in the time limit of a try.
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    limit = re.search(r"#define MEASURE_TRY_LIMIT_SECONDS ([\d.]+)", measure)
    assert limit is not None
    parts = [float(_define(f"BOT_FIRE_{name}")) for name in ("BOT_WAIT", "REST", "WATCH")]
    assert sum(parts) + 2.0 < float(limit.group(1))
    # A bot forgets an enemy after 30 seconds out of its knowledge.
    assert float(_define("BOT_FIRE_REST")) > 30.0


def test_the_bot_stands_on_the_nav_mesh_with_a_clear_line_to_the_puppet_and_rests_out_of_its_sight() -> None:
    vmf = VMF.parse(Keyvalues.parse((FIXTURES / "src" / f"{MAP}.vmf").read_text(encoding="utf-8")))
    stations = {ent["targetname"]: ent.get_origin() for ent in vmf.by_class["info_target"]}
    puppet, rest = stations[_define("BOT_FIRE_TARGET")], stations[_define("BOT_FIRE_REST_STATION")]
    begin = _function(_source(), "BotFireBegin")
    assert "point[1] -= float(g_tryHeight[t]);" in begin
    solids = [solid.get_bbox() for solid in (*vmf.brushes, *(s for ent in vmf.entities for s in ent.solids))]

    def blocked(x: float, y: float) -> bool:
        """Whether a solid's box meets the eye-height line, 16 units to each side, from the puppet to (x, y)."""
        steps = 400
        for n in range(steps + 1):
            px = puppet.x + (x - puppet.x) * n / steps
            py = puppet.y + (y - puppet.y) * n / steps
            if any(
                lo.x < px + 16 and hi.x > px - 16 and lo.y < py and hi.y > py and lo.z < 72 < hi.z for lo, hi in solids
            ):
                return True
        return False

    areas = load_nav(FIXTURES / MAP / f"{MAP}.nav").areas
    for distance in _numbers("BOT_FIRE_DISTANCES"):
        x, y = puppet.x, puppet.y - distance
        assert not blocked(x, y), distance
        assert any(
            a.north_west[0] <= x <= a.south_east[0] and a.north_west[1] <= y <= a.south_east[1] for a in areas
        ), distance
    assert blocked(rest.x, rest.y)


def test_the_level_is_held_at_every_tick_and_the_bot_keeps_its_own_trigger_and_stance() -> None:
    source = _source()
    sample = _function(source, "BotFireSample")
    # The level is read before it is written again, so the line shows how far it fell between two ticks.
    assert _in_order(sample, "SuppressionLevel(bot)", "BotFireHold(bot)")
    assert "SuppressionSetLevel(bot, g_botFireLevel);" in _function(source, "BotFireHold")
    command = _function(source, "BotFireRunCmd")
    assert "buttons &= ~(INS_FORWARD | INS_BACKWARD | INS_LEFT | INS_RIGHT | INS_JUMP | INS_SPRINT);" in command
    drive = _function((SOURCEMOD / "mapgen_drive.inc").read_text(), "OnPlayerRunCmd")
    assert _in_order(drive, "BotFireRunCmd(client, buttons, vel)", "!IsPuppet(client)")
    # The puppet's health is refilled at each command of the try.
    act = _function(source, "BotFireAct")
    assert _in_order(act, "CombatHealth(client, BOT_FIRE_HEALTH);", "if (g_measureStep == 0)")


def test_a_try_with_another_difficulty_than_the_run_asks_for_fails() -> None:
    begin = _function(_source(), "BotFireBegin")
    check = "GetEntData(bot, BOT_DIFFICULTY_OFFSET) != g_botFireDifficulty.IntValue"
    assert _in_order(begin, check, 'BotFireFail(client, "difficulty");', "g_botFireStart = now;")
    # The change of the cvar reaches a bot in the game only while this other one is set.
    change = _function(_source(), "BotFireSetDifficulty")
    assert _in_order(change, "change.IntValue = 1;", "difficulty.IntValue = ")


def test_the_game_s_other_bots_are_killed_before_and_during_the_watch() -> None:
    source = _source()
    remove = _function(source, "BotFireRemoveOthers")
    for check in (
        "client != bot",
        "IsFakeClient(client)",
        "!IsPuppet(client)",
        "GetClientTeam(client) == INSURGENT_TEAM",
    ):
        assert check in remove
    assert "ForcePlayerSuicide(client);" in remove
    assert "BotFireRemoveOthers(bot)" in _function(source, "BotFireHold")
    for held in ("BotFireBegin", "BotFireSample"):
        assert "BotFireHold(bot)" in _function(source, held)


def test_a_gun_that_stays_empty_is_filled_after_the_wait_and_not_during_a_reload() -> None:
    source = _source()
    assert re.search(r"^#define BOT_FIRE_DRY 4\.0$", source, re.M)
    fill = _function(source, "BotFireSample")
    # The clock starts again with each round in the magazine and with each reload.
    assert _in_order(fill, "InReload(gun)", "g_botFireDryAt = -1.0;", "g_botFireDryAt = now;", "BOT_FIRE_DRY)")
    assert _in_order(fill.partition("BOT_FIRE_DRY)")[2], "AmmoLoad(bot, gun);", "MeasureMaxClip(gun)")


def test_shots_and_hits_are_counted_from_the_bot_alone() -> None:
    source = _source()
    assert "client != g_botFireClient" in _function(source, "BotFireWeaponFire")
    assert "victim == g_measureClient && attacker == g_botFireClient" in _function(source, "BotFireHit")
    event = _function((SOURCEMOD / "mapgen_puppet.sp").read_text(), "Event_WeaponFire")
    assert 'BotFireWeaponFire(GetClientOfUserId(event.GetInt("userid")));' in event
    # The damage hook returns early for a shooter that is no puppet, so the count comes before that.
    damage = _function((SOURCEMOD / "mapgen_bullet.inc").read_text(), "BulletDamage")
    assert _in_order(damage, "BotFireHit(victim, attacker);", "!IsPuppet(attacker)")


def test_the_stance_ticks_are_written_under_the_names_of_the_game_s_stance_numbers() -> None:
    names = re.search(r"char STANCE_NAMES\[\]\[\] = \{([^}]*)\};", (SOURCEMOD / "mapgen_puppet.sp").read_text())
    assert names is not None
    assert re.findall(r'"(\w+)"', names.group(1)) == ["stand", "crouch", "prone"]
    assert "stand=%d crouch=%d prone=%d" in _source()
    act = _function(_source(), "BotFireAct")
    assert re.findall(r"g_botFireStances\[(\d)\]", act) == ["0", "1", "2"]


def test_the_image_builds_the_tries_into_the_plugin() -> None:
    assert '#include "mapgen_bot_fire.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert "images/builder/sourcemod/mapgen_bot_fire.inc" in (ROOT / "images/builder/Dockerfile").read_text()
    assert "!images/builder/sourcemod/mapgen_bot_fire.inc" in (ROOT / ".dockerignore").read_text().splitlines()
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    step = re.search(r"#define MEASURE_STEP_BOT_FIRE (\d+)", measure)
    assert names is not None
    assert step is not None
    assert re.findall(r'"(\w+)"', names.group(1))[int(step.group(1))] == "bot_fire"
    # The kinds of try are numbered from 0 without a number used twice, so no try acts as one of another kind.
    kinds = re.findall(r"^#define (MEASURE_\w+) (\d+)$", measure.partition("#define RELOAD_PRESS_FIRE ")[0], re.M)
    kinds = kinds[[name for name, _ in kinds].index("MEASURE_JUMP") :]
    assert "MEASURE_BOT_FIRE" in dict(kinds)
    assert [int(number) for _, number in kinds] == list(range(len(kinds)))
    for call in ("BotFireCreateConVars();", "BotFireAddTries();", "BotFireAct(client, now, map, uid);"):
        assert call in measure
