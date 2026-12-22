"""The movement tries of the measurement puppet: how the speed follows the inputs. The lines are built from the
plugin's own format strings and read into measure.json."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from mapgen.build import measure_movement
from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
PREFIX = "L 12/22/2026 - 10:00:00: "
MAP = "fixture_measure"
TICK = 1 / 64


def _source() -> str:
    return (SOURCEMOD / "mapgen_movement.inc").read_text()


def _format(kind: str) -> str:
    """The format string of the plugin's own line of this kind."""
    formats = re.findall(rf'LogToGame\("(mapgen_puppet measure {kind} [^"]*)"', _source())
    assert len(formats) == 1, kind
    return PREFIX + str(formats[0])


class Try:
    """The lines of one try, a command at a time: each moves the player by its velocity for one tick."""

    def __init__(self, case: str, number: int = 0, weapon: str = "weapon_m4a1") -> None:
        self.case, self.number, self.weapon = case, number, weapon
        self.count, self.x, self.y = 0, 0.0, 0.0
        self.lines: list[str] = []

    def hold(
        self,
        phase: str,
        speeds: list[float],
        *,
        side: bool = False,
        stance: int = 0,
        sights: int = 0,
        reload: int = 0,
        clip: int = 30,
    ) -> Try:
        for speed in speeds:
            vx, vy = (speed, 0.0) if side else (0.0, speed)
            self.x += vx * TICK
            self.y += vy * TICK
            values = (self.weapon, self.case, self.number, phase, self.count * TICK, self.x, self.y, 8.0, vx, vy, 0.0)
            self.lines.append(_format("move") % (MAP, 2, *values, stance, sights, reload, clip))
            self.count += 1
        return self

    def end(self) -> list[str]:
        return [*self.lines, _format("move_end") % (MAP, 2, self.weapon, self.case, self.number)]


def _rows(lines: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    rows = read_measurements(lines, {})["movement"]
    assert isinstance(rows, list)
    return {(row["case"], row["phase"]): row for row in rows}


def test_a_stop_gives_the_seconds_and_the_distance_from_the_release_to_the_stand() -> None:
    # Four commands to a stand: 128, 64, 32 and 0 units a second, 1/64 s each.
    lines = Try("stop").hold("run", [170.0] * 32).hold("release", [128.0, 64.0, 32.0] + [0.0] * 20).end()
    release = _rows(lines)["stop", "release"]
    assert release["start_speed"]["values"] == [170.0]
    assert release["end_speed"]["values"] == [0.0]
    assert release["seconds"]["values"] == [0.0625]
    assert release["distance"]["values"] == [3.5]


def test_a_reversal_gives_the_time_through_zero_and_the_time_to_full_speed_the_other_way() -> None:
    lines = Try("reversal").hold("left", [-102.0] * 32, side=True)
    lines.hold("right", [-60.0, -20.0, 20.0, 60.0, 90.0, *[102.0] * 20], side=True)
    right = _rows(lines.end())["reversal", "right"]
    # The third command is the first that moves right, the sixth the first at full speed.
    assert right["turn_seconds"]["values"] == [pytest.approx(3 / 64, abs=1e-4)]
    assert right["seconds"]["values"] == [pytest.approx(6 / 64, abs=1e-4)]
    assert right["low_speed"]["values"] == [20.0]


def test_a_released_sprint_gives_the_time_until_the_run_speed() -> None:
    lines = Try("sprint_release").hold("sprint", [288.0] * 32).hold("run", [250.0, 200.0, 171.5, *[170.0] * 20]).end()
    run = _rows(lines)["sprint_release", "run"]
    assert (run["start_speed"]["median"], run["end_speed"]["median"]) == (288.0, 170.0)
    # 171.5 is not yet within 1 unit a second of 170: the fourth command is.
    assert run["seconds"]["median"] == 0.0625


def test_sights_and_reload_are_1_only_when_they_held_to_the_end_of_the_phase() -> None:
    up = Try("sights").hold("sights", [102.0] * 32, sights=1).end()
    cut = Try("reload").hold("reload", [127.5] * 32, reload=1).hold("reload", [127.5]).end()
    whole = Try("reload", 1).hold("reload", [127.5] * 32, reload=1).end()
    rows = _rows([*up, *cut, *whole])
    assert rows["sights", "sights"]["sights"]["values"] == [1]
    assert rows["sights", "sights"]["end_speed"]["values"] == [102.0]
    assert rows["reload", "reload"]["reload"]["values"] == [0, 1]
    assert rows["reload", "reload"]["sights"]["values"] == [0, 0]


def test_going_prone_gives_the_time_until_prone_and_the_path_moved_meanwhile() -> None:
    # On the way down the player is crouched for a command, which is not prone yet.
    down = Try("prone").hold("run", [160.0] * 32).hold("prone", [128.0]).hold("prone", [128.0], stance=1)
    lines = down.hold("prone", [54.0] * 20, stance=2).end()
    prone = _rows(lines)["prone", "prone"]
    assert prone["prone_seconds"]["values"] == [pytest.approx(3 / 64, abs=1e-4)]
    assert prone["end_speed"]["values"] == [54.0]
    # Two commands at 128 and the first at 54.
    assert prone["distance"]["values"] == [pytest.approx(4.84, abs=0.01)]


def test_fire_in_a_crawl_gives_the_time_of_the_first_round_and_the_speed_then() -> None:
    lines = Try("crawl_fire").hold("crawl", [54.0] * 32, stance=2).hold("fire", [30.0], stance=2)
    # A clip of -1 is a command without a weapon in the hands, not a shot.
    lines.hold("fire", [0.0], stance=2, clip=-1).hold("fire", [0.0], stance=2)
    fire = _rows(lines.hold("fire", [0.0] * 20, stance=2, clip=29).end())["crawl_fire", "fire"]
    assert fire["shot_seconds"]["values"] == [0.0625]
    assert fire["shot_speed"]["values"] == [0.0]
    assert fire["prone_seconds"]["values"] == [None]
    crawl = _rows(lines.end())["crawl_fire", "crawl"]
    assert crawl["shot_seconds"] == {"values": [None], "median": None}


def test_a_hit_gives_the_lowest_speed_after_it_and_the_time_to_full_speed() -> None:
    lines = Try("hit").hold("run", [170.0] * 32).hold("leg", [34.0, 80.0, 130.0, *[170.0] * 20])
    rows = _rows(lines.hold("stray", [170.0] * 20).hold("chest", [102.0, 140.0, *[170.0] * 20]).end())
    assert list(rows) == [("hit", "run"), ("hit", "leg"), ("hit", "chest"), ("hit", "stray")]
    assert [rows["hit", part]["low_speed"]["median"] for part in ("leg", "chest")] == [34.0, 102.0]
    assert [rows["hit", part]["seconds"]["median"] for part in ("leg", "chest")] == [0.0625, 0.0469]


# Still falling at the last command, and level for only the last 15 commands of the 16 that a steady speed needs.
@pytest.mark.parametrize("speeds", [[170.0 - 5 * n for n in range(20)], [120.0, 60.0, *[0.0] * 15]])
def test_a_speed_that_still_changes_near_the_end_has_no_time_to_a_steady_speed(speeds: list[float]) -> None:
    lines = Try("stop").hold("run", [170.0] * 32).hold("release", speeds).end()
    release = _rows(lines)["stop", "release"]
    assert (release["seconds"]["values"], release["distance"]["values"]) == ([None], [None])


def test_a_speed_that_is_level_for_the_last_16_commands_has_a_time() -> None:
    lines = Try("stop").hold("run", [170.0] * 32).hold("release", [120.0, 60.0, *[0.0] * 16]).end()
    assert _rows(lines)["stop", "release"]["seconds"]["values"] == [pytest.approx(3 / 64, abs=1e-4)]


def test_a_row_has_every_finished_try_and_its_median_and_leaves_out_a_try_without_an_end() -> None:
    tries = [Try("sights", n).hold("sights", [speed] * 32, sights=1) for n, speed in enumerate((101.0, 104.0, 102.0))]
    failed = Try("sprint_side").hold("sprint_side", [102.0] * 32, side=True).lines
    rows = _rows([*(line for one in tries for line in one.end()), *failed])
    assert rows["sights", "sights"]["end_speed"] == {"values": [101.0, 104.0, 102.0], "median": 102.0}
    assert rows["sights", "sights"]["tries"] == 3
    assert set(rows) == {("sights", "sights")}


def test_a_try_that_a_new_round_began_again_counts_only_its_second_run() -> None:
    cut = Try("sights").hold("sights", [50.0] * 40).lines
    whole = Try("sights").hold("sights", [102.0] * 32).end()
    row = _rows([*cut, *whole])["sights", "sights"]
    assert (row["tries"], row["start_speed"]["values"]) == (1, [102.0])


def test_the_movement_lines_add_only_their_own_section_and_the_same_lines_give_the_same_bytes() -> None:
    lines = Try("sights").hold("sights", [102.0] * 32).end()
    before, after = read_measurements([], {}), read_measurements(lines, {})
    assert set(after) - set(before) == {"movement"}
    assert to_json(after) == to_json(read_measurements(lines, {}))
    other = Try("stop", weapon="weapon_m1014").hold("run", [170.0] * 32).end()
    assert to_json(read_measurements([*lines, *other], {})) == to_json(read_measurements([*other, *lines], {}))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("case=stop", "case=jump", "case must be"),
        ("phase=run", "phase=left", "a phase of stop must be"),
        ("vx=0.00", "vx=nan", "vx must be"),
        ("vx=0.00", "vx=5000.1", "vx must be"),
        ("vx=0.00", "vx=fast", "vx is not a number"),
        ("stance=0", "stance=3", "stance must be"),
        ("sights=0", "sights=0.5", "sights must be a whole number"),
        ("clip=30", "clip=-2", "clip must be"),
        ("t=0.0000", "t=180.1", "t must be"),
        (" clip=30", "", "needs the fields"),
    ],
)
def test_a_line_with_a_bad_value_stops_the_read(old: str, new: str, message: str) -> None:
    (line,) = Try("stop").hold("run", [170.0]).lines
    assert old in line
    with pytest.raises(MeasureError, match=message):
        read_measurements([line.replace(old, new)], {})


def test_a_try_with_more_commands_than_the_limit_stops_the_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(measure_movement, "MAX_TICKS", 20)
    assert _rows(Try("sights").hold("sights", [102.0] * 20).end())
    with pytest.raises(MeasureError, match="more than 20 move lines"):
        read_measurements(Try("sights").hold("sights", [102.0] * 21).end(), {})


def test_an_end_without_its_commands_stops_the_read() -> None:
    with pytest.raises(MeasureError, match="without move lines"):
        read_measurements(Try("stop").end(), {})


def _strings(name: str) -> list[str]:
    table = re.search(rf"char {name}(?:\[\w*\])+ = \{{(.*?)\n?\}};", _source(), re.S)
    assert table is not None, name
    return re.findall(r'"(\w*)"', table[1])


def test_the_reader_knows_every_case_and_phase_the_plugin_plays() -> None:
    cases, phases = _strings("MOVE_CASES"), _strings("MOVE_PHASES")
    planned = {case: tuple(p for p in phases[2 * i : 2 * i + 2] if p) for i, case in enumerate(cases)}
    # The hit case names its later phases by what the bullets hit.
    planned["hit"] += ("leg", "chest", "stray")
    assert planned == measure_movement.PHASES
    named = re.findall(r"#define MOVE_(RELOAD|STOP|PRONE|CRAWL_FIRE|HIT|COUNT) (\d+)", _source())
    numbers = {name.lower(): int(value) for name, value in named}
    assert numbers.pop("count") == len(cases)
    assert {cases[value] for value in numbers.values()} == set(numbers)
    assert all(cases[value] == name for name, value in numbers.items())


def _function(name: str, source: str | None = None) -> str:
    """The body of a plugin function, of the movement include or of `source`, without its comments."""
    body = re.search(rf"^\w+ {name}\([^)]*\)\n\{{\n(.*?)^\}}", source or _source(), re.S | re.M)
    assert body is not None, name
    return re.sub(r"\s*//[^\n]*", "", body[1])


def test_a_hit_try_aims_at_the_next_group_before_the_command_that_fires() -> None:
    # The view of a command is set before the try acts in it: a bullet fired in the command that changes the
    # planned group still goes to the old group.
    act = _function("MoveHitAct")
    change = "g_damageGroup = MOVE_HIT_GROUPS[g_moveHitNext];\n        g_damageGroupAt = now;"
    assert act.count("g_damageGroup = ") == act.count(change) == 1
    held = re.search(r"if \(now - g_damageGroupAt < MOVE_HIT_AIM\)\s*\{\s*return;\s*\}", act)
    assert held is not None
    # The change comes before the wait after a hit, so the aim is on the next group during that wait.
    assert act.index(change) < act.index("MOVE_HIT_RECOVER") < held.start() < act.index("INS_ATTACK1")
    aim = re.search(r"#define MOVE_HIT_AIM ([\d.]+)", _source())
    assert aim is not None
    assert float(aim[1]) >= 2 * TICK


def test_the_runner_of_a_hit_try_goes_back_to_where_it_stood() -> None:
    start, cleanup = _function("MoveStartPrepare"), _function("MoveCleanup")
    home = start.index("GetClientAbsOrigin(g_damageVictim, g_moveRunnerHome);")
    assert start.index("g_damageVictim = GrenadeTeammate(client);") < home
    # The reset forgets the runner.
    back = cleanup.index("TeleportEntity(g_damageVictim, g_moveRunnerHome, NULL_VECTOR, still);")
    assert back < cleanup.index("DamageReset();")


def test_a_movement_try_forgets_the_target_of_an_earlier_damage_try_before_it_can_fail() -> None:
    # The cleanup of a failed try moves the damage target back to a place that only the preparation saves.
    command = _function("MeasureRunCmd", (SOURCEMOD / "mapgen_measure.inc").read_text())
    began = command.index("if (g_measureState == MEASURE_TELEPORT)")
    reset = re.search(r"if \(MoveKind\(g_tryKind\[t\]\)\)\s*\{\s*DamageReset\(\);\s*\}", command)
    assert reset is not None
    assert began < reset.start() < command.index("return", began)
    assert reset.start() < command.index("MeasureFail(", began)


def test_a_step_line_of_the_movement_step_is_read_for_a_weapon_outside_the_class_table() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    number = re.search(r"#define MEASURE_STEP_MOVEMENT (\d+)", measure)
    assert names is not None
    assert number is not None
    step = re.findall(r'"(\w+)"', names[1])[int(number[1])]
    assert step == "movement"
    assert step in STEP_NAMES
    line = f"{PREFIX}mapgen_puppet measure step map={MAP} uid=2 name={step} weapon=weapon_m1014 status=ok reason=none"
    rows = read_measurements([f"{line} tries=3 failed=0"], {})["steps"]
    assert isinstance(rows, list)
    assert [row["name"] for row in rows] == ["movement"]


def test_no_other_try_has_the_number_of_the_movement_try() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    kinds = re.findall(
        r"^#define (MEASURE_\w+) (\d+)$", measure.split("// The variants of a reload-press try")[0], re.M
    )
    (number,) = [number for name, number in kinds if name == "MEASURE_MOVEMENT"]
    assert [name for name, other in kinds if other == number] == ["MEASURE_MOVEMENT"]


def test_the_image_build_gets_the_movement_include() -> None:
    path = "images/builder/sourcemod/mapgen_movement.inc"
    assert '#include "mapgen_movement.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert path in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert f"!{path}" in (ROOT / ".dockerignore").read_text().splitlines()


def test_no_brush_stands_where_the_movement_tries_run() -> None:
    path = ROOT / "tests" / "fixtures" / "src" / "build_fixtures.py"
    spec = importlib.util.spec_from_file_location("fixture_generator_movement", path)
    assert spec is not None
    assert spec.loader is not None
    generator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = generator
    spec.loader.exec_module(generator)
    vmf, _ = generator.measure_room()
    (start,) = [ent for ent in vmf.entities if ent["targetname"] == "measure_damage_3000"]
    x, y, _ = (float(part) for part in start["origin"].split())
    ahead = re.search(r"#define MOVE_STATION_AHEAD ([\d.]+)", _source())
    distance = re.search(r"#define MOVE_HIT_DISTANCE ([\d.]+)", _source())
    assert ahead is not None
    assert distance is not None
    y += float(ahead[1])
    # Ahead: the runner's start. Behind: 2 s of a back step at 187.2, the sprint speed times the back share, at
    # most. West: 2 s of a side step. A player is 32 units wide.
    boxes = [((x - 16, y - 391), (x + 16, y + float(distance[1]) + 16)), ((x - 362, y - 16), (x + 16, y + 16))]
    solids = [*vmf.brushes, *(solid for ent in vmf.entities for solid in ent.solids if ent["classname"] != "trigger")]
    hits = [
        (low, high)
        for low, high in (solid.get_bbox() for solid in solids)
        for lo, hi in boxes
        if low.x < hi[0] and high.x > lo[0] and low.y < hi[1] and high.y > lo[1] and low.z < 80 and high.z > 0
    ]
    assert hits == []


def test_the_sights_up_speeds_of_the_old_runs_are_in_the_engine_fixture() -> None:
    golden = json.loads((ROOT / "tests" / "fixtures" / "engine_golden.json").read_text())
    speeds = {
        entry["name"]: entry["expected"] for entry in golden["values"] if entry["name"].startswith("sights_speed.")
    }
    assert speeds == {
        "sights_speed.side.crouch_run": 38.8,
        "sights_speed.side.crouch_walk": 16.5,
        "sights_speed.side.run": 61.2,
        "sights_speed.side.walk": 28.8,
    }
