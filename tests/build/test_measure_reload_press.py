"""The reload-press tries of the measurement puppet: fire or a throw pressed during a reload, and a throw or
a reload pressed while sprinting. The lines are built from the plugin's own format strings and read into
measure.json; a run without these lines gives the document it gave before."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
CLASSES = {"weapon_m4a1": "rifle"}
PREFIX = "L 12/14/2026 - 10:00:00: "
MAP = "fixture_measure"
NEW_SECTIONS = {
    "reload_fire",
    "reload_throw",
    "sprint_throw",
    "sprint_reload",
    "sprint_release_throw",
    "underbarrel_reload",
}
# The sections of a measurement document before the reload-press steps existed.
SECTIONS_BEFORE = {
    "schema_version",
    "map",
    "jump_apex",
    "mantle",
    "reload",
    "fire",
    "reload_round",
    "round_by_round",
    "fire_control",
    "magazines",
    "next_magazine",
    "slide",
    "slide_thresholds",
    "rack",
    "rack_extra",
    "rack_kit",
    "grenade",
    "grenade_fuse",
    "grenade_cancel",
    "grenade_death",
    "damage",
    "door",
    "door_shot",
    "breakable",
    "pickup",
    "pickup_load",
    "drop_life",
    "drop_limit",
    "ladder",
    "ladder_exit",
    "crouch_eye",
    "crouch_gap",
    "lean",
    "stance_ticks",
    "hitgroup",
    "light",
    "flash",
    "magazine_sequence",
    "cache",
    "pickup_aim",
    "pickup_aim_cone",
    "launcher",
    "launcher_spread",
    "kit_change_at",
    "cache_health",
    "suppression",
    "suppression_decay",
    "suppression_spread",
    "suppression_sway",
    "steps",
}


def _format(kind: str) -> str:
    source = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    formats = re.findall(rf'LogToGame\("(mapgen_puppet measure {kind} [^"]*)"', source)
    assert len(formats) == 1
    return str(formats[0])


def _line(kind: str, *values: object) -> str:
    return PREFIX + _format(kind) % (MAP, 7, *values)


def _fire(planned: float, shot: float, ended: int, reload: float, *, in_reload: int = 1) -> str:
    return _line("reload_fire", "weapon_m4a1", planned, planned + 0.016, in_reload, shot, ended, reload, 30)


def _throw(planned: float, active: float, thrown: float, ended: int, *, clip: int = 0, in_reload: int = 1) -> str:
    return _line("reload_throw", "weapon_m4a1", "weapon_m67", planned, planned, in_reload, active, thrown, ended, clip)


def _release(planned: float, thrown: float) -> str:
    return _line("sprint_release_throw", "weapon_m67", planned, planned + 0.016, thrown, int(thrown >= 0), 230.0)


def _underbarrel(*, loaded: float = 2.84, refire: float = 3.87, rifle_after: int = 30) -> str:
    return _line(
        "underbarrel_reload",
        "weapon_m4a1",
        "weapon_m203_he",
        "underbarrel_m203_he",
        0.8,
        0.81,
        loaded,
        refire,
        30,
        rifle_after,
    )


# The lines of a run without the reload-press steps: a reload, a fire line and a step.
OTHER_LINES = [
    PREFIX
    + f"mapgen_puppet measure reload map={MAP} uid=7 weapon=weapon_m4a1 kind=tactical seconds=2.500"
    + " clip_after=30 full=1 first=2.000 last=2.000 end=2.500 ended=1",
    PREFIX
    + f"mapgen_puppet measure fire map={MAP} uid=7 weapon=weapon_m4a1 magazine=30 cycle=0.0750 mode=auto shots=9",
    PREFIX
    + f"mapgen_puppet measure step map={MAP} uid=7 name=reload_tactical weapon=weapon_m4a1 status=ok reason=none"
    + " tries=3 failed=0",
]


def test_fire_during_a_reload_reads_the_shot_and_whether_the_reload_finished() -> None:
    lines = [_fire(0.5, 2.1, 1, 2.55), _fire(0.5, 2.3, 1, 2.75), _fire(1.5, -1.0, 0, -1.0, in_reload=0)]
    rows = read_measurements(lines, CLASSES)["reload_fire"]
    assert rows == [
        {
            "weapon": "weapon_m4a1",
            "planned": 0.5,
            "tries": 2,
            "delay": 0.516,
            "in_reload": 2,
            "shot": 2.2,
            "no_shot": 0,
            "ended": 2,
            "reload": 2.65,
            "clip_after": 30,
        },
        {
            "weapon": "weapon_m4a1",
            "planned": 1.5,
            "tries": 1,
            "delay": 1.516,
            "in_reload": 0,
            "shot": None,
            "no_shot": 1,
            "ended": 0,
            "reload": None,
            "clip_after": 30,
        },
    ]


OUTCOME_NAMES = ("cancelled", "not_in_reload", "refused", "waited")


@pytest.mark.parametrize(
    ("active", "thrown", "ended", "in_reload", "outcome"),
    [
        (-1.0, -1.0, 0, 1, "refused"),
        (2.0, 3.9, 1, 1, "waited"),
        (0.6, 2.5, 0, 1, "cancelled"),
        (0.6, 1.2, 0, 0, "not_in_reload"),
        (0.6, 1.2, 1, 0, "not_in_reload"),
        (-1.0, -1.0, 0, 0, "not_in_reload"),
    ],
)
def test_a_throw_during_a_reload_names_whether_it_was_refused_waited_or_cancelled(
    active: float, thrown: float, ended: int, in_reload: int, outcome: str
) -> None:
    rows = read_measurements([_throw(1.5, active, thrown, ended, in_reload=in_reload)], CLASSES)["reload_throw"]
    assert isinstance(rows, list)
    [row] = rows
    assert row["outcome"] == outcome
    assert row["grenade"] == "weapon_m67"
    assert row["planned"] == 1.5
    assert row["active"] == (None if active < 0 else active)
    assert row["thrown"] == (None if thrown < 0 else thrown)
    assert row["not_thrown"] == (1 if thrown < 0 else 0)
    assert {name: row[name] for name in OUTCOME_NAMES} == {name: int(name == outcome) for name in OUTCOME_NAMES}


def test_throw_tries_that_disagree_give_a_mixed_outcome_with_the_count_of_each() -> None:
    lines = [_throw(0.5, 0.6, 2.4, 0), _throw(0.5, 0.7, 2.6, 0), _throw(0.5, -1.0, -1.0, 0)]
    rows = read_measurements(lines, CLASSES)["reload_throw"]
    assert isinstance(rows, list)
    [row] = rows
    assert (row["outcome"], row["cancelled"], row["refused"], row["waited"]) == ("mixed", 2, 1, 0)
    assert row["active"] == pytest.approx(0.65)
    assert row["thrown"] == pytest.approx(2.5)


def test_a_measured_time_of_exactly_zero_counts_in_the_median() -> None:
    lines = [_fire(0.5, 0.0, 0, 2.5), _fire(0.5, 0.0, 0, 2.7), _fire(0.5, 0.4, 0, 2.6)]
    rows = read_measurements(lines, CLASSES)["reload_fire"]
    assert isinstance(rows, list)
    [row] = rows
    assert (row["shot"], row["no_shot"]) == (0.0, 0)


def test_a_throw_while_sprinting_reads_the_speeds_during_and_after_the_throw() -> None:
    lines = [
        _line("sprint_throw", "weapon_m67", 290.0, 1.9, 120.0, 140.0, 210.0),
        _line("sprint_throw", "weapon_m67", 292.0, 2.1, 100.0, 120.0, 230.0),
        _line("sprint_throw", "weapon_m67", 291.0, -1.0, 280.0, -1.0, -1.0),
    ]
    assert read_measurements(lines, CLASSES)["sprint_throw"] == [
        {
            "weapon": "weapon_m67",
            "tries": 3,
            "thrown": 2.0,
            "not_thrown": 1,
            "speed_press": 291.0,
            "speed_low": 120.0,
            "speed_throw": 130.0,
            "speed_after": 220.0,
        }
    ]


def test_a_reload_while_sprinting_reads_whether_it_started_and_the_speeds() -> None:
    lines = [
        _line("sprint_reload", "weapon_m4a1", 290.0, 0.1, 2.6, 110.0, 120.0),
        _line("sprint_reload", "weapon_m4a1", 290.0, -1.0, -1.0, 285.0, 289.0),
    ]
    assert read_measurements(lines, CLASSES)["sprint_reload"] == [
        {
            "weapon": "weapon_m4a1",
            "tries": 2,
            "started": 1,
            "start": 0.1,
            "reload": 2.6,
            "not_ended": 1,
            "speed_press": 290.0,
            "speed_low": 197.5,
            "speed_end": 204.5,
        }
    ]


def test_a_run_without_the_new_steps_gives_the_document_it_gave_before() -> None:
    document = read_measurements(OTHER_LINES, CLASSES)
    assert set(document) == SECTIONS_BEFORE
    assert document["schema_version"] == 36


def test_the_new_lines_add_only_their_own_sections() -> None:
    before = read_measurements(OTHER_LINES, CLASSES)
    pressed = [
        _fire(0.5, 2.1, 1, 2.55),
        _throw(0.5, 0.6, 2.4, 0),
        _line("sprint_throw", "weapon_m67", 290.0, 1.9, 120.0, 140.0, 210.0),
        _line("sprint_reload", "weapon_m4a1", 290.0, 0.1, 2.6, 110.0, 120.0),
        _release(0.1, 1.2),
        _underbarrel(),
    ]
    after = read_measurements(OTHER_LINES + pressed, CLASSES)
    assert set(after) - set(before) == NEW_SECTIONS
    assert {key: after[key] for key in before} == before


def test_the_reload_press_sections_are_byte_identical_across_reads() -> None:
    lines = [_throw(0.5, 0.6, 2.4, 0), _fire(1.5, 2.1, 1, 2.55), _fire(0.5, 2.1, 1, 2.55), _throw(1.5, -1.0, -1.0, 0)]
    first = to_json(read_measurements(lines, CLASSES))
    assert first == to_json(read_measurements(list(reversed(lines)), CLASSES))
    assert first == to_json(read_measurements(lines, CLASSES))


def test_each_new_step_reads_from_its_step_line_and_a_sprint_throw_names_an_unclassed_throwable() -> None:
    for name, weapon in [
        ("reload_fire", "weapon_m4a1"),
        ("reload_throw", "weapon_m4a1"),
        ("sprint_throw", "weapon_m67"),
        ("sprint_reload", "weapon_m4a1"),
        ("sprint_release_throw", "weapon_m67"),
        ("underbarrel_reload", "weapon_m4a1"),
    ]:
        step = (
            PREFIX + f"mapgen_puppet measure step map={MAP} uid=7 name={name} weapon={weapon} status=ok"
            " reason=none tries=2 failed=0"
        )
        steps = read_measurements([step], CLASSES)["steps"]
        assert isinstance(steps, list)
        assert (steps[0]["name"], steps[0]["weapon"]) == (name, weapon)


def test_the_plugin_names_the_steps_the_reader_knows() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    listed = re.findall(r'"(\w+)"', names.group(1))
    # The plugin numbers the six steps after MEASURE_STEP_RELOAD_FIRE in the order of its variants.
    first = listed.index("reload_fire")
    assert listed[first : first + 6] == [
        "reload_fire",
        "reload_throw",
        "sprint_throw",
        "sprint_reload",
        "sprint_release_throw",
        "underbarrel_reload",
    ]
    # The step after them takes the next number, so no two steps share one.
    assert re.search(rf"#define MEASURE_STEP_LAUNCHER_FIRE {first + 6}\b", measure)
    assert re.search(rf"#define MEASURE_STEP_RELOAD_FIRE {first}\b", measure)
    assert set(STEP_NAMES) >= NEW_SECTIONS


@pytest.mark.parametrize(
    "line",
    [
        # A throwable thrown that never came to hand.
        _throw(0.5, -1.0, 2.0, 0),
        # A flag that is not 0 or 1.
        _fire(0.5, 2.1, 2, 2.55),
        # A speed below 0 that is not the unset -1.
        _line("sprint_reload", "weapon_m4a1", -5.0, 0.1, 2.6, 110.0, 120.0),
        # A press that was taken without a throw.
        _release(0.1, -1.0).replace("taken=0", "taken=1"),
        # A magazine below the unset -1.
        _underbarrel(rifle_after=-2),
        # A field missing.
        PREFIX + f"mapgen_puppet measure sprint_throw map={MAP} uid=7 weapon=weapon_m67 speed_press=290.0",
    ],
)
def test_a_malformed_reload_press_line_stops_the_read(line: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def test_a_sprint_try_sets_the_forward_move_that_the_measure_command_zeroes() -> None:
    magazine = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    # The puppet moves from the command's forward move, not from the forward button.
    assert "vel[0] = MOVE_INPUT;" in _function(magazine, "ReloadPressSprint")
    act = _function(magazine, "ReloadPressAct")
    assert act.count("ReloadPressSprint(buttons, vel);") == 2
    # The release try leaves the sprint before the sprint is held again.
    assert act.index("ReleaseThrowAct(") < act.rindex("ReloadPressSprint(buttons, vel);")
    assert "ReloadPressAct(client, buttons, vel, now, map, uid);" in _function(measure, "MeasureRunCmd")


def test_a_throw_try_waits_for_live_grenades_of_the_try_before() -> None:
    magazine = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    grenade = (SOURCEMOD / "mapgen_grenade.inc").read_text()
    throws = _function(magazine, "ReloadPressThrows")
    assert "RELOAD_PRESS_THROW" in throws
    assert "RELOAD_PRESS_SPRINT_THROW" in throws
    wait = _function(grenade, "GrenadeWaitClear")
    assert "!GrenadeKind(g_tryKind[t]) && !ReloadPressThrows(t)" in wait
    assert "ReloadPressThrows(t) ? RELOAD_PRESS_CLEAR" in wait


def test_a_throw_after_the_sprint_presses_once_and_holds_no_sprint() -> None:
    magazine = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    act = _function(magazine, "ReleaseThrowAct")
    # One press for each try: a second one would hide a refused first press.
    assert act.count("buttons |= INS_ATTACK1;") == 1
    assert "g_measureStep = 5;" in act
    assert "INS_SPRINT" not in act
    assert "ReloadPressSprint" not in act
    assert "float RELEASE_THROW_DELAYS[] = {0.0, 0.1, 0.2, 0.3, 0.5};" in magazine
    assert "#define RELEASE_THROW_TRIES 10" in magazine
    for name in ("ReloadPressThrows", "ReloadPressThrowable"):
        assert "RELOAD_PRESS_RELEASE_THROW" in _function(magazine, name)


def test_an_underbarrel_try_runs_on_each_host_rifle_and_times_from_the_reload_to_the_next_shot() -> None:
    magazine = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    hosts = re.search(r"char UNDERBARREL_HOSTS\[\]\[\] = \{([^}]*)\};", magazine)
    upgrades = re.search(r"char UNDERBARREL_UPGRADES\[\]\[\] = \{([^}]*)\};", magazine)
    assert hosts is not None
    assert upgrades is not None
    pairs = dict(zip(re.findall(r'"(\w+)"', hosts.group(1)), re.findall(r'"(\w+)"', upgrades.group(1)), strict=True))
    assert pairs == {
        "weapon_m4a1": "underbarrel_m203_he",
        "weapon_m16a4": "underbarrel_m203_he",
        "weapon_akm": "underbarrel_gp25_he",
        "weapon_enfield": "underbarrel_rifle_grenade",
    }
    assert "UnderbarrelIndex(weapon) >= 0" in _function(magazine, "ReloadPressAddTries")
    act = _function(magazine, "UnderbarrelAct")
    # The next shot's time counts from the reload press, and a shot of the rifle never passes for it.
    assert "ReloadPressSince(g_measureFiredAt, from)" in act
    assert act.index('"launcher_put_away"') < act.index("buttons |= INS_RELOAD;\n            g_reloadPressAt = now;")


def test_a_release_throw_row_counts_the_presses_that_were_taken() -> None:
    lines = [_release(0.1, 1.2), _release(0.1, -1.0), _release(0.1, 1.4), _release(0.0, -1.0)]
    assert read_measurements(lines, CLASSES)["sprint_release_throw"] == [
        {
            "weapon": "weapon_m67",
            "tries": 1,
            "planned": 0.0,
            "delay": 0.016,
            "taken": 0,
            "thrown": None,
            "speed_press": 230.0,
        },
        {
            "weapon": "weapon_m67",
            "tries": 3,
            "planned": 0.1,
            "delay": 0.116,
            "taken": 2,
            "thrown": pytest.approx(1.3),
            "speed_press": 230.0,
        },
    ]


def test_an_underbarrel_row_keeps_the_launcher_times_apart_from_a_rifle_reload() -> None:
    lines = [
        _underbarrel(loaded=2.84, refire=3.87),
        _underbarrel(loaded=2.86, refire=-1.0),
        _underbarrel(loaded=2.85, refire=3.89, rifle_after=31),
    ]
    assert read_measurements(lines, CLASSES)["underbarrel_reload"] == [
        {
            "weapon": "weapon_m4a1",
            "tries": 3,
            "launcher": "weapon_m203_he",
            "upgrade": "underbarrel_m203_he",
            "press": 0.8,
            "start": 0.81,
            "loaded": 2.85,
            "refire": 3.88,
            "not_refired": 1,
            "rifle_reloaded": 1,
        }
    ]


def test_the_fire_and_throw_steps_skip_a_weapon_that_loads_round_by_round() -> None:
    magazine = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    act = _function(magazine, "ReloadPressAct")
    assert "bool magazineOnly = press == RELOAD_PRESS_FIRE || press == RELOAD_PRESS_THROW;" in act
    assert "magazineOnly && ReloadPressRoundByRound(g_tryWeapon[t])" in act
    assert "magazineOnly && g_reloadPressRises > 1" in act
    assert act.count('MeasureSkipStep(client, "round_by_round");') == 2
    # A reload try that sees a second clip rise tells the reload-press steps.
    assert re.search(r"if \(roundByRound\)\s*\{\s*ReloadPressNoteRoundByRound\(g_tryWeapon\[t\]\);", measure)
