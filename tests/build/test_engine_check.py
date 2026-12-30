"""The round-server runs of an engine check, and the results of their logs."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest
from scipy import stats

from mapgen.build import aim as aim_reader
from mapgen.build import measure as measure_reader
from mapgen.build.engine_check import (
    AIM_RANGE_SEED,
    RUN_START_SECONDS,
    STEP_COST_SECONDS,
    TIMESCALE,
    EngineCheckError,
    EngineRun,
    bsp_cache_key,
    plan,
    planned_seconds,
    results,
    step_game_seconds,
    weapon_seconds,
)
from mapgen.build.puppet_level0 import AimErrors
from mapgen.build.workflow import ENGINE_TIMESCALE
from mapgen.sim.limits import AIM_ERROR_DEG, AIM_TAIL_DF, aim_spread_at

GOLDEN_FILE = Path(__file__).resolve().parents[1] / "fixtures" / "engine_golden.json"
WEAPONS = {
    "weapon_m249": "lmg",
    "weapon_m40a1": "sniper",
    "weapon_m4a1": "rifle",
    "weapon_m590": "shotgun",
    "weapon_ump45": "smg",
}
PREFIX = "L 12/03/2026 - 10:00:00: mapgen_puppet"


def _convars(run: EngineRun) -> dict[str, str]:
    return dict(run.convars)


def _runs(lanes: list[list[EngineRun]]) -> dict[str, EngineRun]:
    return {run.name: run for lane in lanes for run in lane}


def test_the_check_uses_five_round_servers_with_the_fixed_runs_balanced() -> None:
    lanes = plan(WEAPONS)
    assert len(lanes) == 5
    assert [[run.name for run in lane] for lane in lanes] == [
        ["measure-1"],
        ["measure-2"],
        ["pickup", "suppression"],
        ["grenade", "light"],
        ["aim", "ladder", "aim-range", "fire-control"],
    ]


def test_every_run_of_the_check_is_in_exactly_one_lane() -> None:
    names = [run.name for lane in plan(WEAPONS, light_rounds=30, cache=True, burst=True) for run in lane]
    assert sorted(names) == sorted(
        [
            *("measure-1", "measure-2", "aim", "aim-range", "fire-control", "pickup", "grenade", "ladder"),
            *("suppression", "light", "light-2", "light-3", "cache-attacker", "aim-burst", "view-kick"),
        ]
    )


def test_each_weapon_is_measured_in_exactly_one_measurement_run() -> None:
    runs = _runs(plan(WEAPONS))
    measured = [
        weapon
        for name in ("measure-1", "measure-2")
        for weapon in _convars(runs[name])["mapgen_puppet_measure_weapons"].split(",")
    ]
    assert sorted(measured) == sorted(WEAPONS)
    assert len(measured) == len(set(measured))


def test_the_body_steps_run_once_and_every_weapon_step_runs_for_every_measured_weapon() -> None:
    runs = _runs(plan(WEAPONS))
    weapon_steps = ["reload_tactical", "reload_empty", "reload_interrupt", "slide", "rack", "stance"]
    steps = [_convars(runs[name])["mapgen_puppet_measure_steps"].split(",") for name in ("measure-1", "measure-2")]
    assert sorted(step for run in steps for step in run if step not in weapon_steps) == [
        "breakable",
        "door",
        "door_shot",
        "jump",
        "mantle",
        "rack_kit",
    ]
    assert all(run[-6:] == weapon_steps for run in steps)


def test_no_lane_plans_more_than_the_mean_plus_its_largest_step() -> None:
    lanes = plan(WEAPONS)
    costs = [planned_seconds(lane, WEAPONS) for lane in lanes]
    mean = sum(costs) / len(costs)
    # The largest single step: one weapon's steps, for the slowest class.
    largest = max(weapon_seconds(weapon_class) for weapon_class in WEAPONS.values())
    assert max(costs) <= mean + largest
    # Three weapons and every body step in one measure run, as the first split did, is far above that. The
    # fixed runs that share a lane with a measure run are not part of that split, so only the measure runs count.
    measure_costs = [
        planned_seconds([run], WEAPONS) for lane in lanes for run in lane if run.name.startswith("measure")
    ]
    assert max(measure_costs) < RUN_START_SECONDS + 3 * weapon_seconds("rifle") + sum(
        STEP_COST_SECONDS[step] for step in ("jump", "mantle", "rack_kit")
    )


def test_a_new_weapon_goes_to_the_lane_with_the_least_planned_work() -> None:
    eight = {f"weapon_w{n}": "rifle" for n in range(8)}
    counts = [
        len(_convars(run)["mapgen_puppet_measure_weapons"].split(","))
        for run in _runs(plan(eight)).values()
        if run.name.startswith("measure")
    ]
    assert sorted(counts) == [4, 4]


def test_step_game_seconds_run_from_the_end_of_the_previous_step_to_the_step_line() -> None:
    def at(second: int, text: str) -> str:
        return f"L 12/03/2026 - 10:00:{second:02d}: mapgen_puppet {text}"

    lines = [
        at(0, "squad uid=2 team=2 result=ready"),
        at(5, "measure jump_apex map=fixture_measure uid=2 apex=49.5"),
        at(7, "measure jump_apex map=fixture_measure uid=2 apex=50.5"),
        "L 12/03/2026 - 10:00:09: unrelated line",
        at(7, _step("jump").split("mapgen_puppet ", 1)[1]),
        at(12, "measure reload map=fixture_measure uid=2 weapon=weapon_m4a1 kind=tactical"),
        at(19, _step("slide", "weapon_m4a1").split("mapgen_puppet ", 1)[1]),
    ]
    assert step_game_seconds(lines) == {"jump none": 28.0, "slide weapon_m4a1": 48.0}


def test_a_sniper_or_shotgun_costs_more_to_plan_than_a_rifle() -> None:
    assert weapon_seconds("sniper") > weapon_seconds("rifle")
    assert weapon_seconds("shotgun") > weapon_seconds("smg")


def test_one_weapon_needs_only_one_measurement_round_server() -> None:
    lanes = plan({"weapon_m4a1": "rifle"})
    assert [[run.name for run in lane] for lane in lanes] == [
        ["measure-1"],
        ["pickup", "suppression"],
        ["grenade", "light"],
        ["aim", "ladder", "aim-range", "fire-control"],
    ]


def test_every_run_plays_at_timescale_4() -> None:
    for run in _runs(plan(WEAPONS)).values():
        assert run.config_lines()[-1] == "host_timescale 4"
        assert sum(line.startswith("host_timescale") for line in run.config_lines()) == 1


def test_the_aim_run_holds_four_yaws_at_two_pitches_with_five_standing_rounds_per_weapon() -> None:
    convars = _convars(_runs(plan(WEAPONS))["aim"])
    assert convars["mapgen_puppet_measure_wall"] == "1"
    views = convars["mapgen_puppet_measure_wall_angles"].split(",")
    assert sorted(views) == sorted(f"{p} {y}" for p in (0, -20) for y in (0, 90, 180, 270))
    assert convars["mapgen_puppet_measure_wall_rounds"] == "5"
    assert convars["mapgen_puppet_measure_wall_stances"] == "stand"
    assert sorted(convars["mapgen_puppet_measure_weapons"].split(",")) == sorted(WEAPONS)


def test_the_fire_control_and_grenade_runs_start_two_puppets_and_the_others_one() -> None:
    runs = _runs(plan(WEAPONS))
    assert runs["fire-control"].puppets == 2
    assert _convars(runs["fire-control"])["mapgen_puppet_measure_fire_control"] == "1"
    # A grenade death try needs a teammate next to the body.
    assert runs["grenade"].puppets == 2
    # A pickup try needs a teammate to die with the item.
    assert runs["pickup"].puppets == 2
    # A suppression try fires past a second puppet.
    assert runs["suppression"].puppets == 2
    assert _convars(runs["suppression"])["mapgen_puppet_measure_suppression"] == "weapon_m4a1"
    skipped = ("fire-control", "grenade", "pickup", "suppression")
    assert {name: run.puppets for name, run in runs.items() if name not in skipped} == {
        "measure-1": 1,
        "measure-2": 1,
        "aim": 1,
        "aim-range": 1,
        "ladder": 1,
        "light": 1,
    }


def test_the_fire_control_run_ends_at_the_plugin_s_last_line_also_when_the_test_failed() -> None:
    run = _runs(plan(WEAPONS))["fire-control"]
    stamp = "L 12/03/2026 - 10:00:00: "
    result = f"{stamp}mapgen_puppet measure fire_control map=fixture_measure uid=2 teammate=3 commands=192"
    failed = f"{stamp}mapgen_puppet measure_failed uid=2 reason=fire_control_wait"
    # The step line and the result come before the end; only measure_done ends the run.
    assert not run.finished(result)
    assert not run.finished(failed)
    assert run.finished(f"{stamp}mapgen_puppet measure_done uid=2 tries=1")


def test_eight_weapons_are_planned_and_nine_are_refused() -> None:
    eight = {f"weapon_w{i}": "rifle" for i in range(8)}
    assert len(_convars(_runs(plan(eight))["aim"])["mapgen_puppet_measure_weapons"].split(",")) == 8
    with pytest.raises(EngineCheckError):
        plan({**eight, "weapon_w8": "rifle"})


@pytest.mark.parametrize(
    "weapons",
    [{}, {"weapon_m4a1": "pistol"}, {"m4a1": "rifle"}, {'weapon_m4a1" ; quit': "rifle"}],
)
def test_a_bad_weapon_table_is_refused(weapons: dict[str, str]) -> None:
    with pytest.raises(EngineCheckError):
        plan(weapons)


def test_the_plan_does_not_depend_on_the_table_order() -> None:
    assert plan(WEAPONS) == plan(dict(reversed(list(WEAPONS.items()))))


def test_the_golden_file_names_the_weapons_the_check_measures() -> None:
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    weapons = golden["weapons"]
    named = {entry["name"].split(".")[1] for entry in golden["values"] if entry["name"].startswith("fire.")}
    assert set(weapons) == named
    assert plan(weapons)


def test_the_grenade_run_measures_every_throwable_the_golden_file_names() -> None:
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    # grenade_contact.teammate names a victim, not a throwable.
    names = {entry["name"].split(".")[1] for entry in golden["values"] if entry["name"].startswith("grenade")}
    named = {name for name in names if name.startswith("weapon_")}
    convars = _convars(_runs(plan(WEAPONS))["grenade"])
    assert convars["mapgen_puppet_measure"] == "1"
    assert convars["mapgen_puppet_measure_steps"].split(",") == ["grenade", "grenade_cancel", "grenade_death"]
    assert set(convars["mapgen_puppet_measure_grenades"].split(",")) == named
    # The molotov and the incendiary grenade start a fire; the plugin reports fire only for these.
    assert convars["mapgen_puppet_measure_fire"].split(",") == ["weapon_anm14", "weapon_molotov"]
    # The grenade run plays no weapon step, so it does not need the weapon table.
    assert "mapgen_puppet_measure_weapons" not in convars


def test_the_cache_key_changes_with_the_vmf_and_with_the_compile_image() -> None:
    key = bsp_cache_key(b"versioninfo {}", "harbor/compile:1@sha256:aa")
    assert key == bsp_cache_key(b"versioninfo {}", "harbor/compile:1@sha256:aa")
    assert key != bsp_cache_key(b"versioninfo { }", "harbor/compile:1@sha256:aa")
    assert key != bsp_cache_key(b"versioninfo {}", "harbor/compile:1@sha256:ab")
    assert bsp_cache_key(b"ab", "c") != bsp_cache_key(b"a", "bc")


def _step(name: str, weapon: str = "none") -> str:
    return (
        f"{PREFIX} measure step map=fixture_measure uid=2 name={name} weapon={weapon} "
        "status=ok reason=none tries=3 failed=0"
    )


def _bullet(yaw: float) -> str:
    # A bullet that struck the aim wall along world +x from the eye, with the view's yaw logged beside it.
    return (
        f"{PREFIX} wall_hit uid=2 weapon=weapon_m4a1 pos=100.00,0.00,64.00 eye=0.00,0.00,64.00 "
        f"view=0.00,{yaw:.2f} t=1.25"
    )


def _straight(weapon: str, pitch: float, yaw: float) -> str:
    # A bullet that struck the aim wall 100 units along the view.
    p, y = math.radians(pitch), math.radians(yaw)
    x, yy, z = 100 * math.cos(p) * math.cos(y), 100 * math.cos(p) * math.sin(y), 64 - 100 * math.sin(p)
    return (
        f"{PREFIX} wall_hit uid=2 weapon={weapon} pos={x:.2f},{yy:.2f},{z:.2f} eye=0.00,0.00,64.00 "
        f"view={pitch:.2f},{yaw:.2f} t=1.25"
    )


def _aim_log(skip: tuple[str, float, float] | None = None) -> list[str]:
    # Five straight bullets at each of the eight views, for every weapon of the check.
    views = [(pitch, yaw) for pitch in (0.0, -20.0) for yaw in (0.0, 90.0, 180.0, 270.0)]
    groups = [(weapon, pitch, yaw) for weapon in sorted(WEAPONS) for pitch, yaw in views]
    return [_straight(*group) for group in groups if group != skip for _ in range(5)]


def _logs() -> dict[str, list[str]]:
    return {
        "measure-1": [f"{PREFIX} measure jump_apex map=fixture_measure uid=2 apex=49.75", _step("jump")],
        "measure-2": [_step("reload_tactical", "weapon_m590"), _bullet(90.0)],
        "aim": _aim_log(),
    }


def test_measure_json_holds_the_values_of_every_run() -> None:
    measure, _, _ = results(plan(WEAPONS), _logs(), WEAPONS)
    assert measure["jump_apex"] == {"value": 49.75, "tries": 1}
    steps = measure["steps"]
    assert isinstance(steps, list)
    assert [(s["name"], s["weapon"]) for s in steps] == [("jump", None), ("reload_tactical", "weapon_m590")]


def test_aim_json_reads_only_the_aim_run() -> None:
    # measure-2 fires along +x while it looks at yaw 90; that is not an aim result.
    _, aim, _ = results(plan(WEAPONS), _logs(), WEAPONS)
    assert aim is not None
    assert aim["pass"] is True


def test_a_planned_aim_view_without_a_bullet_on_the_wall_fails_the_aim_test() -> None:
    weapon = sorted(WEAPONS)[0]
    logs = {**_logs(), "aim": _aim_log(skip=(weapon, -20.0, 270.0))}
    _, aim, _ = results(plan(WEAPONS), logs, WEAPONS)
    assert aim is not None
    assert aim["missing"] == [{"weapon": weapon, "view_pitch": -20.0, "view_yaw": 270.0}]
    assert aim["pass"] is False


def test_without_the_aim_run_s_log_there_is_no_aim_document() -> None:
    logs = _logs()
    del logs["aim"]
    measure, aim, _ = results(plan(WEAPONS), logs, WEAPONS)
    assert aim is None
    assert measure["jump_apex"] is not None


def test_the_results_are_the_same_bytes_twice() -> None:
    first = results(plan(WEAPONS), _logs(), WEAPONS)
    second = results(plan(WEAPONS), _logs(), WEAPONS)
    assert measure_reader.to_json(first[0]) == measure_reader.to_json(second[0])
    assert first[1] is not None
    assert second[1] is not None
    assert aim_reader.to_json(first[1]) == aim_reader.to_json(second[1])


def test_the_summary_records_the_timescale_the_runs_play_at() -> None:
    assert ENGINE_TIMESCALE == TIMESCALE


def test_every_measurement_run_buys_its_kit_from_the_whole_weapon_table() -> None:
    # A lane holds only some weapons, but the kit tries need one for each firearm slot of the class.
    runs = _runs(plan(WEAPONS))
    for name in ("measure-1", "measure-2"):
        assert _convars(runs[name])["mapgen_puppet_measure_kit"].split(",") == sorted(WEAPONS)


def test_each_measurement_run_names_the_squad_slot_of_each_weapon_a_class_can_carry() -> None:
    slots = {"weapon_m249": (1, 2), "weapon_m4a1": (0, 0), "weapon_m40a1": (0, 1)}
    runs = _runs(plan(WEAPONS, slots))
    named: dict[str, str] = {}
    for name in ("measure-1", "measure-2"):
        convars = _convars(runs[name])
        weapons = convars["mapgen_puppet_measure_weapons"].split(",")
        value = convars["mapgen_puppet_measure_classes"]
        entries = dict(entry.split("=") for entry in value.split(",")) if value else {}
        # A run names only its own weapons, and leaves out a weapon that no class can carry.
        assert set(entries) <= set(weapons)
        named.update(entries)
    assert named == {"weapon_m249": "1:2", "weapon_m4a1": "0:0", "weapon_m40a1": "0:1"}


def test_without_the_theater_the_runs_keep_the_puppets_class() -> None:
    runs = _runs(plan(WEAPONS))
    assert all(_convars(runs[name])["mapgen_puppet_measure_classes"] == "" for name in ("measure-1", "measure-2"))


def test_the_aim_range_run_hands_the_plugin_offsets_drawn_by_the_brain_s_rule() -> None:
    run = _runs(plan(WEAPONS))["aim-range"]
    convars = _convars(run)
    assert convars["mapgen_puppet_measure_aim_range"] == "1"
    assert convars["mapgen_puppet_measure_weapons"] == "weapon_m4a1"
    ((path, text),) = run.files
    assert path == "addons/sourcemod/data/mapgen_aim_range.txt"
    rows = [line.split() for line in text.splitlines()]
    assert [int(row[0]) for row in rows] == [d for d in (250, 500, 1000, 2000, 3000) for _ in range(60)]
    errors = AimErrors(AIM_RANGE_SEED)
    for shot, row in enumerate(rows):
        distance = int(row[0])
        yaw, pitch = errors.error_for(0, ("aim_range", (distance, shot % 60)), float(distance))
        assert (row[1], row[2]) == (f"{yaw:.3f}", f"{pitch:.3f}")
    # The draws spread as the rule says: wide near, narrow far.
    near = statistics.median(abs(float(row[1])) for row in rows[:60])
    far = statistics.median(abs(float(row[1])) for row in rows[-60:])
    assert near > 1.5 * far
    # The tail is heavy, so the middle size of all rows is compared, each over the scale of its range.
    sizes = [abs(float(row[1])) / aim_spread_at(AIM_ERROR_DEG, float(row[0])) for row in rows]
    assert statistics.median(sizes) == pytest.approx(stats.t.ppf(0.75, AIM_TAIL_DF), rel=0.15)
    assert plan(WEAPONS) == plan(WEAPONS)


def test_a_check_without_the_cache_option_plans_no_cache_run() -> None:
    assert not [name for name in _runs(plan(WEAPONS)) if name.startswith("cache")]


def test_the_only_cache_run_damages_a_cache_with_a_security_puppet_s_explosives_and_fire() -> None:
    # Only the defending side has caches, only the attackers damage them, and bullets do no damage to one.
    runs = _runs(plan(WEAPONS, cache=True))
    assert sorted(name for name in runs if name.startswith("cache")) == ["cache-attacker"]
    attacker = runs["cache-attacker"]
    assert attacker.puppets == 1
    convars = _convars(attacker)
    assert convars["mapgen_puppet_measure_steps"] == "cache"
    assert convars["mapgen_puppet_measure_cache_blast"] == "weapon_m67=grenade_m67,weapon_rpg7=rocket_rpg7"
    assert convars["mapgen_puppet_measure_cache_fire"] == "weapon_molotov=grenade_molotov,weapon_anm14=grenade_anm14"
    assert "mapgen_puppet_measure_cache_bullet" not in convars


def test_a_check_without_the_burst_option_plans_no_burst_run() -> None:
    assert "aim-burst" not in _runs(plan(WEAPONS))


def test_the_burst_run_holds_fire_with_every_weapon_and_takes_the_shortest_lane() -> None:
    lanes = plan(WEAPONS, burst=True)
    run = _runs(lanes)["aim-burst"]
    convars = _convars(run)
    assert convars["mapgen_puppet_measure_burst"] == "1"
    assert convars["mapgen_puppet_measure_weapons"] == ",".join(sorted(WEAPONS))
    assert [line.split()[0] for line in run.files[0][1].splitlines()] == ["250", "500", "1000", "2000", "3000"]
    without = plan(WEAPONS)
    added = [n for n, lane in enumerate(lanes) if any(r.name == "aim-burst" for r in lane)]
    shortest = min(range(len(without)), key=lambda n: (planned_seconds(without[n], WEAPONS), n))
    assert added == [shortest]
    assert planned_seconds(lanes[shortest], WEAPONS) - planned_seconds(without[shortest], WEAPONS) > 100 * len(WEAPONS)


def test_the_two_measure_lanes_differ_by_at_most_their_largest_step() -> None:
    lanes = plan(WEAPONS)
    costs = {lane[0].name: planned_seconds(lane, WEAPONS) for lane in lanes if lane[0].name.startswith("measure")}
    runs = _runs(lanes)
    steps = {
        step
        for name in ("measure-1", "measure-2")
        for step in _convars(runs[name])["mapgen_puppet_measure_steps"].split(",")
        if step in STEP_COST_SECONDS
    }
    largest = max(STEP_COST_SECONDS[step] for step in steps)
    assert abs(costs["measure-1"] - costs["measure-2"]) <= largest


@pytest.mark.parametrize(
    ("step", "game_seconds"),
    [
        ("jump", 12),
        ("mantle", 356),
        ("door", 188),
        ("door_shot", 24),
        ("breakable", 20),
        ("rack", 272 / 5),
        ("rack_kit", 24),
    ],
)
def test_step_costs_follow_the_game_seconds_the_engine_check_logged(step: str, game_seconds: float) -> None:
    assert STEP_COST_SECONDS[step] == math.ceil(game_seconds / TIMESCALE)
