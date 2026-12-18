"""The human-limits measurement on traces built in code, with values worked out by hand."""

from __future__ import annotations

import gzip
import itertools
import json
import math
import weakref
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mapgen.build.theater import load_path
from mapgen.cli import main
from mapgen.sim.human_limits import measure, theater_weapon_classes, weapon_class
from mapgen_trace.v2 import HumanTrace, parse_v2

ME = "a1b2c3d4e5f60718a1b2c3d4e5f60718"
FOE = "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
MATE = "c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0"
RATE = 16
ROUND_IDS = itertools.count(1)
KIT = {
    "class": "rifleman",
    "primary": "weapon_m4a1",
    "primary_attachments": [],
    "secondary": "",
    "explosives": {},
    "armor": "",
}


def sample(
    x: float, y: float, yaw: float, pitch: float = 0.0, *, fire: int = 0, weapon: str = "weapon_m4a1"
) -> list[Any]:
    return [x, y, 0.0, yaw, pitch, 0.0, 0.0, 0.0, 0, 0, 0, fire, weapon, 30, 100]


def player(pid: str, team: int, rows: list[list[Any]], bot: bool = False) -> dict[str, Any]:
    life = {"start": 0.0, "end": (len(rows) - 1) / RATE, "died": False, "kit": KIT, "samples": rows, "mags": []}
    return {"id": pid, "bot": bot, "team": team, "lives": [life]}


def trace(players: list[dict[str, Any]], events: list[dict[str, Any]], seconds: float = 4.0) -> HumanTrace:
    return parse_v2(
        {
            "schema": "human-trace",
            "version": 2,
            "round": f"{next(ROUND_IDS):032x}",
            "session": "5c0ffee5c0ffee5c5c0ffee5c0ffee5c",
            "map": "test_map",
            "mode": "checkpoint",
            "started_at": "2026-12-04T06:30:00Z",
            "rate_hz": RATE,
            "bot_rate_hz": RATE,
            "round_seconds": seconds,
            "stages": 1,
            "settings": {
                "tickrate": 64,
                "theater": {"name": "t", "sha256": "ab" * 32},
                "cvars": {},
            },
            "players": players,
            "events": events,
        }
    )


def test_turn_rate_counts_flicks_and_tracks_per_axis() -> None:
    # Yaw steps: 0 (still), 10 deg (160 deg/s, a track), 20 deg (320 deg/s, a flick), then across the
    # -180/180 seam by 5 deg (80 deg/s).
    yaws = [0.0, 0.0, 10.0, 30.0, 30.0]
    rows = [sample(0, 0, y) for y in yaws]
    rows += [sample(0, 0, 178.0), sample(0, 0, -177.0)]
    result = measure([trace([player(ME, 2, rows)], [])])
    turn = result["measured"]["all"]["turn_rate"]
    # Seven samples, six steps: still, 160, 320, still, 148 deg (a jump to 178: flick), 5 deg (80).
    assert turn["n"] == 6
    kinds = result["turn_kinds"]
    assert kinds["flick"] == pytest.approx(2 / 6, abs=1e-4)
    assert kinds["track"] == pytest.approx(2 / 6, abs=1e-4)
    assert kinds["still"] == pytest.approx(2 / 6, abs=1e-4)
    assert turn["p50"] == pytest.approx(120.0, abs=1e-3)


def test_bots_are_not_measured() -> None:
    rows = [sample(0, 0, 0.0), sample(0, 0, 90.0)]
    result = measure([trace([player(ME, 2, rows, bot=True)], [])])
    assert result["measured"] == {}


def hit_trace(victim_team: int, pitch: float = 0.0) -> HumanTrace:
    rows = [sample(0, 0, 0.0, pitch) for _ in range(49)]
    foe = [sample(300, 30, 0.0) for _ in range(49)]
    events = [
        {
            "t": 2.0,
            "type": "shot",
            "player": ME,
            "weapon": "weapon_m4a1",
            "origin": [0, 0, 69],
            "dir": [0, 0],
            "spread": 0.1,
        },
        {
            "t": 2.05,
            "type": "damage",
            "attacker": ME,
            "victim": FOE,
            "weapon": "weapon_m4a1",
            "hitgroup": 2,
            "amount": 30.0,
        },
    ]
    return trace([player(ME, 2, rows), player(FOE, victim_team, foe)], events)


def test_aim_error_is_the_angle_from_the_view_to_the_chest() -> None:
    result = measure([hit_trace(3)])
    error = result["measured"]["rifle"]["aim_error_near"]
    # Eye (0, 0, 69), chest (300, 30, 51.75): cos = 300 / sqrt(300^2 + 30^2 + 17.25^2) -> 6.5801 degrees.
    assert error["n"] == 1
    assert error["p50"] == pytest.approx(6.5801, abs=0.01)


def test_aim_error_ignores_hits_on_a_teammate() -> None:
    result = measure([hit_trace(2)])
    assert "aim_error_near" not in result["measured"].get("rifle", {})


def test_aim_error_far_is_kept_apart() -> None:
    rows = [sample(0, 0, 0.0) for _ in range(49)]
    foe = [sample(900, 0, 0.0) for _ in range(49)]
    events = [
        {
            "t": 2.0,
            "type": "shot",
            "player": ME,
            "weapon": "weapon_m4a1",
            "origin": [0, 0, 69],
            "dir": [0, 0],
            "spread": 0.1,
        },
        {
            "t": 2.05,
            "type": "damage",
            "attacker": ME,
            "victim": FOE,
            "weapon": "weapon_m4a1",
            "hitgroup": 2,
            "amount": 30.0,
        },
    ]
    result = measure([trace([player(ME, 2, rows), player(FOE, 3, foe)], events)])
    group = result["measured"]["rifle"]
    assert group["aim_error_far"]["n"] == 1
    assert group["aim_error_far_500_1000"]["n"] == 1
    assert "aim_error_far_over_1000" not in group
    assert "aim_error_near" not in group


def reaction_trace(fire_from: int, start: float | None = None) -> HumanTrace:
    # The enemy walks toward the player from x = 600 at 100 units/s and is seen once x <= 400 (t >= 2 s).
    mine = [sample(0, 0, 0.0, fire=1 if i >= fire_from else 0) for i in range(49)]
    foe = [sample(600 - 100 * i / RATE, 0, 180.0) for i in range(49)]
    events = [] if start is None else [{"t": start, "type": "round_start"}]
    return trace([player(ME, 2, mine), player(FOE, 3, foe, bot=True)], events)


def seen_inside_four_hundred(eye: tuple[float, float, float], target: tuple[float, float, float]) -> bool:
    return target[0] <= 400.0


def test_reaction_time_runs_from_sight_to_the_first_shot() -> None:
    # Sight at sample 32 (2.0 s), first shot at sample 40 (2.5 s).
    result = measure([reaction_trace(40)], seen_inside_four_hundred)
    reaction = result["measured"]["all"]["reaction_time"]
    assert reaction["n"] == 1
    assert reaction["p50"] == pytest.approx(0.5, abs=1e-6)


def test_reaction_time_counts_an_unanswered_enemy() -> None:
    result = measure([reaction_trace(10_000)], seen_inside_four_hundred)
    assert result["reaction_onsets"] == 1
    assert result["reaction_unanswered"] == 1
    assert "reaction_time" not in result["measured"].get("all", {})


def test_reaction_time_needs_a_sight_test() -> None:
    result = measure([reaction_trace(40)])
    assert result["reaction_measured"] is False
    assert "reaction_time" not in result["measured"]["all"]


def test_reaction_time_ignores_an_enemy_that_was_never_out_of_sight() -> None:
    result = measure([reaction_trace(40)], lambda eye, target: True)
    assert result["reaction_onsets"] == 0


def test_measurement_is_deterministic_and_carries_the_schema_version() -> None:
    traces = [hit_trace(3), reaction_trace(40)]
    first = json.dumps(measure(traces, seen_inside_four_hundred), sort_keys=True)
    second = json.dumps(measure(list(reversed(traces)), seen_inside_four_hundred), sort_keys=True)
    assert first == second
    assert json.loads(first)["schema_version"] == 5


def test_measure_reads_one_trace_at_a_time() -> None:
    sight_tests: list[int] = []
    requested_after: list[int] = []

    def visible(eye: tuple[float, float, float], target: tuple[float, float, float]) -> bool:
        sight_tests.append(1)
        return target[0] <= 400.0

    alive: list[weakref.ref[HumanTrace]] = []
    most_alive = 0

    def source() -> Iterator[HumanTrace]:
        nonlocal most_alive
        for _ in range(3):
            # Every trace makes sight tests, so a trace measured before the next request shows up here.
            requested_after.append(len(sight_tests))
            made = reaction_trace(40)
            alive.append(weakref.ref(made))
            most_alive = max(most_alive, sum(ref() is not None for ref in alive))
            yield made
            del made

    result = measure(source(), visible)
    assert result["rounds"] == 3
    # The loop still holds the previous trace while the next one is parsed; never more than that.
    assert most_alive <= 2
    assert requested_after[0] == 0
    assert requested_after[1] > requested_after[0]
    assert requested_after[2] > requested_after[1]


@pytest.mark.parametrize(
    ("weapon", "expected"),
    [
        ("weapon_m4a1", "rifle"),
        ("weapon_m249", "machine_gun"),
        ("weapon_sks", "marksman"),
        ("weapon_mp5", "smg"),
        ("weapon_m590", "shotgun"),
        ("weapon_x", "other"),
    ],
)
def test_weapon_class(weapon: str, expected: str) -> None:
    assert weapon_class(weapon) == expected


def test_trace_measure_command_prints_the_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [sample(0, 0, 0.0), sample(0, 0, 10.0), sample(0, 0, 10.0)]
    document = {
        "schema": "human-trace",
        "version": 2,
        "round": "0123456789abcdef0123456789abcdef",
        "session": "5c0ffee5c0ffee5c5c0ffee5c0ffee5c",
        "map": "test_map",
        "mode": "checkpoint",
        "started_at": "2026-12-04T06:30:00Z",
        "rate_hz": RATE,
        "bot_rate_hz": RATE,
        "round_seconds": 4.0,
        "stages": 1,
        "settings": {"tickrate": 64, "theater": {"name": "t", "sha256": "ab" * 32}, "cvars": {}},
        "players": [player(ME, 2, rows)],
        "events": [],
    }
    (tmp_path / "nested").mkdir()
    with gzip.open(tmp_path / "nested" / "r.trace.json.gz", "wt") as handle:
        json.dump(document, handle)
    assert main(["trace", "measure", str(tmp_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["rounds"] == 1
    assert printed["measured"]["all"]["turn_rate"]["p99"] == pytest.approx(160.0 * 0.99 + 0.0, abs=2.0)


def test_samples_before_the_round_starts_are_not_measured() -> None:
    # Two seconds of spinning during the freeze, then standing still.
    rows = [sample(0, 0, 90.0 * i % 360 - 180) for i in range(32)] + [sample(0, 0, 0.0) for _ in range(17)]
    events = [{"t": 2.0, "type": "round_start"}]
    result = measure([trace([player(ME, 2, rows)], events)])
    turn = result["measured"]["all"]["turn_rate"]
    assert result["turn_kinds"] == {"flick": 0.0, "track": 0.0, "still": 1.0}
    assert turn["p99"] == 0.0


def test_reaction_ignores_the_freeze() -> None:
    # The enemy is in sight from 2 s and the round starts at 3 s: it was not newly seen.
    result = measure([reaction_trace(40, start=3.0)], seen_inside_four_hundred)
    assert result["reaction_onsets"] == 0
    assert result["reaction_fire_held"] == 0
    assert result["reaction_unanswered"] == 0


def flick_trace(shot_time: float, shot_weapon: str = "weapon_m4a1", damage_weapon: str = "weapon_m4a1") -> HumanTrace:
    # The view sweeps from yaw 0 to yaw 40 between samples 32 (2.0 s) and 33 (2.0625 s); the enemy stands
    # straight ahead of the 40-degree view, so a shot halfway through the flick is 20 degrees off.
    rows = [sample(0, 0, 0.0 if i <= 32 else 40.0) for i in range(49)]
    foe_x, foe_y = 300 * math.cos(math.radians(40)), 300 * math.sin(math.radians(40))
    foe = [sample(foe_x, foe_y, 0.0) for _ in range(49)]
    events = [
        {
            "t": shot_time,
            "type": "shot",
            "player": ME,
            "weapon": shot_weapon,
            "origin": [0, 0, 51.75],
            "dir": [0, 0],
            "spread": 0.1,
        },
        {
            "t": shot_time + 0.05,
            "type": "damage",
            "attacker": ME,
            "victim": FOE,
            "weapon": damage_weapon,
            "hitgroup": 2,
            "amount": 30.0,
        },
    ]
    return trace([player(ME, 2, rows), player(FOE, 3, foe)], events)


def test_aim_error_is_interpolated_to_the_shot_time() -> None:
    # Halfway between the two samples the view is at yaw 20: 20 degrees off the enemy at yaw 40.
    result = measure([flick_trace(2.03125)])
    assert result["measured"]["rifle"]["aim_error_near"]["p50"] == pytest.approx(20.0, abs=0.05)


def test_aim_error_uses_the_origin_of_the_shot() -> None:
    # The chest is at z = 51.75; an origin at z = 51.75 sees it level, so only the yaw offset remains.
    result = measure([flick_trace(2.0625)])
    assert result["measured"]["rifle"]["aim_error_near"]["p50"] == pytest.approx(0.0, abs=0.01)


def test_a_hit_with_another_weapon_pairs_with_no_shot() -> None:
    result = measure([flick_trace(2.0, damage_weapon="weapon_akm")])
    assert "aim_error_near" not in result["measured"].get("rifle", {})


def test_a_burst_counts_only_the_shot_that_hit() -> None:
    base = flick_trace(2.0625)
    shots = [
        {
            "t": t,
            "type": "shot",
            "player": ME,
            "weapon": "weapon_m4a1",
            "origin": [0, 0, 51.75],
            "dir": [0, 0],
            "spread": 0.1,
        }
        for t in (1.9, 2.0, 2.0625)
    ]
    damage = [e for e in base.events if e.type == "damage"]
    assert len(damage) == 1
    document_events = [
        *shots,
        {
            "t": damage[0].t,
            "type": "damage",
            "attacker": ME,
            "victim": FOE,
            "weapon": "weapon_m4a1",
            "hitgroup": 2,
            "amount": 30.0,
        },
    ]
    players = [
        player(ME, 2, [sample(0, 0, 0.0 if i <= 32 else 40.0) for i in range(49)]),
        player(
            FOE, 3, [sample(300 * math.cos(math.radians(40)), 300 * math.sin(math.radians(40)), 0.0) for _ in range(49)]
        ),
    ]
    result = measure([trace(players, document_events)])
    # Only the shot at 2.0625 s is paired (the 2.0 s shot is older but the nearest earlier one wins).
    assert result["measured"]["rifle"]["aim_error_near"]["n"] == 1
    assert result["measured"]["rifle"]["aim_error_near"]["p50"] == pytest.approx(0.0, abs=0.01)


def test_reaction_needs_the_enemy_inside_the_field_of_view() -> None:
    mine = [sample(0, 0, 180.0, fire=1 if i >= 40 else 0) for i in range(49)]
    foe = [sample(600 - 100 * i / RATE, 0, 180.0) for i in range(49)]
    result = measure([trace([player(ME, 2, mine), player(FOE, 3, foe, bot=True)], [])], seen_inside_four_hundred)
    assert result["reaction_onsets"] == 0


def test_fire_held_at_sight_is_not_a_reaction() -> None:
    result = measure([reaction_trace(0)], seen_inside_four_hundred)
    assert result["reaction_onsets"] == 0
    assert result["reaction_fire_held"] == 1


def test_a_shot_away_from_the_enemy_is_not_a_reaction() -> None:
    # The player fires at 2.5 s while looking 30 degrees off the enemy, and never turns toward it.
    mine = [sample(0, 0, 0.0 if i < 40 else 30.0, fire=1 if i >= 40 else 0) for i in range(49)]
    foe = [sample(400 - 100 * i / RATE, 0, 180.0) for i in range(49)]
    result = measure(
        [trace([player(ME, 2, mine), player(FOE, 3, foe, bot=True)], [])], lambda eye, target: target[0] <= 300
    )
    assert result["reaction_onsets"] == 1
    assert result["reaction_unanswered"] == 1
    assert "reaction_time" not in result["measured"].get("all", {})


def test_damage_before_a_shot_does_not_pair_with_it() -> None:
    events = [
        {
            "t": 2.0,
            "type": "damage",
            "attacker": ME,
            "victim": FOE,
            "weapon": "weapon_m4a1",
            "hitgroup": 2,
            "amount": 30.0,
        },
        {
            "t": 2.0625,
            "type": "shot",
            "player": ME,
            "weapon": "weapon_m4a1",
            "origin": [0, 0, 51.75],
            "dir": [0, 0],
            "spread": 0.1,
        },
    ]
    result = measure(
        [trace([player(ME, 2, [sample(0, 0, 0.0)] * 49), player(FOE, 3, [sample(300, 0, 0.0)] * 49)], events)]
    )
    assert "aim_error_near" not in result["measured"].get("rifle", {})


def test_an_enemy_crossing_a_still_view_is_not_a_reaction() -> None:
    mine = [sample(0, 0, 0.0) for _ in range(49)]
    foe = [sample(300, -450 + 20 * i, 0.0) for i in range(49)]
    result = measure([trace([player(ME, 2, mine), player(FOE, 3, foe, bot=True)], [])], lambda eye, target: True)
    assert result["reaction_onsets"] == 1
    assert result["reaction_unanswered"] == 1
    assert "reaction_time" not in result["measured"].get("all", {})


def test_aim_error_interpolates_the_view_across_the_yaw_seam() -> None:
    # The view turns from yaw 170 to yaw -170 (a 20 degree step through 180); halfway it points at 180,
    # straight at the enemy.
    rows = [sample(0, 0, 170.0 if i <= 32 else -170.0) for i in range(49)]
    foe = [sample(-300, 0, 0.0) for _ in range(49)]
    events = [
        {
            "t": 2.03125,
            "type": "shot",
            "player": ME,
            "weapon": "weapon_m4a1",
            "origin": [0, 0, 51.75],
            "dir": [0, 0],
            "spread": 0.1,
        },
        {
            "t": 2.08,
            "type": "damage",
            "attacker": ME,
            "victim": FOE,
            "weapon": "weapon_m4a1",
            "hitgroup": 2,
            "amount": 30.0,
        },
    ]
    result = measure([trace([player(ME, 2, rows), player(FOE, 3, foe)], events)])
    assert result["measured"]["rifle"]["aim_error_near"]["p50"] == pytest.approx(0.0, abs=0.01)


def test_trace_measure_skips_an_unreadable_round_and_counts_it_by_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [sample(0, 0, 0.0), sample(0, 0, 10.0), sample(0, 0, 10.0)]
    document = {
        "schema": "human-trace",
        "version": 2,
        "round": "0123456789abcdef0123456789abcdef",
        "session": "5c0ffee5c0ffee5c5c0ffee5c0ffee5c",
        "map": "test_map",
        "mode": "checkpoint",
        "started_at": "2026-12-04T06:30:00Z",
        "rate_hz": RATE,
        "bot_rate_hz": RATE,
        "round_seconds": 4.0,
        "stages": 1,
        "settings": {"tickrate": 64, "theater": {"name": "t", "sha256": "ab" * 32}, "cvars": {}},
        "players": [player(ME, 2, rows)],
        "events": [],
    }
    bad = {**document, "events": [{"t": 1.0, "type": "nonsense"}]}
    for name, content in (("a", document), ("b", bad), ("c", bad)):
        with gzip.open(tmp_path / f"{name}.trace.json.gz", "wt") as handle:
            json.dump(content, handle)
    assert main(["trace", "measure", str(tmp_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["rounds"] == 1
    assert list(printed["skipped"].values()) == [2]


def test_a_round_given_twice_counts_once() -> None:
    one = hit_trace(3)
    result = measure([one, one])
    assert result["rounds"] == 1
    assert result["duplicate_rounds"] == 1
    assert result["measured"]["rifle"]["aim_error_near"]["n"] == 1


def test_weapon_names_are_counted_for_each_quantity() -> None:
    rows = [sample(0, 0, 0.0, weapon="weapon_unknown"), sample(0, 0, 10.0, weapon="weapon_unknown"), sample(0, 0, 20.0)]
    result = measure([trace([player(ME, 2, rows)], [])])
    assert result["weapons"]["turn_rate"] == {"weapon_m4a1": 1, "weapon_unknown": 1}
    assert result["measured"]["other"]["turn_rate"]["n"] == 1


KNOWN_ITEMS = {
    "rifle": ("weapon_ak74", "weapon_akm", "weapon_fal", "weapon_galil", "weapon_galil_sar", "weapon_l1a1"),
    "marksman": ("weapon_m14", "weapon_mini14", "weapon_sks"),
    "pistol": ("weapon_m1911", "weapon_m45", "weapon_m9", "weapon_makarov", "weapon_model10"),
    "melee": ("weapon_kabar", "weapon_gurkha"),
    "grenade": ("weapon_f1", "weapon_m67", "weapon_m84", "weapon_m18", "weapon_molotov", "weapon_anm14"),
    "launcher": ("weapon_at4", "weapon_rpg7", "weapon_gp25_he", "weapon_m203_smoke", "weapon_p2a1"),
    "explosive": ("weapon_c4_clicker", "weapon_c4_ied"),
}


@pytest.mark.parametrize(("expected", "name"), [(c, n) for c, names in KNOWN_ITEMS.items() for n in names])
def test_every_known_item_name_has_a_class(expected: str, name: str) -> None:
    assert weapon_class(name) == expected


def test_a_name_in_no_table_is_other() -> None:
    assert weapon_class("weapon_unknown") == "other"


def test_the_sample_counts_are_given_per_round_type() -> None:
    rows = [sample(0, 0, 0.0), sample(0, 0, 10.0), sample(0, 0, 20.0)]
    result = measure([trace([player(ME, 2, rows)], []), trace([player(ME, 2, rows[:2])], [])])
    (kind,) = result["round_samples"]
    assert result["round_samples"][kind] == {"rounds": 2, "samples": 3, "median_per_round": 1.5}


THEATER_TEXT = """"theater"
{
	"weapons"
	{
		"base_gun"
		{
			"IsBase" "1"
			"weapon_class" "lmg"
		}
		"weapon_custom_belt"
		{
			"import" "base_gun"
			"rounds_per_minute" "700"
		}
		"weapon_custom_carbine"
		{
			"weapon_class" "RIFLE_AUTOMATIC_FIRE"
		}
		"weapon_custom_shell"
		{
			"weapon_class" "shotgun"
		}
		"weapon_custom_odd"
		{
			"weapon_class" "mystery"
		}
		"weapon_m4a1"
		{
			"weapon_class" "shotgun"
		}
	}
}
"""


def test_theater_weapon_classes_follow_each_entry(tmp_path: Path) -> None:
    (tmp_path / "default.theater").write_text(THEATER_TEXT, encoding="utf-8")
    classes = theater_weapon_classes(load_path(tmp_path))
    assert classes == {
        "base_gun": "machine_gun",
        "weapon_custom_belt": "machine_gun",
        "weapon_custom_carbine": "rifle",
        "weapon_custom_shell": "shotgun",
        "weapon_m4a1": "shotgun",
    }
    assert weapon_class("weapon_custom_belt") == "other"
    assert weapon_class("weapon_custom_belt", classes) == "machine_gun"
    assert weapon_class("weapon_custom_odd", classes) == "other"
    assert weapon_class("weapon_m4a1", classes) == "rifle"


def test_trace_measure_theater_puts_a_custom_weapon_in_its_class(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "default.theater").write_text(THEATER_TEXT, encoding="utf-8")
    rows = [sample(0, 0, 0.0, weapon="weapon_custom_belt"), sample(0, 0, 10.0, weapon="weapon_custom_belt")] * 2
    traces = tmp_path / "traces"
    traces.mkdir()
    document = {
        "schema": "human-trace",
        "version": 2,
        "round": "0123456789abcdef0123456789abcdef",
        "session": "5c0ffee5c0ffee5c5c0ffee5c0ffee5c",
        "map": "test_map",
        "mode": "checkpoint",
        "started_at": "2026-12-04T06:30:00Z",
        "rate_hz": RATE,
        "bot_rate_hz": RATE,
        "round_seconds": 4.0,
        "stages": 1,
        "settings": {"tickrate": 64, "theater": {"name": "t", "sha256": "ab" * 32}, "cvars": {}},
        "players": [player(ME, 2, rows)],
        "events": [],
    }
    with gzip.open(traces / "r.trace.json.gz", "wt") as handle:
        json.dump(document, handle)
    assert main(["trace", "measure", str(traces)]) == 0
    assert "other" in json.loads(capsys.readouterr().out)["measured"]
    assert main(["trace", "measure", str(traces), "--theater", str(tmp_path / "default.theater")]) == 0
    measured = json.loads(capsys.readouterr().out)["measured"]
    assert "machine_gun" in measured
    assert "other" not in measured


def test_weapon_names_match_case_insensitively(tmp_path: Path) -> None:
    (tmp_path / "default.theater").write_text(THEATER_TEXT, encoding="utf-8")
    classes = theater_weapon_classes(load_path(tmp_path))
    assert weapon_class("weapon_M4A1") == "rifle"
    assert weapon_class("weapon_Custom_Belt", classes) == "machine_gun"
    assert weapon_class("weapon_M107") == weapon_class("weapon_m107")


def test_theater_weapon_classes_include_base_flagged_weapons(tmp_path: Path) -> None:
    text = """"theater"
{
	"weapons"
	{
		"weapon_base"
		{
			"IsBase" "1"
		}
		"weapon_round_smoke"
		{
			"IsBase" "1"
			"import" "weapon_base"
			"weapon_class" "sniper_rifle"
		}
		"weapon_rocket"
		{
			"IsBase" "1"
			"import" "weapon_base"
			"weapon_class" "launcher"
		}
	}
}
"""
    (tmp_path / "default.theater").write_text(text, encoding="utf-8")
    assert theater_weapon_classes(load_path(tmp_path)) == {
        "weapon_round_smoke": "sniper",
        "weapon_rocket": "launcher",
    }


def shot_event(t: float = 2.0, direction: tuple[float, float] = (0.0, 0.0)) -> dict[str, Any]:
    return {
        "t": t,
        "type": "shot",
        "player": ME,
        "weapon": "weapon_m4a1",
        "origin": [0, 0, 69],
        "dir": list(direction),
        "spread": 0.1,
    }


def miss_trace(foes: list[tuple[str, int, float, float]], direction: tuple[float, float] = (0.0, 0.0)) -> HumanTrace:
    """One shot of ME along `direction`; each foe is (id, team, x, y), standing still."""
    mine = player(ME, 2, [sample(0, 0, 0.0) for _ in range(49)])
    others = [player(pid, team, [sample(x, y, 0.0) for _ in range(49)]) for pid, team, x, y in foes]
    return trace([mine, *others], [shot_event(direction=direction)])


def test_a_shot_that_hits_nothing_still_gives_its_miss_in_units() -> None:
    # Eye (0, 0, 69), chest (300, 30, 51.75), bullet along +x: 30 units to the side, 17.25 units below the line.
    result = measure([miss_trace([(FOE, 3, 300, 30)])])
    rifle = result["measured"]["rifle"]
    assert rifle["shot_side_c10_near"]["n"] == 1
    assert rifle["shot_side_c10_near"]["p50"] == pytest.approx(30.0, abs=1e-3)
    assert rifle["shot_up_c10_near"]["p50"] == pytest.approx(-17.25, abs=1e-3)
    assert "hit_side_c10_near" not in rifle


def test_the_miss_is_measured_from_the_bullet_direction_not_the_view() -> None:
    # The bullet leaves at yaw +10: the foe at (300, 30) is 30 cos(10) - 300 sin(10) from its line.
    yaw = 10.0
    side = -300 * math.sin(math.radians(yaw)) + 30 * math.cos(math.radians(yaw))
    result = measure([miss_trace([(FOE, 3, 300, 30)], direction=(yaw, 0.0))])
    assert result["measured"]["rifle"]["shot_side_c20_near"]["p50"] == pytest.approx(abs(side), abs=1e-3)


def test_the_nearest_enemy_to_the_line_is_the_target() -> None:
    other = "d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0"
    result = measure([miss_trace([(FOE, 3, 300, 60), (other, 3, 300, -20)])])
    side = result["measured"]["rifle"]["shot_side_c20_near"]
    assert side["n"] == 1
    assert side["p50"] == pytest.approx(20.0, abs=1e-3)


def test_a_teammate_is_never_the_target() -> None:
    result = measure([miss_trace([(MATE, 2, 300, 5)])])
    assert "shot_side_c20_near" not in result["measured"].get("rifle", {})
    assert result["shots_without_target"] == 1


def test_an_enemy_outside_the_cone_is_no_target() -> None:
    # 300 units ahead and 60 to the side is 11.3 degrees off: inside the 20 degree cone, outside the 10.
    result = measure([miss_trace([(FOE, 3, 300, 60)])])
    rifle = result["measured"]["rifle"]
    assert "shot_side_c10_near" not in rifle
    assert rifle["shot_side_c20_near"]["n"] == 1


def test_the_miss_is_banded_by_the_range() -> None:
    result = measure([miss_trace([(FOE, 3, 800, 40)])])
    assert result["measured"]["rifle"]["shot_side_c10_mid"]["p50"] == pytest.approx(40.0, abs=1e-3)
    far = measure([miss_trace([(FOE, 3, 1500, 40)])])
    assert far["measured"]["rifle"]["shot_side_c10_far"]["n"] == 1


def test_the_far_band_is_reported_with_the_sight_range_as_its_limit() -> None:
    result = measure([miss_trace([(FOE, 3, 1500, 40)])])
    assert result["method"]["miss_bands"] == {"near": 500.0, "mid": 1000.0, "far": 2000.0}


def test_a_shot_with_its_only_enemy_outside_every_cone_gives_no_miss() -> None:
    # 300 ahead and 300 to the side is 45 degrees off: outside the widest (40 degree) cone.
    result = measure([miss_trace([(FOE, 3, 300, 300)])])
    assert result["shots_without_target"] == 1
    assert result["shots_measured"] == 0
    pools = result["measured"].get("rifle", {})
    assert not [name for name in pools if name.startswith(("shot_side_", "shot_up_"))]


def test_shots_that_hit_are_also_given_apart() -> None:
    result = measure([hit_trace(3)])
    rifle = result["measured"]["rifle"]
    assert rifle["shot_side_c10_near"]["n"] == 1
    assert rifle["hit_side_c10_near"]["p50"] == pytest.approx(30.0, abs=1e-3)
    assert result["shots_hit"] == 1
    assert result["shots_measured"] == 1
