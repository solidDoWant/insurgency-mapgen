"""The human-limits measurement on traces built in code, with values worked out by hand."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.cli import main
from mapgen.sim.human_limits import measure, weapon_class
from mapgen_trace.v2 import HumanTrace, parse_v2

ME = "a1b2c3d4e5f60718a1b2c3d4e5f60718"
FOE = "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
MATE = "c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0"
RATE = 16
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
            "round": "0123456789abcdef0123456789abcdef",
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
            "origin": [0, 0, 64],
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
    # Eye (0, 0, 64), chest (300, 30, 48): cos = 300 / sqrt(300^2 + 30^2 + 16^2) -> 6.4722 degrees.
    assert error["n"] == 1
    assert error["p50"] == pytest.approx(6.4722, abs=0.01)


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
            "origin": [0, 0, 64],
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
    assert "aim_error_near" not in group


def reaction_trace(fire_from: int) -> HumanTrace:
    # The enemy walks toward the player from x = 600 at 100 units/s and is seen once x <= 400 (t >= 2 s).
    mine = [sample(0, 0, 0.0, fire=1 if i >= fire_from else 0) for i in range(49)]
    foe = [sample(600 - 100 * i / RATE, 0, 180.0) for i in range(49)]
    return trace([player(ME, 2, mine), player(FOE, 3, foe, bot=True)], [])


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
    assert json.loads(first)["schema_version"] == 1


@pytest.mark.parametrize(
    ("weapon", "expected"),
    [
        ("weapon_m4a1", "rifle"),
        ("weapon_m249", "lmg"),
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
