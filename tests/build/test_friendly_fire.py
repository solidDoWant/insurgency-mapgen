"""Friendly kills and hits of a round by cause."""

from __future__ import annotations

import json
from dataclasses import asdict

from mapgen.build.playtest import round_result

STAMP = "L 05/01/2026 - 12:00:00: "


def kill(killer: str, victim: str, weapon: str, killer_team: str = "Security", victim_team: str = "Security") -> str:
    return (
        f'{STAMP}"{killer}<5><BOT><#Team_{killer_team}>" killed "{victim}<6><BOT><#Team_{victim_team}>" '
        f'with "{weapon}" at (1.0, 2.0, 3.0)'
    )


def hit(uid: int, weapon: str, victim_team: int, victim: int = 6) -> str:
    return (
        f"{STAMP}mapgen_puppet bullet_hit uid={uid} weapon={weapon} victim={victim} victim_team={victim_team} "
        "damage=30.0 pos=1.0,2.0,3.0 eye=none view=0.0,0.0 t=1.00"
    )


def pos(uid: int, team: int) -> str:
    return f"{STAMP}mapgen_telemetry pos uid={uid} team={team} x=1 y=2 z=3 t=1.00"


def result(lines: list[str]):  # type: ignore[no-untyped-def]
    return round_result(lines, lines, wall_minutes=1.0, end_reason="time")


def test_friendly_kills_are_split_by_cause() -> None:
    lines = [
        kill("a", "b", "obj_weapon_cache<-1>"),
        kill("a", "b", "weapon_m4a1"),
        kill("a", "b", "mystery_gadget"),
        kill("a", "b", "weapon_ak74", killer_team="Insurgents"),
    ]
    out = result(lines)
    ff = out.friendly_fire
    assert ff is not None
    assert out.kills == 4
    assert ff.kills.total == 3
    assert (ff.kills.explosive, ff.kills.weapon, ff.kills.other) == (1, 1, 1)
    assert ff.kills.weapon_line_of_fire == {"unknown": 1}
    assert ff.kills.other_weapons == {"mystery_gadget": 1}
    assert ff.hits.total == 0


def test_friendly_hits_are_split_by_cause() -> None:
    lines = [
        pos(5, 2),
        pos(7, 3),
        hit(5, "weapon_m4a1", 2),
        hit(5, "grenade_m67", 2),
        hit(5, "weapon_strange", 2),
        hit(5, "weapon_m4a1", 3),
        hit(7, "weapon_m4a1", 2),
        hit(9, "weapon_m4a1", 2),
    ]
    ff = result(lines).friendly_fire
    assert ff is not None
    assert ff.hits.total == 3
    assert (ff.hits.explosive, ff.hits.weapon, ff.hits.other) == (1, 1, 1)
    assert ff.hits.weapon_line_of_fire == {"unknown": 1}
    assert ff.hits.other_weapons == {"strange": 1}


def test_a_suicide_is_not_a_friendly_kill() -> None:
    line = (
        f'{STAMP}"a<5><BOT><#Team_Security>" killed "a<5><BOT><#Team_Security>" with "weapon_m4a1" at (1.0, 2.0, 3.0)'
    )
    ff = result([line]).friendly_fire
    assert ff is not None
    assert ff.kills.total == 0


def test_friendly_fire_json_is_byte_identical() -> None:
    lines = [kill("a", "b", "obj_weapon_cache<-1>"), pos(5, 2), hit(5, "weapon_m4a1", 2)]
    first = json.dumps(asdict(result(lines)), sort_keys=True)
    assert first == json.dumps(asdict(result(lines)), sort_keys=True)
