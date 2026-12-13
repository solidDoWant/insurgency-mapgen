"""Write the synthetic version 2 human trace that the reader's tests use.

Nothing in it comes from a server: the players, their paths and the events
are made up here. Run it from anywhere:

    uv run python tests/fixtures/src/build_human_trace.py

It rewrites `tests/fixtures/human_trace/round_v2.json.gz`. The output is
deterministic: the gzip header carries no time and no file name.

The round lasts 20 s with two objectives at 16 samples a second for people
and 8 for bots:

- rifleman A (person, Security) spawns at 0 s at x=100 and runs +x at 40 units/s
  until a fire kills him at 12 s (x=580);
- bot B (Insurgents) spawns at 2.5 s at x=500 and runs -x at 20 units/s until
  A kills him at 11 s (x=330);
- shotgunner D (person, Security) spawns at 15 s and stands at the origin to
  the round end;
- objective 0 is captured at 8 s, the cache of objective 1 is destroyed at 19.5 s.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

OUT = Path(__file__).parents[1] / "human_trace" / "round_v2.json.gz"
RATE = 16
BOT_RATE = 8
A = "a1b2c3d4e5f60718a1b2c3d4e5f60718"
B = "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
D = "d00dd00dd00dd00dd00dd00dd00dd00d"

RIFLE_KIT: dict[str, Any] = {
    "class": "template_rifleman_security",
    "primary": "weapon_m4a1",
    "primary_attachments": ["optic_aimpoint", "foregrip"],
    "secondary": "weapon_m9",
    "explosives": {"weapon_m67": 2, "weapon_m18": 1},
    "armor": "light_armor",
}
BOT_KIT: dict[str, Any] = {
    "class": "template_rifleman_insurgent_bot",
    "primary": "weapon_akm",
    "primary_attachments": [],
    "secondary": "",
    "explosives": {},
    "armor": "",
}
SHOTGUN_KIT: dict[str, Any] = {
    "class": "template_breacher_security",
    "primary": "weapon_toz",
    "primary_attachments": [],
    "secondary": "",
    "explosives": {},
    "armor": "",
}


def samples(start: float, end: float, rate: int, x0: float, speed: float) -> list[list[float | int | str]]:
    """One sample a tick from `start` to `end`, moving along x from `x0` at `speed`."""
    rows: list[list[float | int | str]] = []
    for i in range(round((end - start) * rate) + 1):
        t = i / rate
        firing = 1 if i % 4 == 0 else 0
        heading = 0.0 if speed > 0 else 180.0
        clip = 30 if speed else 7
        weapon = "weapon_toz" if not speed else "weapon_m4a1" if speed > 0 else "weapon_akm"
        state = [i % 3, (i % 3) - 1, 1 if speed > 30 else 0, firing | 2, weapon, clip, 100 - i % 50]
        rows.append([x0 + speed * t, 200.0 if speed else 0.0, 64.0, heading, -2.5, speed, 0.0, 0.0, *state])
    return rows


def document() -> dict[str, Any]:
    events: list[dict[str, Any]] = [
        {"t": 0.0, "type": "round_start"},
        {"t": 0.0, "type": "objective_active", "stage": 0, "kind": "capture"},
        {"t": 1.0, "type": "zone_enter", "player": A, "stage": 0},
        {"t": 1.5, "type": "capture_start", "stage": 0, "attackers_alive": 1},
        {
            "t": 3.0,
            "type": "shot",
            "player": A,
            "weapon": "weapon_m4a1",
            "origin": [180.0, 200.0, 128.0],
            "dir": [0.4, -1.2],
            "spread": 0.35,
        },
        {
            "t": 3.1,
            "type": "damage",
            "attacker": A,
            "victim": B,
            "weapon": "weapon_m4a1",
            "hitgroup": 2,
            "amount": 34.5,
        },
        {"t": 4.0, "type": "reload_start", "player": A, "weapon": "weapon_m4a1", "kind": "tactical", "clip": 12},
        {
            "t": 6.2,
            "type": "reload_end",
            "player": A,
            "weapon": "weapon_m4a1",
            "clip": 31,
            "interrupted": False,
            "mag_out": 11,
            "mag_in": 30,
        },
        {"t": 6.5, "type": "zone_leave", "player": A, "stage": 0},
        {"t": 6.6, "type": "capture_interrupted", "stage": 0, "attackers_alive": 0},
        {"t": 7.0, "type": "zone_enter", "player": A, "stage": 0},
        {"t": 7.1, "type": "capture_start", "stage": 0, "attackers_alive": 1},
        {"t": 8.0, "type": "capture_end", "stage": 0, "attackers_alive": 1},
        {"t": 8.0, "type": "objective_active", "stage": 1, "kind": "cache"},
        {"t": 8.0, "type": "counterattack_start", "stage": 0},
        {
            "t": 9.0,
            "type": "throw",
            "player": A,
            "weapon": "weapon_m67",
            "origin": [460.0, 200.0, 120.0],
            "dir": [0.0, -10.0],
        },
        {"t": 9.5, "type": "reload_start", "player": A, "weapon": "weapon_m4a1", "kind": "empty", "clip": 0},
        {"t": 10.2, "type": "reload_end", "player": A, "weapon": "weapon_m4a1", "clip": 0, "interrupted": True},
        {"t": 10.5, "type": "detonate", "player": A, "weapon": "weapon_m67", "pos": [700.0, 210.0, 64.0]},
        {
            "t": 10.9,
            "type": "damage",
            "attacker": A,
            "victim": B,
            "weapon": "weapon_m67",
            "hitgroup": 0,
            "amount": 80.0,
        },
        {"t": 11.0, "type": "kill", "attacker": A, "victim": B, "weapon": "weapon_m67"},
        {"t": 11.5, "type": "detonate", "weapon": "grenade_molotov", "pos": [590.0, 200.0, 64.0]},
        {
            "t": 11.9,
            "type": "damage",
            "attacker": None,
            "victim": A,
            "weapon": "grenade_molotov",
            "hitgroup": 0,
            "amount": 100.0,
        },
        {"t": 12.0, "type": "kill", "attacker": None, "victim": A, "weapon": "grenade_molotov"},
        {"t": 14.0, "type": "counterattack_end", "stage": 0},
        {"t": 15.0, "type": "resupply", "player": D},
        {"t": 15.5, "type": "kit_change", "player": D, "kit": SHOTGUN_KIT},
        {
            "t": 16.0,
            "type": "shot",
            "player": D,
            "weapon": "weapon_toz",
            "origin": [0.0, 0.0, 64.0],
            "dir": [10.0, 0.0],
            "spread": 3.0,
            "pellets": [[9.0, 1.0], [10.5, -0.5], [11.0, 0.5], [9.5, 0.0]],
        },
        {"t": 17.0, "type": "round_loaded", "player": D, "weapon": "weapon_toz", "clip": 6},
        {
            "t": 19.0,
            "type": "cache_damage",
            "stage": 1,
            "amount": 150.5,
            "weapon": "weapon_m67",
            "attacker": D,
            "health": 180,
        },
        {"t": 19.2, "type": "cache_damage", "stage": 1, "amount": 40.0, "weapon": "", "attacker": None, "health": 140},
        {"t": 19.5, "type": "cache_destroyed", "stage": 1, "by": D, "weapon": "weapon_toz"},
        {"t": 20.0, "type": "round_end", "reason": "capture"},
    ]
    return {
        "schema": "human-trace",
        "version": 2,
        "round": "0123456789abcdef0123456789abcdef",
        "session": "5c0ffee5c0ffee5c5c0ffee5c0ffee5c",
        "map": "fixture_checkpoint",
        "mode": "checkpoint",
        "started_at": "2026-01-02T03:04:05Z",
        "rate_hz": RATE,
        "bot_rate_hz": BOT_RATE,
        "round_seconds": 20.0,
        "stages": 2,
        "settings": {
            "cvars": {
                "mp_cp_capture_time": "30",
                "mp_checkpoint_counterattack_disable": "0",
                "sm_respawn_delay_team_ins": "15",
                "sm_botspawn_min_count": "8",
                "mp_supply_token_base": "10",
                "mp_player_resupply_coop_delay_max": "60",
                "ins_bot_difficulty": "1",
                "bot_damage": "1.0",
                "mp_friendlyfire": "1",
                "mp_friendly_fire_scale": "0.5",
                "sm_firesupport_team_damage_scale": "1.0",
            },
            "theater": {"name": "fixture_theater", "sha256": "ab" * 32},
            "tickrate": 64,
        },
        "players": [
            {
                "id": A,
                "bot": False,
                "team": 2,
                "lives": [
                    {
                        "start": 0.0,
                        "end": 12.0,
                        "died": True,
                        "kit": RIFLE_KIT,
                        "samples": samples(0.0, 12.0, RATE, 100.0, 40.0),
                        "mags": [[float(t), [30, 30, 30]] for t in range(12)],
                    }
                ],
            },
            {
                "id": B,
                "bot": True,
                "team": 3,
                "lives": [
                    {
                        "start": 2.5,
                        "end": 11.0,
                        "died": True,
                        "kit": BOT_KIT,
                        "samples": samples(2.5, 11.0, BOT_RATE, 500.0, -20.0),
                        "mags": [[2.5 + t, [30, 30]] for t in range(8)],
                    }
                ],
            },
            {
                "id": D,
                "bot": False,
                "team": 2,
                "lives": [
                    {
                        "start": 15.0,
                        "end": 20.0,
                        "died": False,
                        "kit": SHOTGUN_KIT,
                        "samples": samples(15.0, 20.0, RATE, 0.0, 0.0),
                        "mags": [[15.0 + t, []] for t in range(5)],
                    }
                ],
            },
        ],
        "events": events,
    }


def main() -> None:
    data = json.dumps(document(), sort_keys=True, separators=(",", ":")).encode()
    OUT.write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
