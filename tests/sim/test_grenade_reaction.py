"""The reaction to a grenade on the ground, measured on traces built in code with values worked out by hand."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

from mapgen.sim import grenadeenv
from mapgen.sim.explosives import throw_speed
from mapgen.sim.grenade_reaction import measure
from mapgen.sim.movement import RUN_SPEED
from mapgen_trace.v2 import HumanTrace, parse_v2
from tests.sim.test_degenerate_policies import _blast_points, _throws

RATE = 16
THROWER = "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
VICTIM = "a1b2c3d4e5f60718a1b2c3d4e5f60718"
MATE = "c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0"
ROUNDS = itertools.count(1)
KIT = {
    "class": "rifleman",
    "primary": "weapon_m4a1",
    "primary_attachments": [],
    "secondary": "",
    "explosives": {},
    "armor": "",
}
# The arc reaches the blast point 1 s after the throw.
LAND = throw_speed().value
BLAST = (LAND, 0.0, 0.0)


def _sample(x: float, vx: float) -> list[Any]:
    return [x, 0.0, 0.0, 0.0, 0.0, vx, 0.0, 0.0, 0, 0, 0, 0, "weapon_m4a1", 30, 100]


def _walker(pid: str, team: int, start: float, leaves_at: float | None, bot: bool = False) -> dict[str, Any]:
    """Stands `start` units past the blast point, and runs straight away from it from `leaves_at` seconds."""
    rows, x = [], BLAST[0] + start
    for i in range(4 * RATE + 1):
        running = leaves_at is not None and i / RATE >= leaves_at
        rows.append(_sample(x, 2 * RUN_SPEED if running else 0.0))
        x += (2 * RUN_SPEED / RATE) if running else 0.0
    life = {"start": 0.0, "end": 4.0, "died": False, "kit": KIT, "samples": rows, "mags": []}
    return {"id": pid, "bot": bot, "team": team, "lives": [life]}


def _trace(players: list[dict[str, Any]]) -> HumanTrace:
    thrower = {"id": THROWER, "bot": False, "team": 3, "lives": []}
    events = [
        {
            "type": "throw",
            "t": 0.0,
            "player": THROWER,
            "weapon": "weapon_m67",
            "origin": [0.0, 0.0, 0.0],
            "dir": [0.0, 0.0],
        },
        {"type": "detonate", "t": 4.0, "player": THROWER, "weapon": "grenade_m67", "pos": list(BLAST)},
    ]
    return parse_v2(
        {
            "schema": "human-trace",
            "version": 2,
            "round": f"{next(ROUNDS):032x}",
            "session": "5c0ffee5c0ffee5c5c0ffee5c0ffee5c",
            "map": "test_map",
            "mode": "checkpoint",
            "started_at": "2026-12-04T06:30:00Z",
            "rate_hz": RATE,
            "bot_rate_hz": RATE,
            "round_seconds": 4.0,
            "stages": 1,
            "settings": {"tickrate": 64, "theater": {"name": "t", "sha256": "ab" * 32}, "cvars": {}},
            "players": [thrower, *players],
            "events": events,
        }
    )


def test_the_reaction_is_the_time_from_the_landing_to_the_first_step_away() -> None:
    result = measure([_trace([_walker(VICTIM, 2, 200.0, leaves_at=1.5)])])
    assert result["reaction_seconds"]["n"] == 1
    assert result["reaction_seconds"]["p50"] == pytest.approx(0.5)
    assert result["unanswered"] == 0


def test_a_person_who_stays_is_unanswered_and_a_bot_or_a_teammate_or_a_far_person_is_not_measured() -> None:
    players = [
        _walker(VICTIM, 2, 200.0, leaves_at=None),
        _walker(MATE, 3, 200.0, leaves_at=1.5),
        _walker("d" * 32, 2, 200.0, leaves_at=1.5, bot=True),
        _walker("e" * 32, 2, 701.0, leaves_at=1.5),
    ]
    result = measure([_trace(players)])
    assert result["reaction_seconds"] == {"n": 0}
    assert result["unanswered"] == 1


def test_a_person_already_running_away_at_the_landing_is_not_reacting() -> None:
    result = measure([_trace([_walker(VICTIM, 2, 200.0, leaves_at=0.0)])])
    assert result["reaction_seconds"] == {"n": 0}
    assert result["unanswered"] == 0


def test_a_target_leaves_a_grenade_after_the_reaction_time_of_people(monkeypatch: pytest.MonkeyPatch) -> None:
    # The median time after which people move off a grenade near them, in 752 recorded rounds.
    people = 1.02
    episode, config = _throws()
    action = grenadeenv.aimed(episode, 11)
    with monkeypatch.context() as never:
        never.setattr(grenadeenv, "REACTION_SECONDS", 1e9)
        blast = _blast_points(episode, action, config)
    # A target on the blast point: its distance from the blast is only what it ran.
    ran = grenadeenv.throw(episode._replace(target=blast), action, config)
    assert np.any(ran.dwell > people)
    np.testing.assert_allclose(ran.error, RUN_SPEED * np.maximum(ran.dwell - people, 0.0), rtol=1e-6, atol=1e-3)
