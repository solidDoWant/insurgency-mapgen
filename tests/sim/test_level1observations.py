"""The exam observations of level 1, counted from small hand-built rounds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim import level1observations as obs
from mapgen.sim.level1observations import Counts, Recording


def _rec(
    steps: int = 40,
    *,
    goal: str = "hold",
    area: int = 7,
    sight: list[tuple[int, int, int, int]] = (),  # type: ignore[assignment]
    fired: list[int] = (),  # type: ignore[assignment]
    reloads: list[int] = (),  # type: ignore[assignment]
    areas: dict[tuple[int, int], int] | None = None,
    dead: dict[int, int] | None = None,
    damage: np.ndarray[Any, Any] | None = None,
    suppressed: np.ndarray[Any, Any] | None = None,
) -> Recording:
    """Agent 0 is the learner's bot, agent 1 the enemy. `sight` holds (from step, to step, seer, seen)."""
    alive = np.ones((steps, 2), bool)
    for agent, step in (dead or {}).items():
        alive[step:, agent] = False
    seen = np.zeros((steps, 2, 2), bool)
    for start, end, a, b in sight:
        seen[start:end, a, b] = True
    shot = np.zeros((steps, 2), bool)
    shot[list(fired), 0] = True
    reload = np.zeros((steps, 2), bool)
    reload[list(reloads), 0] = True
    where = np.full((steps, 2), 99)
    for (agent, step), a in (areas or {}).items():
        where[step:, agent] = a
    return Recording(
        0.1,
        np.array([True, False]),
        alive,
        where,
        seen,
        shot,
        reload,
        np.zeros((steps, 2), int),
        goal,
        area,
        damage,
        suppressed,
    )


def _counted(*recs: Recording) -> dict[str, Any]:
    return obs.observe(list(recs))


def test_engage_counts_enemies_fired_at_within_two_seconds() -> None:
    quick = _rec(sight=[(5, 30, 0, 1)], fired=[25])  # 2.0 s after the sighting
    late = _rec(sight=[(5, 30, 0, 1)], fired=[26])  # 2.1 s after
    assert _counted(quick)["engage"] == {"enemies_seen": 1, "fired_within_window": 1, "share": 1.0}
    assert _counted(late)["engage"]["fired_within_window"] == 0
    assert _counted(quick, late)["engage"]["share"] == 0.5


def test_reload_timing_counts_reloads_started_with_an_enemy_in_sight() -> None:
    rec = _rec(sight=[(10, 20, 0, 1)], reloads=[15, 30])
    assert _counted(rec)["reload_timing"] == {"reloads": 2, "with_enemy_in_sight": 1, "share": 0.5}


def test_peeks_are_short_exposures_and_time_in_sight_counts_every_step() -> None:
    quick = _rec(sight=[(5, 10, 1, 0)])  # exposed 0.5 s
    long = _rec(sight=[(5, 35, 1, 0)])  # exposed 3 s
    result = _counted(quick, long)["peeks"]
    assert result["peeks"] == 1
    assert result["seconds_in_enemy_sight_per_episode"] == pytest.approx((0.5 + 3.0) / 2)
    assert result["peeks_per_minute"] == pytest.approx(1 / (2 * 4.0 / 60.0))


def test_hold_an_angle_counts_enemies_the_bot_saw_before_they_saw_it() -> None:
    first = _rec(sight=[(5, 10, 0, 1), (8, 10, 1, 0)])
    second = _rec(sight=[(5, 10, 1, 0), (8, 10, 0, 1)])
    assert _counted(first)["hold_an_angle"] == {"enemies_entering_sight": 1, "seen_first": 1, "share": 1.0}
    assert _counted(first, second)["hold_an_angle"]["share"] == 0.5


def test_hold_an_angle_ignores_rounds_with_other_goals() -> None:
    assert _counted(_rec(goal="take", sight=[(5, 10, 0, 1)]))["hold_an_angle"]["enemies_entering_sight"] == 0


def test_clear_a_room_counts_enemy_kills_in_the_area_before_it_was_taken() -> None:
    # The enemy dies in area 7 at step 10; the bot is alone in 7 from step 12.
    killed = _rec(goal="take", areas={(1, 0): 7, (0, 12): 7}, dead={1: 10})
    result = _counted(killed)["clear_a_room"]
    assert result["take_episodes"] == 1
    assert result["enemy_kills_in_area_before_taken_per_episode"] == 1.0
    elsewhere = _rec(goal="take", areas={(1, 0): 5, (0, 12): 7}, dead={1: 10})
    assert _counted(elsewhere)["clear_a_room"]["enemy_kills_in_area_before_taken_per_episode"] == 0.0


def test_missing_fields_are_not_measured_and_never_zero() -> None:
    result = _counted(_rec(sight=[(5, 10, 0, 1)]))
    assert result["take_cover"] == {"not_measured": obs.MISSING_DAMAGE}
    assert result["suppression_response"] == {"not_measured": obs.MISSING_SUPPRESSION}
    assert result["grenades"]["damage_per_throw"] == {"not_measured": obs.MISSING_DAMAGE}
    assert result["clear_a_room"]["damage_taken_per_episode"] == {"not_measured": obs.MISSING_DAMAGE}


def test_take_cover_and_suppression_are_counted_when_the_fields_exist() -> None:
    steps = 40
    damage = np.zeros((steps, 2))
    damage[10, 0] = 5.0
    suppressed = np.zeros((steps, 2), bool)
    suppressed[10:20, 0] = True
    leaves = _rec(sight=[(5, 12, 1, 0)], damage=damage, suppressed=suppressed)
    stays = _rec(sight=[(5, 38, 1, 0)], damage=damage, suppressed=suppressed)
    result = _counted(leaves, stays)
    assert result["take_cover"] == {"damage_events": 2, "left_sight_within_window": 1, "share": 0.5}
    assert result["suppression_response"]["seconds_suppressed_per_episode"] == pytest.approx(1.0)
    assert result["suppression_response"]["left_sight_while_suppressed"] == 1


def test_a_round_with_no_cases_reports_no_share() -> None:
    assert _counted(_rec())["engage"]["share"] is None


def test_counts_are_the_same_in_any_order_of_calling() -> None:
    a, b = Counts(), Counts()
    first, second = _rec(sight=[(5, 30, 0, 1)], fired=[8]), _rec(sight=[(3, 9, 1, 0)])
    for rec in (first, second):
        obs.count_round(a, rec)
    for rec in (second, first):
        obs.count_round(b, rec)
    assert obs.observations(a) == obs.observations(b)
