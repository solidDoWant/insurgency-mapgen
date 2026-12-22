"""The exam observations of level 1, counted from small hand-built rounds."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim import level1observations as obs
from mapgen.sim.level1intent import IntentTrace, alert, path_errors
from mapgen.sim.level1observations import Counts, Recording


def _rec(
    steps: int = 40,
    *,
    goal: str = "hold",
    area: int = 7,
    sight: list[tuple[int, int, int, int]] = (),  # ty: ignore[invalid-parameter-default]
    fired: list[int] = (),  # ty: ignore[invalid-parameter-default]
    reloads: list[int] = (),  # ty: ignore[invalid-parameter-default]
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


def _with(rec: Recording, **fields: Any) -> Recording:
    return replace(rec, **fields)


def test_unmeasured_removed_tactics_name_their_missing_field() -> None:
    result = _counted(_rec())
    assert result["misses"] == {"not_measured": obs.MISSING_HITS}
    assert result["grenade_landing"] == {"not_measured": obs.MISSING_THROW_DETAIL}
    assert result["intent_error"] == {"not_measured": obs.MISSING_INTENT}


def test_misses_count_rounds_from_the_shot_counter_not_firing_steps() -> None:
    rounds = np.zeros((40, 2), int)
    hits = np.zeros((40, 2), int)
    rounds[10, 0], rounds[11, 0] = 3, 1  # a full-auto step fires 3 rounds
    hits[10, 0] = 1
    rounds[10, 1], hits[10, 1] = 9, 9  # the enemy's rounds are not the learner's
    rec = _with(_rec(), rounds=rounds, hits=hits)
    assert _counted(rec)["misses"] == {"rounds_fired": 4, "rounds_hit": 1, "share_missed": 0.75}


def test_an_entry_is_measured_only_when_every_round_had_its_fields() -> None:
    full = _with(_rec(), rounds=np.ones((40, 2), int), hits=np.zeros((40, 2), int))
    assert _counted(full)["misses"]["rounds_fired"] == 40
    assert _counted(full, _rec())["misses"] == {"not_measured": obs.MISSING_HITS}
    assert _counted(_rec(), full)["misses"] == {"not_measured": obs.MISSING_HITS}
    only_hits = _with(_rec(), hits=np.zeros((40, 2), int))
    assert _counted(only_hits)["misses"] == {"not_measured": obs.MISSING_HITS}


def test_exposure_is_the_seconds_in_enemy_sight_and_their_share_of_the_round() -> None:
    result = _counted(_rec(sight=[(5, 15, 1, 0)]))["exposure"]  # 1 s of 4 s
    assert result == {"seconds_in_enemy_sight_per_episode": pytest.approx(1.0), "share_of_seconds": pytest.approx(0.25)}


def test_grenade_landing_weights_the_share_and_the_dwell_by_throws_not_steps() -> None:
    steps = 40
    throws = np.zeros((steps, 2), int)
    throws[5, 0], throws[20, 0] = 2, 1  # two grenades in one step
    throws[8, 1] = 5  # the enemy's throws are not counted
    share = np.zeros((steps, 2))
    share[5, 0], share[20, 0], share[8, 1] = 0.5, 0.25, 1.0
    dwell = np.zeros((steps, 2))
    dwell[5, 0], dwell[20, 0], dwell[8, 1] = 1.0, 4.0, 99.0
    rec = _with(_rec(), throws=throws, throw_share=share, throw_dwell=dwell)
    assert _counted(rec)["grenade_landing"] == {
        "throws": 3,
        "share_at_target": pytest.approx((2 * 0.5 + 0.25) / 3),
        "dwell_seconds_per_throw": pytest.approx((2 * 1.0 + 4.0) / 3),
    }


def test_grenade_landing_needs_both_the_share_and_the_dwell() -> None:
    only_share = _with(_rec(), throw_share=np.zeros((40, 2)))
    only_dwell = _with(_rec(), throw_dwell=np.zeros((40, 2)))
    for rec in (only_share, only_dwell):
        assert _counted(rec)["grenade_landing"] == {"not_measured": obs.MISSING_THROW_DETAIL}


def test_bot_seconds_stop_when_the_bot_dies() -> None:
    result = _counted(_rec(steps=40, dead={0: 10}, sight=[(0, 40, 1, 0)]))["exposure"]
    assert result["share_of_seconds"] == pytest.approx(1.0)  # only the 10 living steps are in both counts


def _trace(steps: int = 10, *, yaw: float = 0.0, offset: float = 0.0) -> IntentTrace:
    """A bot at (50, `offset`) looking along `yaw`, with its route point at (50, 0) and its aim point at (100, 0)."""
    here = np.zeros((steps, 2, 3))
    here[..., 0], here[..., 1] = 50.0, offset
    route = np.zeros((steps, 2, 3))
    route[..., 0] = 50.0
    aim = np.zeros((steps, 2, 3))
    aim[..., 0] = 100.0
    return IntentTrace(here, route, aim, np.full((steps, 2), yaw))


def test_intent_error_is_the_mean_distance_to_the_route_point_and_the_angle_off_the_aim() -> None:
    # From (50, 30) the aim point (100, 0) is 30.96 degrees below the x axis; the view points along +x.
    result = _counted(_with(_rec(steps=10), intent=_trace(offset=30.0)))["intent_error"]
    assert result["path_error"] == pytest.approx(30.0)
    assert result["aim_error"] == pytest.approx(np.degrees(np.arctan2(30.0, 50.0)))
    assert result["path_steps"] == result["aim_steps"] == 10


def test_intent_error_wraps_the_aim_angle_and_skips_dead_bots_and_unordered_steps() -> None:
    trace = _trace(yaw=350.0)  # the aim bearing is 0: 10 degrees off, not 350
    nan = np.full((10, 2, 3), np.nan)
    unordered = IntentTrace(trace.position, nan, nan, trace.view_yaw)
    assert _counted(_with(_rec(steps=10), intent=trace))["intent_error"]["aim_error"] == pytest.approx(10.0)
    result = _counted(_with(_rec(steps=10, dead={0: 5}), intent=trace))["intent_error"]
    assert result["aim_steps"] == 5
    assert _counted(_with(_rec(steps=10), intent=unordered))["intent_error"]["path_error"] is None


def test_alert_raises_over_the_limit_and_above_a_quarter_of_growth_only() -> None:
    limits = {"path_error": 100.0, "aim_error": 5.0}
    assert alert({"path_error": 100.0, "aim_error": 5.0}, limits, None)["alert"] is False
    assert alert({"path_error": 100.1, "aim_error": 5.0}, limits, None) == {
        "alert": True,
        "over_limit": ["path_error"],
        "grown": [],
    }
    before = {"path_error": 80.0, "aim_error": 4.0}
    assert alert({"path_error": 100.0, "aim_error": 5.0}, None, before)["alert"] is False  # exactly 25% up
    assert alert({"path_error": 100.0, "aim_error": 5.1}, None, before) == {
        "alert": True,
        "over_limit": [],
        "grown": ["aim_error"],
    }
    assert alert({"path_error": None, "aim_error": None}, limits, before)["alert"] is False


def test_the_exam_alert_reads_the_limits_and_the_earlier_checkpoint() -> None:
    counts = Counts()
    obs.count_round(counts, _with(_rec(steps=10), intent=_trace(offset=30.0)))
    over = obs.observations(counts, {"path_error": 29.0, "aim_error": 90.0}, None)["intent_error"]
    assert over["over_limit"] == ["path_error"]
    grown = obs.observations(counts, None, {"path_error": 20.0, "aim_error": None})["intent_error"]
    assert grown["grown"] == ["path_error"]
    assert (
        obs.observations(counts, {"path_error": 31.0, "aim_error": 90.0}, {"path_error": 25.0})["intent_error"]["alert"]
        is False
    )


def test_path_error_is_measured_to_the_route_point_at_each_step_in_three_dimensions() -> None:
    trace = _trace(steps=3)
    trace.position[...] = 0.0
    trace.route_point[:, :, 0] = np.array([[0.0], [3.0], [6.0]])  # the route point moves each step
    trace.route_point[:, :, 2] = np.array([[0.0], [4.0], [8.0]])  # and rises: 3-4-5 and 6-8-10 triangles
    errors = path_errors(trace, np.array([[True, False]] * 3))
    np.testing.assert_allclose(errors, [0.0, 5.0, 10.0])


def test_the_miss_share_is_never_below_zero_when_hits_exceed_rounds() -> None:
    rounds = np.zeros((40, 2), int)
    hits = np.zeros((40, 2), int)
    rounds[10, 0], hits[10, 0] = 1, 3  # a pellet round hits three times
    assert _counted(_with(_rec(), rounds=rounds, hits=hits))["misses"]["share_missed"] == 0.0


def test_grenade_landing_and_intent_error_need_every_round_to_have_their_fields() -> None:
    full = _with(
        _rec(steps=10),
        throw_share=np.zeros((10, 2)),
        throw_dwell=np.zeros((10, 2)),
        intent=_trace(),
    )
    bare = _rec(steps=10)
    assert "not_measured" not in _counted(full)["grenade_landing"]
    assert "not_measured" not in _counted(full)["intent_error"]
    for rounds in ((full, bare), (bare, full)):
        result = _counted(*rounds)
        assert result["grenade_landing"] == {"not_measured": obs.MISSING_THROW_DETAIL}
        assert result["intent_error"] == {"not_measured": obs.MISSING_INTENT}
