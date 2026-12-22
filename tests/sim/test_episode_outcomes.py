"""What the exams of the aggregates read from each episode, and the rules that judge it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import aimexam, episodetable, level0env
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT, OUTCOME_TERMS, STAGE_REWARD_TERMS
from mapgen.sim.level0env import LEARNER, Level0Config

DT, STEPS = 0.5, 6


def _steps(*episodes: str) -> np.ndarray[Any, Any]:
    """One column of steps for each text of 0 and 1."""
    return np.array([[c == "1" for c in episode] for episode in episodes]).T


def _played(**info: Any) -> Any:
    nothing = np.zeros((STEPS, 3))
    given = {"reached": nothing > 0, "hit": nothing > 0, "damage": nothing, "taken": None} | info
    fields = {"reload_asked": None, "reload_running": None} | given
    return SimpleNamespace(info=SimpleNamespace(**fields), rewards=nothing, lengths=np.array([6, 6, 4]))


def test_an_arrival_counts_its_time_and_a_bot_that_never_arrives_the_whole_episode() -> None:
    found = episodetable.outcomes(_played(reached=_steps("001111", "000000", "000001")), DT)
    # The third episode is over before the step it would arrive in.
    np.testing.assert_array_equal(found["reach_rate"], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(found["time_to_goal"], [1.5, 3.0, 2.0])


def test_an_ordered_reload_takes_from_the_order_to_its_end() -> None:
    asked = _steps("010000", "010000", "000000")
    running = _steps("001100", "001111", "110000")
    seconds = episodetable.outcomes(_played(reload_asked=asked, reload_running=running), DT)["reload_seconds"]
    # Over at the fifth step; never over; never ordered.
    np.testing.assert_array_equal(seconds, [2.0, 2.5, np.nan])


def test_the_batches_of_an_exam_join_into_one_table_with_their_groups() -> None:
    near = np.array([True, False])
    parts = {
        "static": ({"health_removed": np.array([10.0, 30.0])}, {"close": near}),
        # A target asked to stand above the bot, in a room with no floor above.
        "above": ({"health_removed": np.array([50.0, 70.0])}, {"close": ~near, "above": near}),
    }
    found = episodetable.scores(episodetable.joined(parts))
    assert found["health_removed"] == 40.0
    assert found["health_removed_static"] == 20.0
    assert found["health_removed_above"] == 50.0
    assert found["episodes_above"] == 1.0
    assert found["health_removed_close"] == 40.0


def test_a_split_reports_the_two_bots_their_paired_error_and_no_table() -> None:
    def bot(*removed: float) -> dict[str, Any]:
        reload_seconds = np.array([1.0, np.nan, 2.0])
        table = {"health_removed": np.array(removed), "reload_seconds": reload_seconds}, {}
        return episodetable.with_table({"hit_rate": 0.5}, table)

    split = episodetable.split_entry(bot(10, 20, 30), bot(20, 30, 40), bot(10, 20, 36))
    assert split["policy"] == {"hit_rate": 0.5, "health_removed": 20.0, "reload_seconds": 1.5, "episodes_reload": 2.0}
    assert split["scripted"]["health_removed"] == 30.0
    # The learner is 10 behind in each episode, however much the episodes differ from each other.
    assert split["se"]["health_removed"] == 0.0
    assert split["spread"]["health_removed"] == pytest.approx(2.0)


def test_the_bar_of_the_aim_exam_is_the_better_of_its_two_references() -> None:
    """A learner that removes less health from moving targets than the bot that walks and fires fails, although it beats
    the one that stops to aim. At static targets the stopping bot sets the bar."""
    moving = np.arange(400) < 200

    def bot(at_static: float, at_moving: float, *, noise: float = 0.0) -> dict[str, Any]:
        removed = np.where(moving, at_moving, at_static) + noise * np.where(np.arange(400) % 2, 1.0, -1.0)
        # The same episodes by range: half of each kind is close.
        groups = {"static": ~moving, "moving": moving, "close": np.arange(400) % 4 < 2}
        return episodetable.with_table({"hit_rate": 0.5}, ({"health_removed": removed}, groups))

    def verdicts(learner: dict[str, Any]) -> dict[str, bool]:
        reference = aimexam.benchmark(bot(50.0, 40.0), bot(30.0, 60.0, noise=8.0))
        split = episodetable.split_entry(learner, reference, learner)
        assert split["scripted"]["health_removed_static"] == 50.0
        assert split["scripted"]["health_removed_moving"] == 60.0
        assert split["scripted"]["health_removed_close"] == 45.0
        # Each error is paired with the bot that sets the bar: only the walking one is uneven here.
        assert split["se"]["health_removed_static"] == 0.0
        assert split["se"]["health_removed_moving"] == pytest.approx(8.0 / 200**0.5, rel=0.01)
        assert not {episodetable.TABLE, episodetable.BARS} & set(split["scripted"])
        rules = LEVEL0_AIM.rule_results({"training": split, "holdout": split}, None)
        return {
            r["metric"]: r["ok"] for r in rules if r["metric"] in {"health_removed_static", "health_removed_moving"}
        }

    assert verdicts(bot(50.0, 45.0)) == {"health_removed_static": True, "health_removed_moving": False}
    assert verdicts(bot(45.0, 60.0)) == {"health_removed_static": False, "health_removed_moving": True}
    assert verdicts(bot(50.0, 60.0)) == {"health_removed_static": True, "health_removed_moving": True}


# The outcome that pays for each number an aggregate is judged on. A reload that ends late costs the hits it delays.
PAID_BY = {
    "health_removed": "hit",
    "reach_rate": "goal",
    "time_to_goal": "time",
    "reload_seconds": "hit",
    "bad_reload_seconds": "hit",
    "return": "hit",
}


@pytest.mark.parametrize("stage", [LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT], ids=lambda s: s.name)
def test_an_aggregate_is_paid_for_what_it_is_judged_on(stage: Any) -> None:
    paid = set(STAGE_REWARD_TERMS[stage.name])
    assert paid <= set(OUTCOME_TERMS)
    judged = {next(term for name, term in PAID_BY.items() if rule.metric.startswith(name)) for rule in stage.rules}
    # Health lost to the target's own fire is paid only where it fires.
    assert judged == paid - {"taken"}


def test_a_move_and_shoot_order_points_along_the_route_and_not_at_the_far_goal() -> None:
    config = Level0Config(batch=32, map_seeds=1, orders=True, order_stage="move-and-shoot", rays=0)
    state, _ = level0env.reset(jax.random.key(2), config)
    assert np.asarray(state.route_order).all()
    point, goal, start = (
        np.asarray(a) for a in (state.order.move_point, state.goal, state.motors.position[:, LEARNER])
    )
    nearer = np.linalg.norm(point - start, axis=-1) < np.linalg.norm(goal - start, axis=-1) - 1.0
    assert nearer.mean() > 0.5
    # It also aims and fires.
    assert np.asarray(state.order.has_aim_point).all()
