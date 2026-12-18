"""The positional exam orders a peek with its hold, grades whether the policy carried it out, and limits the time in
the target's sight after the hold."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import positionalexam
from mapgen.sim.curriculum import LEVEL0_POSITIONAL
from mapgen.sim.jaxmotor import NO_PRIMITIVE, PEEK, IntentArrays, idle_intents, motor_state
from mapgen.sim.jaxmotor import motor_step as _motor_step
from mapgen.sim.level0env import Level0Config, Observation
from mapgen.sim.level0orderinput import PRIMITIVE_HOLDS
from mapgen.sim.motorconstants import PEEK_OFFSET
from mapgen.sim.movement import CROUCH_RUN_SPEED, CROUCH_WALK_SPEED, RUN_SPEED, WALK_SPEED
from mapgen.sim.positionalexam import scripted_positional
from tests.sim.test_positionalexam import _fast_knobs, _training

pytestmark = [pytest.mark.usefixtures("free_compiled_loops_each_test"), pytest.mark.xdist_group("positionalexam")]


def _ordered(**changes: object) -> Level0Config:
    return replace(_training(knob_ranges=_fast_knobs()), orders=True, order_stage="positional", **changes)  # type: ignore[arg-type]


def _walks_in(obs: Observation, key: jax.Array) -> IntentArrays:
    """Never peeks: walks to the opening and stands there."""
    return scripted_positional(obs, key)._replace(primitive=jnp.zeros(obs.time.shape[0], jnp.int32))


def _stays_out(obs: Observation, key: jax.Array) -> IntentArrays:
    """Peeks for the ordered hold, then walks into the opening and stays: it overstays its hold."""
    base = scripted_positional(obs, key)
    assert obs.order is not None
    over = obs.time > obs.order.primitive_hold + PEEK_OFFSET / jnp.maximum(obs.order.speed, 1.0) + 0.5
    return base._replace(primitive=jnp.where(over, 0, base.primitive).astype(jnp.int32))


def _reissues(obs: Observation, key: jax.Array) -> IntentArrays:
    """Orders the peek again every step toward a new point, so it restarts before its hold ends."""
    base = scripted_positional(obs, key)
    wobble = jnp.stack([jnp.sin(obs.time * 40.0) * 3.0, jnp.zeros_like(obs.time), jnp.zeros_like(obs.time)], axis=-1)
    return base._replace(primitive_point=base.primitive_point + wobble)


@functools.cache
def _sight(policy: Any, hold: float, speed: float, crouch: bool) -> dict[str, Any]:
    return positionalexam.sight_after_hold(policy, _ordered(), hold=hold, speed=speed, crouch=crouch, batch=16, seed=3)


@pytest.mark.parametrize(
    ("speed", "limit"),
    [
        (WALK_SPEED, PEEK_OFFSET / WALK_SPEED + 0.1),
        (RUN_SPEED, PEEK_OFFSET / RUN_SPEED + 0.1),
        (CROUCH_WALK_SPEED, PEEK_OFFSET / CROUCH_WALK_SPEED + 0.1),
        (CROUCH_RUN_SPEED, PEEK_OFFSET / CROUCH_RUN_SPEED + 0.1),
    ],
)
def test_the_limit_is_the_way_back_at_the_gait_speed_plus_one_step(speed: float, limit: float) -> None:
    assert positionalexam.sight_limit(speed) == pytest.approx(limit)


def test_a_longer_hold_keeps_the_peeking_bot_in_the_open_longer() -> None:
    short = _sight(scripted_positional, PRIMITIVE_HOLDS[0], RUN_SPEED, False)["total_seconds"]
    long = _sight(scripted_positional, PRIMITIVE_HOLDS[-1], RUN_SPEED, False)["total_seconds"]
    assert long > short + 2.0


@pytest.mark.parametrize(("name", "speed", "crouch"), positionalexam.GAITS)
@pytest.mark.parametrize("hold", PRIMITIVE_HOLDS)
def test_the_scripted_bot_carries_out_every_ordered_hold_within_the_limit(
    name: str, speed: float, crouch: bool, hold: float
) -> None:
    row = _sight(scripted_positional, hold, speed, crouch)
    assert row["done_rate"] == 1.0
    assert row["over_limit_share"] == 0.0
    assert row["max_seconds"] <= positionalexam.sight_limit(speed)


def test_a_bot_that_never_peeks_fails_the_order_instead_of_scoring_zero() -> None:
    row = _sight(_walks_in, PRIMITIVE_HOLDS[0], RUN_SPEED, False)
    assert row["done_rate"] == 0.0
    assert row["over_limit_share"] == 1.0


def test_a_bot_that_restarts_its_peek_before_the_hold_ends_fails_the_order() -> None:
    row = _sight(_reissues, PRIMITIVE_HOLDS[-1], RUN_SPEED, False)
    assert row["done_rate"] < 1.0
    assert row["over_limit_share"] > 0.0


def test_a_bot_that_overstays_its_hold_goes_over_the_limit() -> None:
    row = _sight(_stays_out, PRIMITIVE_HOLDS[0], RUN_SPEED, False)
    assert row["max_seconds"] > positionalexam.sight_limit(RUN_SPEED)
    assert row["over_limit_share"] > 0.0


def test_the_ordered_gait_and_stance_reach_the_policy_and_the_motor() -> None:
    slow = _sight(scripted_positional, PRIMITIVE_HOLDS[0], CROUCH_WALK_SPEED, True)
    fast = _sight(scripted_positional, PRIMITIVE_HOLDS[0], RUN_SPEED, False)
    assert slow["limit_seconds"] > fast["limit_seconds"]
    assert slow["total_seconds"] != fast["total_seconds"]


def test_the_exam_rule_fails_a_bot_that_overstays_and_passes_the_scripted_one() -> None:
    training = _ordered()
    report = positionalexam.run(
        _stays_out, benchmark=scripted_positional, warm_start=scripted_positional, training=training, batch=8
    )
    assert not any(report["within_hold_limit"].values())
    assert not report["passed"]
    ok = positionalexam.run(
        scripted_positional, benchmark=scripted_positional, warm_start=scripted_positional, training=training, batch=8
    )
    assert all(ok["within_hold_limit"].values())
    assert set(ok["time_in_sight_after_hold"]) == {name for name, _, _ in positionalexam.GAITS}


def test_the_exam_reports_the_hold_as_not_measured_without_orders() -> None:
    report = positionalexam.run(
        scripted_positional,
        benchmark=scripted_positional,
        warm_start=scripted_positional,
        training=_training(knob_ranges=_fast_knobs()),
        batch=8,
    )
    assert report["time_in_sight_after_hold"] == "not measured"
    assert "within_hold_limit" not in report


def test_a_new_hold_restarts_the_peek_and_a_repeated_one_does_not() -> None:
    state = motor_state((0.0, 0.0, 0.0))
    intent = jax.tree.map(lambda x: x[0], idle_intents(1))._replace(
        primitive=jnp.int32(PEEK), primitive_point=jnp.asarray([300.0, 0.0, 0.0], jnp.float32)
    )
    table, present = np.zeros((5, 3), np.float32), np.zeros(5, bool)
    walk_to = jnp.zeros(3, jnp.float32)

    def step(s: Any, now: float, hold: float) -> Any:
        return _motor_step(s, intent, now, 0.1, table, present, walk_to, False, jax.random.key(1), peek_hold=hold)

    first = step(state, 0.0, 1.0)
    again = step(first, 0.1, 1.0)
    assert float(again.primitive_since) == float(first.primitive_since)
    changed = step(again, 0.2, 2.0)
    assert float(changed.primitive_since) == pytest.approx(0.2)
    assert int(changed.primitive) == PEEK
    assert int(idle_intents(1).primitive[0]) == NO_PRIMITIVE


def _exam_with(over: float | None) -> dict[str, Any]:
    policy: dict[str, float] = {}
    if over is not None:
        policy = {f"sight_after_hold_over_limit_{gait}": over for gait in positionalexam_gaits()}
        policy["sight_after_hold_episodes"] = 64.0
    return {"holdout": {"policy": policy, "scripted": {}}}


def positionalexam_gaits() -> tuple[str, ...]:
    return tuple(name for name, _, _ in positionalexam.GAITS)


def _hold_rules(over: float | None) -> list[dict[str, Any]]:
    results = LEVEL0_POSITIONAL.rule_results(_exam_with(over), None)
    return [r for r in results if str(r["metric"]).startswith("sight_after_hold_over_limit_")]


def test_the_curriculum_gate_fails_a_stage_with_peeks_over_the_limit() -> None:
    rules = _hold_rules(0.25)
    assert {r["metric"] for r in rules} == {f"sight_after_hold_over_limit_{g}" for g in positionalexam_gaits()}
    assert all(r["status"] == "measured" and not r["ok"] for r in rules)


def test_the_curriculum_gate_passes_a_stage_whose_peeks_are_all_within_the_limit() -> None:
    assert all(r["status"] == "measured" and r["ok"] for r in _hold_rules(0.0))


def test_the_curriculum_gate_leaves_the_hold_rules_unmeasured_without_orders() -> None:
    assert all(r["status"] == "not_measured" for r in _hold_rules(None))


def test_the_stage_metrics_name_each_gait_and_count_the_episodes() -> None:
    scores = positionalexam.gait_scores(scripted_positional, _ordered(), 4, 3)
    assert set(scores) == {
        *(f"sight_after_hold_over_limit_{g}" for g in positionalexam_gaits()),
        "sight_after_hold_episodes",
    }
    assert scores["sight_after_hold_episodes"] == 4 * len(PRIMITIVE_HOLDS) * len(positionalexam.GAITS)
    assert all(v == 0.0 for k, v in scores.items() if k.endswith(positionalexam_gaits()))


def _wrong_side(obs: Observation, key: jax.Array) -> IntentArrays:
    """Carries out the order except that it peeks the opposite side."""
    base = scripted_positional(obs, key)
    return base._replace(primitive_side=-base.primitive_side)


def test_a_bot_that_peeks_the_wrong_side_fails_the_order() -> None:
    row = _sight(_wrong_side, PRIMITIVE_HOLDS[0], RUN_SPEED, False)
    assert row["done_rate"] == 0.0
    assert row["over_limit_share"] == 1.0


def test_a_chain_of_peeks_each_restarted_just_before_its_hold_ends_fails_the_order() -> None:
    dt, out, hold = 0.1, 0.5, 1.0
    steps = 100
    first = np.arange(steps)
    # Peeks start at 0, 1.4, 2.8, ... and each is restarted 0.1 s before its hold (out + hold = 1.5 s) ends.
    since = np.floor(first * dt / 1.4) * 1.4
    since = since.astype(float)[:, None]
    shape = (steps, 1)
    done = positionalexam._graded(
        np.ones(shape, bool),
        np.full(shape, PEEK),
        since,
        np.ones(shape, np.int32),
        np.full(shape, hold),
        np.ones(1, np.int32),
        hold,
        out,
        dt,
    )[1]
    assert not done[0]


def test_the_stage_score_runs_the_hold_exam_on_the_holdout_with_orders_on() -> None:
    from mapgen.sim.positionalstage import PositionalEnvironment  # noqa: PLC0415
    from mapgen.sim.trainer import TrainConfig  # noqa: PLC0415

    config = TrainConfig(hidden=8, rollout_episodes=4, exam_episodes=4, exam_rewards=True, orders=True)
    scores = PositionalEnvironment(config)._score(scripted_positional, True, 3)
    assert scores["sight_after_hold_episodes"] == 4 * len(PRIMITIVE_HOLDS) * len(positionalexam.GAITS)
    assert all(f"sight_after_hold_over_limit_{g}" in scores for g in positionalexam_gaits())


def test_a_peek_dropped_before_its_hold_ends_fails_the_order() -> None:
    dt, out, hold = 0.1, 0.2, 4.0
    steps = 100
    kind = np.full((steps, 1), NO_PRIMITIVE)
    kind[:3] = PEEK
    done = positionalexam._graded(
        np.ones((steps, 1), bool),
        kind,
        np.zeros((steps, 1)),
        np.ones((steps, 1), np.int32),
        np.full((steps, 1), hold),
        np.ones(1, np.int32),
        hold,
        out,
        dt,
    )[1]
    assert not done[0]
