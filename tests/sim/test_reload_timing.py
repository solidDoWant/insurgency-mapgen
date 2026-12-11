"""The move-and-shoot exam's reload timing rule and the shots the aim exam counts, under the full gun model."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import aimexam, shootexam
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, reset, rollout, scripted_policy, step
from mapgen.sim.level0exam import SETTINGS

CONFIG = Level0Config(batch=32, episode_seconds=12.0, guns="full", start_rounds=1.0, min_sight_share=0.5)


def _learner(reload: bool, fire: bool) -> Any:
    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        base = scripted_policy(obs, key)
        return base._replace(reload=jnp.full_like(base.reload, reload), fire=jnp.full_like(base.fire, fire))

    return policy


def _bad_seconds(policy: Any) -> float:
    return shootexam.reload_scores(rollout(jax.random.key(1), CONFIG, policy), CONFIG.dt)["reload_at_a_good_time"]


def test_a_learner_that_reloads_with_rounds_left_and_the_enemy_in_sight_is_timed_badly() -> None:
    assert _bad_seconds(_learner(reload=True, fire=False)) > 0.0


def test_a_learner_that_never_reloads_or_fires_is_timed_well() -> None:
    assert _bad_seconds(_learner(reload=False, fire=False)) == 0.0


def test_a_learner_that_runs_dry_with_the_enemy_in_sight_is_timed_badly() -> None:
    assert _bad_seconds(_learner(reload=False, fire=True)) > 0.0


def _dry_seconds(has_target: bool) -> float:
    state, obs = reset(jax.random.key(2), CONFIG)
    state = state._replace(
        gun={**state.gun, "clip": jnp.zeros_like(state.gun["clip"])},
        has_target=jnp.full_like(state.has_target, has_target),
    )
    bad = 0
    for k in jax.random.split(jax.random.key(3), 6):
        result = step(state, _learner(reload=True, fire=False)(obs, k))
        bad += int(np.asarray(result.info.bad_reload).sum())
        state, obs = result.state, result.observation
    return float(bad)


def test_a_learner_that_reloads_when_dry_and_the_enemy_is_out_of_sight_is_timed_well() -> None:
    assert _dry_seconds(has_target=False) == 0.0
    assert _dry_seconds(has_target=True) > 0.0


def test_the_reload_timing_rule_fails_a_policy_that_is_worse_than_the_scripted_value() -> None:
    def results(value: float) -> dict[str, Any]:
        return {s: {"reload_at_a_good_time": value, "hit_rate_in_sight": 1.0} for s in SETTINGS}

    def rule(policy: float, bench: float) -> dict[str, bool]:
        both = {"policy": results(policy), "benchmark": results(bench), "warm_start": results(0.0)}
        for side in both.values():
            for cell in side.values():
                cell.update({"path_error": 0.0, "return": 0.0})
        return shootexam._rules(both)["reload_at_a_good_time"]  # type: ignore[no-any-return]

    assert all(rule(1.0, 1.0).values())
    assert not any(rule(1.1, 1.0).values())


def test_the_stage_reports_the_reload_timing_rule_against_the_scripted_controller() -> None:
    rule = next(r for r in LEVEL0_MOVE_AND_SHOOT.as_json()["rules"] if r["metric"] == "reload_at_a_good_time")  # type: ignore[attr-defined]
    assert rule["reference"] == "scripted"
    assert rule["gate"] is True
    assert "reload_at_a_good_time" not in [r["metric"] for r in LEVEL0_AIM.as_json()["rules"]]  # type: ignore[attr-defined]


def test_the_shots_the_aim_exam_counts_are_rounds_actually_fired() -> None:
    config = Level0Config(batch=8, episode_seconds=6.0, guns="full", start_rounds=1.0, min_sight_share=0.5)
    kinds = jnp.zeros(config.batch, jnp.int32)
    played, trace = aimexam.rollout_with_views(jax.random.key(4), config, _learner(reload=False, fire=True), kinds)
    assert np.array_equal(np.asarray(trace.fire), np.asarray(played.info.shots) > 0)
    assert np.asarray(played.info.shots).sum() < np.asarray(trace.fire).size  # the gun runs dry: not every step fires


def test_the_exam_output_is_byte_identical_across_two_runs() -> None:
    first = shootexam.play_scores(_learner(reload=True, fire=True), CONFIG, 7)
    second = shootexam.play_scores(_learner(reload=True, fire=True), CONFIG, 7)
    assert repr(sorted(first.items())) == repr(sorted(second.items()))
