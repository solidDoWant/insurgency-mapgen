"""The move-and-shoot exam's reload timing rule and the shots the aim exam counts, under the full gun model."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import aimexam, shootexam
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, reset, rollout, scripted_policy, step
from mapgen.sim.level0exam import SETTINGS
from mapgen.sim.level0guns import DEFAULT_WEAPON

CONFIG = Level0Config(batch=32, episode_seconds=12.0, guns="full", start_rounds=1.0, min_sight_share=0.5)


def _learner(reload: bool, fire: bool) -> Any:
    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        base = scripted_policy(obs, key)
        return base._replace(reload=jnp.full_like(base.reload, reload), fire=jnp.full_like(base.fire, fire))

    return policy


def _bad_seconds(policy: Any) -> float:
    return shootexam.reload_scores(rollout(jax.random.key(1), CONFIG, policy), CONFIG.dt)["bad_reload_seconds"]


def test_a_learner_that_reloads_with_rounds_left_and_the_enemy_in_sight_is_timed_badly() -> None:
    assert _bad_seconds(_learner(reload=True, fire=False)) > 0.0


def test_a_learner_that_never_reloads_or_fires_is_timed_well() -> None:
    assert _bad_seconds(_learner(reload=False, fire=False)) == 0.0


def test_a_learner_that_runs_dry_with_the_enemy_in_sight_is_timed_badly() -> None:
    # A gun held on the trigger starts its empty reload by itself, so it stays dry only once its spare magazines
    # are spent: the episode is long enough for the rifle to spend them all.
    gun = GUNS[DEFAULT_WEAPON]
    cycle, empty, magazine, spares = gun.cycle, gun.empty, gun.magazine, gun.spares
    assert cycle is not None
    assert empty is not None
    assert magazine is not None
    assert spares is not None
    firing = magazine * (spares + 1) * cycle + spares * empty
    config = replace(CONFIG, episode_seconds=math.ceil(firing * 1.25))
    played = rollout(jax.random.key(1), config, _learner(reload=False, fire=True))
    spent = np.asarray(played.observations.magazines) == 0
    assert spent.any(axis=0).all()
    bad = np.asarray(played.info.bad_reload)
    assert (bad * spent).sum() > 1.0


def _dry_seconds(has_target: bool, reload: bool = True) -> float:
    state, obs = reset(jax.random.key(2), CONFIG)
    state = state._replace(
        gun={**state.gun, "clip": jnp.zeros_like(state.gun["clip"])},
        has_target=jnp.full_like(state.has_target, has_target),
    )
    bad = 0.0
    for k in jax.random.split(jax.random.key(3), 6):
        result = step(state, _learner(reload=reload, fire=False)(obs, k))
        bad += float(np.asarray(result.info.bad_reload).sum())
        state, obs = result.state, result.observation
    return float(bad)


def test_a_learner_that_reloads_when_dry_is_timed_well_and_one_that_stays_dry_in_sight_is_not() -> None:
    # The decision noise can hold the reload back a step, and a gun with no magazine left stays dry: both count.
    dry = _dry_seconds(has_target=True, reload=False)
    assert dry > 0.0
    assert _dry_seconds(has_target=True) < 0.25 * dry
    assert _dry_seconds(has_target=False, reload=False) == 0.0


def test_the_reload_timing_rule_fails_a_policy_that_is_worse_than_the_scripted_value() -> None:
    def results(value: float) -> dict[str, Any]:
        return {s: {"bad_reload_seconds": value, "hit_rate_in_sight": 1.0} for s in SETTINGS}

    def rule(policy: float, bench: float) -> dict[str, bool]:
        both = {"policy": results(policy), "benchmark": results(bench), "warm_start": results(0.0)}
        for side in both.values():
            for cell in side.values():
                cell.update({"path_error": 0.0, "return": 0.0})
        return shootexam._rules(both)["bad_reload_seconds"]  # type: ignore[no-any-return]

    assert all(rule(1.0, 1.0).values())
    assert not any(rule(1.1, 1.0).values())


def test_the_stage_reports_the_reload_timing_rule_against_the_scripted_controller() -> None:
    rule = next(r for r in LEVEL0_MOVE_AND_SHOOT.as_json()["rules"] if r["metric"] == "bad_reload_seconds")  # type: ignore[attr-defined]
    assert rule["reference"] == "scripted"
    assert rule["gate"] is False  # a process diagnostic: shown, never gating
    assert "bad_reload_seconds" not in [r["metric"] for r in LEVEL0_AIM.as_json()["rules"]]  # type: ignore[attr-defined]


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


# Every knob at its best: the bot hits what it shoots at as well as the gun lets it.
SHARP = replace(
    CONFIG,
    knob_ranges={
        "reaction_time": (0.15, 0.15),
        "aim_spread": (0.0, 0.0),
        "tracking_lag": (0.05, 0.05),
        "decision_noise": (0.0, 0.0),
    },
)


def _seconds(config: Level0Config, policy: Any) -> float:
    return shootexam.reload_scores(rollout(jax.random.key(1), config, policy), config.dt)["bad_reload_seconds"]


def _sharp_shooter(obs: Observation, key: jax.Array) -> IntentArrays:
    """Fires only with the target in sight and reloads only once its count says the clip is empty."""
    base = scripted_policy(obs, key)
    return base._replace(fire=jnp.asarray(obs.target_visible, jnp.bool_))


def test_a_bot_that_keeps_hitting_and_reloads_only_when_empty_is_timed_no_worse_than_the_scripted_bot() -> None:
    # It empties its clips with the target in sight, so it makes every reload in sight.
    sharp = _seconds(SHARP, _sharp_shooter)
    assert sharp <= _seconds(SHARP, scripted_policy) + SHARP.dt
    # Its reloads in sight cost it next to nothing: a reload of the default weapon takes seconds, and a clip lasts
    # a few seconds of fire, so counting those reloads would cost it a large share of the episode.
    assert sharp <= 0.01 * SHARP.episode_seconds


def _half_clip_reloader(obs: Observation, key: jax.Array) -> IntentArrays:
    base = _sharp_shooter(obs, key)
    half = (obs.ammo_estimate > 0.5) & (obs.ammo_estimate <= 15.0) & jnp.asarray(obs.target_visible, jnp.bool_)
    return base._replace(reload=half)


def test_a_reload_with_half_a_clip_and_the_enemy_in_sight_is_still_counted() -> None:
    assert _seconds(SHARP, _half_clip_reloader) > _seconds(SHARP, _sharp_shooter) + 0.5


def _looking_away(policy: Any) -> Any:
    def turned(obs: Observation, key: jax.Array) -> IntentArrays:
        base: IntentArrays = policy(obs, key)
        away = 2.0 * obs.position - obs.target_position  # the point behind the bot, seen from the target
        return base._replace(
            aim_at=jnp.full_like(base.aim_at, -1), has_aim_point=jnp.ones_like(base.has_aim_point), aim_point=away
        )

    return turned


def test_turning_away_from_a_visible_target_does_not_change_the_reload_timing() -> None:
    facing = _learner(reload=True, fire=False)
    assert _seconds(SHARP, _looking_away(facing)) == _seconds(SHARP, facing) > 0.0
