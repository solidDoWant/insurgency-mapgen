"""The level-0 exam: benchmarks, skill settings, monotonicity, the inference budget and determinism."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from mapgen.sim import level0exam
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.level0env import KNOBS, Level0Config, Observation, scripted_policy
from mapgen.sim.micromaps import is_holdout

TRAINING = Level0Config(episode_seconds=2.0, map_seeds=2)
BATCH = 16
BUDGET_OK = 0.5


def _route_following(obs: Observation, key: jax.Array) -> IntentArrays:
    """Scripted aim and fire, but walks to where the route says the agent should be now."""
    return scripted_policy(obs, key)._replace(move_point=obs.route_point)


def _fires_three_steps_in_four(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted controller holding fire one step in four."""
    step = jnp.round(obs.time / 0.1).astype(jnp.int32)
    return scripted_policy(obs, key)._replace(fire=step % 4 != 0)


def _never_fires(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


def _fires_only_for_slow_reactions(obs: Observation, key: jax.Array) -> IntentArrays:
    """Route-following, but fires only when the reaction time knob is high: worse at high skill."""
    slow = obs.knobs[:, KNOBS.index("reaction_time")] > 0.5
    return _route_following(obs, key)._replace(fire=slow)


def _stands_still(obs: Observation, key: jax.Array) -> IntentArrays:
    return idle_intents(obs.time.shape[0])


def _exam(
    policy: Any, benchmark: Any = _fires_three_steps_in_four, p99: float = BUDGET_OK, warm_start: Any = _never_fires
) -> dict[str, Any]:
    return level0exam.run(
        policy,
        benchmark=benchmark,
        warm_start=warm_start,
        inference_p99_ms=p99,
        training=TRAINING,
        batch=BATCH,
    )


def test_a_policy_that_beats_the_benchmark_at_every_setting_within_budget_passes() -> None:
    report = _exam(_route_following)
    assert report["passed"]
    assert report["monotone"]
    assert all(report["beats_warm_start"].values())
    assert all(report["meets_benchmark"].values())
    assert report["inference"]["within_budget"]


def test_the_scripted_controller_at_a_worse_setting_than_the_benchmark_does_not_pass() -> None:
    report = _exam(_fires_three_steps_in_four, benchmark=scripted_policy, warm_start=_stands_still)
    assert not report["passed"]
    assert not any(report["meets_benchmark"].values())


def test_a_policy_better_at_low_skill_than_at_high_skill_fails_on_monotonicity() -> None:
    report = _exam(_fires_only_for_slow_reactions)
    assert not report["monotone"]
    assert not report["passed"]


def test_a_policy_that_does_not_beat_the_warm_start_does_not_pass() -> None:
    report = level0exam.run(
        _route_following,
        benchmark=_fires_three_steps_in_four,
        warm_start=_route_following,
        inference_p99_ms=BUDGET_OK,
        training=TRAINING,
        batch=BATCH,
    )
    assert not any(report["beats_warm_start"].values())
    assert not report["passed"]


def test_the_inference_budget_fails_at_two_milliseconds_and_passes_just_under() -> None:
    assert _exam(_route_following, p99=1.999)["passed"]
    over = _exam(_route_following, p99=2.0)
    assert not over["inference"]["within_budget"]
    assert not over["passed"]


def test_two_exams_with_the_same_policy_and_seed_give_the_same_bytes() -> None:
    first = level0exam.report_bytes(_exam(_route_following))
    second = level0exam.report_bytes(_exam(_route_following))
    assert first == second
    assert json.loads(first)["schema_version"] == level0exam.SCHEMA_VERSION


def test_the_exam_plays_hold_out_maps_only_in_the_training_stage() -> None:
    for setting in level0exam.SETTINGS:
        config = level0exam.exam_config(TRAINING, setting, BATCH)
        assert config.holdout
        assert config.stage == TRAINING.stage
        assert config.maps()
        assert all(is_holdout(m.name) for m in config.maps())
    report = _exam(_route_following)
    assert report["maps"]
    assert all(is_holdout(name) for name in report["maps"])


def test_skill_settings_pin_knobs_to_the_worst_middle_and_best_of_the_training_range() -> None:
    for name, (low, high) in TRAINING.knob_ranges.items():
        assert level0exam.exam_config(TRAINING, "low", 1).knob_ranges[name] == (high, high)
        assert level0exam.exam_config(TRAINING, "high", 1).knob_ranges[name] == (low, low)
        assert level0exam.exam_config(TRAINING, "mid", 1).knob_ranges[name] == ((low + high) / 2,) * 2
        assert level0exam.exam_config(TRAINING, "mixed", 1).knob_ranges[name] == (low, high)


def test_the_card_line_says_the_hit_rate_in_plain_words(tmp_path: Path) -> None:
    report = _exam(_route_following)
    mixed = report["results"]["policy"]["mixed"]["hit_rate"]
    lines = level0exam.card_lines(report)
    assert lines[0].startswith(f"aim: hits {round(100 * mixed)}% of moving targets at human reaction times, was 0%")
    path = level0exam.write(report, tmp_path)
    assert path.name == level0exam.RESULTS_NAME
    assert path.read_bytes() == level0exam.report_bytes(report)
