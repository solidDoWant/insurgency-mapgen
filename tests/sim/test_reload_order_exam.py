"""The move-and-shoot exam grades how long an ordered reload takes to run to its end."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from mapgen.sim import shootexam
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, rollout, scripted_policy
from mapgen.sim.level0exam import SETTINGS

CONFIG = Level0Config(
    batch=32, episode_seconds=12.0, guns="full", start_rounds=0.5, orders=True, order_stage="move-and-shoot"
)
LATE_STEPS = 10


def _follows_the_order(obs: Observation, key: Array) -> IntentArrays:
    base = scripted_policy(obs, key)
    assert obs.order is not None
    return base._replace(reload=obs.order.reload, fire=jnp.zeros_like(base.fire))


def _never_reloads(obs: Observation, key: Array) -> IntentArrays:
    base = scripted_policy(obs, key)
    return base._replace(reload=jnp.zeros_like(base.reload), fire=jnp.zeros_like(base.fire))


def _reloads_late(obs: Observation, key: Array) -> IntentArrays:
    base = scripted_policy(obs, key)
    assert obs.order is not None
    late = obs.time >= LATE_STEPS * CONFIG.dt
    return base._replace(reload=obs.order.reload & late, fire=jnp.zeros_like(base.fire))


def _scores(policy: object) -> dict[str, float]:
    played = rollout(jax.random.key(1), CONFIG, policy)  # type: ignore[arg-type]
    return shootexam.reload_order_scores(played, CONFIG.dt)


def test_a_policy_that_follows_a_reload_order_finishes_it_in_the_guns_reload_time() -> None:
    scores = _scores(_follows_the_order)
    assert scores["reload_order_done"] >= 0.4
    assert 1.0 <= scores["reload_order_seconds"] <= 4.5


def test_a_policy_that_never_reloads_has_no_ordered_reload_done() -> None:
    assert _scores(_never_reloads)["reload_order_done"] == 0.0


def test_a_policy_that_reloads_late_takes_longer_by_its_delay() -> None:
    on_time, late = _scores(_follows_the_order), _scores(_reloads_late)
    assert late["reload_order_seconds"] - on_time["reload_order_seconds"] >= (LATE_STEPS - 1) * CONFIG.dt


@pytest.mark.parametrize("breaker", [_never_reloads, _reloads_late], ids=["never", "late"])
def test_the_exam_rule_fails_a_policy_that_ignores_or_delays_the_ordered_reload(breaker: object) -> None:
    other = {"hit_rate_in_sight": 0.5, "path_error": 1.0, "return": 1.0}
    results = {
        "policy": {s: {**other, **_scores(breaker)} for s in SETTINGS},
        "benchmark": {s: {**other, **_scores(_follows_the_order)} for s in SETTINGS},
    }
    rules = shootexam._rules({**results, "warm_start": results["benchmark"]})
    assert not any(rules["reload_order"].values())
    assert np.isfinite(results["benchmark"]["mid"]["reload_order_seconds"])
