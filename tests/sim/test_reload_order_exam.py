"""The move-and-shoot exam grades whether an ordered reload runs to its end, and how long it takes. Level 0 has no
reload of its own: the order's reload reaches the gun whatever the policy asks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from mapgen.sim import shootexam
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, rollout, scripted_policy
from mapgen.sim.level0exam import SETTINGS

CONFIG = Level0Config(
    batch=32, episode_seconds=12.0, guns="full", start_rounds=0.5, orders=True, order_stage="move-and-shoot"
)


def _fires_every_step(obs: Observation, key: Array) -> IntentArrays:
    """Holds the trigger, so every gun runs dry and the order asks for a reload."""
    base = scripted_policy(obs, key)
    return base._replace(fire=jnp.ones_like(base.fire))


def _never_asks(obs: Observation, key: Array) -> IntentArrays:
    """Holds the trigger and never asks for a reload with its own intent."""
    base = _fires_every_step(obs, key)
    return base._replace(reload=jnp.zeros_like(base.reload))


def _scores(policy: object) -> dict[str, float]:
    played = rollout(jax.random.key(1), CONFIG, policy)  # type: ignore[arg-type]
    return shootexam.reload_order_scores(played, CONFIG.dt)


def test_an_ordered_reload_runs_to_its_end_in_the_guns_reload_time() -> None:
    scores = _scores(_fires_every_step)
    assert scores["reload_order_done"] >= 0.4
    assert 1.0 <= scores["reload_order_seconds"] <= 4.5


def test_a_policy_cannot_drop_the_ordered_reload() -> None:
    assert _scores(_never_asks) == _scores(_fires_every_step)


def test_the_exam_rule_fails_an_ordered_reload_left_undone_or_late() -> None:
    other = {"hit_rate_in_sight": 0.5, "path_error": 1.0, "return": 1.0}
    bench = {**other, **_scores(_fires_every_step)}
    assert np.isfinite(bench["reload_order_seconds"])
    for broken in (
        {**bench, "reload_order_done": 0.0},
        {**bench, "reload_order_seconds": bench["reload_order_seconds"] + 2 * shootexam.RELOAD_MARGIN},
    ):
        results = {"policy": dict.fromkeys(SETTINGS, broken), "benchmark": dict.fromkeys(SETTINGS, bench)}
        rules = shootexam._rules({**results, "warm_start": results["benchmark"]})
        assert not any(rules["reload_order"].values())
