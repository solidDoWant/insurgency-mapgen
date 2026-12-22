"""The pickup check of level 0: each stage's orders with an item to pick up, on the hold-out maps.

For each stage whose orders can carry a pickup (`STAGES`) the exam draws the stage's orders, adds a
pickup of an item lying on the floor at the episode's goal, and plays the policy for the whole episode. The item is
taken when the game's use search from the bot's eye along its view finds it within `Level0Config.pickup_search`
seconds (the environment's `pickup_done` rule). For each stage the check reports the success rate and the mean seconds
until the item was picked up (the search limit for an episode that never picked it up).

The policy passes a stage when its success rate is no more than `SUCCESS_MARGIN` below the reference policy's, and its
time to pick up is at most `TIME_MARGIN` seconds above it. The reference follows the pickup order: it walks to the
item and looks at it. A policy that ignores the order walks the route and looks at the target, and fails.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import level0env
from mapgen.sim.jaxdrops import ITEM_CENTRE_HEIGHT
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, Observation, Policy
from mapgen.sim.level0exam import ExamError
from mapgen.sim.level0orderinput import STAGES as ORDER_STAGES

# The stages whose orders can carry a pickup. The positional stage's order always holds a primitive, and the pickup
# waits until a primitive ends (the conflict table's pickup + primitive row), so it has nothing to pick up.
STAGES: Final = tuple(s for s in ORDER_STAGES if s != "positional")
SCHEMA_NAME: Final = "pickup_exam"
SCHEMA_VERSION: Final = 1
RESULTS_NAME: Final = "pickup_exam.json"
EXAM_SEED: Final = 20264
DEFAULT_BATCH: Final = 64
# A policy may pick up this share of the episodes less than the reference, and take this many seconds longer.
SUCCESS_MARGIN: Final = 0.1
TIME_MARGIN: Final = 1.0
# The distance the reference stops from the item, in units (inside `jaxdrops.PICKUP_RANGE`).
STOP_SHORT: Final = 40.0
# The motor turns the view from the bot's feet, so the point that puts the eye's line on an item on the floor lies the
# eye height less the item's centre height below it.
_EYE_TO_ITEM: Final = jnp.asarray([0.0, 0.0, ITEM_CENTRE_HEIGHT - EYE_HEIGHT], jnp.float32)


def following_policy(obs: Observation, key: jax.Array) -> Any:
    """The reference: go to the ordered item and look at it, as the pickup order asks."""
    order = obs.order
    batch = obs.time.shape[0]
    # Stop short of the item: from its own spot the bot could not look at it from the eye.
    to_item = order.pickup_point - obs.position
    flat = to_item * jnp.asarray([1.0, 1.0, 0.0])
    reach = jnp.linalg.norm(flat, axis=-1, keepdims=True)
    stop = obs.position + flat * jnp.maximum(reach - STOP_SHORT, 0.0) / jnp.maximum(reach, 1e-6)
    return idle_intents(batch)._replace(
        has_move_point=order.has_pickup,
        move_point=stop,
        has_aim_point=order.has_pickup,
        aim_point=order.pickup_point + _EYE_TO_ITEM,
    )


def stage_config(training: Level0Config, stage: str, batch: int) -> Level0Config:
    """The configuration of one stage's pickup check: the training configuration with orders, on the hold-out maps.
    Every episode has one order, so the item lies at the goal the bot is sent to (no follow-up order)."""
    if stage not in STAGES:
        raise ExamError(f"stage must be one of {list(STAGES)}, not {stage!r}")
    return replace(training, orders=True, order_stage=stage, holdout=True, batch=batch, follow_up_share=0.0)


def _with_pickup(state: level0env.Level0State) -> level0env.Level0State:
    """`state` with a pickup of an item at each episode's goal added to its order."""
    order = state.order
    return level0env.with_order(
        state,
        order._replace(
            has_pickup=jnp.ones_like(order.has_pickup),
            pickup_point=state.goal,
            pickup_status=jnp.zeros_like(order.pickup_status),
        ),
    )


def stage_scores(policy: Policy, config: Level0Config, seed: int) -> dict[str, float]:
    """The scores of `config.batch` episodes of one stage's orders with a pickup: `success_rate` and
    `seconds_to_pickup`."""
    key = jax.random.key(seed)
    k_reset, k_policy = jax.random.split(key)
    state = _with_pickup(level0env.reset(k_reset, config)[0])
    obs = level0env.map_episodes(lambda one: level0env._observe(one, False), state)
    first = np.full(config.batch, np.inf)
    for index, k in enumerate(jax.random.split(k_policy, config.steps)):
        result = level0env.step(state, policy(obs, k))
        state, obs = result.state, result.observation
        picked = np.asarray(state.picked)
        first = np.where(np.isinf(first) & picked, (index + 1) * config.dt, first)
    done = np.isfinite(first)
    limit = float(config.pickup_search)
    return {
        "success_rate": float(done.mean()),
        "seconds_to_pickup": float(np.where(done, first, limit).mean()),
    }


def _scores(policy: Policy, training: Level0Config, batch: int, seed: int) -> dict[str, dict[str, float]]:
    return {s: stage_scores(policy, stage_config(training, s, batch), seed) for s in STAGES}


def _rules(results: dict[str, Any]) -> dict[str, Any]:
    policy, bench = results["policy"], results["benchmark"]
    return {
        "near_benchmark": {
            s: bool(
                policy[s]["success_rate"] >= bench[s]["success_rate"] - SUCCESS_MARGIN
                and policy[s]["seconds_to_pickup"] <= bench[s]["seconds_to_pickup"] + TIME_MARGIN
            )
            for s in STAGES
        }
    }


def run(
    policy: Policy,
    *,
    benchmark: Policy = following_policy,
    training: Level0Config | None = None,
    batch: int = DEFAULT_BATCH,
    seed: int = EXAM_SEED,
) -> dict[str, Any]:
    """Play `policy` and the `benchmark` through the pickup check of every stage."""
    if batch < 1:
        raise ExamError("batch must be at least 1")
    base = training or Level0Config(guns="full")
    results = {"policy": _scores(policy, base, batch, seed), "benchmark": _scores(benchmark, base, batch, seed)}
    rules = _rules(results)
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "batch": batch,
        "stages": list(STAGES),
        "rules": {"success_margin": SUCCESS_MARGIN, "time_margin_seconds": TIME_MARGIN},
        "results": results,
        **rules,
        "passed": all(all(v.values()) for v in rules.values()),
    }


def write(report: dict[str, Any], run_dir: Path) -> Path:
    """Write the exam results into the run folder."""
    path = run_dir / RESULTS_NAME
    path.write_bytes(dumps(report))
    return path


__all__ = ["RESULTS_NAME", "SCHEMA_NAME", "SCHEMA_VERSION", "following_policy", "run", "stage_scores", "write"]
