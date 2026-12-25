"""League matchmaking (PFSP) and sparse outcome-only HER relabeling in pure JAX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp

PFSPMode = Literal["hard", "var"]
HERStrategy = Literal["final", "future"]


def pfsp_weights(
    win_rates: jax.Array,
    mode: PFSPMode = "hard",
    *,
    exponent: float = 2.0,
    min_prob: float = 0.01,
    eps: float = 1e-6,
) -> jax.Array:
    """Compute Prioritized Fictitious Self-Play opponent sampling weights.

    - `mode="hard"`: `f_hard(p) = (1 - p)^exponent` (prioritizes tougher opponents).
    - `mode="var"`: `f_var(p) = p * (1 - p)` (prioritizes evenly matched opponents).

    Applies uniform Laplace-style mixing so every opponent keeps at least
    `min(min_prob, 1 / K)` probability mass while summing strictly to `1.0`.
    """
    p = jnp.clip(win_rates.astype(jnp.float32), 0.0, 1.0)
    k = int(p.shape[-1])
    if k < 1:
        msg = "win_rates must have at least one opponent on the last axis"
        raise ValueError(msg)

    if mode == "hard":
        raw = jnp.power(1.0 - p, exponent)
    elif mode == "var":
        raw = p * (1.0 - p)
    else:
        msg = f"Unknown PFSP mode {mode!r}; expected 'hard' or 'var'"
        raise ValueError(msg)

    raw_sum = jnp.sum(raw, axis=-1, keepdims=True)
    uniform = jnp.full_like(p, 1.0 / float(k))
    normalized = jnp.where(raw_sum > eps, raw / jnp.maximum(raw_sum, eps), uniform)
    alpha = jnp.clip(jnp.asarray(min_prob * float(k), dtype=jnp.float32), 0.0, 1.0)
    return (1.0 - alpha) * normalized + alpha * uniform


def pfsp_sample(
    key: jax.Array,
    win_rates: jax.Array,
    *,
    mode: PFSPMode = "hard",
    exponent: float = 2.0,
    min_prob: float = 0.01,
    shape: tuple[int, ...] = (),
) -> jax.Array:
    """Sample opponent indices according to PFSP weights."""
    weights = pfsp_weights(win_rates, mode=mode, exponent=exponent, min_prob=min_prob)
    logits = jnp.log(jnp.maximum(weights, 1e-30))
    return jax.random.categorical(key, logits, shape=shape)


def _episode_end_indices(dones: jax.Array) -> jax.Array:
    """For each `(t, b)`, return the index of the final step of its episode."""
    t_len, b_size = dones.shape
    done_bool = dones.astype(jnp.bool_)
    t_idx = jnp.arange(t_len, dtype=jnp.int32)[:, None] * jnp.ones((1, b_size), dtype=jnp.int32)
    init_end = jnp.full((b_size,), t_len - 1, dtype=jnp.int32)

    def _scan_step(next_end: jax.Array, xs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        cur_t, is_done = xs
        cur_end = jnp.where(is_done, cur_t, next_end)
        return cur_end, cur_end

    _, end_indices = jax.lax.scan(_scan_step, init_end, (t_idx, done_bool), reverse=True)
    return end_indices


def her_relabel(
    key: jax.Array,
    achieved_goals: jax.Array,
    desired_goals: jax.Array,
    rewards: jax.Array,
    dones: jax.Array,
    *,
    strategy: HERStrategy = "future",
    relabel_prob: float = 0.8,
    goal_tolerance: float = 1e-3,
    achieved_fn: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Hindsight Experience Replay relabeling for sparse outcome-only rewards.

    Substitutes either the episode's terminal (`strategy="final"`) or a random
    future (`strategy="future"`) achieved goal strictly within episode boundaries
    defined by `dones`. Relabeled transitions receive strictly binary outcome
    rewards (`1.0` if achieved else `0.0`) with zero distance shaping.

    Returns `(new_desired_goals, new_rewards, relabeled_mask)`.
    """
    t_len, b_size = rewards.shape
    if achieved_goals.shape[:2] != (t_len, b_size) or desired_goals.shape != achieved_goals.shape:
        msg = (
            f"Goal shapes {achieved_goals.shape} / {desired_goals.shape} must share "
            f"leading shape ({t_len}, {b_size}) with rewards"
        )
        raise ValueError(msg)
    if dones.shape != (t_len, b_size):
        msg = f"dones shape {dones.shape} must match rewards shape {(t_len, b_size)}"
        raise ValueError(msg)

    key_idx, key_mask = jax.random.split(key)
    end_idx = _episode_end_indices(dones)
    t_grid = jnp.arange(t_len, dtype=jnp.int32)[:, None]

    if strategy == "final":
        goal_t_idx = end_idx
    elif strategy == "future":
        span = end_idx - t_grid
        u = jax.random.uniform(key_idx, shape=(t_len, b_size), dtype=jnp.float32)
        offset = jnp.where(span > 0, 1 + jnp.floor(u * span.astype(jnp.float32)).astype(jnp.int32), 0)
        goal_t_idx = jnp.clip(t_grid + offset, t_grid, end_idx)
    else:
        msg = f"Unknown HER strategy {strategy!r}; expected 'final' or 'future'"
        raise ValueError(msg)

    b_grid = jnp.arange(b_size, dtype=jnp.int32)[None, :]
    her_goals = achieved_goals[goal_t_idx, b_grid]

    relabel_mask = jax.random.bernoulli(key_mask, p=relabel_prob, shape=(t_len, b_size))
    new_desired_goals = jnp.where(relabel_mask[..., None], her_goals, desired_goals)

    if achieved_fn is not None:
        achieved = achieved_fn(achieved_goals, new_desired_goals).astype(jnp.bool_)
    else:
        dist = jnp.linalg.norm(achieved_goals.astype(jnp.float32) - new_desired_goals.astype(jnp.float32), axis=-1)
        achieved = dist <= goal_tolerance

    outcome_rewards = achieved.astype(rewards.dtype)
    new_rewards = jnp.where(relabel_mask, outcome_rewards, rewards)
    return new_desired_goals, new_rewards, relabel_mask
