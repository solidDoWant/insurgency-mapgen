"""Exact function-preserving dormant neuron revival for recurrent actor-critic encoders.

Measures per-unit mean absolute activation across the two-layer MLP encoder
(``enc_w1``/``enc_b1`` and ``enc_w2``/``enc_b2``) and splits the highest-activity
neurons into dormant slots while halving outgoing weights so the represented
function and policy distribution remain mathematically identical at the moment
of revival. Optimizer state moments for revived slots are reset to zero so
subsequent gradient updates break symmetry naturally.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from typing import Any, cast

import jax
import jax.numpy as jnp
import optax

from mapgen.sim.rl_norm import ObsMinStd, RunningStats
from mapgen.sim.rl_trainer_core import (
    ActorCriticParams,
    normalize_actor_critic_obs,
    resolve_enemy_set_slice,
)


def _apply_encoder_activation(x: jax.Array, *, use_encoder_rmsnorm_silu: bool) -> jax.Array:
    """Apply either the default ``tanh`` or optional RMSNorm + SiLU encoder nonlinearity."""
    if use_encoder_rmsnorm_silu:
        rms = jnp.sqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + jnp.float32(1e-6))
        return jax.nn.silu(x / rms)
    return jnp.tanh(x)


def measure_encoder_activity(
    params: ActorCriticParams,
    obs_stats: RunningStats | None,
    obs_batch: jax.Array,
    *,
    use_obs_norm: bool = True,
    obs_clip: float = 10.0,
    obs_min_std: ObsMinStd = 0.0,
    enemy_set_k: int = 0,
    enemy_slot_dim: int = 0,
    enemy_set_start: int | None = None,
    use_encoder_rmsnorm_silu: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute per-unit mean absolute activation for encoder layers 1 and 2 over ``obs_batch``.

    Returns ``(layer1_activity, layer2_activity)`` as float32 1D arrays of shape
    ``(hidden_dim,)`` corresponding to ``params.enc_w1`` and ``params.enc_w2`` outputs.
    """
    obs_f = obs_batch.astype(jnp.float32)
    if (
        use_obs_norm
        and obs_stats is not None
        and obs_stats.mean.ndim >= 1
        and int(obs_stats.mean.shape[-1]) == int(obs_f.shape[-1])
    ):
        normed = normalize_actor_critic_obs(
            obs_f,
            obs_stats,
            use_obs_norm=True,
            obs_clip=obs_clip,
            obs_min_std=obs_min_std,
            enemy_set_k=enemy_set_k,
            enemy_slot_dim=enemy_slot_dim,
            enemy_set_start=enemy_set_start,
        )
    else:
        normed = obs_f

    in_dim = int(params.enc_w1.shape[0])
    obs_w = int(normed.shape[-1])
    if params.enemy_attn is not None and enemy_set_k > 0 and enemy_slot_dim > 0 and obs_w != in_dim:
        s, e = resolve_enemy_set_slice(obs_w, enemy_set_k, enemy_slot_dim, enemy_set_start)
        if e == obs_w:
            self_obs = normed[..., :s]
        elif s == 0:
            self_obs = normed[..., e:]
        else:
            self_obs = jnp.concatenate([normed[..., :s], normed[..., e:]], axis=-1)
    else:
        self_obs = normed

    if int(self_obs.shape[-1]) != in_dim:
        raise ValueError(
            f"Encoder input width mismatch: obs has trailing dim {int(self_obs.shape[-1])}, "
            f"expected {in_dim} to match enc_w1"
        )

    h1 = _apply_encoder_activation(
        self_obs @ params.enc_w1 + params.enc_b1,
        use_encoder_rmsnorm_silu=use_encoder_rmsnorm_silu,
    )
    h2 = _apply_encoder_activation(
        h1 @ params.enc_w2 + params.enc_b2,
        use_encoder_rmsnorm_silu=use_encoder_rmsnorm_silu,
    )

    reduce_axes = tuple(range(h1.ndim - 1))
    if reduce_axes:
        act1 = jnp.mean(jnp.abs(h1), axis=reduce_axes)
        act2 = jnp.mean(jnp.abs(h2), axis=reduce_axes)
    else:
        act1 = jnp.abs(h1)
        act2 = jnp.abs(h2)
    return act1.astype(jnp.float32), act2.astype(jnp.float32)


def _zero_revived_param_slices(node: ActorCriticParams, dead_arr: jax.Array) -> ActorCriticParams:
    """Zero optimizer moment slices corresponding to revived layer-1 encoder slots."""
    return node._replace(
        enc_w1=node.enc_w1.at[:, dead_arr].set(jnp.zeros_like(node.enc_w1[:, dead_arr])),
        enc_b1=node.enc_b1.at[dead_arr].set(jnp.zeros_like(node.enc_b1[dead_arr])),
        enc_w2=node.enc_w2.at[dead_arr, :].set(jnp.zeros_like(node.enc_w2[dead_arr, :])),
    )


def _reset_opt_state_slices(opt_state: Any, dead_arr: jax.Array) -> Any:
    """Recursively zero revived layer-1 slots inside any Optax state tree.

    Handles ``optax.ScaleByAdamState``, ``optax.TraceState``, ``optax.EmptyState``,
    ``optax.chain`` tuples, and arbitrary nested ``NamedTuple`` / ``tuple`` / ``list`` /
    ``dict`` containers cleanly.
    """
    if isinstance(opt_state, ActorCriticParams):
        return _zero_revived_param_slices(opt_state, dead_arr)
    if isinstance(opt_state, tuple) and hasattr(opt_state, "_fields"):
        cls = type(opt_state)
        return cls(*(_reset_opt_state_slices(v, dead_arr) for v in opt_state))
    if isinstance(opt_state, tuple):
        return tuple(_reset_opt_state_slices(v, dead_arr) for v in opt_state)
    if isinstance(opt_state, list):
        return [_reset_opt_state_slices(v, dead_arr) for v in opt_state]
    if isinstance(opt_state, dict):
        return {k: _reset_opt_state_slices(v, dead_arr) for k, v in opt_state.items()}
    return opt_state


def revive_dormant_encoder_neurons(
    params: ActorCriticParams,
    opt_state: optax.OptState,
    layer1_activity: jax.Array,
    layer2_activity: jax.Array,
    *,
    dormant_threshold: float = 0.01,
    max_revive_frac: float = 0.25,
    jitter: float = 0.0,
    key: jax.Array | None = None,
) -> tuple[ActorCriticParams, optax.OptState, dict[str, int]]:
    """Revive dormant layer-1 encoder neurons via exact function-preserving neuron splits.

    Units with ``layer1_activity[i] < dormant_threshold * mean(layer1_activity)`` are
    considered dormant. Up to ``floor(hidden_dim * max_revive_frac)`` dormant units
    (ordered from lowest activity) are paired 1-to-1 with the highest-activity active
    units:

    - ``enc_w1[:, dead] = enc_w1[:, hot]``
    - ``enc_b1[dead] = enc_b1[hot]``
    - ``enc_w2[hot, :] *= 0.5``
    - ``enc_w2[dead, :] = enc_w2[hot, :]``

    When ``jitter == 0.0`` (default) and the revived dormant units had zero activation,
    the resulting layer-2 pre-activation is mathematically identical
    (``0.5 * h_hot * w2_hot + 0.5 * h_hot * w2_hot == h_hot * w2_hot``), producing
    zero policy/value/KL jump. Resetting optimizer moments on ``dead`` while keeping
    non-zero moments on ``hot`` naturally breaks symmetry on the next optimizer step.
    When ``jitter > 0.0``, an orthogonal perturbation of relative norm ``jitter`` is
    added to ``enc_w1[:, dead]``.
    """
    if not math.isfinite(dormant_threshold) or dormant_threshold < 0.0:
        raise ValueError(f"dormant_threshold must be finite and >= 0.0, got {dormant_threshold}")
    if not math.isfinite(max_revive_frac) or not (0.0 <= max_revive_frac <= 1.0):
        raise ValueError(f"max_revive_frac must be in [0.0, 1.0], got {max_revive_frac}")
    if not math.isfinite(jitter) or jitter < 0.0:
        raise ValueError(f"jitter must be finite and >= 0.0, got {jitter}")

    hidden1 = int(params.enc_w1.shape[1])
    hidden2 = int(params.enc_w2.shape[1])
    if layer1_activity.shape != (hidden1,):
        raise ValueError(f"layer1_activity must have shape ({hidden1},), got {layer1_activity.shape}")
    if layer2_activity.shape != (hidden2,):
        raise ValueError(f"layer2_activity must have shape ({hidden2},), got {layer2_activity.shape}")

    act1_host = jax.device_get(layer1_activity.astype(jnp.float32))
    mean_act1 = float(act1_host.mean()) if hidden1 > 0 else 0.0
    if not math.isfinite(mean_act1) or mean_act1 <= 0.0:
        return params, opt_state, {"revived_l1": 0, "dormant_l1": 0}

    cutoff = dormant_threshold * mean_act1
    dead_indices = sorted(
        (i for i in range(hidden1) if float(act1_host[i]) < cutoff),
        key=lambda i: float(act1_host[i]),
    )
    n_dormant = len(dead_indices)
    if n_dormant == 0:
        return params, opt_state, {"revived_l1": 0, "dormant_l1": 0}

    dead_set = set(dead_indices)
    active_indices = sorted(
        (i for i in range(hidden1) if i not in dead_set),
        key=lambda i: float(act1_host[i]),
        reverse=True,
    )
    max_revive = math.floor(hidden1 * max_revive_frac)
    n_revive = min(n_dormant, len(active_indices), max_revive)
    if n_revive <= 0:
        return params, opt_state, {"revived_l1": 0, "dormant_l1": n_dormant}

    dead_arr = jnp.asarray(dead_indices[:n_revive], dtype=jnp.int32)
    hot_arr = jnp.asarray(active_indices[:n_revive], dtype=jnp.int32)

    parent_w1 = params.enc_w1[:, hot_arr]
    new_w1 = params.enc_w1.at[:, dead_arr].set(parent_w1)
    if jitter > 0.0:
        rng_key = jax.random.key(0) if key is None else key
        eps = jax.random.normal(rng_key, parent_w1.shape, dtype=new_w1.dtype)
        parent_norm_sq = jnp.sum(jnp.square(parent_w1), axis=0, keepdims=True)
        proj = jnp.sum(eps * parent_w1, axis=0, keepdims=True) / jnp.maximum(parent_norm_sq, jnp.float32(1e-12))
        ortho = eps - proj * parent_w1
        ortho_norm = jnp.sqrt(jnp.sum(jnp.square(ortho), axis=0, keepdims=True))
        parent_norm = jnp.sqrt(jnp.maximum(parent_norm_sq, jnp.float32(1e-12)))
        delta = ortho / jnp.maximum(ortho_norm, jnp.float32(1e-12)) * (jnp.float32(jitter) * parent_norm)
        new_w1 = new_w1.at[:, dead_arr].add(delta)

    new_b1 = params.enc_b1.at[dead_arr].set(params.enc_b1[hot_arr])
    half_w2 = params.enc_w2[hot_arr, :] * jnp.float32(0.5)
    new_w2 = params.enc_w2.at[hot_arr, :].set(half_w2).at[dead_arr, :].set(half_w2)

    new_params = params._replace(enc_w1=new_w1, enc_b1=new_b1, enc_w2=new_w2)
    new_opt_state = cast(optax.OptState, _reset_opt_state_slices(opt_state, dead_arr))
    return new_params, new_opt_state, {"revived_l1": n_revive, "dormant_l1": n_dormant}
