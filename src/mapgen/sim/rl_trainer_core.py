"""Pure-JAX contract-compliant recurrent PPO training core.

Wires the environment contract and RL building blocks into a single ``jax.jit``
rollout-and-update step with donated ``TrainState`` buffers, zero host
synchronization, and zero aliased leaves.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax

from mapgen.sim.env_contract import (
    ArraySpec,
    AutoResetStep,
    EnvSpec,
    PRNGKey,
    ResetFn,
    RolloutBatch,
    RolloutCarry,
    StepFn,
    init_hard_state_buffer,
    make_jitted_rollout,
    rollout_scan,
)
from mapgen.sim.rl_dist import (
    beta_log_prob,
    beta_sample,
    hybrid_bernoulli_entropy_from_raw,
    hybrid_bernoulli_log_prob,
    hybrid_bernoulli_sample_with_raw,
    tanh_gaussian_entropy_from_raw,
    tanh_gaussian_log_prob,
    tanh_gaussian_sample_with_raw,
)
from mapgen.sim.rl_league import HERStrategy, PFSPMode, her_relabel, pfsp_sample, pfsp_weights
from mapgen.sim.rl_norm import (
    ObsMinStd,
    PopArtState,
    RunningStats,
    init_popart,
    init_running_stats,
    normalize_obs,
    popart_denormalize,
    popart_normalize,
    popart_update,
    twohot_decode,
    twohot_encode,
    update_running_stats,
    validate_obs_min_std,
)
from mapgen.sim.rl_ppo import (
    OptimizerMode,
    PPOHyperParams,
    cast_bf16,
    cast_fp32,
    compute_gae,
    make_adam_optimizer,
    make_adamh_optimizer,
    make_donated_update,
    make_muonh_optimizer,
    project_params_to_hyperball,
)
from mapgen.sim.rl_rnn import (
    DEFAULT_GRU_SCAN_UNROLL,
    GRUCellBlock,
    fused_gru_scan,
    fused_gru_step,
    init_gru_carry,
    shuffle_trajectory_chunks,
)

type ValueMode = Literal["popart", "symlog"]
type ActionDistMode = Literal["tanh_gaussian", "beta", "hybrid_bernoulli"]
type LossAux = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
type PolicyBundle = tuple[ActorCriticParams, RunningStats, PopArtState]
type EpochCarry = tuple[PRNGKey, ActorCriticParams, optax.OptState, jax.Array, jax.Array, LossAux]


@dataclass(frozen=True)
class TrainerConfig:
    """Static hyperparameter configuration for the recurrent PPO training core."""

    horizon: int = 32
    hidden_dim: int = 64
    value_mode: ValueMode = "popart"
    action_dist: ActionDistMode = "tanh_gaussian"
    use_bf16: bool = False
    num_minibatches: int = 4
    num_epochs: int = 4
    target_kl: float | None = 0.015
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    gamma: float = 0.99
    gae_lambda: float = 0.95
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4
    use_obs_norm: bool = True
    chunk_len: int | None = None
    popart_beta: float | None = None
    twohot_bins: int = 255
    twohot_low: float = -20.0
    twohot_high: float = 20.0
    obs_clip: float = 10.0
    obs_min_std: ObsMinStd = 0.0
    normalize_advantages: bool = True
    log_std_min: float = -5.0
    log_std_max: float = 0.5
    action_init_bias: tuple[float, ...] | None = None
    binary_action_indices: tuple[int, ...] = ()
    categorical_action_slices: tuple[tuple[int, int], ...] = ()
    categorical_mask_obs_indices: tuple[tuple[int, ...], ...] = ()
    action_mean_hinge_coef: float = 0.0
    action_mean_hinge_limit: float = 2.0
    enemy_set_k: int = 0
    enemy_slot_dim: int = 0
    enemy_set_start: int | None = None
    scale_enemy_slot_features: bool = False
    use_enemy_qk_norm_gate: bool = False
    use_enemy_ste_top1: bool = False
    use_encoder_rmsnorm_silu: bool = False
    optimizer_mode: OptimizerMode = "adam"
    mup_base_width: int | None = None
    hard_state_mix_prob: float = 0.0
    hard_state_buffer_size: int = 256
    hard_state_lead_ticks: int = 20

    def _validate_action_config(self) -> None:
        if self.action_init_bias is not None and not all(math.isfinite(float(v)) for v in self.action_init_bias):
            raise ValueError("action_init_bias entries must all be finite")
        if any(i < 0 for i in self.binary_action_indices):
            raise ValueError(f"binary_action_indices must be non-negative, got {self.binary_action_indices}")
        if len(set(self.binary_action_indices)) != len(self.binary_action_indices):
            raise ValueError(f"binary_action_indices must not contain duplicates, got {self.binary_action_indices}")
        seen_cat: set[int] = set()
        for start, end in self.categorical_action_slices:
            if start < 0 or end - start < 2:
                raise ValueError(
                    f"categorical_action_slices entries must satisfy 0 <= start and end - start >= 2, "
                    f"got {(start, end)}"
                )
            span = set(range(start, end))
            if seen_cat & span or (set(self.binary_action_indices) & span):
                raise ValueError(
                    f"categorical_action_slices {self.categorical_action_slices} overlap each other or "
                    f"binary_action_indices {self.binary_action_indices}"
                )
            seen_cat |= span
        if (
            self.action_dist == "hybrid_bernoulli"
            and not self.binary_action_indices
            and not self.categorical_action_slices
        ):
            raise ValueError(
                "action_dist='hybrid_bernoulli' requires non-empty binary_action_indices or categorical_action_slices"
            )
        if not math.isfinite(self.action_mean_hinge_coef) or self.action_mean_hinge_coef < 0.0:
            raise ValueError(f"action_mean_hinge_coef must be finite and >= 0.0, got {self.action_mean_hinge_coef}")
        if not math.isfinite(self.action_mean_hinge_limit) or self.action_mean_hinge_limit < 0.0:
            raise ValueError(f"action_mean_hinge_limit must be finite and >= 0.0, got {self.action_mean_hinge_limit}")

    def _validate_hard_state_config(self) -> None:
        if not math.isfinite(self.hard_state_mix_prob) or not (0.0 <= self.hard_state_mix_prob <= 1.0):
            raise ValueError(f"hard_state_mix_prob must be finite and in [0.0, 1.0], got {self.hard_state_mix_prob}")
        if self.hard_state_buffer_size < 1:
            raise ValueError(f"hard_state_buffer_size must be >= 1, got {self.hard_state_buffer_size}")
        if self.hard_state_lead_ticks < 0:
            raise ValueError(f"hard_state_lead_ticks must be >= 0, got {self.hard_state_lead_ticks}")

    def __post_init__(self) -> None:
        if self.horizon < 1 or self.hidden_dim < 1:
            raise ValueError("horizon and hidden_dim must be >= 1")
        if self.value_mode not in ("popart", "symlog"):
            raise ValueError(f"Unsupported value_mode {self.value_mode!r}")
        if self.action_dist not in ("tanh_gaussian", "beta", "hybrid_bernoulli"):
            raise ValueError(f"Unsupported action_dist {self.action_dist!r}")
        if self.num_minibatches < 1 or self.num_epochs < 1:
            raise ValueError("num_minibatches and num_epochs must be >= 1")
        if self.twohot_bins < 2 or self.twohot_high <= self.twohot_low:
            raise ValueError("Invalid twohot bin configuration")
        if self.log_std_max <= self.log_std_min:
            raise ValueError(f"log_std_max ({self.log_std_max}) must exceed log_std_min ({self.log_std_min})")
        if self.chunk_len is not None and (self.chunk_len < 1 or self.horizon % self.chunk_len != 0):
            raise ValueError(f"chunk_len ({self.chunk_len}) must divide horizon ({self.horizon})")
        self._validate_action_config()
        if self.enemy_set_k < 0 or self.enemy_slot_dim < 0:
            raise ValueError(
                f"enemy_set_k ({self.enemy_set_k}) and enemy_slot_dim ({self.enemy_slot_dim}) must be >= 0"
            )
        if (self.enemy_set_k == 0) != (self.enemy_slot_dim == 0):
            raise ValueError(
                f"enemy_set_k ({self.enemy_set_k}) and enemy_slot_dim ({self.enemy_slot_dim}) must both be 0 or > 0"
            )
        if self.enemy_set_start is not None and self.enemy_set_start < 0:
            raise ValueError(f"enemy_set_start must be >= 0, got {self.enemy_set_start}")
        if self.optimizer_mode not in ("adam", "adamh", "muonh"):
            raise ValueError(f"Unsupported optimizer_mode {self.optimizer_mode!r}")
        if self.mup_base_width is not None and self.mup_base_width < 1:
            raise ValueError(f"mup_base_width must be >= 1, got {self.mup_base_width}")
        self._validate_hard_state_config()
        validate_obs_min_std(self.obs_min_std)

    # fmt: off
    def ppo_hyperparams(self) -> PPOHyperParams:
        """Build the matching :class:`PPOHyperParams` bundle."""
        return PPOHyperParams(
            self.clip_eps, self.vf_clip_eps, self.vf_coef, self.ent_coef, self.target_kl,
            self.num_minibatches, self.num_epochs, self.max_grad_norm, self.use_bf16,
            self.action_mean_hinge_coef, self.action_mean_hinge_limit,
        )
    # fmt: on


class DynamicPPOHyperParams(NamedTuple):
    """Dynamic per-step PPO hyperparameters passed at runtime without triggering XLA recompilation."""

    learning_rate: jax.Array  # float32 scalar
    clip_eps: jax.Array  # float32 scalar
    ent_coef: jax.Array  # float32 scalar


def make_dynamic_ppo_hparams(
    *,
    learning_rate: float,
    clip_eps: float,
    ent_coef: float,
) -> DynamicPPOHyperParams:
    """Build a pure-JAX :class:`DynamicPPOHyperParams` PyTree from Python floats."""
    return DynamicPPOHyperParams(
        learning_rate=jnp.float32(float(learning_rate)),
        clip_eps=jnp.float32(float(clip_eps)),
        ent_coef=jnp.float32(float(ent_coef)),
    )


class RecurrentPolicyState(NamedTuple):
    """Per-lane recurrent state carried across rollout steps."""

    hidden: jax.Array
    prev_done: jax.Array


ENEMY_ATTN_DIM: Final[int] = 32
ENEMY_ATTN_HEADS: Final[int] = 2
# Variance-matched feature scales for raw (unnormalized) 14-dim visible enemy slots:
# 0:present, 1:dir_fwd, 2:dir_right, 3:dir_up, 4:dist_norm, 5:yaw_err_norm, 6:pitch_err_norm,
# 7:stance_norm, 8:facing_me_cos, 9:weapon_known, 10..13:weapon_props (damage/range/rof/clip).
ENEMY_SLOT_FEATURE_SCALES: Final[tuple[float, ...]] = (
    1.0,
    1.0,
    3.5,
    9.0,
    3.5,
    14.0,
    14.0,
    1.0,
    1.0,
    1.0,
    3.5,
    3.5,
    3.5,
    3.5,
)


class EnemyAttentionParams(NamedTuple):
    """Pure-JAX 2-head cross-attention parameters over variable-size visible enemy sets."""

    q_w: jax.Array
    q_b: jax.Array
    k_w: jax.Array
    k_b: jax.Array
    v_w: jax.Array
    v_b: jax.Array
    out_w: jax.Array
    out_b: jax.Array
    gate_w: jax.Array | None = None
    gate_b: jax.Array | None = None


class ActorCriticParams(NamedTuple):
    """Explicit pure-JAX parameter PyTree for :class:`RecurrentActorCritic`."""

    enc_w1: jax.Array
    enc_b1: jax.Array
    enc_w2: jax.Array
    enc_b2: jax.Array
    gru: Any
    pi_w: jax.Array
    pi_b: jax.Array
    pi_log_std: jax.Array | None
    v_w: jax.Array
    v_b: jax.Array
    enemy_attn: EnemyAttentionParams | None = None


class TrainState(NamedTuple):
    """Complete on-device trainer state donated across consecutive training steps."""

    params: ActorCriticParams
    opt_state: optax.OptState
    obs_stats: RunningStats
    popart_state: PopArtState
    carry: RolloutCarry
    step: jax.Array


class _TrajectoryChunks(NamedTuple):
    obs: jax.Array
    action: jax.Array
    raw_action: jax.Array
    old_log_prob: jax.Array
    old_value: jax.Array
    advantage: jax.Array
    returns: jax.Array
    hidden_in: jax.Array
    prev_done: jax.Array
    valid_mask: jax.Array
    cat_mask: jax.Array | None = None


def _clone_distinct_buffers[T](tree: T) -> T:
    """Copy every JAX array leaf so no two PyTree leaves share a buffer."""
    return jax.tree.map(lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x, tree)


def _init_linear(key: PRNGKey, in_dim: int, out_dim: int, gain: float) -> tuple[jax.Array, jax.Array]:
    w = jax.nn.initializers.orthogonal(scale=gain)(key, (in_dim, out_dim), jnp.float32)
    return w, jnp.zeros((out_dim,), jnp.float32)


def resolve_enemy_set_slice(
    obs_dim: int,
    enemy_set_k: int,
    enemy_slot_dim: int,
    enemy_set_start: int | None,
) -> tuple[int, int]:
    """Return ``(start, end)`` slice bounds for the enemy-set block within a flat observation vector."""
    if enemy_set_k <= 0 or enemy_slot_dim <= 0:
        return 0, 0
    width = enemy_set_k * enemy_slot_dim
    start = obs_dim - width if enemy_set_start is None else enemy_set_start
    end = start + width
    if start < 0 or end > obs_dim:
        raise ValueError(
            f"Enemy-set slice [{start}:{end}] (k={enemy_set_k}, slot_dim={enemy_slot_dim}) "
            f"out of bounds for obs_dim={obs_dim}"
        )
    return start, end


def normalize_actor_critic_obs(
    obs: jax.Array,
    obs_stats: RunningStats,
    *,
    use_obs_norm: bool,
    obs_clip: float,
    obs_min_std: ObsMinStd,
    enemy_set_k: int = 0,
    enemy_slot_dim: int = 0,
    enemy_set_start: int | None = None,
) -> jax.Array:
    """Normalize observations while keeping structured enemy-set slots raw and permutation-invariant."""
    if not use_obs_norm:
        return obs.astype(jnp.float32)
    normed = normalize_obs(obs, obs_stats, clip=obs_clip, min_std=obs_min_std)
    if enemy_set_k > 0 and enemy_slot_dim > 0:
        obs_w = int(obs.shape[-1])
        s, e = resolve_enemy_set_slice(obs_w, enemy_set_k, enemy_slot_dim, enemy_set_start)
        normed = normed.at[..., s:e].set(obs[..., s:e].astype(jnp.float32))
    return normed


def mup_readout_scale(hidden_dim: int, mup_base_width: int | None) -> float:
    """Return the μP readout multiplier ``mup_base_width / hidden_dim`` (or ``1.0`` when disabled)."""
    if mup_base_width is None:
        return 1.0
    return float(mup_base_width) / float(hidden_dim)


def _rms_norm(x: jax.Array, *, eps: float = 1e-6) -> jax.Array:
    """Parameter-free RMS normalization along the trailing axis, computed in float32."""
    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + jnp.float32(eps))
    return (xf * inv_rms).astype(x.dtype)


def cast_params_for_bf16_forward(params: ActorCriticParams) -> ActorCriticParams:
    """Cast bulk encoder/GRU/attention weights to bfloat16 while keeping output heads in float32."""
    return ActorCriticParams(
        enc_w1=cast_bf16(params.enc_w1),
        enc_b1=cast_bf16(params.enc_b1),
        enc_w2=cast_bf16(params.enc_w2),
        enc_b2=cast_bf16(params.enc_b2),
        gru=cast_bf16(params.gru),
        pi_w=cast_fp32(params.pi_w),
        pi_b=cast_fp32(params.pi_b),
        pi_log_std=None if params.pi_log_std is None else cast_fp32(params.pi_log_std),
        v_w=cast_fp32(params.v_w),
        v_b=cast_fp32(params.v_b),
        enemy_attn=None if params.enemy_attn is None else cast_bf16(params.enemy_attn),
    )


def encode_enemy_set(
    attn: EnemyAttentionParams,
    self_embed: jax.Array,
    enemy_slots: jax.Array,
    *,
    num_heads: int = ENEMY_ATTN_HEADS,
    use_qk_norm_gate: bool = False,
    rms_norm_output: bool = False,
    scale_enemy_slot_features: bool = False,
    use_enemy_ste_top1: bool = False,
) -> jax.Array:
    """Permutation-invariant multi-head cross-attention over ``enemy_slots[..., K, D_slot]``.

    Queried by ``self_embed[..., H]`` and strictly masked by ``enemy_slots[..., 0] > 0.5``
    (``present`` flag). Weights are independent of ``K`` so policies trained with ``K = 8``
    attend natively over arbitrary ``K`` visible enemies at inference time.
    """
    dtype = self_embed.dtype
    lead = self_embed.shape[:-1]
    k_slots = int(enemy_slots.shape[-2])
    attn_dim = int(attn.q_b.shape[0])
    d_head = attn_dim // num_heads

    slots_f = enemy_slots.astype(dtype)
    present = enemy_slots[..., 0].astype(jnp.float32) > jnp.float32(0.5)
    any_present = jnp.any(present, axis=-1, keepdims=True)
    if scale_enemy_slot_features:
        if int(enemy_slots.shape[-1]) != len(ENEMY_SLOT_FEATURE_SCALES):
            raise ValueError(
                f"scale_enemy_slot_features requires enemy_slot_dim={len(ENEMY_SLOT_FEATURE_SCALES)}, "
                f"got {int(enemy_slots.shape[-1])}"
            )
        slots_f = slots_f * jnp.asarray(ENEMY_SLOT_FEATURE_SCALES, dtype=dtype)

    q = (self_embed @ attn.q_w + attn.q_b).reshape((*lead, num_heads, d_head))
    k = (slots_f @ attn.k_w + attn.k_b).reshape((*lead, k_slots, num_heads, d_head))
    v = (slots_f @ attn.v_w + attn.v_b).reshape((*lead, k_slots, num_heads, d_head))

    q_f = q.astype(jnp.float32)
    k_f = k.astype(jnp.float32)
    if use_qk_norm_gate:
        qk_mult = jnp.float32(1.3)
        q_f = _rms_norm(q_f, eps=1e-6) * qk_mult
        k_f = _rms_norm(k_f, eps=1e-6) * qk_mult

    scores = jnp.einsum("...hd,...khd->...hk", q_f, k_f) / jnp.float32(math.sqrt(d_head))
    mask_hk = present[..., None, :]
    masked_scores = jnp.where(mask_hk, scores, jnp.float32(-1e9))
    weights = jax.nn.softmax(masked_scores, axis=-1)
    weights = jnp.where(mask_hk, weights, jnp.float32(0.0))
    if use_enemy_ste_top1:
        w_soft_0 = weights[..., 0, :]
        w_hard_0 = jax.nn.one_hot(
            jnp.argmax(masked_scores[..., 0, :], axis=-1),
            k_slots,
            dtype=w_soft_0.dtype,
        ) * any_present.astype(w_soft_0.dtype)
        w_head0 = w_soft_0 + jax.lax.stop_gradient(w_hard_0 - w_soft_0)
        weights = weights.at[..., 0, :].set(w_head0)

    pooled_heads = jnp.einsum("...hk,...khd->...hd", weights.astype(dtype), v)
    if use_qk_norm_gate and attn.gate_w is not None and attn.gate_b is not None:
        gate_logits = (self_embed @ attn.gate_w + attn.gate_b).astype(jnp.float32)
        gate = (jnp.float32(2.0) * jax.nn.sigmoid(gate_logits)).astype(dtype)
        pooled_heads = pooled_heads * gate[..., None]
    pooled = pooled_heads.reshape((*lead, attn_dim))
    out = jnp.tanh(pooled @ attn.out_w + attn.out_b)
    if rms_norm_output:
        out = _rms_norm(out, eps=1e-6)
    return jnp.where(any_present, out, jnp.zeros_like(out))


def encode_actor_critic_obs(
    params: ActorCriticParams,
    obs: jax.Array,
    *,
    enemy_set_k: int = 0,
    enemy_slot_dim: int = 0,
    enemy_set_start: int | None = None,
    enemy_slots_override: jax.Array | None = None,
    use_enemy_qk_norm_gate: bool = False,
    use_encoder_rmsnorm_silu: bool = False,
    scale_enemy_slot_features: bool = False,
    use_enemy_ste_top1: bool = False,
) -> jax.Array:
    """Encode flat observations with optional 2-head cross-attention over visible enemy slots."""

    def _mlp(x: jax.Array) -> jax.Array:
        if use_encoder_rmsnorm_silu:
            h1 = _rms_norm(jax.nn.silu(x @ params.enc_w1 + params.enc_b1), eps=1e-6)
            return _rms_norm(jax.nn.silu(h1 @ params.enc_w2 + params.enc_b2), eps=1e-6)
        return jnp.tanh(jnp.tanh(x @ params.enc_w1 + params.enc_b1) @ params.enc_w2 + params.enc_b2)

    if params.enemy_attn is None or enemy_set_k <= 0 or enemy_slot_dim <= 0:
        return _mlp(obs)
    obs_w = int(obs.shape[-1])
    s, e = resolve_enemy_set_slice(obs_w, enemy_set_k, enemy_slot_dim, enemy_set_start)
    if e == obs_w:
        self_obs = obs[..., :s]
    elif s == 0:
        self_obs = obs[..., e:]
    else:
        self_obs = jnp.concatenate([obs[..., :s], obs[..., e:]], axis=-1)
    self_h = _mlp(self_obs)
    if enemy_slots_override is not None:
        slots = enemy_slots_override
    else:
        slots = obs[..., s:e].reshape((*obs.shape[:-1], enemy_set_k, enemy_slot_dim))
    enemy_ctx = encode_enemy_set(
        params.enemy_attn,
        self_h,
        slots,
        use_qk_norm_gate=use_enemy_qk_norm_gate,
        rms_norm_output=use_encoder_rmsnorm_silu,
        scale_enemy_slot_features=scale_enemy_slot_features,
        use_enemy_ste_top1=use_enemy_ste_top1,
    )
    return jnp.concatenate([self_h, enemy_ctx], axis=-1)


def _resolve_chunk_len(horizon: int, batch_size: int, num_minibatches: int, requested: int | None) -> int:
    if requested is not None:
        if ((horizon // requested) * batch_size) % num_minibatches != 0:
            raise ValueError(f"Cannot divide chunked batch into {num_minibatches} minibatches")
        return requested
    for candidate in range(horizon, 0, -1):
        if horizon % candidate == 0 and ((horizon // candidate) * batch_size) % num_minibatches == 0:
            return candidate
    raise ValueError(f"Cannot divide horizon={horizon} * batch_size={batch_size} into {num_minibatches} minibatches")


def _beta_entropy(alpha: jax.Array, beta: jax.Array, min_c: float = 1.0, max_c: float = 1e4) -> jax.Array:
    a, b = jnp.clip(alpha.astype(jnp.float32), min_c, max_c), jnp.clip(beta.astype(jnp.float32), min_c, max_c)
    lb = jax.lax.lgamma(a) + jax.lax.lgamma(b) - jax.lax.lgamma(a + b)
    ent = lb - (a - 1.0) * jax.lax.digamma(a) - (b - 1.0) * jax.lax.digamma(b) + (a + b - 2.0) * jax.lax.digamma(a + b)
    return jnp.sum(ent, axis=-1)


def _masked_mean(x: jax.Array, mask: jax.Array) -> jax.Array:
    w = mask.astype(jnp.float32)
    return jnp.sum(x.astype(jnp.float32) * w) / jnp.maximum(jnp.sum(w), jnp.float32(1.0))


def _masked_var(x: jax.Array, mask: jax.Array) -> jax.Array:
    w = mask.astype(jnp.float32)
    mean = _masked_mean(x, w)
    return jnp.sum(jnp.square(x.astype(jnp.float32) - mean) * w) / jnp.maximum(jnp.sum(w), jnp.float32(1.0))


def _explained_variance(targets: jax.Array, preds: jax.Array, mask: jax.Array | None = None) -> jax.Array:
    y, p = targets.astype(jnp.float32), preds.astype(jnp.float32)
    if mask is None:
        vy = jnp.var(y)
        return jnp.where(vy > 1e-8, 1.0 - jnp.var(y - p) / jnp.maximum(vy, 1e-8), 0.0)
    vy = _masked_var(y, mask)
    return jnp.where(vy > 1e-8, 1.0 - _masked_var(y - p, mask) / jnp.maximum(vy, 1e-8), 0.0)


@dataclass(frozen=True)
class RecurrentActorCritic:
    """Pure-JAX MLP encoder, ``GRUCellBlock``, bounded/discrete actor, and PopArt/symlog critic."""

    config: TrainerConfig
    obs_shape: tuple[int, ...]
    obs_dim: int
    action_dim: int
    action_shape: tuple[int, ...]
    action_dtype: Any
    is_discrete: bool
    action_low: int = 0
    beta_signed: bool = False
    binary_action_indices: tuple[int, ...] = ()
    categorical_action_slices: tuple[tuple[int, int], ...] = ()
    categorical_mask_obs_indices: tuple[tuple[int, ...], ...] = ()
    cont_action_dim: int = 0

    @classmethod
    def from_spec(cls, spec: EnvSpec, config: TrainerConfig) -> RecurrentActorCritic:
        """Construct network geometry from a static :class:`EnvSpec` and :class:`TrainerConfig`."""
        if not isinstance(spec.obs_spec, ArraySpec) or not isinstance(spec.action_spec, ArraySpec):
            raise TypeError("obs_spec and action_spec must be ArraySpec instances")
        obs_shape, act = spec.obs_spec.shape, spec.action_spec
        is_disc = bool(jnp.issubdtype(act.dtype, jnp.integer))
        bin_indices: tuple[int, ...] = ()
        cat_slices: tuple[tuple[int, int], ...] = ()
        cont_dim = 0
        if is_disc:
            if act.low is None or act.high is None:
                raise ValueError("Discrete action_spec must specify finite low and high bounds")
            low, dim = int(act.low), int(act.high) - int(act.low) + 1
            if dim < 2:
                raise ValueError(f"Discrete action count must be >= 2, got {dim}")
            beta_signed = False
        else:
            low, dim = 0, max(1, math.prod(act.shape))
            beta_signed = (
                config.action_dist == "beta"
                and act.low is not None
                and act.high is not None
                and float(act.low) == -1.0
                and float(act.high) == 1.0
            )
            if config.action_dist == "hybrid_bernoulli":
                bin_indices = tuple(sorted(int(i) for i in config.binary_action_indices))
                cat_slices = tuple((int(s), int(e)) for s, e in config.categorical_action_slices)
                if any(i < 0 or i >= dim for i in bin_indices):
                    raise ValueError(f"binary_action_indices {bin_indices} out of range for action_dim={dim}")
                if any(s < 0 or e > dim or e - s < 2 for s, e in cat_slices):
                    raise ValueError(f"categorical_action_slices {cat_slices} out of range for action_dim={dim}")
                cat_count = sum(e - s for s, e in cat_slices)
                cont_dim = dim - len(bin_indices) - cat_count
                if cont_dim < 1:
                    raise ValueError(
                        f"hybrid_bernoulli requires at least one continuous channel, got action_dim={dim}, "
                        f"binary_action_indices={bin_indices}, categorical_action_slices={cat_slices}"
                    )
            else:
                cont_dim = dim
        return cls(
            config,
            obs_shape,
            max(1, math.prod(obs_shape)),
            dim,
            act.shape,
            act.dtype,
            is_disc,
            low,
            beta_signed,
            bin_indices,
            cat_slices,
            tuple(tuple(int(i) for i in group) for group in config.categorical_mask_obs_indices),
            cont_dim,
        )

    def _categorical_masks_from_raw_obs(self, raw_obs: jax.Array) -> tuple[jax.Array | None, ...]:
        """Derive per-slice boolean masks (``0=none`` always True, ``1..K`` iff obs stock > 0)."""
        if not self.categorical_mask_obs_indices:
            return ()
        obs_f = raw_obs.astype(jnp.float32)
        obs_w = int(obs_f.shape[-1])
        lead = obs_f.shape[:-1]
        masks: list[jax.Array | None] = []
        for idx_group in self.categorical_mask_obs_indices:
            if not idx_group or max(idx_group) >= obs_w:
                masks.append(None)
                continue
            stock_pos = jnp.take(obs_f, jnp.asarray(idx_group, dtype=jnp.int32), axis=-1) > jnp.float32(0.0)
            none_ok = jnp.ones((*lead, 1), dtype=jnp.bool_)
            masks.append(jnp.concatenate([none_ok, stock_pos], axis=-1))
        return tuple(masks)

    @property
    def _gru(self) -> GRUCellBlock:
        return GRUCellBlock(hidden_size=self.config.hidden_dim)

    def gru_step(
        self, gru_params: Any, hidden: jax.Array, encoded: jax.Array, prev_done: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Run one reset-masked ``GRUCellBlock`` step with fused input/recurrent projections."""
        return fused_gru_step(gru_params, hidden, encoded, prev_done)

    def init_params(self, key: PRNGKey) -> ActorCriticParams:
        """Initialize all actor-critic parameters in float32."""
        k_e1, k_e2, k_gru, k_pi, k_v, k_attn = jax.random.split(key, 6)
        h = self.config.hidden_dim
        pi_d = 2 * self.action_dim if (not self.is_discrete and self.config.action_dist == "beta") else self.action_dim
        v_d = 1 if self.config.value_mode == "popart" else self.config.twohot_bins
        has_enemy_attn = self.config.enemy_set_k > 0 and self.config.enemy_slot_dim > 0
        if has_enemy_attn:
            s, e = resolve_enemy_set_slice(
                self.obs_dim,
                self.config.enemy_set_k,
                self.config.enemy_slot_dim,
                self.config.enemy_set_start,
            )
            self_obs_dim = self.obs_dim - (e - s)
            k_q, k_k, k_val, k_o = jax.random.split(k_attn, 4)
            qw, qb = _init_linear(k_q, h, ENEMY_ATTN_DIM, 1.0)
            kw, kb = _init_linear(k_k, self.config.enemy_slot_dim, ENEMY_ATTN_DIM, 1.0)
            vw_a, vb_a = _init_linear(k_val, self.config.enemy_slot_dim, ENEMY_ATTN_DIM, 1.0)
            ow, ob = _init_linear(k_o, ENEMY_ATTN_DIM, ENEMY_ATTN_DIM, 1.0)
            if self.config.use_enemy_qk_norm_gate:
                gate_w: jax.Array | None = jnp.zeros((h, ENEMY_ATTN_HEADS), jnp.float32)
                gate_b: jax.Array | None = jnp.zeros((ENEMY_ATTN_HEADS,), jnp.float32)
            else:
                gate_w = None
                gate_b = None
            enemy_attn: EnemyAttentionParams | None = EnemyAttentionParams(
                qw, qb, kw, kb, vw_a, vb_a, ow, ob, gate_w, gate_b
            )
            gru_in_dim = h + ENEMY_ATTN_DIM
        else:
            self_obs_dim = self.obs_dim
            enemy_attn = None
            gru_in_dim = h
        gru_init = self._gru.init(
            k_gru,
            init_gru_carry(1, h, jnp.float32),
            jnp.zeros((1, gru_in_dim), jnp.float32),
            jnp.zeros((1,), jnp.bool_),
        )
        gru_params = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), gru_init)
        is_tg = not self.is_discrete and self.config.action_dist == "tanh_gaussian"
        is_hb = not self.is_discrete and self.config.action_dist == "hybrid_bernoulli"
        if is_tg:
            log_std: jax.Array | None = jnp.zeros((self.action_dim,), jnp.float32)
        elif is_hb:
            log_std = jnp.zeros((self.cont_action_dim,), jnp.float32)
        else:
            log_std = None
        ew1, eb1 = _init_linear(k_e1, self_obs_dim, h, math.sqrt(2.0))
        ew2, eb2 = _init_linear(k_e2, h, h, math.sqrt(2.0))
        readout_init_mult = (
            1.0 if self.config.mup_base_width is None else (float(h) / float(self.config.mup_base_width))
        )
        pw, pb = _init_linear(k_pi, h, pi_d, 0.01 * readout_init_mult)
        if self.config.action_init_bias is not None:
            if len(self.config.action_init_bias) != self.action_dim:
                raise ValueError(
                    f"action_init_bias length ({len(self.config.action_init_bias)}) "
                    f"must match action_dim ({self.action_dim})"
                )
            bias_arr = jnp.asarray(self.config.action_init_bias, dtype=jnp.float32)
            if not self.is_discrete and self.config.action_dist == "beta":
                pb = jnp.concatenate([bias_arr, -bias_arr], axis=0)
            else:
                pb = bias_arr
        vw, vb = _init_linear(k_v, h, v_d, 1.0 * readout_init_mult)
        return ActorCriticParams(ew1, eb1, ew2, eb2, gru_params, pw, pb, log_std, vw, vb, enemy_attn)

    def _norm_obs(self, obs: jax.Array, obs_stats: RunningStats) -> jax.Array:
        return normalize_actor_critic_obs(
            obs,
            obs_stats,
            use_obs_norm=self.config.use_obs_norm,
            obs_clip=self.config.obs_clip,
            obs_min_std=self.config.obs_min_std,
            enemy_set_k=self.config.enemy_set_k,
            enemy_slot_dim=self.config.enemy_slot_dim,
            enemy_set_start=self.config.enemy_set_start,
        )

    def encode(
        self,
        params: ActorCriticParams,
        obs: jax.Array,
        *,
        enemy_slots_override: jax.Array | None = None,
    ) -> jax.Array:
        """Flatten trailing observation axes and apply the MLP + optional enemy-set attention encoder."""
        flat = obs.reshape((*obs.shape[: obs.ndim - len(self.obs_shape)], self.obs_dim))
        return encode_actor_critic_obs(
            params,
            flat,
            enemy_set_k=self.config.enemy_set_k,
            enemy_slot_dim=self.config.enemy_slot_dim,
            enemy_set_start=self.config.enemy_set_start,
            enemy_slots_override=enemy_slots_override,
            use_enemy_qk_norm_gate=self.config.use_enemy_qk_norm_gate,
            use_encoder_rmsnorm_silu=self.config.use_encoder_rmsnorm_silu,
            scale_enemy_slot_features=self.config.scale_enemy_slot_features,
            use_enemy_ste_top1=self.config.use_enemy_ste_top1,
        )

    def _pi_raw(self, params: ActorCriticParams, feat: jax.Array) -> jax.Array:
        proj = feat.astype(params.pi_w.dtype) @ params.pi_w
        if self.config.mup_base_width is not None:
            scale = jnp.asarray(
                mup_readout_scale(self.config.hidden_dim, self.config.mup_base_width),
                dtype=proj.dtype,
            )
            proj = proj * scale
        return proj + params.pi_b

    def _raw_value(self, params: ActorCriticParams, feat: jax.Array) -> jax.Array:
        proj = feat.astype(params.v_w.dtype) @ params.v_w
        if self.config.mup_base_width is not None:
            scale = jnp.asarray(
                mup_readout_scale(self.config.hidden_dim, self.config.mup_base_width),
                dtype=proj.dtype,
            )
            proj = proj * scale
        raw = proj + params.v_b
        return raw.squeeze(-1) if self.config.value_mode == "popart" else raw

    def decode_value(self, raw_value: jax.Array, popart_state: PopArtState) -> jax.Array:
        """Convert raw critic head output into unnormalized float32 scalar values."""
        if self.config.value_mode == "popart":
            return popart_denormalize(raw_value, popart_state)
        c = self.config
        return twohot_decode(raw_value, low=c.twohot_low, high=c.twohot_high, from_logits=True, use_symlog=True)

    def _beta_params(self, raw: jax.Array) -> tuple[jax.Array, jax.Array]:
        a_raw, b_raw = jnp.split(raw.astype(jnp.float32), 2, axis=-1)
        return jax.nn.softplus(a_raw) + 1.0, jax.nn.softplus(b_raw) + 1.0

    def _sample_action(
        self,
        key: PRNGKey,
        params: ActorCriticParams,
        feat: jax.Array,
        *,
        categorical_masks: tuple[jax.Array | None, ...] = (),
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        pi_raw, lead = self._pi_raw(params, feat), feat.shape[:-1]
        if self.is_discrete:
            logits = pi_raw.astype(jnp.float32)
            idx = jax.random.categorical(key, logits, axis=-1)
            lp = jnp.take_along_axis(jax.nn.log_softmax(logits, axis=-1), idx[..., None], axis=-1).squeeze(-1)
            raw_dummy = jnp.zeros((*lead, self.action_dim), jnp.float32)
            return (
                (idx + jnp.int32(self.action_low)).astype(self.action_dtype).reshape((*lead, *self.action_shape)),
                lp,
                raw_dummy,
            )
        if self.config.action_dist == "hybrid_bernoulli":
            assert params.pi_log_std is not None
            flat_act, raw_u, lp = hybrid_bernoulli_sample_with_raw(
                key,
                pi_raw.astype(jnp.float32),
                params.pi_log_std.astype(jnp.float32),
                self.binary_action_indices,
                categorical_slices=self.categorical_action_slices,
                categorical_masks=categorical_masks,
                log_std_min=self.config.log_std_min,
                log_std_max=self.config.log_std_max,
            )
        elif self.config.action_dist == "tanh_gaussian":
            assert params.pi_log_std is not None
            mean = pi_raw.astype(jnp.float32)
            flat_act, raw_u, lp = tanh_gaussian_sample_with_raw(
                key,
                mean,
                jnp.broadcast_to(params.pi_log_std.astype(jnp.float32), mean.shape),
                log_std_min=self.config.log_std_min,
                log_std_max=self.config.log_std_max,
            )
        else:
            alpha, beta = self._beta_params(pi_raw)
            u = beta_sample(key, alpha, beta)
            if self.beta_signed:
                flat_act = jnp.float32(2.0) * u - jnp.float32(1.0)
                # Re-map via the same float32 round-trip used in _action_stats so PPO log_ratio is exact.
                u_eval = jnp.float32(0.5) * (flat_act + jnp.float32(1.0))
                lp = beta_log_prob(alpha, beta, u_eval) - jnp.float32(self.action_dim * math.log(2.0))
            else:
                flat_act = u
                lp = beta_log_prob(alpha, beta, u)
            raw_u = flat_act.astype(jnp.float32)
        return flat_act.astype(self.action_dtype).reshape((*lead, *self.action_shape)), lp, raw_u

    def _action_stats_from_pi_raw(
        self,
        params: ActorCriticParams,
        pi_raw: jax.Array,
        lead: tuple[int, ...],
        action: jax.Array,
        raw_action: jax.Array | None = None,
        *,
        categorical_masks: tuple[jax.Array | None, ...] = (),
    ) -> tuple[jax.Array, jax.Array]:
        if self.is_discrete:
            log_probs = jax.nn.log_softmax(pi_raw.astype(jnp.float32), axis=-1)
            idx = jnp.clip(action.astype(jnp.int32) - jnp.int32(self.action_low), 0, self.action_dim - 1).reshape(lead)
            return jnp.take_along_axis(log_probs, idx[..., None], axis=-1).squeeze(-1), -jnp.sum(
                jnp.exp(log_probs) * log_probs, axis=-1
            )
        flat_act = action.astype(jnp.float32).reshape((*lead, self.action_dim))
        if self.config.action_dist == "hybrid_bernoulli":
            assert params.pi_log_std is not None
            raw_flat = None if raw_action is None else raw_action.astype(jnp.float32).reshape((*lead, self.action_dim))
            lp = hybrid_bernoulli_log_prob(
                pi_raw.astype(jnp.float32),
                params.pi_log_std.astype(jnp.float32),
                flat_act,
                self.binary_action_indices,
                categorical_slices=self.categorical_action_slices,
                categorical_masks=categorical_masks,
                raw_action=raw_flat,
                log_std_min=self.config.log_std_min,
                log_std_max=self.config.log_std_max,
            )
            ent = hybrid_bernoulli_entropy_from_raw(
                pi_raw.astype(jnp.float32),
                params.pi_log_std.astype(jnp.float32),
                flat_act,
                self.binary_action_indices,
                categorical_slices=self.categorical_action_slices,
                categorical_masks=categorical_masks,
                raw_action=raw_flat,
                log_std_min=self.config.log_std_min,
                log_std_max=self.config.log_std_max,
            )
            return lp, ent
        if self.config.action_dist == "tanh_gaussian":
            assert params.pi_log_std is not None
            mean = pi_raw.astype(jnp.float32)
            ls = jnp.broadcast_to(params.pi_log_std.astype(jnp.float32), mean.shape)
            raw_flat = None if raw_action is None else raw_action.astype(jnp.float32).reshape((*lead, self.action_dim))
            lp = tanh_gaussian_log_prob(
                mean,
                ls,
                flat_act,
                raw_action=raw_flat,
                log_std_min=self.config.log_std_min,
                log_std_max=self.config.log_std_max,
            )
            ent = tanh_gaussian_entropy_from_raw(
                mean,
                ls,
                flat_act,
                raw_action=raw_flat,
                log_std_min=self.config.log_std_min,
                log_std_max=self.config.log_std_max,
            )
            return lp, ent
        alpha, beta = self._beta_params(pi_raw)
        if self.beta_signed:
            u = jnp.float32(0.5) * (flat_act + jnp.float32(1.0))
            log_jac = jnp.float32(self.action_dim * math.log(2.0))
            return beta_log_prob(alpha, beta, u) - log_jac, _beta_entropy(alpha, beta) + log_jac
        return beta_log_prob(alpha, beta, flat_act), _beta_entropy(alpha, beta)

    def _action_stats(
        self,
        params: ActorCriticParams,
        feat: jax.Array,
        action: jax.Array,
        raw_action: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        pi_raw = self._pi_raw(params, feat)
        return self._action_stats_from_pi_raw(params, pi_raw, feat.shape[:-1], action, raw_action=raw_action)

    def step(
        self,
        key: PRNGKey,
        policy_params: PolicyBundle,
        policy_state: RecurrentPolicyState,
        obs: jax.Array,
        *,
        categorical_masks: tuple[jax.Array | None, ...] | None = None,
    ) -> tuple[jax.Array, RecurrentPolicyState, dict[str, jax.Array]]:
        """Run one batched rollout step matching :class:`env_contract.PolicyFn`."""
        params, obs_stats, popart_state = policy_params
        normed = self._norm_obs(obs, obs_stats)
        if self.config.use_bf16:
            fwd_params = cast_params_for_bf16_forward(params)
            enc = self.encode(fwd_params, cast_bf16(normed))
            next_hidden_raw, feat = self.gru_step(
                fwd_params.gru, policy_state.hidden.astype(jnp.bfloat16), enc, policy_state.prev_done
            )
            next_hidden = next_hidden_raw.astype(jnp.float32)
        else:
            fwd_params = params
            enc = self.encode(fwd_params, normed)
            next_hidden, feat = self.gru_step(fwd_params.gru, policy_state.hidden, enc, policy_state.prev_done)
        cat_masks = self._categorical_masks_from_raw_obs(obs) if categorical_masks is None else categorical_masks
        action, log_prob, raw_action = self._sample_action(key, fwd_params, feat, categorical_masks=cat_masks)
        aux: dict[str, jax.Array] = {
            "log_prob": log_prob,
            "raw_action": raw_action,
            "value": self.decode_value(self._raw_value(fwd_params, feat), popart_state),
            "hidden_in": policy_state.hidden,
            "hidden_out": next_hidden,
            "prev_done": policy_state.prev_done,
        }
        if cat_masks and cat_masks[0] is not None:
            aux["cat_mask"] = cat_masks[0].astype(jnp.bool_)
        return action, RecurrentPolicyState(next_hidden, jnp.zeros_like(policy_state.prev_done)), aux

    def predict_value(self, policy_params: PolicyBundle, hidden: jax.Array, obs: jax.Array) -> jax.Array:
        """Predict unnormalized scalar values for bootstrap observations."""
        params, obs_stats, popart_state = policy_params
        no_done = jnp.zeros(obs.shape[: -len(self.obs_shape)], dtype=jnp.bool_)
        normed = self._norm_obs(obs, obs_stats)
        if self.config.use_bf16:
            fwd_params = cast_params_for_bf16_forward(params)
            _, feat = self.gru_step(
                fwd_params.gru,
                hidden.astype(jnp.bfloat16),
                self.encode(fwd_params, cast_bf16(normed)),
                no_done,
            )
        else:
            fwd_params = params
            _, feat = self.gru_step(fwd_params.gru, hidden, self.encode(fwd_params, normed), no_done)
        return self.decode_value(self._raw_value(fwd_params, feat), popart_state)

    def eval_sequence_with_raw(
        self,
        params: ActorCriticParams,
        hidden_init: jax.Array,
        obs_seq: jax.Array,
        action_seq: jax.Array,
        prev_done_seq: jax.Array,
        *,
        raw_action_seq: jax.Array | None = None,
        categorical_masks: tuple[jax.Array | None, ...] = (),
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Evaluate a ``(T, B, ...)`` sequence chunk, also returning raw actor outputs ``pi_raw``."""
        encoded = self.encode(params, obs_seq)
        _, feats = fused_gru_scan(
            params.gru,
            hidden_init.astype(encoded.dtype),
            encoded,
            prev_done_seq,
            unroll=DEFAULT_GRU_SCAN_UNROLL,
        )
        pi_raw = self._pi_raw(params, feats)
        lp, ent = self._action_stats_from_pi_raw(
            params,
            pi_raw,
            feats.shape[:-1],
            action_seq,
            raw_action=raw_action_seq,
            categorical_masks=categorical_masks,
        )
        return lp, self._raw_value(params, feats), ent, pi_raw

    def eval_sequence(
        self,
        params: ActorCriticParams,
        hidden_init: jax.Array,
        obs_seq: jax.Array,
        action_seq: jax.Array,
        prev_done_seq: jax.Array,
        *,
        raw_action_seq: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Evaluate a ``(T, B, ...)`` sequence chunk with exact GRU reset masking."""
        lp, v_raw, ent, _ = self.eval_sequence_with_raw(
            params,
            hidden_init,
            obs_seq,
            action_seq,
            prev_done_seq,
            raw_action_seq=raw_action_seq,
        )
        return lp, v_raw, ent


def _reset_recurrent_state(ps: RecurrentPolicyState, reset_mask: jax.Array) -> RecurrentPolicyState:
    mask = reset_mask.astype(jnp.bool_)
    return RecurrentPolicyState(jnp.where(mask[..., None], jnp.zeros_like(ps.hidden), ps.hidden), mask)


def _hyperball_param_mask(params: Any) -> Any:
    """Return a boolean PyTree marking 2D hidden weight matrices for Hyperball/MuonH updates.

    Includes ``enc_w1``, ``enc_w2``, 2D GRU kernels, and 2D ``EnemyAttentionParams`` projections
    (``q_w``, ``k_w``, ``v_w``, ``out_w``). Excludes 1D biases, zero-initialized ``gate_w``,
    output heads (``pi_w``, ``pi_b``, ``pi_log_std``), and PopArt/critic heads (``v_w``, ``v_b``).
    """
    p = cast(ActorCriticParams, params)
    gru_mask = jax.tree.map(lambda x: isinstance(x, jax.Array) and x.ndim == 2, p.gru)
    attn_mask: EnemyAttentionParams | None
    if p.enemy_attn is None:
        attn_mask = None
    else:
        attn_mask = EnemyAttentionParams(
            q_w=cast(Any, True),
            q_b=cast(Any, False),
            k_w=cast(Any, True),
            k_b=cast(Any, False),
            v_w=cast(Any, True),
            v_b=cast(Any, False),
            out_w=cast(Any, True),
            out_b=cast(Any, False),
            gate_w=None if p.enemy_attn.gate_w is None else cast(Any, False),
            gate_b=None if p.enemy_attn.gate_b is None else cast(Any, False),
        )
    return ActorCriticParams(
        enc_w1=cast(Any, True),
        enc_b1=cast(Any, False),
        enc_w2=cast(Any, True),
        enc_b2=cast(Any, False),
        gru=gru_mask,
        pi_w=cast(Any, False),
        pi_b=cast(Any, False),
        pi_log_std=None if p.pi_log_std is None else cast(Any, False),
        v_w=cast(Any, False),
        v_b=cast(Any, False),
        enemy_attn=attn_mask,
    )


def _mup_lr_scale_tree(params: Any, *, hidden_dim: int, mup_base_width: int) -> Any:
    """Return per-leaf μP LR multipliers: ``mup_base_width / hidden_dim`` for hidden-to-hidden & readout 2D matrices."""
    p = cast(ActorCriticParams, params)
    inv_mult = mup_readout_scale(hidden_dim, mup_base_width)
    gru_scales = jax.tree.map(lambda x: inv_mult if (isinstance(x, jax.Array) and x.ndim == 2) else 1.0, p.gru)
    attn_scales: EnemyAttentionParams | None
    if p.enemy_attn is None:
        attn_scales = None
    else:
        attn_scales = EnemyAttentionParams(
            q_w=cast(Any, inv_mult),
            q_b=cast(Any, 1.0),
            k_w=cast(Any, inv_mult),
            k_b=cast(Any, 1.0),
            v_w=cast(Any, inv_mult),
            v_b=cast(Any, 1.0),
            out_w=cast(Any, inv_mult),
            out_b=cast(Any, 1.0),
            gate_w=None if p.enemy_attn.gate_w is None else cast(Any, 1.0),
            gate_b=None if p.enemy_attn.gate_b is None else cast(Any, 1.0),
        )
    return ActorCriticParams(
        enc_w1=cast(Any, 1.0),
        enc_b1=cast(Any, 1.0),
        enc_w2=cast(Any, inv_mult),
        enc_b2=cast(Any, 1.0),
        gru=gru_scales,
        pi_w=cast(Any, inv_mult),
        pi_b=cast(Any, 1.0),
        pi_log_std=None if p.pi_log_std is None else cast(Any, 1.0),
        v_w=cast(Any, inv_mult),
        v_b=cast(Any, 1.0),
        enemy_attn=attn_scales,
    )


def _make_optimizer(config: TrainerConfig) -> optax.GradientTransformation:
    lr_scale_fn: Callable[[Any], Any] | None = None
    if config.mup_base_width is not None:
        base_w = config.mup_base_width
        h_dim = config.hidden_dim

        def _scale_fn(params: Any) -> Any:
            return _mup_lr_scale_tree(params, hidden_dim=h_dim, mup_base_width=base_w)

        lr_scale_fn = _scale_fn
    if config.optimizer_mode == "adamh":
        return make_adamh_optimizer(
            config.learning_rate, config.max_grad_norm, _hyperball_param_mask, eps=1e-5, lr_scale_fn=lr_scale_fn
        )
    if config.optimizer_mode == "muonh":
        return make_muonh_optimizer(
            config.learning_rate, config.max_grad_norm, _hyperball_param_mask, adam_eps=1e-5, lr_scale_fn=lr_scale_fn
        )
    return make_adam_optimizer(config.learning_rate, config.max_grad_norm, eps=1e-5, lr_scale_fn=lr_scale_fn)


def _ppo_chunk_loss(
    p_fp32: ActorCriticParams,
    chunk: _TrajectoryChunks,
    model: RecurrentActorCritic,
    hp: PPOHyperParams,
    dyn_hparams: DynamicPPOHyperParams | None = None,
) -> tuple[jax.Array, LossAux]:
    cfg, h_init = model.config, jax.lax.stop_gradient(chunk.hidden_in[0].astype(jnp.float32))
    clip_eps = jnp.float32(hp.clip_eps) if dyn_hparams is None else dyn_hparams.clip_eps.astype(jnp.float32)
    ent_coef = jnp.float32(hp.entropy_coef) if dyn_hparams is None else dyn_hparams.ent_coef.astype(jnp.float32)
    cat_masks = (chunk.cat_mask,) if chunk.cat_mask is not None else ()
    if hp.use_bf16:
        lp_raw, v_raw, ent_raw, pi_raw = model.eval_sequence_with_raw(
            cast_params_for_bf16_forward(p_fp32),
            h_init,
            cast_bf16(chunk.obs),
            chunk.action,
            chunk.prev_done,
            raw_action_seq=chunk.raw_action,
            categorical_masks=cat_masks,
        )
    else:
        lp_raw, v_raw, ent_raw, pi_raw = model.eval_sequence_with_raw(
            p_fp32,
            h_init,
            chunk.obs,
            chunk.action,
            chunk.prev_done,
            raw_action_seq=chunk.raw_action,
            categorical_masks=cat_masks,
        )
    mask = chunk.valid_mask.astype(jnp.float32)
    log_ratio = lp_raw.astype(jnp.float32) - chunk.old_log_prob
    ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
    pg_loss = _masked_mean(
        jnp.maximum(
            -chunk.advantage * ratio,
            -chunk.advantage * jnp.clip(ratio, jnp.float32(1.0) - clip_eps, jnp.float32(1.0) + clip_eps),
        ),
        mask,
    )
    if cfg.value_mode == "popart":
        v = v_raw.astype(jnp.float32)
        v_clip = chunk.old_value + jnp.clip(v - chunk.old_value, -hp.value_clip_eps, hp.value_clip_eps)
        v_loss = 0.5 * _masked_mean(
            jnp.maximum(jnp.square(v - chunk.returns), jnp.square(v_clip - chunk.returns)), mask
        )
    else:
        t_probs = twohot_encode(
            chunk.returns, num_bins=cfg.twohot_bins, low=cfg.twohot_low, high=cfg.twohot_high, use_symlog=True
        )
        v_loss = -_masked_mean(jnp.sum(t_probs * jax.nn.log_softmax(v_raw.astype(jnp.float32), axis=-1), axis=-1), mask)
    ent_mean = _masked_mean(ent_raw.astype(jnp.float32), mask)
    approx_kl = _masked_mean((ratio - 1.0) - log_ratio, mask)
    clip_frac = _masked_mean((jnp.abs(ratio - jnp.float32(1.0)) > clip_eps).astype(jnp.float32), mask)
    aux: LossAux = (pg_loss, v_loss, ent_mean, approx_kl, clip_frac)
    total_loss = pg_loss + jnp.float32(hp.value_coef) * v_loss - ent_coef * ent_mean
    if (
        hp.action_mean_hinge_coef > 0.0
        and not model.is_discrete
        and cfg.action_dist in ("tanh_gaussian", "hybrid_bernoulli")
    ):
        if cfg.action_dist == "hybrid_bernoulli":
            non_cont = set(model.binary_action_indices)
            for s, e in model.categorical_action_slices:
                non_cont.update(range(s, e))
            cont_idx = jnp.asarray([i for i in range(model.action_dim) if i not in non_cont], dtype=jnp.int32)
            cont_mean = jnp.take(pi_raw, cont_idx, axis=-1)
        else:
            cont_mean = pi_raw
        excess = jnp.maximum(
            jnp.abs(cont_mean.astype(jnp.float32)) - jnp.float32(hp.action_mean_hinge_limit),
            jnp.float32(0.0),
        )
        hinge_loss = _masked_mean(jnp.mean(jnp.square(excess), axis=-1), mask)
        total_loss = total_loss + jnp.float32(hp.action_mean_hinge_coef) * hinge_loss
    return total_loss, aux


def _run_ppo_epochs(
    key: PRNGKey,
    params: ActorCriticParams,
    opt_state: optax.OptState,
    full_traj: _TrajectoryChunks,
    *,
    model: RecurrentActorCritic,
    optimizer: optax.GradientTransformation,
    chunk_len: int,
    dyn_hparams: DynamicPPOHyperParams | None = None,
) -> tuple[ActorCriticParams, optax.OptState, LossAux, jax.Array]:
    cfg, hp = model.config, model.config.ppo_hyperparams()
    loss_and_grad = jax.value_and_grad(lambda p, mb: _ppo_chunk_loss(p, mb, model, hp, dyn_hparams), has_aux=True)
    target_kl = float(hp.target_kl) if (hp.target_kl is not None and hp.target_kl > 0.0) else 0.0
    use_kl_stop = jnp.asarray(hp.target_kl is not None and hp.target_kl > 0.0, dtype=jnp.bool_)
    target_kl_arr = jnp.asarray(target_kl, dtype=jnp.float32)
    lr_scale = (
        None
        if dyn_hparams is None
        else dyn_hparams.learning_rate.astype(jnp.float32) / jnp.float32(max(float(cfg.learning_rate), 1e-12))
    )

    def _mb_step(
        carry: tuple[ActorCriticParams, optax.OptState], mb: _TrajectoryChunks
    ) -> tuple[tuple[ActorCriticParams, optax.OptState], LossAux]:
        p, opt_s = carry
        (_, aux), grads = loss_and_grad(p, mb)
        updates, new_opt_s = optimizer.update(cast_fp32(grads), opt_s, cast(optax.Params, p))
        if lr_scale is not None:
            updates = jax.tree.map(lambda u: u * lr_scale, updates)
        new_p = cast(ActorCriticParams, optax.apply_updates(cast(optax.Params, p), updates))
        if lr_scale is not None and cfg.optimizer_mode in ("adamh", "muonh"):
            hb_state = cast(tuple[Any, ...], new_opt_s)[-1]
            new_p = project_params_to_hyperball(new_p, hb_state, _hyperball_param_mask)
        return (new_p, new_opt_s), aux

    def _run_epoch(ec: EpochCarry) -> EpochCarry:
        rng, p, opt_s, _, epochs_run, sums = ec
        rng, perm_key = jax.random.split(rng)
        mb_tree = shuffle_trajectory_chunks(
            perm_key, full_traj, chunk_len=chunk_len, num_minibatches=cfg.num_minibatches
        )
        (new_p, new_opt_s), mb_aux = jax.lax.scan(_mb_step, (p, opt_s), mb_tree)
        pg_l, v_l, ent_m, kl_m, clip_f = (jnp.mean(x) for x in mb_aux)
        new_sums = (sums[0] + pg_l, sums[1] + v_l, sums[2] + ent_m, sums[3] + kl_m, sums[4] + clip_f)
        return (rng, new_p, new_opt_s, use_kl_stop & (kl_m > target_kl_arr), epochs_run + 1.0, new_sums)

    z = jnp.asarray(0.0, jnp.float32)
    init_ec: EpochCarry = (key, params, opt_state, jnp.asarray(False), z, (z, z, z, z, z))
    (_, new_p, new_opt, _, epochs_run, sums), _ = jax.lax.scan(
        lambda ec, _: (jax.lax.cond(ec[3], lambda c: c, _run_epoch, ec), None), init_ec, xs=None, length=cfg.num_epochs
    )
    return new_p, new_opt, sums, epochs_run


def init_train_state[StateT, EnvParamsT](
    key: PRNGKey,
    spec: EnvSpec,
    reset_fn: ResetFn[StateT, jax.Array, EnvParamsT],
    env_params: EnvParamsT,
    config: TrainerConfig,
    *,
    extract_state_fn: Callable[[StateT], Any] | None = None,
) -> TrainState:
    """Initialize a :class:`TrainState` with distinct allocated buffers per leaf."""
    if not isinstance(spec.obs_spec, ArraySpec):
        raise TypeError(f"Expected ArraySpec obs_spec, got {type(spec.obs_spec).__name__}")
    k_params, k_env = jax.random.split(key)
    params = RecurrentActorCritic.from_spec(spec, config).init_params(k_params)
    opt_state = _make_optimizer(config).init(cast(optax.Params, params))
    env_state, obs = reset_fn(k_env, env_params)
    ps = RecurrentPolicyState(
        init_gru_carry(spec.batch_size, config.hidden_dim, jnp.float32), jnp.zeros((spec.batch_size,), jnp.bool_)
    )
    obs_s, pa_s = init_running_stats(spec.obs_spec.shape), init_popart(())
    hard_buf = (
        init_hard_state_buffer(
            env_state if extract_state_fn is None else extract_state_fn(env_state),
            obs,
            config.hard_state_buffer_size,
        )
        if config.hard_state_mix_prob > 0.0
        else None
    )
    carry = RolloutCarry(env_state, obs, ps, hard_state_buffer=hard_buf)
    return _clone_distinct_buffers(TrainState(params, opt_state, obs_s, pa_s, carry, jnp.int32(0)))


def _resolve_rollout_reset_pool[StateT, EnvParamsT](
    step_fn: StepFn[StateT, jax.Array, EnvParamsT],
    reset_fn: ResetFn[StateT, jax.Array, EnvParamsT],
    *,
    auto_reset: bool,
) -> tuple[
    StepFn[StateT, jax.Array, EnvParamsT],
    ResetFn[Any, jax.Array, EnvParamsT] | None,
    Callable[[jax.Array, Any, StateT], StateT] | None,
    Callable[[StateT], Any] | None,
    int,
]:
    """Resolve ``(scan_step_fn, pool_reset_fn, select_state_fn, extract_state_fn, agents_per_env)``."""
    if auto_reset:
        return step_fn, reset_fn, None, None, 1
    if isinstance(step_fn, AutoResetStep):
        return (
            step_fn.raw_step_fn,
            step_fn.reset_fn,
            step_fn.select_state_fn,
            step_fn.extract_state_fn,
            step_fn.agents_per_env,
        )
    return step_fn, None, None, None, 1


def make_rollout_fn[StateT, EnvParamsT](
    spec: EnvSpec,
    step_fn: StepFn[StateT, jax.Array, EnvParamsT],
    reset_fn: ResetFn[StateT, jax.Array, EnvParamsT],
    config: TrainerConfig,
    *,
    auto_reset: bool = False,
) -> Callable[[PRNGKey, RolloutCarry, PolicyBundle, EnvParamsT], tuple[RolloutCarry, RolloutBatch]]:
    """Build a standalone donated ``jax.jit`` rollout function."""
    model = RecurrentActorCritic.from_spec(spec, config)
    scan_step_fn, pool_reset_fn, select_state_fn, extract_state_fn, agents_per_env = _resolve_rollout_reset_pool(
        step_fn, reset_fn, auto_reset=auto_reset
    )
    return make_jitted_rollout(
        scan_step_fn,
        model.step,
        horizon=config.horizon,
        donate_carry=True,
        reset_policy_state_fn=_reset_recurrent_state,
        obs_dtype=jnp.bfloat16 if config.use_bf16 else None,
        reset_fn=pool_reset_fn,
        select_state_fn=select_state_fn,
        extract_state_fn=extract_state_fn,
        hard_state_mix_prob=config.hard_state_mix_prob,
        hard_state_lead_ticks=config.hard_state_lead_ticks,
        agents_per_env=agents_per_env,
    )


def _resolve_her_goals(
    traj: RolloutBatch,
    achieved_key: str | None,
    desired_key: str | None,
) -> tuple[jax.Array, jax.Array]:
    """Extract ``(achieved_goals, desired_goals)`` of shape ``(T, B, G)`` from a rollout batch."""
    info = traj.info
    a_key = "achieved_goal" if achieved_key is None else achieved_key
    d_key = "desired_goal" if desired_key is None else desired_key
    if a_key in info and d_key in info:
        achieved = info[a_key].astype(jnp.float32)
        desired = info[d_key].astype(jnp.float32)
    else:
        obs_flat = traj.obs.astype(jnp.float32).reshape((traj.obs.shape[0], traj.obs.shape[1], -1))
        goal_dim = min(3, int(obs_flat.shape[-1]))
        achieved = obs_flat[..., :goal_dim]
        desired = achieved
    if achieved.ndim == 2:
        achieved = achieved[..., None]
    if desired.ndim == 2:
        desired = desired[..., None]
    return achieved, desired


def _resolve_gae_done_flags(traj: RolloutBatch) -> tuple[jax.Array, jax.Array]:
    """Return ``(gae_terminated, gae_truncated)`` suppressing bootstrap on terminal timeouts."""
    raw_term_timeout = traj.info.get("terminal_timeout")
    if raw_term_timeout is None:
        return traj.terminated, traj.truncated
    tt = raw_term_timeout.astype(jnp.bool_)
    return traj.terminated | tt, traj.truncated & (~tt)


def _prepare_rollout_chunks(
    state: TrainState,
    traj: RolloutBatch,
    rewards_for_gae: jax.Array,
    *,
    model: RecurrentActorCritic,
    config: TrainerConfig,
) -> tuple[_TrajectoryChunks, ActorCriticParams, PopArtState, jax.Array, jax.Array, jax.Array]:
    """Compute GAE, PopArt update, and masked trajectory chunks from a collected rollout."""
    bundle: PolicyBundle = (state.params, state.obs_stats, state.popart_state)
    old_lp, old_v = traj.policy_aux["log_prob"].astype(jnp.float32), traj.policy_aux["value"].astype(jnp.float32)
    raw_act = traj.policy_aux["raw_action"].astype(jnp.float32)
    h_out = traj.policy_aux["hidden_out"].astype(jnp.float32)
    final_obs = traj.info.get("final_obs", traj.obs)
    raw_valid = traj.info.get("valid_mask")
    valid_mask = jnp.ones(traj.reward.shape, dtype=jnp.bool_) if raw_valid is None else raw_valid.astype(jnp.bool_)
    gae_terminated, gae_truncated = _resolve_gae_done_flags(traj)

    def _gae_with_per_step_boot() -> tuple[jax.Array, jax.Array]:
        boot_v = jax.vmap(lambda h_t, o_t: model.predict_value(bundle, h_t, o_t))(h_out, final_obs)
        return compute_gae(
            rewards_for_gae,
            old_v,
            boot_v,
            gae_terminated,
            gae_truncated,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )

    def _gae_with_last_boot() -> tuple[jax.Array, jax.Array]:
        final_obs_last = jax.tree.map(lambda x: x[-1], final_obs)
        boot_v_last = model.predict_value(bundle, h_out[-1], final_obs_last)
        return compute_gae(
            rewards_for_gae,
            old_v,
            boot_v_last,
            gae_terminated,
            gae_truncated,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )

    adv, returns = jax.lax.cond(jnp.any(gae_truncated), _gae_with_per_step_boot, _gae_with_last_boot)
    if config.normalize_advantages:
        adv_used = (adv - _masked_mean(adv, valid_mask)) / jnp.sqrt(_masked_var(adv, valid_mask) + jnp.float32(1e-8))
    else:
        adv_used = adv
    if config.value_mode == "popart":
        new_pa, new_vw, new_vb = popart_update(
            state.popart_state, state.params.v_w, state.params.v_b, returns, beta=config.popart_beta, mask=valid_mask
        )
        p_ppo = state.params._replace(v_w=new_vw, v_b=new_vb)
        old_v_ppo, ret_ppo = popart_normalize(old_v, new_pa), popart_normalize(returns, new_pa)
    else:
        new_pa, p_ppo, old_v_ppo, ret_ppo = state.popart_state, state.params, old_v, returns
    h_in, p_done = traj.policy_aux["hidden_in"].astype(jnp.float32), traj.policy_aux["prev_done"].astype(jnp.bool_)
    stored_cat_mask = traj.policy_aux.get("cat_mask")
    if stored_cat_mask is not None:
        cat_mask: jax.Array | None = stored_cat_mask.astype(jnp.bool_)
    else:
        cat_masks = model._categorical_masks_from_raw_obs(traj.obs)
        cat_mask = cat_masks[0] if cat_masks else None
    norm_obs = model._norm_obs(traj.obs, state.obs_stats)
    chunks = _TrajectoryChunks(
        cast_bf16(norm_obs) if config.use_bf16 else norm_obs,
        traj.action,
        raw_act,
        old_lp,
        old_v_ppo,
        adv_used.astype(jnp.float32),
        ret_ppo.astype(jnp.float32),
        h_in,
        p_done,
        valid_mask,
        cat_mask,
    )
    return chunks, p_ppo, new_pa, returns, old_v, valid_mask


def _build_train_step_body[StateT, EnvParamsT](
    spec: EnvSpec,
    step_fn: StepFn[StateT, jax.Array, EnvParamsT],
    reset_fn: ResetFn[StateT, jax.Array, EnvParamsT],
    config: TrainerConfig,
    *,
    auto_reset: bool = False,
    use_her: bool = False,
    her_strategy: HERStrategy = "future",
    her_relabel_prob: float = 0.8,
    her_goal_tolerance: float = 1e-3,
    her_achieved_goal_key: str | None = None,
    her_desired_goal_key: str | None = None,
    categorical_mask_fn: Callable[[StateT], jax.Array] | None = None,
) -> Callable[..., tuple[TrainState, dict[str, jax.Array]]]:
    """Build the pure rollout+PPO update function accepting ``env_params`` and optional ``dyn_hparams``."""
    model, optimizer = RecurrentActorCritic.from_spec(spec, config), _make_optimizer(config)
    chunk_len = _resolve_chunk_len(config.horizon, spec.batch_size, config.num_minibatches, config.chunk_len)
    scan_step_fn, pool_reset_fn, select_state_fn, extract_state_fn, agents_per_env = _resolve_rollout_reset_pool(
        step_fn, reset_fn, auto_reset=auto_reset
    )
    policy_kwargs_fn: Callable[[StateT], dict[str, Any]] | None = None
    if categorical_mask_fn is not None:

        def _policy_kwargs(env_state: StateT) -> dict[str, Any]:
            return {"categorical_masks": (categorical_mask_fn(env_state),)}

        policy_kwargs_fn = _policy_kwargs

    def _train_step(
        key: PRNGKey,
        state: TrainState,
        env_params: EnvParamsT,
        dyn_hparams: DynamicPPOHyperParams | None = None,
    ) -> tuple[TrainState, dict[str, jax.Array]]:
        if use_her:
            k_roll, k_her, k_upd = jax.random.split(key, 3)
        else:
            k_roll, k_upd = jax.random.split(key)
            k_her = k_upd
        bundle: PolicyBundle = (state.params, state.obs_stats, state.popart_state)
        final_carry, traj = rollout_scan(
            k_roll,
            state.carry,
            bundle,
            env_params,
            step_fn=scan_step_fn,
            policy_fn=model.step,
            horizon=config.horizon,
            reset_policy_state_fn=_reset_recurrent_state,
            policy_kwargs_fn=policy_kwargs_fn,
            obs_dtype=jnp.bfloat16 if config.use_bf16 else None,
            reset_fn=pool_reset_fn,
            select_state_fn=select_state_fn,
            extract_state_fn=extract_state_fn,
            hard_state_mix_prob=config.hard_state_mix_prob,
            hard_state_lead_ticks=config.hard_state_lead_ticks,
            agents_per_env=agents_per_env,
        )
        rewards_for_gae = traj.reward
        her_metrics: dict[str, jax.Array] = {}
        if use_her:
            achieved_g, desired_g = _resolve_her_goals(traj, her_achieved_goal_key, her_desired_goal_key)
            reset_mask = traj.terminated | traj.truncated
            _, relabeled_r, relabeled_mask = apply_her_outcome_relabel(
                k_her,
                achieved_g,
                desired_g,
                traj.reward,
                reset_mask,
                strategy=her_strategy,
                relabel_prob=her_relabel_prob,
                goal_tolerance=her_goal_tolerance,
            )
            rewards_for_gae = relabeled_r
            her_metrics = {
                "her_relabeled_frac": jnp.mean(relabeled_mask.astype(jnp.float32)),
                "her_mean_reward": jnp.mean(relabeled_r.astype(jnp.float32)),
            }
        full_traj, p_ppo, new_pa, returns, old_v, valid_mask = _prepare_rollout_chunks(
            state, traj, rewards_for_gae, model=model, config=config
        )
        new_p, new_opt, sums, epochs_run = _run_ppo_epochs(
            k_upd,
            p_ppo,
            state.opt_state,
            full_traj,
            model=model,
            optimizer=optimizer,
            chunk_len=chunk_len,
            dyn_hparams=dyn_hparams,
        )
        new_obs_stats = (
            update_running_stats(state.obs_stats, traj.obs, mask=valid_mask) if config.use_obs_norm else state.obs_stats
        )
        d = jnp.maximum(epochs_run, 1.0)
        names = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
        metrics: dict[str, jax.Array] = {k: v / d for k, v in zip(names, sums, strict=True)}
        metrics |= {
            "explained_variance": _explained_variance(returns, old_v, valid_mask),
            "epochs_run": epochs_run,
            "mean_reward": jnp.mean(traj.reward.astype(jnp.float32)),
        }
        if "combat_reward" in traj.info:
            metrics["mean_combat_reward"] = jnp.mean(traj.info["combat_reward"].astype(jnp.float32))
        if "directive_reward" in traj.info:
            metrics["mean_directive_reward"] = jnp.mean(traj.info["directive_reward"].astype(jnp.float32))
        if "cache_damage" in traj.info:
            metrics["train_cache_damage"] = jnp.sum(traj.info["cache_damage"].astype(jnp.float32))
        if config.hard_state_mix_prob > 0.0 and final_carry.hard_state_buffer is not None:
            metrics["hard_state_buffer_count"] = final_carry.hard_state_buffer.count.astype(jnp.float32)
        metrics |= her_metrics
        return TrainState(new_p, new_opt, new_obs_stats, new_pa, final_carry, state.step + jnp.int32(1)), metrics

    return _train_step


def make_train_step_with_params[StateT, EnvParamsT](
    spec: EnvSpec,
    step_fn: StepFn[StateT, jax.Array, EnvParamsT],
    reset_fn: ResetFn[StateT, jax.Array, EnvParamsT],
    config: TrainerConfig,
    *,
    auto_reset: bool = False,
    use_her: bool = False,
    her_strategy: HERStrategy = "future",
    her_relabel_prob: float = 0.8,
    her_goal_tolerance: float = 1e-3,
    her_achieved_goal_key: str | None = None,
    her_desired_goal_key: str | None = None,
    categorical_mask_fn: Callable[[StateT], jax.Array] | None = None,
) -> Callable[[PRNGKey, TrainState, EnvParamsT], tuple[TrainState, dict[str, jax.Array]]]:
    """Build a donated ``jax.jit`` rollout+update step accepting ``env_params`` as a dynamic argument."""
    body = _build_train_step_body(
        spec,
        step_fn,
        reset_fn,
        config,
        auto_reset=auto_reset,
        use_her=use_her,
        her_strategy=her_strategy,
        her_relabel_prob=her_relabel_prob,
        her_goal_tolerance=her_goal_tolerance,
        her_achieved_goal_key=her_achieved_goal_key,
        her_desired_goal_key=her_desired_goal_key,
        categorical_mask_fn=categorical_mask_fn,
    )

    def _step(key: PRNGKey, state: TrainState, env_params: EnvParamsT) -> tuple[TrainState, dict[str, jax.Array]]:
        return body(key, state, env_params)

    return make_donated_update(_step, donate_argnums=(1,))


def make_train_step_with_dynamic_hparams[StateT, EnvParamsT](
    spec: EnvSpec,
    step_fn: StepFn[StateT, jax.Array, EnvParamsT],
    reset_fn: ResetFn[StateT, jax.Array, EnvParamsT],
    config: TrainerConfig,
    *,
    auto_reset: bool = False,
    use_her: bool = False,
    her_strategy: HERStrategy = "future",
    her_relabel_prob: float = 0.8,
    her_goal_tolerance: float = 1e-3,
    her_achieved_goal_key: str | None = None,
    her_desired_goal_key: str | None = None,
    categorical_mask_fn: Callable[[StateT], jax.Array] | None = None,
) -> Callable[[PRNGKey, TrainState, EnvParamsT, DynamicPPOHyperParams], tuple[TrainState, dict[str, jax.Array]]]:
    """Build a donated ``jax.jit`` rollout+update step accepting dynamic ``env_params`` and ``dyn_hparams``."""
    body = _build_train_step_body(
        spec,
        step_fn,
        reset_fn,
        config,
        auto_reset=auto_reset,
        use_her=use_her,
        her_strategy=her_strategy,
        her_relabel_prob=her_relabel_prob,
        her_goal_tolerance=her_goal_tolerance,
        her_achieved_goal_key=her_achieved_goal_key,
        her_desired_goal_key=her_desired_goal_key,
        categorical_mask_fn=categorical_mask_fn,
    )

    def _step(
        key: PRNGKey,
        state: TrainState,
        env_params: EnvParamsT,
        dyn_hparams: DynamicPPOHyperParams,
    ) -> tuple[TrainState, dict[str, jax.Array]]:
        return body(key, state, env_params, dyn_hparams)

    return make_donated_update(_step, donate_argnums=(1,))


def make_train_step[StateT, EnvParamsT](
    spec: EnvSpec,
    step_fn: StepFn[StateT, jax.Array, EnvParamsT],
    reset_fn: ResetFn[StateT, jax.Array, EnvParamsT],
    env_params: EnvParamsT,
    config: TrainerConfig,
    *,
    auto_reset: bool = False,
    use_her: bool = False,
    her_strategy: HERStrategy = "future",
    her_relabel_prob: float = 0.8,
    her_goal_tolerance: float = 1e-3,
    her_achieved_goal_key: str | None = None,
    her_desired_goal_key: str | None = None,
    categorical_mask_fn: Callable[[StateT], jax.Array] | None = None,
) -> Callable[[PRNGKey, TrainState], tuple[TrainState, dict[str, jax.Array]]]:
    """Build a single ``jax.jit`` rollout+update step donating ``TrainState`` buffers."""
    body = _build_train_step_body(
        spec,
        step_fn,
        reset_fn,
        config,
        auto_reset=auto_reset,
        use_her=use_her,
        her_strategy=her_strategy,
        her_relabel_prob=her_relabel_prob,
        her_goal_tolerance=her_goal_tolerance,
        her_achieved_goal_key=her_achieved_goal_key,
        her_desired_goal_key=her_desired_goal_key,
        categorical_mask_fn=categorical_mask_fn,
    )

    def _bound_step(key: PRNGKey, state: TrainState) -> tuple[TrainState, dict[str, jax.Array]]:
        return body(key, state, env_params)

    return make_donated_update(_bound_step, donate_argnums=(1,))


def pfsp_select_opponent(
    key: PRNGKey, win_rates: jax.Array, *, mode: PFSPMode = "hard", exponent: float = 2.0, min_prob: float = 0.01
) -> tuple[jax.Array, jax.Array]:
    """Select an opponent index via PFSP and return ``(opponent_idx, weights)``."""
    return (
        pfsp_sample(key, win_rates, mode=mode, exponent=exponent, min_prob=min_prob),
        pfsp_weights(win_rates, mode=mode, exponent=exponent, min_prob=min_prob),
    )


def apply_her_outcome_relabel(
    key: PRNGKey,
    achieved_goals: jax.Array,
    desired_goals: jax.Array,
    rewards: jax.Array,
    reset_mask: jax.Array,
    *,
    strategy: HERStrategy = "future",
    relabel_prob: float = 0.8,
    goal_tolerance: float = 1e-3,
    achieved_fn: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Apply sparse outcome-only HER relabeling aligned with rollout ``reset_mask`` boundaries."""
    return her_relabel(
        key,
        achieved_goals,
        desired_goals,
        rewards,
        reset_mask,
        strategy=strategy,
        relabel_prob=relabel_prob,
        goal_tolerance=goal_tolerance,
        achieved_fn=achieved_fn,
    )
