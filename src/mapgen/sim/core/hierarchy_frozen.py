"""Frozen lower-level policy evaluation, validation, and differential-LR optimizer utilities.

Provides pure-JAX, ``jax.lax.stop_gradient``-wrapped forward passes for frozen lower-level
checkpoints (:func:`eval_frozen_policy_single` and :func:`eval_frozen_policy_per_agent`),
checkpoint observation/version compatibility checks (:func:`validate_lower_policy_obs_dim`),
flat-action decoding/modulation helpers, and :func:`build_differential_lr_optimizer`.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import jax
import jax.numpy as jnp
import optax

from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    FLAT_ACTION_DIM,
    FLAT_DEPLOY_UTILITY_IDX,
    FLAT_THROW_UNDERHAND_IDX,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    LEGACY_V2_FLAT_ACTION_DIM,
    LEGACY_V3_ACTION_LAYOUT_VERSION,
    MAX_PITCH_DELTA_DEG,
    MAX_YAW_DELTA_DEG,
    PICKUP_ORDER_OBS_DIM,
    ThrowPolicyFn,
    action_layout_version_from_meta,
    decode_per_agent_flat_actions_for_layout,
    pickup_order_obs_dim,
    slice_flat_action_for_layout,
)
from mapgen.sim.core.adapters_actions import _THROW_THRESHOLD, _decode_legacy_ordnance_kind
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.checkpoint import (
    LoadedCorePolicy,
    action_dist_from_meta,
    binary_action_indices_from_meta,
    categorical_action_slices_from_meta,
    encoder_rmsnorm_silu_from_meta,
    enemy_qk_norm_gate_from_meta,
    enemy_set_spec_from_meta,
    mup_base_width_from_meta,
    scale_enemy_slot_features_from_meta,
)
from mapgen.sim.core.explosives import (
    DEFAULT_C4_THROW_SPEED,
    DEFAULT_GL_LAUNCH_SPEED,
    DEFAULT_ROCKET_START_SPEED,
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_GL_40MM_SMOKE,
    ORD_NONE,
    ORD_ROCKET,
    UNDERHAND_C4_THROW_SPEED,
    UNDERHAND_C4_UP_VEL,
    UNDERHAND_THROW_SPEED,
    UNDERHAND_UP_VEL,
    OrdnanceAction,
    make_ordnance_action,
    ordnance_action_mask,
    view_throw_velocity,
)
from mapgen.sim.core.hierarchy_directives import (
    HIERARCHY_VERSION,
    L1_DIRECTIVE_DIM,
    L2_ORDER_DIM,
    LEGACY_L1_DIRECTIVE_DIM,
    L1Directive,
    l0_directive_obs_dim,
    l1_order_obs_dim,
    project_l1_directive_obs,
)
from mapgen.sim.core.movement import MoveAction, wrap_yaw
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import BucketCaps, SimConfig, SimState, SimStaticTables
from mapgen.sim.core.step import (
    COOKING_OBS_DIM,
    ENEMY_SET_DIM,
    L1_C4_ACTIVE_OBS_DIM,
    LEGACY_OBS_LAYOUT_VERSION,
    LEGACY_V6_OBS_LAYOUT_VERSION,
    LEGACY_V7_ENEMY_OBS_DIM,
    LEGACY_V7_OBS_LAYOUT_VERSION,
    MACRO_OBS_DIM,
    OBS_LAYOUT_VERSION,
    ORDNANCE_STOCK_OBS_DIM,
    SimAction,
    _build_obs,
    _resolve_rules_and_max_ticks,
    l0_obs_dim,
    obs_dim,
    v8_obs_to_v7_obs,
)
from mapgen.sim.env_contract import PRNGKey
from mapgen.sim.rl_dist import hybrid_bernoulli_mode, tanh_gaussian_mode
from mapgen.sim.rl_norm import obs_min_std_from_meta
from mapgen.sim.rl_rnn import GRUCellBlock
from mapgen.sim.rl_trainer_core import encode_actor_critic_obs, mup_readout_scale, normalize_actor_critic_obs


def build_differential_lr_optimizer(
    base_lr: float,
    max_grad_norm: float,
    lower_lr_scale: float = 0.0,
    *,
    eps: float = 1e-5,
) -> optax.GradientTransformation:
    """Build an ``optax.multi_transform`` Adam optimizer with differential learning rates.

    Top-level mapping keys ``"lower"``, ``"l1"``, and ``"l0"`` receive ``base_lr * lower_lr_scale``
    (or are frozen via ``optax.set_to_zero()`` when ``lower_lr_scale == 0.0``). All other keys
    (including ``"upper"`` and ``"l2"``) receive ``base_lr``.
    """
    if base_lr < 0.0:
        raise ValueError(f"base_lr must be >= 0.0, got {base_lr}")
    if max_grad_norm <= 0.0:
        raise ValueError(f"max_grad_norm must be > 0.0, got {max_grad_norm}")
    if lower_lr_scale < 0.0:
        raise ValueError(f"lower_lr_scale must be >= 0.0, got {lower_lr_scale}")

    upper_tx = optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adam(base_lr, eps=eps),
    )
    lower_tx: optax.GradientTransformation = (
        optax.set_to_zero()
        if lower_lr_scale == 0.0
        else optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(base_lr * lower_lr_scale, eps=eps),
        )
    )

    def _label_params(params: Any) -> Any:
        if isinstance(params, Mapping):
            labels: dict[Any, Any] = {}
            for k, v in params.items():
                label = "lower" if k in ("lower", "l1", "l0") else "upper"
                labels[k] = jax.tree.map(lambda _leaf, lbl=label: lbl, v)
            return labels
        return jax.tree.map(lambda _leaf: "upper", params)

    return optax.multi_transform({"upper": upper_tx, "lower": lower_tx}, _label_params)


_ENEMY_OBS_DELTA = ENEMY_SET_DIM - LEGACY_V7_ENEMY_OBS_DIM


def policy_obs_layout_version(policy: LoadedCorePolicy, caps: BucketCaps | None = None) -> int:
    """Return checkpoint ``obs_layout_version``, defaulting cleanly for legacy v5/v6/v7 checkpoints."""
    extra = policy.meta.get("extra_meta")
    if isinstance(extra, Mapping) and "obs_layout_version" in extra:
        raw = extra["obs_layout_version"]
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
    if caps is not None:
        raw_dim = policy.meta.get("obs_dim")
        if isinstance(raw_dim, int) and not isinstance(raw_dim, bool):
            l0_v8 = l0_obs_dim(caps)
            full_v8 = obs_dim(caps)
            v8_dims = {
                full_v8,
                l0_v8,
                pickup_order_obs_dim(caps),
                l0_directive_obs_dim(caps),
                l1_order_obs_dim(caps),
                l0_directive_obs_dim(caps) + PICKUP_ORDER_OBS_DIM,
                l1_order_obs_dim(caps) + PICKUP_ORDER_OBS_DIM,
            }
            if raw_dim not in v8_dims:
                l0_v7 = l0_v8 - _ENEMY_OBS_DELTA
                full_v7 = full_v8 - _ENEMY_OBS_DELTA
                v7_dims = {
                    full_v7,
                    l0_v7,
                    l0_v7 + PICKUP_ORDER_OBS_DIM,
                    l0_v7 + L1_DIRECTIVE_DIM,
                    full_v7 + L2_ORDER_DIM,
                    l0_v7 + PICKUP_ORDER_OBS_DIM + L1_DIRECTIVE_DIM,
                    full_v7 + L2_ORDER_DIM + PICKUP_ORDER_OBS_DIM,
                }
                if raw_dim in v7_dims:
                    return LEGACY_V7_OBS_LAYOUT_VERSION
                l0_v5 = l0_v7 - COOKING_OBS_DIM
                full_v5 = l0_v5 + MACRO_OBS_DIM
                v5_dims = {
                    full_v5,
                    l0_v5,
                    l0_v5 + PICKUP_ORDER_OBS_DIM,
                    l0_v5 + LEGACY_L1_DIRECTIVE_DIM,
                    full_v5 + L2_ORDER_DIM,
                    l0_v5 + PICKUP_ORDER_OBS_DIM + LEGACY_L1_DIRECTIVE_DIM,
                }
                if raw_dim in v5_dims:
                    return LEGACY_OBS_LAYOUT_VERSION
                l0_v6 = l0_v5 + ORDNANCE_STOCK_OBS_DIM
                full_v6 = l0_v6 + MACRO_OBS_DIM
                v6_dims = {
                    full_v6,
                    l0_v6,
                    l0_v6 + PICKUP_ORDER_OBS_DIM,
                    l0_v6 + L1_DIRECTIVE_DIM,
                    full_v6 + L2_ORDER_DIM,
                    l0_v6 + PICKUP_ORDER_OBS_DIM + L1_DIRECTIVE_DIM,
                }
                if raw_dim in v6_dims:
                    return LEGACY_V6_OBS_LAYOUT_VERSION
    return OBS_LAYOUT_VERSION


def policy_action_layout_version(policy: LoadedCorePolicy, caps: BucketCaps | None = None) -> int:
    """Resolve ``action_layout_version`` for ``policy`` from metadata or legacy action/obs widths."""
    obs_ver = policy_obs_layout_version(policy, caps)
    return action_layout_version_from_meta(policy.meta, obs_layout_version=obs_ver)


def validate_lower_policy_obs_dim(
    policy: LoadedCorePolicy,
    caps: BucketCaps,
    *,
    role: str = "lower policy",
    expected_hierarchy_version: int = HIERARCHY_VERSION,
) -> int:
    """Validate that a frozen lower-level checkpoint matches ``caps``, obs layout, and hierarchy version.

    Supports current v8 (``OBS_LAYOUT_VERSION``) and legacy v7/v6/v5 checkpoints, dispatching
    strictly on ``obs_layout_version`` so colliding widths are never misclassified.
    """
    extra = policy.meta.get("extra_meta")
    ckpt_layout: int | None = None
    allowed_layouts = (
        OBS_LAYOUT_VERSION,
        LEGACY_V7_OBS_LAYOUT_VERSION,
        LEGACY_V6_OBS_LAYOUT_VERSION,
        LEGACY_OBS_LAYOUT_VERSION,
    )
    if isinstance(extra, dict) and "obs_layout_version" in extra:
        raw_layout = extra["obs_layout_version"]
        if raw_layout not in allowed_layouts:
            raise ValueError(
                f"Incompatible {role} checkpoint obs_layout_version: checkpoint has {raw_layout!r}, "
                f"but environment expects one of {allowed_layouts}"
            )
        ckpt_layout = int(raw_layout)
    if isinstance(extra, dict) and "hierarchy_version" in extra:
        ckpt_hier = extra["hierarchy_version"]
        if ckpt_hier != expected_hierarchy_version:
            raise ValueError(
                f"Incompatible {role} checkpoint hierarchy_version: checkpoint has {ckpt_hier!r}, "
                f"but environment expects {expected_hierarchy_version!r}"
            )
    resolved_layout = ckpt_layout if ckpt_layout is not None else policy_obs_layout_version(policy, caps)
    base_dim = obs_dim(caps)
    l0_dim = l0_obs_dim(caps)
    l0_v7 = l0_dim - _ENEMY_OBS_DELTA
    base_v7 = base_dim - _ENEMY_OBS_DELTA
    l0_v5 = l0_v7 - COOKING_OBS_DIM
    if resolved_layout == LEGACY_OBS_LAYOUT_VERSION:
        base_v5 = l0_v5 + MACRO_OBS_DIM
        valid_dims = (
            base_v5,
            l0_v5,
            l0_v5 + PICKUP_ORDER_OBS_DIM,
            l0_v5 + LEGACY_L1_DIRECTIVE_DIM,
            base_v5 + L2_ORDER_DIM,
            l0_v5 + PICKUP_ORDER_OBS_DIM + LEGACY_L1_DIRECTIVE_DIM,
            base_v5 + L2_ORDER_DIM + PICKUP_ORDER_OBS_DIM,
        )
        exp_base, exp_l0 = base_v5, l0_v5
    elif resolved_layout == LEGACY_V6_OBS_LAYOUT_VERSION:
        l0_v6 = l0_v5 + ORDNANCE_STOCK_OBS_DIM
        base_v6 = l0_v6 + MACRO_OBS_DIM
        valid_dims = (
            base_v6,
            l0_v6,
            l0_v6 + PICKUP_ORDER_OBS_DIM,
            l0_v6 + L1_DIRECTIVE_DIM,
            base_v6 + L2_ORDER_DIM,
            l0_v6 + PICKUP_ORDER_OBS_DIM + L1_DIRECTIVE_DIM,
            base_v6 + L2_ORDER_DIM + PICKUP_ORDER_OBS_DIM,
        )
        exp_base, exp_l0 = base_v6, l0_v6
    elif resolved_layout == LEGACY_V7_OBS_LAYOUT_VERSION:
        valid_dims = (
            base_v7,
            l0_v7,
            l0_v7 + PICKUP_ORDER_OBS_DIM,
            l0_v7 + L1_DIRECTIVE_DIM,
            base_v7 + L2_ORDER_DIM,
            l0_v7 + PICKUP_ORDER_OBS_DIM + L1_DIRECTIVE_DIM,
            base_v7 + L2_ORDER_DIM + PICKUP_ORDER_OBS_DIM,
        )
        exp_base, exp_l0 = base_v7, l0_v7
    else:
        pickup_dim = pickup_order_obs_dim(caps)
        l0_dir_dim = l0_directive_obs_dim(caps)
        l1_ord_dim = l1_order_obs_dim(caps)
        valid_dims = (
            base_dim,
            l0_dim,
            pickup_dim,
            l0_dir_dim,
            l1_ord_dim,
            l0_dir_dim + PICKUP_ORDER_OBS_DIM,
            l1_ord_dim + PICKUP_ORDER_OBS_DIM,
        )
        exp_base, exp_l0 = base_dim, l0_dim
    raw_dim = policy.meta.get("obs_dim")
    if raw_dim is None or isinstance(raw_dim, bool) or not isinstance(raw_dim, int):
        raise ValueError(f"Invalid {role} checkpoint obs_dim {raw_dim!r} (expected one of {valid_dims})")
    if raw_dim not in valid_dims:
        raise ValueError(
            f"Incompatible {role} checkpoint obs_dim: checkpoint has obs_dim={raw_dim} "
            f"(obs_layout_version={resolved_layout}), but environment expects obs_dim={exp_l0} or {exp_base} "
            f"(valid={valid_dims}; agents={caps.agents}, rays={caps.rays})"
        )
    return raw_dim


_L1_TAIL_OBS_DIM = ORDNANCE_STOCK_OBS_DIM + L1_C4_ACTIVE_OBS_DIM + MACRO_OBS_DIM
_ZERO_RAY_FULL_V8_DIM = obs_dim(BucketCaps(rays=0))


def _v8_to_v7_full(obs: jax.Array, *, num_rays: int | None = None) -> jax.Array:
    """Convert v8 obs (enemy set + tanh counts) to v7 obs (7-float nearest enemy + clip(n/16) counts)."""
    cur_dim = int(obs.shape[-1])
    if num_rays is None:
        ray_span = cur_dim - _ZERO_RAY_FULL_V8_DIM
        if ray_span < 0 or ray_span % 3 != 0:
            return obs
        resolved_rays = ray_span // 3
    else:
        resolved_rays = num_rays
        if cur_dim < l0_obs_dim(BucketCaps(rays=resolved_rays)):
            return obs
    return v8_obs_to_v7_obs(obs, num_rays=resolved_rays)


def _convert_v7_obs_to_layout(
    obs: jax.Array,
    *,
    obs_layout_version: int,
    num_rays: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(full_obs, l0_obs)`` converted from v8 obs to ``obs_layout_version`` (8, 7, 6, or 5)."""
    cur_dim = int(obs.shape[-1])
    if obs_layout_version == OBS_LAYOUT_VERSION:
        l0_part = obs[..., :-_L1_TAIL_OBS_DIM] if cur_dim > _L1_TAIL_OBS_DIM else obs
        return obs, l0_part
    v7_full = _v8_to_v7_full(obs, num_rays=num_rays)
    v7_dim = int(v7_full.shape[-1])
    if obs_layout_version == LEGACY_V7_OBS_LAYOUT_VERSION:
        l0_v7 = v7_full[..., :-_L1_TAIL_OBS_DIM] if v7_dim > _L1_TAIL_OBS_DIM else v7_full
        return v7_full, l0_v7
    cook_end = v7_dim - _L1_TAIL_OBS_DIM
    cook_start = cook_end - COOKING_OBS_DIM
    ord_start = cook_end
    ord_end = ord_start + ORDNANCE_STOCK_OBS_DIM
    macro_start = v7_dim - MACRO_OBS_DIM
    if obs_layout_version == LEGACY_V6_OBS_LAYOUT_VERSION:
        l0_v6 = jnp.concatenate([v7_full[..., :cook_start], v7_full[..., ord_start:ord_end]], axis=-1)
        full_v6 = jnp.concatenate([l0_v6, v7_full[..., macro_start:]], axis=-1)
        return full_v6, l0_v6
    l0_v5 = v7_full[..., :cook_start]
    full_v5 = jnp.concatenate([l0_v5, v7_full[..., macro_start:]], axis=-1)
    return full_v5, l0_v5


def _coerce_suffix_for_layout(suffix: jax.Array | None, *, is_v5: bool) -> jax.Array | None:
    """Cast ``suffix`` to float32 and compress v6/v7 14-dim directives to v5 8-dim when needed."""
    if suffix is None:
        return None
    suf_f = suffix.astype(jnp.float32)
    if is_v5 and int(suf_f.shape[-1]) == L1_DIRECTIVE_DIM:
        has_dir = jnp.any(suf_f != jnp.float32(0.0), axis=-1, keepdims=True).astype(jnp.float32)
        util_any = jnp.any(suf_f[..., 6:] > jnp.float32(0.5), axis=-1, keepdims=True).astype(jnp.float32)
        return jnp.concatenate([has_dir, suf_f[..., :6], util_any], axis=-1)
    return suf_f


def _align_lower_obs(
    obs: jax.Array,
    target_dim: int,
    *,
    suffix: jax.Array | None = None,
    allow_pickup_pad: bool = False,
    require_suffix: bool = False,
    obs_layout_version: int = OBS_LAYOUT_VERSION,
) -> jax.Array:
    """Align environment observations (and optional directive/order suffix) to ``target_dim``.

    Physically drops the trailing L1 utility & ``MACRO_OBS_DIM`` channels when feeding a full
    L1/L2 observation into a compact Level-0 policy, adapts v7 inputs for legacy v6/v5
    checkpoints, and zero-pads only recognized trailing suffixes when expected.
    """
    obs_f = obs.astype(jnp.float32)
    is_v5 = obs_layout_version == LEGACY_OBS_LAYOUT_VERSION
    dir_dim = LEGACY_L1_DIRECTIVE_DIM if is_v5 else L1_DIRECTIVE_DIM
    suf_f = _coerce_suffix_for_layout(suffix, is_v5=is_v5)
    cur_dim = int(obs_f.shape[-1])
    is_l2_order_suffix = suf_f is not None and int(suf_f.shape[-1]) == L2_ORDER_DIM
    full_obs, l0_obs = _convert_v7_obs_to_layout(obs_f, obs_layout_version=obs_layout_version)
    candidates: list[tuple[jax.Array, bool]] = [(full_obs, False)]
    if int(l0_obs.shape[-1]) < int(full_obs.shape[-1]) and not is_l2_order_suffix:
        candidates.append((l0_obs, True))
    if suf_f is not None:
        for base, dropped_macro in candidates:
            combined = jnp.concatenate([base, suf_f], axis=-1)
            comb_dim = int(combined.shape[-1])
            if comb_dim == target_dim:
                return combined
            if comb_dim + PICKUP_ORDER_OBS_DIM == target_dim and (not dropped_macro or allow_pickup_pad):
                zeros = jnp.zeros((*base.shape[:-1], PICKUP_ORDER_OBS_DIM), dtype=jnp.float32)
                return jnp.concatenate([base, zeros, suf_f], axis=-1)
        if require_suffix:
            suf_dim = int(suf_f.shape[-1])
            raise ValueError(
                f"Lower policy obs_dim={target_dim} does not accept the {suf_dim}-dim suffix "
                f"(base obs_dim={cur_dim}, expected obs_dim={cur_dim + suf_dim}). "
                "Refusing to silently drop conditioning suffix."
            )
    valid_pads_full = (PICKUP_ORDER_OBS_DIM, dir_dim, L2_ORDER_DIM, dir_dim + PICKUP_ORDER_OBS_DIM)
    valid_pads_macro_drop = valid_pads_full if allow_pickup_pad else (dir_dim, L2_ORDER_DIM)
    for base, dropped_macro in candidates:
        base_dim = int(base.shape[-1])
        if base_dim == target_dim:
            return base
        pad_needed = target_dim - base_dim
        allowed = valid_pads_macro_drop if dropped_macro else valid_pads_full
        if pad_needed in allowed:
            return jnp.pad(base, [(0, 0)] * (base.ndim - 1) + [(0, pad_needed)])
    raise ValueError(
        f"Incompatible lower policy observation width: checkpoint expects obs_dim={target_dim} "
        f"(obs_layout_version={obs_layout_version}), "
        f"but environment produced obs_dim={cur_dim} (expected exact match or recognized suffix)"
    )


def can_use_l0_only_obs(policy: LoadedCorePolicy, caps: BucketCaps) -> bool:
    """Return True when ``policy`` is a v8 L0-width checkpoint that drops trailing L1/macro channels."""
    if policy_obs_layout_version(policy, caps) != OBS_LAYOUT_VERSION:
        return False
    raw_dim = int(policy.meta["obs_dim"])
    l0_dim = l0_obs_dim(caps)
    return raw_dim in (
        l0_dim,
        l0_dim + PICKUP_ORDER_OBS_DIM,
        l0_dim + L1_DIRECTIVE_DIM,
        l0_dim + L1_DIRECTIVE_DIM + PICKUP_ORDER_OBS_DIM,
    )


def policy_hidden_dim(policy: LoadedCorePolicy | None) -> int:
    """Return the GRU hidden width of ``policy``, or ``1`` placeholder width when ``None``."""
    if policy is None:
        return 1
    return int(policy.params.enc_b1.shape[0])


def _eval_frozen_forward(
    policy: LoadedCorePolicy,
    obs_b: jax.Array,
    hidden_b: jax.Array,
    done_b: jax.Array,
    *,
    suffix_b: jax.Array | None = None,
    require_suffix: bool = False,
    categorical_masks: tuple[jax.Array | None, ...] = (),
) -> tuple[jax.Array, jax.Array]:
    """Run one deterministic forward step of a frozen policy with ``stop_gradient``."""
    cfg = policy.meta.get("config", {}) if isinstance(policy.meta.get("config"), dict) else {}
    target_obs_dim = int(policy.meta["obs_dim"])
    hidden_dim = int(policy.params.enc_b1.shape[0])
    use_obs_norm = bool(cfg.get("use_obs_norm", True))
    obs_clip = float(cfg.get("obs_clip", 10.0))
    action_dist = action_dist_from_meta(policy.meta)

    params = jax.lax.stop_gradient(policy.params)
    obs_norm = jax.lax.stop_gradient(policy.obs_norm)
    gru = GRUCellBlock(hidden_size=hidden_dim)

    obs_min_std = obs_min_std_from_meta(policy.meta)
    binary_action_indices = binary_action_indices_from_meta(policy.meta)
    categorical_action_slices = categorical_action_slices_from_meta(policy.meta)
    enemy_set_k, enemy_slot_dim, enemy_set_start = enemy_set_spec_from_meta(policy.meta)
    use_enemy_qk_norm_gate = enemy_qk_norm_gate_from_meta(policy.meta)
    scale_enemy_slot_features = scale_enemy_slot_features_from_meta(policy.meta)
    use_encoder_rmsnorm_silu = encoder_rmsnorm_silu_from_meta(policy.meta)
    mup_base_width = mup_base_width_from_meta(policy.meta)
    allow_pickup_pad = float(cfg.get("pickup_order_prob", 0.0)) > 0.0
    obs_layout_ver = policy_obs_layout_version(policy)
    flat_obs = _align_lower_obs(
        obs_b,
        target_obs_dim,
        suffix=suffix_b,
        allow_pickup_pad=allow_pickup_pad,
        require_suffix=require_suffix,
        obs_layout_version=obs_layout_ver,
    )
    normed = normalize_actor_critic_obs(
        flat_obs,
        obs_norm,
        use_obs_norm=use_obs_norm,
        obs_clip=obs_clip,
        obs_min_std=obs_min_std,
        enemy_set_k=enemy_set_k,
        enemy_slot_dim=enemy_slot_dim,
        enemy_set_start=enemy_set_start,
    )
    enc = encode_actor_critic_obs(
        params,
        normed,
        enemy_set_k=enemy_set_k,
        enemy_slot_dim=enemy_slot_dim,
        enemy_set_start=enemy_set_start,
        use_enemy_qk_norm_gate=use_enemy_qk_norm_gate,
        use_encoder_rmsnorm_silu=use_encoder_rmsnorm_silu,
        scale_enemy_slot_features=scale_enemy_slot_features,
    )
    next_hidden, feat = cast(tuple[jax.Array, jax.Array], gru.apply(params.gru, hidden_b, enc, done_b))
    pi_proj = feat @ params.pi_w
    if mup_base_width is not None:
        pi_proj = pi_proj * jnp.asarray(mup_readout_scale(hidden_dim, mup_base_width), dtype=pi_proj.dtype)
    pi_raw = (pi_proj + params.pi_b).astype(jnp.float32)
    if action_dist == "hybrid_bernoulli":
        matched_masks = tuple(
            m if (m is not None and int(m.shape[-1]) == (end - start)) else None
            for (start, end), m in zip(categorical_action_slices, categorical_masks, strict=False)
        )
        act = hybrid_bernoulli_mode(
            pi_raw,
            binary_action_indices,
            categorical_slices=categorical_action_slices,
            categorical_masks=matched_masks,
        )
    elif action_dist == "beta":
        a_raw, b_raw = jnp.split(pi_raw, 2, axis=-1)
        alpha = jax.nn.softplus(a_raw) + jnp.float32(1.0)
        beta = jax.nn.softplus(b_raw) + jnp.float32(1.0)
        act = jnp.float32(2.0) * (alpha / (alpha + beta)) - jnp.float32(1.0)
    else:
        act = tanh_gaussian_mode(pi_raw)
    return jax.lax.stop_gradient(act.astype(jnp.float32)), jax.lax.stop_gradient(next_hidden.astype(jnp.float32))


def eval_frozen_policy_single(
    policy: LoadedCorePolicy,
    obs: jax.Array,
    hidden: jax.Array,
    prev_done: jax.Array,
    *,
    suffix: jax.Array | None = None,
    categorical_masks: tuple[jax.Array | None, ...] = (),
) -> tuple[jax.Array, jax.Array]:
    """Evaluate a frozen policy on a single controlled agent ``obs[B, obs_dim]``."""
    return _eval_frozen_forward(
        policy,
        obs,
        hidden,
        prev_done.astype(jnp.bool_),
        suffix_b=suffix,
        categorical_masks=categorical_masks,
    )


def eval_frozen_policy_per_agent(
    policy: LoadedCorePolicy,
    obs_all: jax.Array,
    hidden_all: jax.Array,
    prev_done: jax.Array,
    *,
    suffix_all: jax.Array | None = None,
    require_suffix: bool = False,
    categorical_masks: tuple[jax.Array | None, ...] = (),
) -> tuple[jax.Array, jax.Array]:
    """Evaluate a frozen policy across all agent slots ``obs_all[B, A, obs_dim]`` via ``vmap``."""
    done_b = prev_done.astype(jnp.bool_)
    has_cat_mask = bool(categorical_masks) and any(m is not None for m in categorical_masks)
    cat_mask_0 = categorical_masks[0] if has_cat_mask else None

    if suffix_all is None and cat_mask_0 is None:

        def _one_agent(obs_a: jax.Array, hidden_a: jax.Array) -> tuple[jax.Array, jax.Array]:
            return _eval_frozen_forward(policy, obs_a, hidden_a, done_b)

        obs_ab = jnp.swapaxes(obs_all, 0, 1)
        hidden_ab = jnp.swapaxes(hidden_all, 0, 1)
        act_ab, next_h_ab = jax.vmap(_one_agent)(obs_ab, hidden_ab)
        return jnp.swapaxes(act_ab, 0, 1), jnp.swapaxes(next_h_ab, 0, 1)

    if suffix_all is None and cat_mask_0 is not None:

        def _one_agent_masked(obs_a: jax.Array, hidden_a: jax.Array, mask_a: jax.Array) -> tuple[jax.Array, jax.Array]:
            return _eval_frozen_forward(policy, obs_a, hidden_a, done_b, categorical_masks=(mask_a,))

        obs_ab = jnp.swapaxes(obs_all, 0, 1)
        hidden_ab = jnp.swapaxes(hidden_all, 0, 1)
        mask_ab = jnp.swapaxes(cat_mask_0, 0, 1)
        act_ab, next_h_ab = jax.vmap(_one_agent_masked)(obs_ab, hidden_ab, mask_ab)
        return jnp.swapaxes(act_ab, 0, 1), jnp.swapaxes(next_h_ab, 0, 1)

    assert suffix_all is not None
    if cat_mask_0 is None:

        def _one_agent_with_suffix(
            obs_a: jax.Array, hidden_a: jax.Array, suf_a: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return _eval_frozen_forward(policy, obs_a, hidden_a, done_b, suffix_b=suf_a, require_suffix=require_suffix)

        obs_ab = jnp.swapaxes(obs_all, 0, 1)
        hidden_ab = jnp.swapaxes(hidden_all, 0, 1)
        suf_ab = jnp.swapaxes(suffix_all, 0, 1)
        act_ab, next_h_ab = jax.vmap(_one_agent_with_suffix)(obs_ab, hidden_ab, suf_ab)
        return jnp.swapaxes(act_ab, 0, 1), jnp.swapaxes(next_h_ab, 0, 1)

    def _one_agent_with_suffix_masked(
        obs_a: jax.Array, hidden_a: jax.Array, suf_a: jax.Array, mask_a: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return _eval_frozen_forward(
            policy,
            obs_a,
            hidden_a,
            done_b,
            suffix_b=suf_a,
            require_suffix=require_suffix,
            categorical_masks=(mask_a,),
        )

    obs_ab = jnp.swapaxes(obs_all, 0, 1)
    hidden_ab = jnp.swapaxes(hidden_all, 0, 1)
    suf_ab = jnp.swapaxes(suffix_all, 0, 1)
    mask_ab = jnp.swapaxes(cat_mask_0, 0, 1)
    act_ab, next_h_ab = jax.vmap(_one_agent_with_suffix_masked)(obs_ab, hidden_ab, suf_ab, mask_ab)
    return jnp.swapaxes(act_ab, 0, 1), jnp.swapaxes(next_h_ab, 0, 1)


def modulate_l0_action_with_l1(l0_flat: jax.Array, l1_directive: jax.Array) -> jax.Array:
    """Modulate frozen L0 flat action ``[B, 14]`` using L1 tactical directive ``[B, 14]``.

    Preserves L0's high-frequency fine aiming and reactive combat while letting L1 steer
    movement direction, tactical posture, sprint urgency, and utility/throw intent.
    """
    l0 = jnp.clip(l0_flat[:, :FLAT_ACTION_DIM].astype(jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    l1 = jnp.clip(l1_directive[:, :FLAT_ACTION_DIM].astype(jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))

    move_xy = jnp.clip(jnp.float32(0.5) * l0[:, 0:2] + jnp.float32(0.5) * l1[:, 0:2], -1.0, 1.0)
    aim_yp = jnp.clip(jnp.float32(0.75) * l0[:, 2:4] + jnp.float32(0.25) * l1[:, 2:4], -1.0, 1.0)
    posture = jnp.clip(jnp.float32(0.5) * l0[:, 4:6] + jnp.float32(0.5) * l1[:, 4:6], -1.0, 1.0)
    mobility = jnp.clip(jnp.float32(0.4) * l0[:, 6:9] + jnp.float32(0.6) * l1[:, 6:9], -1.0, 1.0)
    combat = jnp.clip(jnp.float32(0.65) * l0[:, 9:12] + jnp.float32(0.35) * l1[:, 9:12], -1.0, 1.0)
    utility = jnp.maximum(l0[:, 12:14], l1[:, 12:14])
    aux = jnp.clip(jnp.float32(0.5) * l0[:, 14:] + jnp.float32(0.5) * l1[:, 14:], -1.0, 1.0)
    return jnp.concatenate([move_xy, aim_yp, posture, mobility, combat, utility, aux], axis=-1).astype(jnp.float32)


def _decode_per_agent_flat_actions(
    flat_all: jax.Array,
    *,
    batch_size: int,
    num_agents: int,
    controlled_agent: int,
    ordered_utility_kind: jax.Array | None = None,
    detonate_c4: jax.Array | None = None,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
) -> SimAction:
    """Decode ``float32[B, A, >=flat_dim]`` into a batched multi-agent :class:`SimAction`."""
    del batch_size, num_agents, controlled_agent
    return decode_per_agent_flat_actions_for_layout(
        flat_all.astype(jnp.float32),
        action_layout_version=action_layout_version,
        ordered_utility_kind=ordered_utility_kind,
        detonate_c4=detonate_c4,
    )


def blend_order_and_lower_action(order_act: SimAction, lower_act: SimAction) -> SimAction:
    """Blend order-following navigation/utility with a frozen lower-level policy's motor/combat."""
    move = MoveAction(
        move_xy=jnp.clip(
            jnp.float32(0.5) * order_act.move.move_xy + jnp.float32(0.5) * lower_act.move.move_xy,
            jnp.float32(-1.0),
            jnp.float32(1.0),
        ),
        yaw_delta=jnp.float32(0.5) * order_act.move.yaw_delta + jnp.float32(0.5) * lower_act.move.yaw_delta,
        pitch_delta=jnp.float32(0.5) * order_act.move.pitch_delta + jnp.float32(0.5) * lower_act.move.pitch_delta,
        want_stance=lower_act.move.want_stance,
        want_sprint=order_act.move.want_sprint | lower_act.move.want_sprint,
        want_jump=order_act.move.want_jump | lower_act.move.want_jump,
        want_slide=lower_act.move.want_slide,
        want_lean=lower_act.move.want_lean,
    )
    combat = CombatAction(
        fire=order_act.combat.fire | lower_act.combat.fire,
        reload=order_act.combat.reload | lower_act.combat.reload,
        switch_slot=order_act.combat.switch_slot,
        sights_up=order_act.combat.sights_up | lower_act.combat.sights_up,
        aim_group=lower_act.combat.aim_group,
    )
    order_throws = order_act.ordnance.throw_kind > jnp.int8(ORD_NONE)
    ordnance = make_ordnance_action(
        throw_kind=jnp.where(order_throws, order_act.ordnance.throw_kind, lower_act.ordnance.throw_kind),
        throw_vel=jnp.where(order_throws[..., None], order_act.ordnance.throw_vel, lower_act.ordnance.throw_vel),
        detonate_c4=order_act.ordnance.detonate_c4 | lower_act.ordnance.detonate_c4,
        hold_cook=(
            None
            if lower_act.ordnance.hold_cook is None
            else jnp.where(order_throws, jnp.bool_(True), lower_act.ordnance.hold_cook)
        ),
        throw_underhand=(
            None
            if lower_act.ordnance.throw_underhand is None
            else jnp.where(order_throws, jnp.bool_(False), lower_act.ordnance.throw_underhand)
        ),
        immediate_throw=(
            None
            if lower_act.ordnance.immediate_throw is None
            else jnp.where(order_throws, jnp.bool_(True), lower_act.ordnance.immediate_throw)
        ),
    )
    return SimAction(move=move, combat=combat, ordnance=ordnance)


def _compute_l0_throw_vel_for_kind(
    throw_kind_ba: jax.Array,
    throw_yaw: jax.Array,
    throw_pitch: jax.Array,
    stance: jax.Array,
    thrower_vel: jax.Array,
    *,
    throw_underhand: jax.Array,
) -> jax.Array:
    """Compute on-device 3D launch velocity for each ordnance kind using stance, speed, and throw mode."""
    hand_vel = view_throw_velocity(
        throw_yaw,
        throw_pitch,
        stance,
        thrower_vel=thrower_vel,
        underhand=throw_underhand,
        underhand_speed=UNDERHAND_THROW_SPEED,
        underhand_up_vel=UNDERHAND_UP_VEL,
    )
    c4_vel = view_throw_velocity(
        throw_yaw,
        throw_pitch,
        stance,
        speed=DEFAULT_C4_THROW_SPEED,
        thrower_vel=thrower_vel,
        underhand=throw_underhand,
        underhand_speed=UNDERHAND_C4_THROW_SPEED,
        underhand_up_vel=UNDERHAND_C4_UP_VEL,
    )
    gl_vel = view_throw_velocity(
        throw_yaw,
        throw_pitch,
        stance,
        speed=DEFAULT_GL_LAUNCH_SPEED,
        thrower_vel=thrower_vel,
    )
    rocket_vel = view_throw_velocity(
        throw_yaw,
        throw_pitch,
        stance,
        speed=DEFAULT_ROCKET_START_SPEED,
        thrower_vel=thrower_vel,
    )
    is_gl = (throw_kind_ba == jnp.int8(ORD_GL_40MM)) | (throw_kind_ba == jnp.int8(ORD_GL_40MM_SMOKE))
    is_rocket = throw_kind_ba == jnp.int8(ORD_ROCKET)
    is_c4 = throw_kind_ba == jnp.int8(ORD_C4)
    return jnp.where(
        is_gl[..., None],
        gl_vel,
        jnp.where(is_rocket[..., None], rocket_vel, jnp.where(is_c4[..., None], c4_vel, hand_vel)),
    ).astype(jnp.float32)


def make_l0_throw_policy(
    l0_policy: LoadedCorePolicy,
    config: SimConfig,
    *,
    tables: SimStaticTables | None = None,
    max_ticks: int | None = None,
    rules: ObjectiveRules | None = None,
    default_throw_kind: int = ORD_FRAG,
    allow_cook: bool = True,
) -> ThrowPolicyFn:
    """Wrap a frozen Level-0 :class:`LoadedCorePolicy` as a pure-JAX :class:`ThrowPolicyFn`.

    Evaluates ``l0_policy`` per agent on-device (``stop_gradient``-wrapped, zero nested
    ``jax.jit``, no host copies) with a body-relative directive aimed at ``target_xy``, and
    converts L0's learned aim (yaw/pitch), throw mode (overhand/underhand), and hold-to-cook
    control into an :class:`OrdnanceAction` with on-device 3D launch velocity accounting for
    thrower stance and velocity.
    """
    validate_lower_policy_obs_dim(l0_policy, config.caps, role="l0 throw policy")
    _, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    l0_h_dim = policy_hidden_dim(l0_policy)
    act_ver = policy_action_layout_version(l0_policy, config.caps)
    meta_act_dim = int(l0_policy.meta.get("action_dim", FLAT_ACTION_DIM))
    is_legacy = act_ver < LEGACY_V3_ACTION_LAYOUT_VERSION or meta_act_dim == LEGACY_V2_FLAT_ACTION_DIM
    eff_ver = LEGACY_V2_ACTION_LAYOUT_VERSION if meta_act_dim == LEGACY_V2_FLAT_ACTION_DIM else act_ver
    default_kind_i8 = jnp.int8(default_throw_kind)

    def _l0_throw_policy(
        state: SimState,
        key: PRNGKey,
        agent_indices: jax.Array,
        target_xy: jax.Array,
    ) -> OrdnanceAction:
        del key, agent_indices
        batch_size, num_agents = state.agents.alive.shape
        obs_all = _build_obs(state, config, max_ticks=resolved_max_ticks, tables=tables)
        delta_xy = target_xy.astype(jnp.float32) - state.agents.pos[..., :2]
        watch_yaw = jnp.rad2deg(jnp.arctan2(delta_xy[..., 1], delta_xy[..., 0])).astype(jnp.float32)
        is_cooking = (state.agents.cooking_kind > jnp.int8(ORD_NONE)) & (
            state.agents.cooking_kind < jnp.int8(NUM_ORD_KINDS)
        )
        eff_kind = jnp.where(is_cooking, state.agents.cooking_kind, default_kind_i8).astype(jnp.int8)
        throw_directive = L1Directive(
            has_directive=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
            target_xy=target_xy.astype(jnp.float32),
            watch_yaw=watch_yaw,
            urgency=jnp.ones((batch_size, num_agents), dtype=jnp.float32),
            utility_intent=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
            utility_kind=eff_kind,
        )
        dir_obs = project_l1_directive_obs(throw_directive, state.agents)
        ord_mask_all = ordnance_action_mask(state.agents, state.pickups, state.world)
        zero_hidden = jnp.zeros((batch_size, num_agents, l0_h_dim), dtype=jnp.float32)
        done_reset = jnp.ones((batch_size,), dtype=jnp.bool_)
        l0_raw, _ = eval_frozen_policy_per_agent(
            l0_policy,
            obs_all,
            zero_hidden,
            done_reset,
            suffix_all=dir_obs,
            categorical_masks=(ord_mask_all,),
        )
        l0_act = jnp.clip(
            slice_flat_action_for_layout(l0_raw, action_layout_version=act_ver),
            jnp.float32(-1.0),
            jnp.float32(1.0),
        )
        throw_yaw = wrap_yaw(state.agents.yaw + l0_act[..., 2] * jnp.float32(MAX_YAW_DELTA_DEG))
        throw_pitch = jnp.clip(
            state.agents.pitch + l0_act[..., 3] * jnp.float32(MAX_PITCH_DELTA_DEG),
            jnp.float32(-89.0),
            jnp.float32(89.0),
        )
        if is_legacy:
            throw_kind = _decode_legacy_ordnance_kind(l0_act, action_layout_version=eff_ver)
            detonate_c4 = l0_act[..., 13] > jnp.float32(_THROW_THRESHOLD)
            throw_underhand = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
            hold_cook = throw_kind > jnp.int8(ORD_NONE)
            immediate_throw = jnp.ones((batch_size, num_agents), dtype=jnp.bool_)
        else:
            deploy = l0_act[..., FLAT_DEPLOY_UTILITY_IDX] > jnp.float32(_THROW_THRESHOLD)
            throw_underhand = l0_act[..., FLAT_THROW_UNDERHAND_IDX] > jnp.float32(0.0)
            throw_kind = eff_kind
            detonate_c4 = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
            if allow_cook:
                hold_cook = deploy
                immediate_throw = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
            else:
                hold_cook = jnp.ones((batch_size, num_agents), dtype=jnp.bool_)
                immediate_throw = jnp.ones((batch_size, num_agents), dtype=jnp.bool_)

        throw_vel = _compute_l0_throw_vel_for_kind(
            throw_kind,
            throw_yaw,
            throw_pitch,
            state.agents.stance,
            state.agents.vel,
            throw_underhand=throw_underhand,
        )
        return make_ordnance_action(
            throw_kind=throw_kind,
            throw_vel=throw_vel,
            detonate_c4=detonate_c4,
            hold_cook=hold_cook,
            throw_underhand=throw_underhand,
            immediate_throw=immediate_throw,
        )

    return _l0_throw_policy
