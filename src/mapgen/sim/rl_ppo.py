"""Pure-JAX PPO primitives: GAE, shuffled minibatch updates, bf16 helpers, donation."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax

type OptimizerMode = Literal["adam", "adamh", "muonh"]

# 6-step Polar Express minimax quintic coefficients for singular values in [1e-3, 1].
POLAR_EXPRESS_6_COEFFS: Final[tuple[tuple[float, float, float], ...]] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    (1.875, -1.25, 0.375),
)


@dataclass(frozen=True)
class PPOHyperParams:
    """Immutable hyperparameter bundle for clipped PPO updates."""

    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    target_kl: float | None = 0.015
    num_minibatches: int = 4
    num_epochs: int = 4
    max_grad_norm: float = 0.5
    use_bf16: bool = False
    action_mean_hinge_coef: float = 0.0
    action_mean_hinge_limit: float = 2.0


class PPOBatch(NamedTuple):
    """Flat rollout batch for minibatch PPO updates (leading dimension `N`)."""

    obs: Any
    actions: Any
    old_log_probs: jax.Array
    old_values: jax.Array
    advantages: jax.Array
    returns: jax.Array
    valid_mask: jax.Array | None = None


def cast_bf16[T](tree: T) -> T:
    """Cast all floating-point array leaves of `tree` to bfloat16."""

    def _cast(leaf: Any) -> Any:
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf.astype(jnp.bfloat16)
        return leaf

    return jax.tree.map(_cast, tree)


def cast_fp32[T](tree: T) -> T:
    """Cast all floating-point array leaves of `tree` to float32."""

    def _cast(leaf: Any) -> Any:
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf.astype(jnp.float32)
        return leaf

    return jax.tree.map(_cast, tree)


def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    bootstrap_values: jax.Array,
    terminated: jax.Array,
    truncated: jax.Array,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[jax.Array, jax.Array]:
    """Compute Generalized Advantage Estimation over `(T, B, ...)` trajectories.

    Properly distinguishes true termination from time-limit truncation:
    - When `terminated[t]` is True: both bootstrap value and GAE carry are zeroed.
    - When `truncated[t]` is True (and not terminated): the GAE carry is zeroed
      across the auto-reset boundary while bootstrapping is preserved.

    `bootstrap_values` may have either shape `(T, B, ...)` (providing the exact
    pre-reset value for truncated steps and the final rollout step) or shape
    `(B, ...)` (providing only the final rollout value `V(s_T)`).
    """
    r = rewards.astype(jnp.float32)
    v = values.astype(jnp.float32)
    b_val = bootstrap_values.astype(jnp.float32)
    term = terminated.astype(jnp.float32)
    trunc = truncated.astype(jnp.float32)

    per_step_bootstrap = b_val.shape == v.shape
    if not per_step_bootstrap and b_val.shape != v.shape[1:]:
        msg = f"bootstrap_values shape {b_val.shape} must match values shape {v.shape} or {v.shape[1:]}"
        raise ValueError(msg)

    t_len = v.shape[0]
    gamma_f = jnp.asarray(gamma, dtype=jnp.float32)
    lam_f = jnp.asarray(gae_lambda, dtype=jnp.float32)

    init_gae = jnp.zeros_like(v[0])
    init_next_v = b_val[-1] if per_step_bootstrap else b_val
    step_boot = b_val if per_step_bootstrap else jnp.zeros_like(v)
    is_last = (jnp.arange(t_len) == t_len - 1).reshape((t_len,) + (1,) * (v.ndim - 1))

    def _scan_body(
        carry: tuple[jax.Array, jax.Array],
        xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        gae_carry, next_step_v = carry
        r_t, v_t, boot_t, term_t, trunc_t, last_t = xs

        not_term = 1.0 - term_t
        not_done = (1.0 - term_t) * (1.0 - trunc_t)

        if per_step_bootstrap:
            use_boot = (trunc_t > 0.0) | last_t
            raw_next_v = jnp.where(use_boot, boot_t, next_step_v)
        else:
            raw_next_v = next_step_v

        next_v = not_term * raw_next_v
        delta = r_t + gamma_f * next_v - v_t
        gae = delta + gamma_f * lam_f * not_done * gae_carry
        return (gae, v_t), gae

    _, advantages = jax.lax.scan(
        _scan_body,
        (init_gae, init_next_v),
        (r, v, step_boot, term, trunc, is_last),
        reverse=True,
    )
    returns = advantages + v
    return advantages, returns


def _masked_mean(values: jax.Array, mask: jax.Array | None) -> jax.Array:
    vf = values.astype(jnp.float32)
    if mask is None:
        return jnp.mean(vf)
    w = mask.astype(jnp.float32)
    return jnp.sum(vf * w) / jnp.maximum(jnp.sum(w), 1.0)


def _explained_variance(targets: jax.Array, preds: jax.Array, mask: jax.Array | None) -> jax.Array:
    y = targets.astype(jnp.float32)
    p = preds.astype(jnp.float32)
    if mask is None:
        var_y = jnp.var(y)
        var_diff = jnp.var(y - p)
    else:
        w = mask.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(w), 1.0)
        mean_y = jnp.sum(y * w) / denom
        var_y = jnp.sum(jnp.square(y - mean_y) * w) / denom
        diff = y - p
        mean_diff = jnp.sum(diff * w) / denom
        var_diff = jnp.sum(jnp.square(diff - mean_diff) * w) / denom
    return jnp.where(var_y > 1e-8, 1.0 - var_diff / jnp.maximum(var_y, 1e-8), 0.0)


def _clip_by_global_norm[T](grads: T, max_norm: float) -> T:
    g_norm = optax.tree.norm(grads)
    scale = jnp.minimum(1.0, max_norm / jnp.maximum(g_norm, 1e-8))
    return jax.tree.map(lambda g: g * scale, grads)


def _index_batch(batch: PPOBatch, indices: jax.Array) -> PPOBatch:
    def _take(leaf: Any) -> Any:
        return None if leaf is None else leaf[indices]

    return PPOBatch(
        obs=jax.tree.map(_take, batch.obs),
        actions=jax.tree.map(_take, batch.actions),
        old_log_probs=batch.old_log_probs[indices],
        old_values=batch.old_values[indices],
        advantages=batch.advantages[indices],
        returns=batch.returns[indices],
        valid_mask=None if batch.valid_mask is None else batch.valid_mask[indices],
    )


def _ppo_loss[T](
    p_fp32: T,
    mb: PPOBatch,
    eval_fn: Callable[[Any, Any, Any], tuple[jax.Array, jax.Array, jax.Array]],
    hp: PPOHyperParams,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Compute clipped PPO objective and scalar minibatch diagnostics in float32."""
    if hp.use_bf16:
        new_lp_raw, values_raw, ent_raw = eval_fn(cast_bf16(p_fp32), cast_bf16(mb.obs), cast_bf16(mb.actions))
    else:
        new_lp_raw, values_raw, ent_raw = eval_fn(p_fp32, mb.obs, mb.actions)

    new_lp = new_lp_raw.astype(jnp.float32)
    values = values_raw.astype(jnp.float32)
    entropy = ent_raw.astype(jnp.float32)

    log_ratio = new_lp - mb.old_log_probs
    ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))

    pg_unclipped = -mb.advantages * ratio
    pg_clipped = -mb.advantages * jnp.clip(ratio, 1.0 - hp.clip_eps, 1.0 + hp.clip_eps)
    pg_loss = _masked_mean(jnp.maximum(pg_unclipped, pg_clipped), mb.valid_mask)

    v_clipped = mb.old_values + jnp.clip(values - mb.old_values, -hp.value_clip_eps, hp.value_clip_eps)
    v_loss_unclipped = jnp.square(values - mb.returns)
    v_loss_clipped = jnp.square(v_clipped - mb.returns)
    v_loss = 0.5 * _masked_mean(jnp.maximum(v_loss_unclipped, v_loss_clipped), mb.valid_mask)

    ent_mean = _masked_mean(entropy, mb.valid_mask)
    total_loss = pg_loss + hp.value_coef * v_loss - hp.entropy_coef * ent_mean

    approx_kl = _masked_mean((ratio - 1.0) - log_ratio, mb.valid_mask)
    clip_frac = _masked_mean((jnp.abs(ratio - 1.0) > hp.clip_eps).astype(jnp.float32), mb.valid_mask)
    return total_loss, (pg_loss, v_loss, ent_mean, approx_kl, clip_frac)


def _prepare_batch(batch: PPOBatch, *, normalize_advantages: bool) -> PPOBatch:
    adv = batch.advantages.astype(jnp.float32)
    if normalize_advantages:
        adv_mean = _masked_mean(adv, batch.valid_mask)
        adv_var = _masked_mean(jnp.square(adv - adv_mean), batch.valid_mask)
        adv = (adv - adv_mean) / jnp.sqrt(jnp.maximum(adv_var, 0.0) + 1e-8)
    return PPOBatch(
        obs=batch.obs,
        actions=batch.actions,
        old_log_probs=batch.old_log_probs.astype(jnp.float32),
        old_values=batch.old_values.astype(jnp.float32),
        advantages=adv,
        returns=batch.returns.astype(jnp.float32),
        valid_mask=batch.valid_mask,
    )


def ppo_minibatch_update[T](
    key: jax.Array,
    params: T,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    batch: PPOBatch,
    *,
    eval_fn: Callable[[Any, Any, Any], tuple[jax.Array, jax.Array, jax.Array]],
    hp: PPOHyperParams,
    normalize_advantages: bool = True,
) -> tuple[T, optax.OptState, dict[str, jax.Array]]:
    """Run shuffled-minibatch PPO inside `jax.lax.scan` with KL early stopping.

    `params` and `opt_state` remain in float32 even when `hp.use_bf16=True`; only
    the forward/backward pass through `eval_fn` runs in bfloat16.
    `eval_fn(params, obs, actions)` must return `(log_prob, value, entropy)`
    each of shape `(minibatch_size,)`.
    """
    batch_size = int(batch.old_log_probs.shape[0])
    if hp.num_minibatches < 1 or batch_size % hp.num_minibatches != 0:
        msg = f"batch_size ({batch_size}) must be divisible by num_minibatches ({hp.num_minibatches})"
        raise ValueError(msg)
    if hp.num_epochs < 1:
        msg = f"num_epochs must be >= 1, got {hp.num_epochs}"
        raise ValueError(msg)

    mb_size = batch_size // hp.num_minibatches
    prepared_batch = _prepare_batch(batch, normalize_advantages=normalize_advantages)
    use_kl_stop = hp.target_kl is not None and hp.target_kl > 0.0
    target_kl_val = jnp.asarray(
        hp.target_kl if hp.target_kl is not None and hp.target_kl > 0.0 else 0.0,
        dtype=jnp.float32,
    )
    loss_and_grad = jax.value_and_grad(lambda p, mb: _ppo_loss(p, mb, eval_fn, hp), has_aux=True)

    def _mb_step(
        carry: tuple[T, optax.OptState],
        mb_idx: jax.Array,
    ) -> tuple[tuple[T, optax.OptState], tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
        p, opt_s = carry
        mb = _index_batch(prepared_batch, mb_idx)
        (_, aux), grads = loss_and_grad(p, mb)
        clipped_grads = _clip_by_global_norm(cast_fp32(grads), hp.max_grad_norm)
        p_tree = cast(optax.Params, p)
        updates, new_opt_s = optimizer.update(cast(optax.Updates, clipped_grads), opt_s, p_tree)
        new_p = cast(T, optax.apply_updates(p_tree, updates))
        return (new_p, new_opt_s), aux

    type EpochCarry = tuple[
        jax.Array,
        T,
        optax.OptState,
        jax.Array,
        jax.Array,
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ]
    zero = jnp.asarray(0.0, dtype=jnp.float32)

    def _run_epoch(carry: EpochCarry) -> EpochCarry:
        rng, p, opt_s, _, epochs_run, sums = carry
        rng, perm_key = jax.random.split(rng)
        perm = jax.random.permutation(perm_key, batch_size).reshape((hp.num_minibatches, mb_size))
        (new_p, new_opt_s), mb_aux = jax.lax.scan(_mb_step, (p, opt_s), perm)
        pg_l, v_l, ent_m, kl_m, clip_f = (jnp.mean(x) for x in mb_aux)
        new_sums = (sums[0] + pg_l, sums[1] + v_l, sums[2] + ent_m, sums[3] + kl_m, sums[4] + clip_f)
        new_stop = jnp.asarray(use_kl_stop, dtype=jnp.bool_) & (kl_m > target_kl_val)
        return (rng, new_p, new_opt_s, new_stop, epochs_run + 1.0, new_sums)

    def _epoch_step(carry: EpochCarry, _: None) -> tuple[EpochCarry, None]:
        return jax.lax.cond(carry[3], lambda c: c, _run_epoch, carry), None

    init_carry: EpochCarry = (key, params, opt_state, jnp.asarray(False), zero, (zero, zero, zero, zero, zero))
    (_, new_params, new_opt_state, _, epochs_run, sums), _ = jax.lax.scan(
        _epoch_step,
        init_carry,
        xs=None,
        length=hp.num_epochs,
    )
    denom = jnp.maximum(epochs_run, 1.0)
    metrics: dict[str, jax.Array] = {
        "policy_loss": sums[0] / denom,
        "value_loss": sums[1] / denom,
        "entropy": sums[2] / denom,
        "approx_kl": sums[3] / denom,
        "clip_fraction": sums[4] / denom,
        "explained_variance": _explained_variance(
            prepared_batch.returns, prepared_batch.old_values, prepared_batch.valid_mask
        ),
        "epochs_run": epochs_run,
    }
    return new_params, new_opt_state, metrics


def _invoke_update(update_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return update_fn(*args, **kwargs)


_JIT_UPDATES: dict[tuple[int, ...], Any] = {
    (): jax.jit(_invoke_update, static_argnums=(0,)),
    (0,): jax.jit(_invoke_update, static_argnums=(0,), donate_argnums=(1,)),
    (1,): jax.jit(_invoke_update, static_argnums=(0,), donate_argnums=(2,)),
    (0, 1): jax.jit(_invoke_update, static_argnums=(0,), donate_argnums=(1, 2)),
}


def make_donated_update[**P, R](
    update_fn: Callable[P, R],
    *,
    donate_argnums: tuple[int, ...] = (0, 1),
    static_argnums: tuple[int, ...] = (),
) -> Callable[P, R]:
    """Wrap a pure update function in `jax.jit` with donated parameter/optimizer buffers."""
    if static_argnums:
        raise ValueError(f"static_argnums must be empty for hoisted donated updates, got {static_argnums}")
    compiled = _JIT_UPDATES.get(donate_argnums)
    if compiled is None:
        raise ValueError(f"Unsupported donate_argnums for hoisted update wrapper: {donate_argnums}")
    return functools.partial(compiled, update_fn)


class _HyperballState(NamedTuple):
    """Per-leaf initial Frobenius radii for Hyperball sphere projection."""

    radii: Any


class _MuonState(NamedTuple):
    """Per-leaf Nesterov momentum buffers for 2D MuonH matrices."""

    momentum: Any


def polar_express_orthogonalize(
    g: jax.Array,
    *,
    coeffs: tuple[tuple[float, float, float], ...] = POLAR_EXPRESS_6_COEFFS,
    eps: float = 1e-7,
) -> jax.Array:
    """Compute approximate matrix sign / polar factor via 6-step Polar Express quintic iteration."""
    if g.ndim != 2:
        raise ValueError(f"polar_express_orthogonalize requires a 2D matrix, got shape {g.shape}")
    x = g.astype(jnp.float32)
    x = x / (jnp.linalg.norm(x) + jnp.float32(eps))
    transposed = int(x.shape[0]) > int(x.shape[1])
    if transposed:
        x = x.T
    for a, b, c in coeffs:
        a_mat = x @ x.T
        b_mat = jnp.float32(b) * a_mat + jnp.float32(c) * (a_mat @ a_mat)
        x = jnp.float32(a) * x + b_mat @ x
    if transposed:
        x = x.T
    return x


def project_params_to_hyperball[T](
    params: T,
    hb_state: Any,
    hyperball_mask_fn: Callable[[Any], Any],
    *,
    eps: float = 1e-8,
) -> T:
    """Project masked 2D weight matrices in ``params`` onto the radii stored in ``hb_state``."""
    state = cast(_HyperballState, hb_state)
    mask = hyperball_mask_fn(params)

    def _proj(w: Any, r0: jax.Array, is_hb: Any) -> Any:
        if not (bool(is_hb) and isinstance(w, jax.Array) and w.ndim == 2):
            return w
        w_f = w.astype(jnp.float32)
        w_norm = jnp.maximum(jnp.linalg.norm(w_f), jnp.float32(eps))
        return (w_f * (r0 / w_norm)).astype(w.dtype)

    return jax.tree.map(_proj, params, state.radii, mask)


def _hyperball_project_transform(
    hyperball_mask_fn: Callable[[Any], Any],
    *,
    eps: float = 1e-8,
) -> optax.GradientTransformation:
    """Optax transformation projecting masked 2D weight matrices onto their initial Frobenius sphere."""

    def init_fn(params: optax.Params) -> _HyperballState:
        mask = hyperball_mask_fn(params)

        def _init_radius(w: Any, is_hb: Any) -> jax.Array:
            if bool(is_hb) and isinstance(w, jax.Array) and w.ndim == 2:
                return jnp.maximum(jnp.linalg.norm(w.astype(jnp.float32)), jnp.float32(eps))
            return jnp.float32(0.0)

        return _HyperballState(radii=jax.tree.map(_init_radius, params, mask))

    def update_fn(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, _HyperballState]:
        hb_state = cast(_HyperballState, state)
        if params is None:
            raise ValueError("Hyperball projection requires params to be passed to optimizer.update")
        mask = hyperball_mask_fn(params)

        def _proj(u: Any, w: Any, r0: jax.Array, is_hb: Any) -> Any:
            if not (bool(is_hb) and isinstance(w, jax.Array) and w.ndim == 2):
                return u
            w_f = w.astype(jnp.float32)
            w_cand = w_f + u.astype(jnp.float32)
            w_norm = jnp.maximum(jnp.linalg.norm(w_cand), jnp.float32(eps))
            w_proj = w_cand * (r0 / w_norm)
            return (w_proj - w_f).astype(u.dtype)

        return jax.tree.map(_proj, updates, params, hb_state.radii, mask), hb_state

    return optax.GradientTransformation(init_fn, update_fn)


def _muon_2d_transform(
    hyperball_mask_fn: Callable[[Any], Any],
    *,
    learning_rate: float,
    beta: float = 0.95,
    adam_eps: float = 1e-5,
) -> optax.GradientTransformation:
    """Apply Nesterov + 6-step Polar Express Muon to masked 2D matrices and Adam to all other leaves."""
    adam_tx = optax.adam(learning_rate, eps=adam_eps)

    def init_fn(params: optax.Params) -> tuple[optax.OptState, _MuonState]:
        mask = hyperball_mask_fn(params)
        adam_state = adam_tx.init(params)

        def _init_mom(w: Any, is_hb: Any) -> jax.Array:
            if bool(is_hb) and isinstance(w, jax.Array) and w.ndim == 2:
                return jnp.zeros_like(w, dtype=jnp.float32)
            return jnp.float32(0.0)

        return adam_state, _MuonState(momentum=jax.tree.map(_init_mom, params, mask))

    def update_fn(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, tuple[optax.OptState, _MuonState]]:
        adam_state, muon_state = cast(tuple[optax.OptState, _MuonState], state)
        if params is None:
            raise ValueError("MuonH requires params to be passed to optimizer.update")
        mask = hyperball_mask_fn(params)
        adam_updates, new_adam_state = adam_tx.update(updates, adam_state, params)
        beta_f = jnp.float32(beta)
        lr_f = jnp.float32(learning_rate)

        def _step_mom(g: Any, m: jax.Array, is_hb: Any) -> jax.Array:
            if bool(is_hb) and isinstance(g, jax.Array) and g.ndim == 2:
                return beta_f * m + g.astype(jnp.float32)
            return m

        new_mom = jax.tree.map(_step_mom, updates, muon_state.momentum, mask)

        def _muon_or_adam(g: Any, m: jax.Array, adam_u: Any, is_hb: Any) -> Any:
            if not (bool(is_hb) and isinstance(g, jax.Array) and g.ndim == 2):
                return adam_u
            g_nesterov = g.astype(jnp.float32) + beta_f * m
            ortho = polar_express_orthogonalize(g_nesterov)
            rms_scale = jnp.float32(0.2 * math.sqrt(max(int(g.shape[0]), int(g.shape[1]))))
            return (-lr_f * rms_scale * ortho).astype(g.dtype)

        combined = jax.tree.map(_muon_or_adam, updates, new_mom, adam_updates, mask)
        return combined, (new_adam_state, _MuonState(momentum=new_mom))

    return optax.GradientTransformation(init_fn, update_fn)


def _mup_lr_scale_transform(
    scale_tree_fn: Callable[[Any], Any],
) -> optax.GradientTransformation:
    """Stateless Optax transformation scaling per-leaf updates by a static μP width multiplier tree."""

    def init_fn(params: optax.Params) -> optax.EmptyState:
        del params
        return optax.EmptyState()

    def update_fn(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, optax.EmptyState]:
        if params is None:
            raise ValueError("μP LR scaling requires params to be passed to optimizer.update")
        scales = scale_tree_fn(params)
        scaled = jax.tree.map(lambda u, s: (u.astype(jnp.float32) * jnp.float32(s)).astype(u.dtype), updates, scales)
        return scaled, optax.EmptyState()

    return optax.GradientTransformation(init_fn, update_fn)


def make_adam_optimizer(
    learning_rate: float,
    max_grad_norm: float,
    *,
    eps: float = 1e-5,
    lr_scale_fn: Callable[[Any], Any] | None = None,
) -> optax.GradientTransformation:
    """Build clipped Adam with optional per-leaf μP width LR scaling."""
    transforms: list[optax.GradientTransformation] = [
        optax.clip_by_global_norm(max_grad_norm),
        optax.adam(learning_rate, eps=eps),
    ]
    if lr_scale_fn is not None:
        transforms.append(_mup_lr_scale_transform(lr_scale_fn))
    return optax.chain(*transforms)


def make_adamh_optimizer(
    learning_rate: float,
    max_grad_norm: float,
    hyperball_mask_fn: Callable[[Any], Any],
    *,
    eps: float = 1e-5,
    lr_scale_fn: Callable[[Any], Any] | None = None,
) -> optax.GradientTransformation:
    """Build AdamH: clipped Adam followed by constant-radius Frobenius sphere projection on masked 2D matrices."""
    transforms: list[optax.GradientTransformation] = [
        optax.clip_by_global_norm(max_grad_norm),
        optax.adam(learning_rate, eps=eps),
    ]
    if lr_scale_fn is not None:
        transforms.append(_mup_lr_scale_transform(lr_scale_fn))
    transforms.append(_hyperball_project_transform(hyperball_mask_fn))
    return optax.chain(*transforms)


def make_muonh_optimizer(
    learning_rate: float,
    max_grad_norm: float,
    hyperball_mask_fn: Callable[[Any], Any],
    *,
    beta: float = 0.95,
    adam_eps: float = 1e-5,
    lr_scale_fn: Callable[[Any], Any] | None = None,
) -> optax.GradientTransformation:
    """Build MuonH: Nesterov + 6-step Polar Express + RMS scaling + sphere projection on masked 2D matrices."""
    transforms: list[optax.GradientTransformation] = [
        optax.clip_by_global_norm(max_grad_norm),
        _muon_2d_transform(hyperball_mask_fn, learning_rate=learning_rate, beta=beta, adam_eps=adam_eps),
    ]
    if lr_scale_fn is not None:
        transforms.append(_mup_lr_scale_transform(lr_scale_fn))
    transforms.append(_hyperball_project_transform(hyperball_mask_fn))
    return optax.chain(*transforms)
