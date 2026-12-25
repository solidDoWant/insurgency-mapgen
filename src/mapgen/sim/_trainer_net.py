"""Neural network, PPO math, rollout, and compiled step helpers for the level-0 trainer."""

from __future__ import annotations

import functools
import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import optax

if TYPE_CHECKING:
    from mapgen.sim.trainer import Trainer
import rlax
from flax import linen, serialization

from mapgen.sim import (
    episode_record,
    level0env,
    level0io,
    rays,
)
from mapgen.sim._trainer_config import (
    ARMOUR_FEATURES,
    CHOICES,
    CRITIC_CONTEXT_FEATURES,
    GAUSSIAN,
    HEALTH_FEATURES,
    LADDER_FEATURES,
    LAUNCHER_FEATURES,
    LEAN_CHOICES,
    LOADOUT_FEATURES,
    LOG_2PI_E,
    LOOKAHEAD_FEATURES,
    MOVE,
    NEXT_LINK_FEATURES,
    NO_VARIANCE,
    ORDER_FEATURES,
    OWN_ARMOUR_FEATURES,
    OWN_WEIGHT_FEATURES,
    SCALE,
    SENSE_FEATURES,
    SWITCH_CHOICES,
    URGENCY_FEATURES,
    VALUE_GAIN,
    WEAPON_FEATURES,
    TrainConfig,
    TrainerError,
    feature_count,
    features,
    to_intent,
)
from mapgen.sim.jaxmotor import (
    IntentArrays,
)
from mapgen.sim.level0env import Level0Config, Observation
from mapgen.sim.rl_dist import (
    beta_log_prob,
    beta_mode,
    beta_sample,
    tanh_gaussian_entropy_proxy,
    tanh_gaussian_log_prob,
    tanh_gaussian_mode,
    tanh_gaussian_sample,
)
from mapgen.sim.rl_league import HERStrategy, her_relabel
from mapgen.sim.rl_norm import (
    symlog,
)
from mapgen.sim.rl_ppo import compute_gae
from mapgen.sim.rl_rnn import GRUCellBlock, init_gru_carry


def activation_function(name: str) -> Callable[[Any], Any]:
    """The hidden-layer activation of the level-0 network by its config name."""
    return linen.silu if name == "silu" else linen.tanh


RING_CHANNELS: Final = 8
RING_KERNEL: Final = 3


def split_ring(x: Any, rays: int, after_rays: int = 0) -> tuple[Any, Any]:
    """The features without the ring, and the ring as `(..., rays, 3)`: the three runs of `rays` values (distance,
    floor, crouch gain) that end `after_rays` features before the end of `x`, laid out as `features` puts them."""
    end = x.shape[-1] - after_rays
    runs = x[..., end - 3 * rays : end]
    ring = jnp.swapaxes(runs.reshape(*runs.shape[:-1], 3, rays), -1, -2)
    return jnp.concatenate([x[..., : end - 3 * rays], x[..., end:]], axis=-1), ring


class RingLayer(linen.Module):
    """One circular 1-D convolution of kernel `RING_KERNEL` over a ring `(..., rays, channels)`, written as each
    slot's window (the slot before it, itself and the slot after it, wrapping within the ring) and one matrix
    multiply. Its parameters have the names, shapes and initialisers of `linen.Conv`, so checkpoints of the
    convolution load as they are. The GPU runs a convolution over these small rings as many slow kernels. The
    window is built from fixed rolls, not a gather, because a gather's gradient is a slow scatter-add."""

    features: int

    @linen.compact
    def __call__(self, ring: Any) -> Any:
        channels = ring.shape[-1]
        kernel = self.param(
            "kernel", linen.initializers.lecun_normal(), (RING_KERNEL, channels, self.features), jnp.float32
        )
        bias = self.param("bias", linen.initializers.zeros_init(), (self.features,), jnp.float32)
        flat = jnp.concatenate([jnp.roll(ring, 1, axis=-2), ring, jnp.roll(ring, -1, axis=-2)], axis=-1)
        return flat @ kernel.reshape(RING_KERNEL * channels, self.features) + bias


class RingEncoder(linen.Module):
    """Two 1-D convolutions over a ring of rays, `(..., rays, 3)` in (distance, floor height, crouch gain), the
    same weights in every direction. The ring wraps, so turning the ring by one slot turns the output by one slot."""

    @linen.compact
    def __call__(self, ring: Any) -> Any:
        for layer in range(2):
            ring = linen.tanh(RingLayer(RING_CHANNELS, name=f"Conv_{layer}")(ring))
        return ring


class Level0Net(linen.Module):
    """The level-0 actor-critic: features in; the mean of the move and view change, the choice logits, their
    log-std and the values out. The values are one per reward term (`level0env.REWARD_TERMS`, in the value head's
    units), each the return that term alone would pay; `Trainer._apply` weighs them by the episode's own reward
    weights. So an episode is valued by the reward it is paid, whichever stage drew it. With
    `ring_encoder="conv"` and `rays` above zero, the `3 * rays` ring features
    (ending `after_rays` before the end of the input) go through a `RingEncoder`, and the flattened result
    replaces them in the input of the dense layers."""

    hidden: int
    initial_log_std: float = -1.5
    depth: int = 2
    activation: str = "tanh"
    layer_norm: bool = False
    rays: int = 0
    # How many features follow the rays in the input (the senses, when on).
    after_rays: int = 0
    ring_encoder: str = "concat"
    # Choices after the `CHOICES` (`LEAN_CHOICES` with lean on).
    extra_choices: int = 0
    # The network can choose the jump (`TrainConfig.jumping`).
    jumps: bool = False
    # The network can choose to hold its breath (`TrainConfig.gun_aim`).
    breath: bool = False
    # How many trailing inputs only the critic reads (`CRITIC_CONTEXT_FEATURES` with `critic_context` on): the
    # actor never sees them, so the policy still acts on what the bot can sense.
    critic_inputs: int = 0
    # Compact GRU hidden size on the actor backbone (0: feedforward only).
    gru_hidden: int = 0
    # Compress continuous observations with `rl_norm.symlog` before encoding.
    symlog_obs: bool = False
    # Number of two-hot symlog bins per reward-term value head (0: scalar value per term).
    value_bins: int = 0
    # Continuous action distribution: "gaussian" (legacy), "tanh_gaussian", or "beta".
    action_dist: str = "gaussian"

    def init_carry(self, batch_size: int, dtype: Any = jnp.float32) -> jax.Array:
        """Allocate a zero-initialized GRU hidden state of shape `(batch_size, gru_hidden)`."""
        return init_gru_carry(batch_size, max(self.gru_hidden, 0), dtype=dtype)

    def _head(self, x: Any) -> Any:
        for _ in range(self.depth):
            x = linen.Dense(self.hidden)(x)
            if self.layer_norm:
                x = linen.LayerNorm()(x)
            x = activation_function(self.activation)(x)
        return x

    @linen.compact
    def __call__(
        self,
        x: Any,
        carry: Any = None,
        prev_done: Any = None,
        *,
        return_carry: bool = False,
    ) -> tuple[Any, ...]:
        context = None
        if self.critic_inputs:
            x, context = x[..., : -self.critic_inputs], x[..., -self.critic_inputs :]
        if self.symlog_obs:
            x = symlog(x).astype(x.dtype)
            if context is not None:
                context = symlog(context).astype(context.dtype)
        if self.ring_encoder == "conv" and self.rays > 0:
            flat, ring = split_ring(x, self.rays, self.after_rays)
            encoded = RingEncoder()(ring)
            x = jnp.concatenate([flat, encoded.reshape(*ring.shape[:-2], -1)], axis=-1)
        actor = self._head(x)
        new_carry: Any = None
        if self.gru_hidden > 0:
            lead = actor.shape[:-1]
            flat_n = 1
            for dim in lead:
                flat_n *= dim
            c_in = (
                init_gru_carry(flat_n, self.gru_hidden, dtype=actor.dtype)
                if carry is None
                else jnp.asarray(carry, dtype=actor.dtype).reshape((flat_n, self.gru_hidden))
            )
            d_in = (
                jnp.zeros((flat_n,), dtype=jnp.bool_)
                if prev_done is None
                else jnp.asarray(prev_done, dtype=jnp.bool_).reshape((flat_n,))
            )
            c_out, a_out = GRUCellBlock(hidden_size=self.gru_hidden, name="gru")(
                c_in, actor.reshape((flat_n, actor.shape[-1])), d_in
            )
            new_carry = c_out.reshape((*lead, self.gru_hidden))
            actor = a_out.reshape((*lead, self.gru_hidden))
        cont_dim = 2 * GAUSSIAN if self.action_dist == "beta" else GAUSSIAN
        mean = linen.Dense(cont_dim)(actor)
        choices = linen.Dense(CHOICES + self.extra_choices)(actor)
        logits = level0io.with_reserved_off(choices, self.jumps, self.breath)
        critic = self._head(x if context is None else jnp.concatenate([x, context], axis=-1))
        # Zero at the start, so a term the network has never been paid for is valued at 0, not at a random value.
        zeros = linen.initializers.zeros_init()
        n_terms = len(level0env.REWARD_TERMS)
        if self.value_bins > 0:
            raw_v = linen.Dense(n_terms * self.value_bins, kernel_init=zeros, bias_init=zeros)(critic)
            value = raw_v.reshape((*critic.shape[:-1], n_terms, self.value_bins))
        else:
            value = linen.Dense(n_terms, kernel_init=zeros, bias_init=zeros)(critic)
        log_std = self.param("log_std", linen.initializers.constant(self.initial_log_std), (GAUSSIAN,))
        if return_carry and self.gru_hidden > 0:
            return mean, logits, log_std, value, new_carry
        return mean, logits, log_std, value


def extra_choices(config: TrainConfig) -> int:
    """How many choices follow the `CHOICES` in the network's action: none, the slide and lean ones with `lean`, and
    with a `launcher` those and the switch one (the lean columns stay, so the switch column has one place)."""
    if config.launcher is not None or config.launcher_mix:
        return LEAN_CHOICES + SWITCH_CHOICES
    return LEAN_CHOICES if config.lean else 0


def choice_bits(action: Any, width: int) -> Any:
    """The `width` choice bits of actions, with the choices the actions leave out (a teacher that never leans)
    taken as not chosen."""
    bits = action[..., GAUSSIAN : GAUSSIAN + width]
    missing = width - bits.shape[-1]
    if missing <= 0:
        return bits
    return jnp.concatenate([bits, jnp.zeros((*bits.shape[:-1], missing), bits.dtype)], axis=-1)


def _clone_distinct_buffers[T](tree: T) -> T:
    """Copy every JAX array leaf so donated parameter and optimizer leaves never alias."""
    return jax.tree.map(lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x, tree)


def _beta_concentrations(raw: Any) -> tuple[jax.Array, jax.Array]:
    a_raw, b_raw = jnp.split(jnp.asarray(raw, dtype=jnp.float32), 2, axis=-1)
    return jax.nn.softplus(a_raw) + 1.0, jax.nn.softplus(b_raw) + 1.0


def _beta_entropy(alpha: jax.Array, beta: jax.Array, min_c: float = 1.0, max_c: float = 1e4) -> jax.Array:
    a = jnp.clip(alpha.astype(jnp.float32), min_c, max_c)
    b = jnp.clip(beta.astype(jnp.float32), min_c, max_c)
    lb = jax.lax.lgamma(a) + jax.lax.lgamma(b) - jax.lax.lgamma(a + b)
    ent = lb - (a - 1.0) * jax.lax.digamma(a) - (b - 1.0) * jax.lax.digamma(b) + (a + b - 2.0) * jax.lax.digamma(a + b)
    return jnp.sum(ent, axis=-1)


def _sample_continuous(key: Any, mean: Any, log_std: Any, action_dist: str = "gaussian") -> jax.Array:
    if action_dist == "tanh_gaussian":
        ls = jnp.broadcast_to(jnp.asarray(log_std, jnp.float32), mean.shape)
        action, _ = tanh_gaussian_sample(key, mean, ls)
        return action
    if action_dist == "beta":
        alpha, beta = _beta_concentrations(mean)
        return beta_sample(key, alpha, beta)
    return jnp.asarray(mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape))


def _continuous_mode(mean: Any, action_dist: str = "gaussian") -> jax.Array:
    if action_dist == "tanh_gaussian":
        return tanh_gaussian_mode(mean)
    if action_dist == "beta":
        alpha, beta = _beta_concentrations(mean)
        return beta_mode(alpha, beta)
    return jnp.asarray(mean)


def _log_prob(mean: Any, logits: Any, log_std: Any, action: Any, action_dist: str = "gaussian") -> Any:
    move = action[..., :GAUSSIAN]
    if action_dist == "tanh_gaussian":
        ls = jnp.broadcast_to(jnp.asarray(log_std, jnp.float32), mean.shape)
        cont_lp = tanh_gaussian_log_prob(mean, ls, move)
    elif action_dist == "beta":
        alpha, beta = _beta_concentrations(mean)
        cont_lp = beta_log_prob(alpha, beta, move)
    else:
        gaussian = -0.5 * (((move - mean) / jnp.exp(log_std)) ** 2 + 2 * log_std + math.log(2 * math.pi))
        cont_lp = jnp.sum(gaussian, axis=-1)
    bits = choice_bits(action, logits.shape[-1])
    bernoulli = bits * jax.nn.log_sigmoid(logits) + (1 - bits) * jax.nn.log_sigmoid(-logits)
    return cont_lp + jnp.sum(bernoulli, axis=-1)


def _episode_ends(lengths: Any, rewards: Any, gamma: float, steps: int | None) -> tuple[Any, Any, Any]:
    """Which steps count, the rewards and the discounts of a rollout of `rewards.shape[0]` steps.

    Episodes have a fixed length and end at the last step, so nothing is bootstrapped past it. With `steps` set,
    each episode (its length in `lengths`) ends at its own step: later steps earn nothing and are not counted."""
    if steps is None:
        return jnp.ones_like(rewards, dtype=jnp.bool_), rewards, jnp.full_like(rewards, gamma).at[-1].set(0.0)
    at = jnp.arange(steps)[:, None]
    valid = at < lengths[None, :]
    return valid, jnp.where(valid, rewards, 0.0), jnp.where(at == lengths[None, :] - 1, 0.0, gamma)


def add_counts(total: Any, more: Any) -> Any:
    """`total + more` where either may be a device array; a host zero is skipped so the sum makes no transfer."""
    if isinstance(total, int) and total == 0:
        return more
    if isinstance(more, int) and more == 0:
        return total
    return total + more


def episode_returns(played: level0env.Rollout, dtype: Any = None) -> Any:
    """The summed reward of each episode over its own steps only (the steps after its limit earn nothing)."""
    rewards = np.asarray(played.rewards, dtype)
    if played.lengths is not None:
        at = np.arange(rewards.shape[0])[:, None]
        rewards = np.where(at < np.asarray(played.lengths)[None, :], rewards, 0)
    return rewards.sum(axis=0)


def _standardise(values: Any, weight: Any | None) -> Any:
    """`values` with mean 0 and deviation 1 (over the samples whose `weight` is 1 when given)."""
    if weight is None:
        return (values - values.mean()) / (values.std() + 1e-8)
    average = _weighted_mean(weight)
    centred = values - average(values)
    return centred / (jnp.sqrt(average(centred**2)) + 1e-8)


def _standardise_by_source(advantages: Any, valid: Any, sources: tuple[int, ...], weighted: bool) -> Any:
    """`advantages` (steps by episodes) flattened, each source's episodes (`sources` counts them in order, along the
    episode axis) standardised on its own, so that every source has the same scale in the update."""
    parts = []
    start = 0
    for count in sources:
        block = slice(start, start + count)
        start += count
        part = advantages[:, block]
        parts.append(
            _standardise(part.reshape(-1), valid[:, block].reshape(-1) if weighted else None).reshape(part.shape)
        )
    return jnp.concatenate(parts, axis=1).reshape(-1)


def _unseen_explained(
    rewards: Any, discounts: Any, values: Any, valid: Any, sources: tuple[int, ...] | None
) -> dict[str, Any]:
    """`unseen_explained_<i>`: how much of the variance of source i's returns the critic explains on this batch before
    it trains on it (source 0 is the stage's own episodes, then the rehearsed ones in order; steps by episodes).

    The returns are the ones the episodes paid, without the critic's own estimate. A source whose episodes all paid the
    same has no variance to explain, so its value is 0, not the 1 or the large negative number of a division by
    nothing."""

    def back(later: Any, step: Any) -> tuple[Any, Any]:
        total = step[0] + step[1] * later
        return total, total

    _, returns = jax.lax.scan(back, jnp.zeros_like(rewards[0]), (rewards, discounts), reverse=True)
    out = {}
    start = 0
    for i, count in enumerate(sources or (rewards.shape[1],)):
        block = slice(start, start + count)
        start += count
        weight = valid[:, block].reshape(-1).astype(jnp.float32)
        paid = returns[:, block].reshape(-1)
        variance = _weighted_variance(paid, weight)
        left = _weighted_variance(paid - values[:, block].reshape(-1), weight)
        some = variance > NO_VARIANCE
        out[f"unseen_explained_{i}"] = jnp.where(some, 1.0 - left / jnp.where(some, variance, 1.0), 0.0)
    return out


def _policy_loss(ratio: Any, advantage: Any, epsilon: float, weight: Any | None) -> Any:
    """The clipped surrogate policy loss, over the samples whose `weight` is 1 when given."""
    if weight is None:
        return rlax.clipped_surrogate_pg_loss(ratio, advantage, epsilon)
    clipped = jnp.clip(ratio, 1.0 - epsilon, 1.0 + epsilon)
    return -_weighted_mean(weight)(jnp.minimum(ratio * advantage, clipped * advantage))


def _full_batch_grad(loss_fn: Callable[[Any], tuple[Any, Any]]) -> Callable[[Any], tuple[Any, Any]]:
    """`loss_fn`'s terms and gradient, from the whole batch at once."""

    def grad_terms(params: Any) -> tuple[Any, Any]:
        (_, terms), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        return terms, grads

    return grad_terms


def _weighted_mean(weight: Any) -> Any:
    """The mean over the samples whose `weight` is 1 (a mask), of a vector of one value per sample."""
    total = jnp.sum(weight)
    return lambda values: jnp.sum(weight * values) / total


def _entropy(
    logits: Any, log_std: Any, weight: Any | None = None, *, mean: Any = None, action_dist: str = "gaussian"
) -> Any:
    """The policy's entropy; with `weight` (a 0/1 mask), the choices' part averages over the counted samples."""
    p = jax.nn.sigmoid(logits)
    bernoulli = jnp.sum(-(p * jax.nn.log_sigmoid(logits) + (1 - p) * jax.nn.log_sigmoid(-logits)), axis=-1)
    choices = jnp.mean(bernoulli) if weight is None else _weighted_mean(weight)(bernoulli)
    if action_dist == "tanh_gaussian" and mean is not None:
        ls = jnp.broadcast_to(jnp.asarray(log_std, jnp.float32), mean.shape)
        cont = tanh_gaussian_entropy_proxy(mean, ls)
        cont_mean = jnp.mean(cont) if weight is None else _weighted_mean(weight)(cont)
        return cont_mean + choices
    if action_dist == "beta" and mean is not None:
        alpha, beta = _beta_concentrations(mean)
        cont = _beta_entropy(alpha, beta)
        cont_mean = jnp.mean(cont) if weight is None else _weighted_mean(weight)(cont)
        return cont_mean + choices
    return jnp.sum(log_std + 0.5 * LOG_2PI_E) + choices


def auto_reset_rollout(
    key: jax.Array,
    env_state: Any,
    obs: Any,
    *,
    step_fn: Callable[[Any, Any], tuple[Any, Any, jax.Array, jax.Array, jax.Array, dict[str, Any]]],
    reset_fn: Callable[[jax.Array], tuple[Any, Any]],
    policy_fn: Callable[[jax.Array, Any], tuple[Any, jax.Array]],
    horizon: int,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    bootstrap_value_fn: Callable[[Any], jax.Array] | None = None,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    """Run a fixed-horizon auto-resetting rollout with terminated vs truncated GAE bootstrapping."""

    def _scan_step(carry: tuple[Any, Any], step_key: jax.Array) -> tuple[tuple[Any, Any], dict[str, Any]]:
        k_pol, k_rst = jax.random.split(step_key)
        state, cur_obs = carry
        action, value = policy_fn(k_pol, cur_obs)
        next_state, next_obs, reward, terminated, truncated, info = step_fn(state, action)
        done = jnp.asarray(terminated, jnp.bool_) | jnp.asarray(truncated, jnp.bool_)
        final_obs = info.get("final_obs", next_obs)
        boot_v = (
            bootstrap_value_fn(final_obs).astype(jnp.float32)
            if bootstrap_value_fn is not None
            else value.astype(jnp.float32)
        )
        rst_state, rst_obs = reset_fn(k_rst)
        out_state = jax.tree.map(
            lambda r, n: jnp.where(done.reshape((*done.shape, *((1,) * (r.ndim - done.ndim)))), r, n),
            rst_state,
            next_state,
        )
        out_obs = jax.tree.map(
            lambda r, n: jnp.where(done.reshape((*done.shape, *((1,) * (r.ndim - done.ndim)))), r, n),
            rst_obs,
            next_obs,
        )
        return (out_state, out_obs), {
            "obs": cur_obs,
            "action": action,
            "value": value.astype(jnp.float32),
            "bootstrap_value": boot_v,
            "reward": reward.astype(jnp.float32),
            "terminated": jnp.asarray(terminated, jnp.bool_),
            "truncated": jnp.asarray(truncated, jnp.bool_),
        }

    keys = jax.random.split(key, horizon)
    (final_state, final_obs), traj = jax.lax.scan(_scan_step, (env_state, obs), keys)
    adv, returns = compute_gae(
        traj["reward"],
        traj["value"],
        traj["bootstrap_value"],
        traj["terminated"],
        traj["truncated"],
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    traj["advantages"] = adv
    traj["returns"] = returns
    return final_state, final_obs, traj


def relabel_level0_her(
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
    """Apply sparse outcome-only HER relabeling (`rl_league.her_relabel`) to a level-0 rollout."""
    return her_relabel(
        key,
        achieved_goals,
        desired_goals,
        rewards,
        dones,
        strategy=strategy,
        relabel_prob=relabel_prob,
        goal_tolerance=goal_tolerance,
        achieved_fn=achieved_fn,
    )


def _weighted_variance(values: Any, weight: Any) -> Any:
    """The variance of `values` over the samples whose `weight` is 1."""
    average = _weighted_mean(weight)
    return average((values - average(values)) ** 2)


def _greedy(mean: Any, logits: Any, *, action_dist: str = "gaussian") -> Any:
    """The greedy action, its move offset and view change on the grids of the light replay record."""
    cont = _continuous_mode(mean, action_dist)
    move = episode_record.snap(cont[..., :MOVE])
    view = episode_record.snap_view(cont[..., MOVE:GAUSSIAN])
    return jnp.concatenate([move, view, (logits > 0).astype(jnp.float32)], axis=-1)


def greedy_order_policy(c: TrainConfig) -> Callable[[Any, level0io.Level0Input, Any], Any]:
    """The greedy action of the level-0 network of `c` for one bot from its own input and its order: the input
    `level0io.level0_features` builds, and the action the trainer's greedy policy takes. This is the network
    `mapgen.sim.level0hook.learned_level0` plays under level 1. Only a network trained with `orders` reads that
    input."""
    if not c.orders:
        raise TrainerError("only a level-0 network trained with orders reads its own input and the order")
    net = level0_net(c)

    def apply(params: Any, own: level0io.Level0Input, order: Any) -> Any:
        mean, logits = net.apply(params, level0io.level0_features(own, order)[None])[:2]
        return _greedy(mean, logits)[0]

    return apply


def restore_checked(target: Any, data: bytes) -> Any:
    """`target` filled from the msgpack checkpoint `data`. Raises `TrainerError` when an array of the checkpoint
    has another shape than the same array of `target`: a level-0 checkpoint of an older network layout (the one
    with an aim choice and no view change, or other features) is refused, never loaded into the wrong places."""
    try:
        loaded = serialization.from_bytes(target, data)
    except (ValueError, KeyError, TypeError) as error:
        raise TrainerError(f"not a usable checkpoint: {error}") from error
    expected = jax.tree_util.tree_flatten_with_path(target)[0]
    found = jax.tree_util.tree_leaves(loaded)
    for (path, want), got in zip(expected, found, strict=True):
        if np.shape(want) != np.shape(got):
            raise TrainerError(
                f"the checkpoint is of another network layout: {jax.tree_util.keystr(path)} has shape "
                f"{np.shape(got)}, this trainer's has {np.shape(want)} (a level-0 checkpoint from before the "
                "learned view change must be trained again)"
            )
    return loaded


def _fit_critic_context(want: Any, got: Any) -> Any:
    """`got` (checkpoint parameters) with each kernel that differs from `want` only by the critic-only inputs
    resized to `want`'s rows. Those inputs are the trailing rows of the critic's first layer: a stage with
    `critic_context` off drops them, one with it on adds them as zeros, so the actor and the rest of the critic
    carry over unchanged."""
    if isinstance(want, dict) and isinstance(got, dict):
        return {k: _fit_critic_context(want[k], v) if k in want else v for k, v in got.items()}
    have, need = np.shape(got), np.shape(want)
    if len(have) == 2 and len(need) == 2 and have[1] == need[1] and abs(have[0] - need[0]) == CRITIC_CONTEXT_FEATURES:
        array = np.asarray(got)
        if have[0] > need[0]:
            return array[: need[0]]
        return np.concatenate([array, np.zeros((need[0] - have[0], need[1]), array.dtype)], axis=0)
    return got


def _is_critic_leaf(path: Any, depth: int) -> bool:
    """Whether the parameter at `path` (in a `Level0Net`) belongs to the critic alone. The modules number in the
    order the network creates them: the actor's `depth` dense layers, the mean and logits heads, then the critic's
    `depth` dense layers and the value head. Layer norms count apart: the actor's first, then the critic's."""
    names = [getattr(k, "key", None) for k in path]
    module = next((n for n in names if isinstance(n, str) and "_" in n), "")
    kind, _, number = module.rpartition("_")
    if not number.isdigit():
        return False
    return (kind == "Dense" and int(number) >= depth + 2) or (kind == "LayerNorm" and int(number) >= depth)


def _critic_part(before: Any, after: Any, depth: int) -> Any:
    """`after` for the critic's parameters and `before` for every other one (the actor's, the ring encoder's and
    `log_std`)."""
    return jax.tree_util.tree_map_with_path(
        lambda path, old, new: new if _is_critic_leaf(path, depth) else old, before, after
    )


def level0_checkpoint(data: bytes) -> bytes:
    """The `{"params": ...}` checkpoint of the level-0 network inside any stage checkpoint.

    A stage that adds a head (grenades) stores `{"level0": ..., "throw": ...}` under `params`; the other stages
    store the level-0 parameters themselves. Both give bytes `Trainer.params_from_bytes` reads, so an earlier
    stage's exam can run on a later stage's checkpoint."""
    stored = serialization.msgpack_restore(data)["params"]
    if isinstance(stored, dict) and "level0" in stored:
        return bytes(serialization.msgpack_serialize({"params": stored["level0"]}))
    return data


def lr_schedule(config: TrainConfig, decay_iterations: int) -> Any:
    """The PPO learning rate by iteration of one stage: full at iteration 0, `ppo_lr_final_fraction` of it from
    `decay_iterations` on (0: always full)."""
    if decay_iterations <= 0:
        return optax.constant_schedule(config.ppo_learning_rate)
    return optax.linear_schedule(
        config.ppo_learning_rate, config.ppo_learning_rate * config.ppo_lr_final_fraction, decay_iterations
    )


def stage_checkpoint(stage: str, state: _State) -> bytes:
    """A PPO stage's checkpoint: the weights (what a later stage warm-starts from) and, under `resume`, the
    optimiser state and the iteration of this stage, so a resumed run continues the learning-rate schedule and
    Adam's moments exactly."""
    resume: dict[str, Any] = {"stage": stage, "opt_state": state.opt_state, "iteration": state.step}
    if state.aim_skill is not None:
        resume["aim_skill"] = np.float32(state.aim_skill)
    return bytes(serialization.to_bytes({"params": state.params, "resume": resume}))


def reset_log_std(params: Any, value: float) -> Any:
    """`params` with the noise of every Gaussian head (the move and the view) at `value`. Without a reset the noise
    a stage's PPO left in them reaches the next group's first stage: a view head noisy enough to turn at the limit
    every tick never finds the target."""
    log_std = params["params"]["log_std"]
    return {**params, "params": {**params["params"], "log_std": jnp.full_like(log_std, value)}}


def _episode_end(goal_done: Any) -> dict[str, Any]:
    """Where an episode ended, as the frame a player shows it at: the frame after the first step that ended it on
    its goal reward (the bots are frozen from there), or the last frame when only the time limit ended it."""
    ticks = len(goal_done)
    if not ticks:
        return {"tick": 0, "kind": "time"}
    done = np.flatnonzero(goal_done)
    if done.size:
        return {"tick": min(int(done[0]) + 1, ticks - 1), "kind": "goal"}
    return {"tick": ticks - 1, "kind": "time"}


@dataclass
class _State:
    params: Any
    opt_state: Any
    step: int
    # The aim stage's estimate of the reward paid per round missed in sight (a diagnostic); None until
    # the first batch has measured it.
    aim_skill: Any = None


def first_exam_program(env: Level0Config) -> str:
    """A short name of the compiled reset program of `env`, to tell the splits' programs apart in the log."""
    return hashlib.sha256(level0env.program_key(env).encode()).hexdigest()[:12]


def level0_net(c: TrainConfig) -> Level0Net:
    """The level-0 network of a configuration."""
    return Level0Net(
        hidden=c.hidden,
        initial_log_std=c.initial_log_std,
        depth=c.depth,
        activation=c.activation,
        layer_norm=c.layer_norm,
        rays=c.rays,
        after_rays=(
            ORDER_FEATURES
            + LOOKAHEAD_FEATURES
            + (NEXT_LINK_FEATURES if c.ladder_training else 0)
            + (LOADOUT_FEATURES if c.episode_loadout else 0)
            + (ARMOUR_FEATURES if c.armour_seen else 0)
            + (OWN_ARMOUR_FEATURES if c.own_armour else 0)
            + (OWN_WEIGHT_FEATURES if c.own_weight else 0)
            if c.orders
            else (SENSE_FEATURES if c.senses else 0)
            + (WEAPON_FEATURES if c.weapon_lowering else 0)
            + (LOADOUT_FEATURES if c.episode_loadout else 0)
            + (ARMOUR_FEATURES if c.armour_seen else 0)
            + (OWN_ARMOUR_FEATURES if c.own_armour else 0)
            + (OWN_WEIGHT_FEATURES if c.own_weight else 0)
            + (URGENCY_FEATURES if c.urgency else 0)
            + (LADDER_FEATURES if c.ladder_training else 0)
        )
        + (LAUNCHER_FEATURES if c.launcher is not None or c.launcher_mix else 0)
        + (HEALTH_FEATURES if c.falling and not c.orders else 0),
        ring_encoder=c.ring_encoder,
        extra_choices=extra_choices(c),
        jumps=c.jumping,
        breath=c.gun_aim,
        critic_inputs=CRITIC_CONTEXT_FEATURES if c.critic_context else 0,
        gru_hidden=c.gru_hidden,
        symlog_obs=c.symlog_obs,
        value_bins=c.twohot_bins if c.use_symlog_value else 0,
        action_dist=c.action_dist,
    )


def plain_width(c: TrainConfig) -> int:
    """The width of `features(obs)` for a configuration, with its ray features: what the actor reads."""
    return feature_count(
        c.senses,
        c.weapon_lowering,
        c.episode_loadout,
        c.urgency,
        c.ladder_training,
        orders=c.orders,
        launcher=c.launcher is not None or bool(c.launcher_mix),
        health=c.falling and not c.orders,
        armour_seen=c.armour_seen,
        own_armour=c.own_armour,
        own_weight=c.own_weight,
    ) + rays.ray_features(c.rays)


def critic_context(state: level0env.Level0State, obs: Observation) -> Any:
    """What only the critic reads (`TrainConfig.critic_context`): the share of the episode's own step limit still
    to play, and the goal relative to the bot (its three offsets and its distance, in `SCALE` units). The return
    of a step is the goal reward less the time to reach it, so it depends on both; the actor's input has neither
    (it sees the next waypoint, not the goal), which leaves the value mostly unexplained."""
    left = jnp.clip((state.steps - state.step) / jnp.maximum(state.steps, 1), 0.0, 1.0)
    offset = (state.goal - obs.position) / SCALE
    return jnp.concatenate([left[..., None], offset, jnp.linalg.norm(offset, axis=-1, keepdims=True)], axis=-1).astype(
        jnp.float32
    )


def value_input(x: Any, c: TrainConfig, state: level0env.Level0State, obs: Observation) -> Any:
    """The actor's features `x` with what the value reads after them: the critic's own inputs (with
    `critic_context`) and the episode's reward weights, which weigh the network's value of each reward term."""
    if c.critic_context:
        x = jnp.concatenate([x, critic_context(state, obs)], axis=-1)
    return jnp.concatenate([x, jnp.asarray(state.weights, jnp.float32)], axis=-1)


def with_term_values(params: Any, goal_weight: float) -> Any:
    """The level-0 `params` (`{"params": ...}`) of a network with one value output, as a network with one value
    per reward term. That value was mostly the movement return, so it becomes the goal term's value over
    `goal_weight` and `VALUE_GAIN`: an episode paid the movement reward is valued as before, and one paid only for
    other terms (hits) at 0. Other parameters are returned as they are."""
    inner = params.get("params") if isinstance(params, dict) else None
    if not isinstance(inner, dict):
        return params
    for name, layer in inner.items():
        if not str(name).startswith("Dense_") or not isinstance(layer, dict) or "kernel" not in layer:
            continue
        kernel = layer["kernel"]
        if np.ndim(kernel) != 2 or np.shape(kernel)[1] != 1:
            continue
        goal = level0env.REWARD_TERMS.index("goal")
        terms = len(level0env.REWARD_TERMS)
        wide = np.zeros((np.shape(kernel)[0], terms), np.float32)
        wide[:, goal] = np.asarray(kernel, np.float32)[:, 0] / (goal_weight * VALUE_GAIN)
        bias = np.zeros(terms, np.float32)
        bias[goal] = float(np.asarray(layer["bias"]).reshape(-1)[0]) / (goal_weight * VALUE_GAIN)
        return {**params, "params": {**inner, name: {**layer, "kernel": wide, "bias": bias}}}
    return params


def initial_params(net: Level0Net, c: TrainConfig) -> Any:
    """The freshly initialised parameters of `net`, with the input width the configuration gives."""
    return net.init(jax.random.key(c.seed), jnp.zeros((1, plain_width(c) + net.critic_inputs)))


class _BoundJit:
    """Binds a static prefix to a module-level `jax.jit` function while forwarding `lower` and `trace`."""

    __slots__ = ("_fn", "_prefix")

    def __init__(self, fn: Any, *prefix: Any) -> None:
        self._fn = fn
        self._prefix = prefix

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*self._prefix, *args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.lower(*self._prefix, *args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.trace(*self._prefix, *args, **kwargs)


@functools.partial(jax.jit, static_argnums=(0,), static_argnames=("steps", "parts", "own_episodes", "sources"))
def _jit_ppo_step(  # noqa: PLR0917 - mirrors Trainer._ppo positional and keyword arguments
    trainer: Trainer,
    params: Any,
    opt_state: Any,
    env_state: Any,
    obs: Observation,
    key: Any,
    *,
    iteration: Any = 0,
    steps: int | None = None,
    parts: tuple[tuple[int, int], ...] | None = None,
    own_episodes: int | None = None,
    sources: tuple[int, ...] | None = None,
    skill: Any = None,
    critic_only: bool = False,
) -> tuple[Any, Any, Any]:
    return trainer._ppo(
        params,
        opt_state,
        env_state,
        obs,
        key,
        iteration=iteration,
        steps=steps,
        parts=parts,
        own_episodes=own_episodes,
        sources=sources,
        skill=skill,
        critic_only=critic_only,
    )


@functools.partial(
    jax.jit,
    static_argnums=(0,),
    static_argnames=("steps", "parts", "own_episodes", "sources"),
    donate_argnums=(1, 2),
)
def _jit_ppo_step_donated(  # noqa: PLR0917 - mirrors Trainer._ppo with donated buffers
    trainer: Trainer,
    params: Any,
    opt_state: Any,
    env_state: Any,
    obs: Observation,
    key: Any,
    *,
    iteration: Any = 0,
    steps: int | None = None,
    parts: tuple[tuple[int, int], ...] | None = None,
    own_episodes: int | None = None,
    sources: tuple[int, ...] | None = None,
    skill: Any = None,
    critic_only: bool = False,
) -> tuple[Any, Any, Any]:
    return trainer._ppo(
        params,
        opt_state,
        env_state,
        obs,
        key,
        iteration=iteration,
        steps=steps,
        parts=parts,
        own_episodes=own_episodes,
        sources=sources,
        skill=skill,
        critic_only=critic_only,
    )


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_ppo_steps(  # noqa: PLR0917 - mirrors Trainer._ppo_loop positional arguments
    trainer: Trainer,
    params: Any,
    opt_state: Any,
    base: Any,
    first: Any,
    count: Any,
    tables: level0env.MapTables,
    skill: Any,
) -> tuple[Any, ...]:
    return trainer._ppo_loop(params, opt_state, base, first, count, tables, skill)


@functools.partial(jax.jit, static_argnums=(0,), donate_argnums=(1, 2))
def _jit_ppo_steps_donated(  # noqa: PLR0917 - mirrors Trainer._ppo_loop with donated buffers
    trainer: Trainer,
    params: Any,
    opt_state: Any,
    base: Any,
    first: Any,
    count: Any,
    tables: level0env.MapTables,
    skill: Any,
) -> tuple[Any, ...]:
    return trainer._ppo_loop(params, opt_state, base, first, count, tables, skill)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_act(trainer: Trainer, params: Any, obs: Observation) -> jax.Array:
    mean, logits = trainer._apply(params, features(obs, trainer.config.senses))[:2]
    return _greedy(mean, logits, action_dist=trainer.config.action_dist)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_intent(trainer: Trainer, params: Any, obs: Observation) -> IntentArrays:
    return to_intent(obs, _jit_act(trainer, params, obs))
