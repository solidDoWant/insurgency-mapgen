"""GPU-native batched environment and trainer PyTree contract.

Shared pure-JAX functional interface for vectorized environments and on-device rollouts:

- ``StepOut`` separates true episode termination (``terminated``) from horizon or external
  truncation (``truncated``) and maintains ``reset_mask = terminated | truncated`` so advantage
  estimators can bootstrap truncated lanes from ``info["final_obs"]`` while zeroing truly
  terminal states.
- ``EnvSpec`` and ``ArraySpec`` capture static PyTree shapes, dtypes, agent/batch counts,
  episode horizons, and bucketed feature-mask capacities for compilation reuse.
- ``ResetFn``, ``StepFn``, and ``PolicyFn`` define structural protocols compatible with
  ``jax.jit``, ``jax.vmap``, and ``jax.lax.scan``.
- ``auto_reset_step`` resets done lanes on device with zero host syncs and zero cross-episode
  state bleed while preserving pre-reset observations in ``info["final_obs"]``.
- ``rollout_scan`` and ``make_jitted_rollout`` run fixed-horizon trajectories on device with
  optional ``donate_argnums`` carry buffer reuse.
- ``SyntheticGridEnv`` is a minimal pure-JAX vectorized grid environment implementing the
  contract for standalone verification.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp

type PRNGKey = jax.Array
type PyTree = Any

GRID_NUM_ACTIONS: Final[int] = 5
GRID_OBS_DIM: Final[int] = 6
_GRID_DELTA_ROWS: Final[tuple[tuple[int, int], ...]] = (
    (0, 0),  # stay
    (0, -1),  # up
    (0, 1),  # down
    (-1, 0),  # left
    (1, 0),  # right
)


def next_power_of_two(size: int) -> int:
    """Return the smallest power of two greater than or equal to ``size`` (at least 1)."""
    if size < 0:
        raise ValueError(f"size must be non-negative, got {size}")
    return 1 if size <= 1 else 1 << (size - 1).bit_length()


def valid_feature_mask(valid_count: jax.Array, capacity: int) -> jax.Array:
    """Return a boolean mask of shape ``(..., capacity)`` marking valid entries before padding."""
    if capacity < 0:
        raise ValueError(f"capacity must be non-negative, got {capacity}")
    indices = jnp.arange(capacity, dtype=jnp.int32)
    return indices < jnp.asarray(valid_count, dtype=jnp.int32)[..., None]


@dataclass(frozen=True)
class ArraySpec:
    """Static shape and dtype descriptor for one PyTree leaf of a single environment lane."""

    shape: tuple[int, ...]
    dtype: Any
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        if any(dim < 0 for dim in self.shape):
            raise ValueError(f"ArraySpec shape dimensions must be non-negative, got {self.shape}")
        object.__setattr__(self, "dtype", jnp.dtype(self.dtype))

    def batched_shape(self, batch_size: int) -> tuple[int, ...]:
        """Return the array shape with a leading ``batch_size`` axis."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        return (batch_size, *self.shape)

    def zeros(self, batch_size: int | None = None) -> jax.Array:
        """Allocate a zero-filled JAX array matching this spec (optionally batched)."""
        full_shape = self.shape if batch_size is None else self.batched_shape(batch_size)
        return jnp.zeros(full_shape, dtype=self.dtype)


@dataclass(frozen=True)
class EnvSpec:
    """Static specification of a batched pure-JAX environment.

    ``obs_spec`` and ``action_spec`` are PyTrees of per-lane :class:`ArraySpec` leaves (excluding
    the leading ``batch_size`` dimension). ``feature_mask_dims`` records ``(name, capacity)``
    pairs for bucketed padded axes shared across maps of varying sizes.
    """

    obs_spec: PyTree
    action_spec: PyTree
    batch_size: int
    num_agents: int
    max_episode_steps: int
    feature_mask_dims: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.num_agents < 1:
            raise ValueError(f"num_agents must be at least 1, got {self.num_agents}")
        if self.max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be at least 1, got {self.max_episode_steps}")
        seen: set[str] = set()
        for name, dim in self.feature_mask_dims:
            if not name:
                raise ValueError("feature_mask_dims names must be non-empty")
            if dim < 0:
                raise ValueError(f"feature_mask_dims capacity for {name!r} must be non-negative, got {dim}")
            if name in seen:
                raise ValueError(f"duplicate feature_mask_dims entry {name!r}")
            seen.add(name)

    def feature_mask_capacity(self, name: str) -> int:
        """Look up the padded capacity of bucketed feature axis ``name``."""
        for key, dim in self.feature_mask_dims:
            if key == name:
                return dim
        raise KeyError(name)


class StepOut(NamedTuple):
    """Per-step transition PyTree returned by a pure-JAX environment step.

    Invariant: ``reset_mask == (terminated | truncated)``.
    ``terminated`` marks true terminal transitions (zero bootstrap value); ``truncated`` marks
    horizon or external cutoffs (bootstrap value from ``info["final_obs"]``).
    """

    obs: PyTree
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    reset_mask: jax.Array
    info: dict[str, Any]


def make_step_out(
    obs: PyTree,
    reward: jax.Array,
    terminated: jax.Array,
    truncated: jax.Array,
    info: dict[str, Any] | None = None,
) -> StepOut:
    """Construct a :class:`StepOut` enforcing ``reset_mask == terminated | truncated``."""
    term_bool = jnp.asarray(terminated, dtype=jnp.bool_)
    trunc_bool = jnp.asarray(truncated, dtype=jnp.bool_)
    return StepOut(
        obs=obs,
        reward=jnp.asarray(reward, dtype=jnp.float32),
        terminated=term_bool,
        truncated=trunc_bool,
        reset_mask=jnp.logical_or(term_bool, trunc_bool),
        info={} if info is None else dict(info),
    )


@runtime_checkable
class ResetFn[StateT, ObsT, ParamsT](Protocol):
    """Structural protocol for pure functional environment reset: ``(key, params) -> (state, obs)``."""

    def __call__(self, key: PRNGKey, params: ParamsT) -> tuple[StateT, ObsT]: ...


@runtime_checkable
class StepFn[StateT, ActionT, ParamsT](Protocol):
    """Structural protocol for pure functional environment step: ``(key, state, action, params) -> (state, out)``."""

    def __call__(self, key: PRNGKey, state: StateT, action: ActionT, params: ParamsT) -> tuple[StateT, StepOut]: ...


@runtime_checkable
class PolicyFn[ObsT, ActionT, PolicyStateT, PolicyParamsT](Protocol):
    """Structural protocol for pure functional policy evaluation during rollouts."""

    def __call__(
        self,
        key: PRNGKey,
        policy_params: PolicyParamsT,
        policy_state: PolicyStateT,
        obs: ObsT,
    ) -> tuple[ActionT, PolicyStateT, PyTree]: ...


def _select_by_mask[TreeT](mask: jax.Array, on_true: TreeT, on_false: TreeT) -> TreeT:
    """Select leaves from ``on_true`` where ``mask`` is True, else ``on_false``, broadcasting trailing axes."""
    batch_ndim = mask.ndim
    batch_shape = mask.shape

    def _pick(true_leaf: jax.Array, false_leaf: jax.Array) -> jax.Array:
        if batch_ndim == 0:
            return jnp.where(mask, true_leaf, false_leaf)
        if true_leaf.ndim < batch_ndim or true_leaf.shape[:batch_ndim] != batch_shape:
            raise ValueError(f"Leaf shape {true_leaf.shape} does not match reset_mask batch shape {batch_shape}")
        if false_leaf.shape != true_leaf.shape:
            raise ValueError(f"Mismatched reset/step leaf shapes: {true_leaf.shape} vs {false_leaf.shape}")
        expanded_shape = batch_shape + (1,) * (true_leaf.ndim - batch_ndim)
        return jnp.where(mask.reshape(expanded_shape), true_leaf, false_leaf)

    return jax.tree.map(_pick, on_true, on_false)


def _gather_batch_tree[TreeT](tree: TreeT, take_idx: jax.Array, batch_size: int) -> TreeT:
    """Gather ``take_idx`` along leading axis 0 of every batched leaf in ``tree``."""

    def _gather(leaf: jax.Array) -> jax.Array:
        if leaf.ndim < 1 or leaf.shape[0] != batch_size:
            raise ValueError(f"Leaf shape {leaf.shape} does not match reset pool batch size {batch_size}")
        return leaf[take_idx]

    return jax.tree.map(_gather, tree)


def _has_per_lane_heterogeneous_params(env_params: Any) -> bool:
    """Return True when ``env_params`` carries per-lane heterogeneous map tables (3D ``area_centers``)."""
    area_centers = getattr(env_params, "area_centers", None)
    return isinstance(area_centers, jax.Array) and area_centers.ndim == 3


@dataclass(frozen=True)
class AutoResetStep[StateT, ObsT, ActionT, ParamsT]:
    """Callable wrapper returned by :func:`auto_reset_step` exposing ``raw_step_fn`` and ``reset_fn``.

    When called directly, resets done lanes on device guarded by ``jax.lax.cond(jnp.any(reset_mask), ...)``.
    When passed into rollout helpers that support reset pooling, exposing ``raw_step_fn`` and ``reset_fn``
    allows the rollout scan to amortize ``reset_fn`` across ticks using a pre-sampled reset pool.
    """

    raw_step_fn: StepFn[StateT, ActionT, ParamsT]
    reset_fn: ResetFn[Any, ObsT, ParamsT]
    select_state_fn: Callable[[jax.Array, Any, StateT], StateT] | None = None

    def __call__(self, key: PRNGKey, state: StateT, action: ActionT, params: ParamsT) -> tuple[StateT, StepOut]:
        step_key, reset_key = jax.random.split(key)
        stepped_state, step_out = self.raw_step_fn(step_key, state, action, params)
        terminated = jnp.asarray(step_out.terminated, dtype=jnp.bool_)
        truncated = jnp.asarray(step_out.truncated, dtype=jnp.bool_)
        reset_mask = jnp.logical_or(terminated, truncated)

        final_obs = step_out.obs

        def _do_reset() -> tuple[StateT, Any]:
            reset_state, reset_obs = self.reset_fn(reset_key, params)
            next_s = (
                _select_by_mask(reset_mask, reset_state, stepped_state)
                if self.select_state_fn is None
                else self.select_state_fn(reset_mask, reset_state, stepped_state)
            )
            return next_s, _select_by_mask(reset_mask, reset_obs, final_obs)

        def _keep_state() -> tuple[StateT, Any]:
            return stepped_state, final_obs

        next_state, next_obs = jax.lax.cond(jnp.any(reset_mask), _do_reset, _keep_state)

        next_info = dict(step_out.info)
        next_info["final_obs"] = final_obs
        next_out = StepOut(
            obs=next_obs,
            reward=step_out.reward,
            terminated=terminated,
            truncated=truncated,
            reset_mask=reset_mask,
            info=next_info,
        )
        return next_state, next_out


def auto_reset_step[StateT, ObsT, ActionT, ParamsT](
    step_fn: StepFn[StateT, ActionT, ParamsT],
    reset_fn: ResetFn[StateT, ObsT, ParamsT],
) -> AutoResetStep[StateT, ObsT, ActionT, ParamsT]:
    """Wrap ``step_fn`` so lanes with ``reset_mask`` True are reset on device with zero bleed.

    Done lanes receive fresh ``next_state`` and ``StepOut.obs`` from ``reset_fn`` while their
    pre-reset observation is preserved in ``StepOut.info["final_obs"]``. Continuing lanes keep
    their post-step state and observation in both ``obs`` and ``info["final_obs"]``.

    Guards ``reset_fn`` with ``jax.lax.cond(jnp.any(reset_mask), ...)`` so reset computation is
    skipped on ticks where zero lanes terminated or truncated while preserving identical PRNG
    key splitting and exact output parity.
    """
    return AutoResetStep(raw_step_fn=step_fn, reset_fn=reset_fn)


class RolloutCarry(NamedTuple):
    """On-device carry threaded across scan steps and consecutive rollout chunks."""

    env_state: PyTree
    obs: PyTree
    policy_state: PyTree


class RolloutBatch(NamedTuple):
    """Fixed-horizon trajectory collected by :func:`rollout_scan` with leading axis ``horizon``."""

    obs: PyTree
    action: PyTree
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    reset_mask: jax.Array
    info: dict[str, Any]
    policy_aux: PyTree


def _take_from_reset_pool[ObsT, EnvParamsT](
    refill_key: PRNGKey,
    reset_mask: jax.Array,
    pool_state: Any,
    pool_obs: Any,
    pool_cursor: jax.Array,
    *,
    env_params: EnvParamsT,
    reset_fn: ResetFn[Any, ObsT, EnvParamsT],
) -> tuple[Any, Any, Any, Any, jax.Array]:
    """Gather distinct unused fresh lanes from ``(pool_state, pool_obs)``, refilling via ``lax.cond`` if needed."""

    def _refill() -> tuple[Any, Any, jax.Array]:
        fresh_s, fresh_o = reset_fn(refill_key, env_params)
        return fresh_s, fresh_o, jnp.int32(0)

    def _keep() -> tuple[Any, Any, jax.Array]:
        return pool_state, pool_obs, pool_cursor

    if reset_mask.ndim == 0:
        n_done = reset_mask.astype(jnp.int32)
        cur_pool_state, cur_pool_obs, cur_cursor = jax.lax.cond((pool_cursor + n_done) > jnp.int32(1), _refill, _keep)
        return cur_pool_state, cur_pool_obs, cur_pool_state, cur_pool_obs, cur_cursor + n_done
    if reset_mask.ndim == 1:
        batch_size = int(reset_mask.shape[0])
        reset_i32 = reset_mask.astype(jnp.int32)
        n_done = jnp.sum(reset_i32, dtype=jnp.int32)
        cur_pool_state, cur_pool_obs, cur_cursor = jax.lax.cond(
            (pool_cursor + n_done) > jnp.int32(batch_size), _refill, _keep
        )
        offset = jnp.cumsum(reset_i32, dtype=jnp.int32) - jnp.int32(1)
        take_idx = jnp.clip(cur_cursor + offset, jnp.int32(0), jnp.int32(batch_size - 1))
        gathered_state = _gather_batch_tree(cur_pool_state, take_idx, batch_size)
        gathered_obs = _gather_batch_tree(cur_pool_obs, take_idx, batch_size)
        return gathered_state, gathered_obs, cur_pool_state, cur_pool_obs, cur_cursor + n_done
    raise ValueError(f"Reset pool requires 0D or 1D reset_mask, got shape {reset_mask.shape}")


def _rollout_scan_pooled[StateT, ObsT, ActionT, PolicyStateT, PolicyParamsT, EnvParamsT](
    key: PRNGKey,
    carry: RolloutCarry,
    policy_params: PolicyParamsT,
    env_params: EnvParamsT,
    *,
    step_fn: StepFn[StateT, ActionT, EnvParamsT],
    policy_fn: PolicyFn[ObsT, ActionT, PolicyStateT, PolicyParamsT],
    horizon: int,
    reset_policy_state_fn: Callable[[PolicyStateT, jax.Array], PolicyStateT] | None,
    policy_kwargs_fn: Callable[[StateT], dict[str, Any]] | None,
    unroll: int | bool,
    obs_dtype: Any | None,
    reset_fn: ResetFn[Any, ObsT, EnvParamsT],
    select_state_fn: Callable[[jax.Array, Any, StateT], StateT] | None,
    cast_obs_tree: Callable[[Any], Any],
) -> tuple[RolloutCarry, RolloutBatch]:
    """Run ``rollout_scan`` using a pre-sampled ``B``-lane reset pool amortized across ticks."""
    pool_init_key, scan_key = jax.random.split(key)
    step_keys = jax.random.split(scan_key, horizon)
    init_pool_state, init_pool_obs = reset_fn(pool_init_key, env_params)
    init_cursor = jnp.int32(0)

    def _pooled_scan_body(
        scan_carry: tuple[RolloutCarry, Any, Any, jax.Array],
        step_key: PRNGKey,
    ) -> tuple[tuple[RolloutCarry, Any, Any, jax.Array], RolloutBatch]:
        loop_carry, pool_state, pool_obs, pool_cursor = scan_carry
        policy_key, env_key = jax.random.split(step_key)
        raw_step_key, refill_key = jax.random.split(env_key)
        extra_kwargs = policy_kwargs_fn(loop_carry.env_state) if policy_kwargs_fn is not None else {}
        action, next_policy_state, policy_aux = policy_fn(
            policy_key, policy_params, loop_carry.policy_state, loop_carry.obs, **extra_kwargs
        )
        stepped_state, step_out = step_fn(raw_step_key, loop_carry.env_state, action, env_params)
        terminated = jnp.asarray(step_out.terminated, dtype=jnp.bool_)
        truncated = jnp.asarray(step_out.truncated, dtype=jnp.bool_)
        reset_mask = jnp.logical_or(terminated, truncated)
        final_obs = step_out.obs

        gathered_state, gathered_obs, cur_pool_state, cur_pool_obs, next_cursor = _take_from_reset_pool(
            refill_key,
            reset_mask,
            pool_state,
            pool_obs,
            pool_cursor,
            env_params=env_params,
            reset_fn=reset_fn,
        )
        next_env_state = (
            _select_by_mask(reset_mask, gathered_state, stepped_state)
            if select_state_fn is None
            else select_state_fn(reset_mask, gathered_state, stepped_state)
        )
        next_obs = _select_by_mask(reset_mask, gathered_obs, final_obs)
        if reset_policy_state_fn is not None:
            next_policy_state = reset_policy_state_fn(next_policy_state, reset_mask)

        next_carry = RolloutCarry(env_state=next_env_state, obs=next_obs, policy_state=next_policy_state)
        stored_info = dict(step_out.info)
        stored_info["final_obs"] = cast_obs_tree(final_obs) if obs_dtype is not None else final_obs
        transition = RolloutBatch(
            obs=cast_obs_tree(loop_carry.obs),
            action=action,
            reward=step_out.reward,
            terminated=terminated,
            truncated=truncated,
            reset_mask=reset_mask,
            info=stored_info,
            policy_aux=policy_aux,
        )
        return (next_carry, cur_pool_state, cur_pool_obs, next_cursor), transition

    (final_carry, _, _, _), trajectory = jax.lax.scan(
        _pooled_scan_body, (carry, init_pool_state, init_pool_obs, init_cursor), step_keys, unroll=unroll
    )
    return final_carry, trajectory


def rollout_scan[StateT, ObsT, ActionT, PolicyStateT, PolicyParamsT, EnvParamsT](
    key: PRNGKey,
    carry: RolloutCarry,
    policy_params: PolicyParamsT,
    env_params: EnvParamsT,
    *,
    step_fn: StepFn[StateT, ActionT, EnvParamsT],
    policy_fn: PolicyFn[ObsT, ActionT, PolicyStateT, PolicyParamsT],
    horizon: int,
    reset_policy_state_fn: Callable[[PolicyStateT, jax.Array], PolicyStateT] | None = None,
    policy_kwargs_fn: Callable[[StateT], dict[str, Any]] | None = None,
    unroll: int | bool = 1,
    obs_dtype: Any | None = None,
    reset_fn: ResetFn[Any, ObsT, EnvParamsT] | None = None,
    select_state_fn: Callable[[jax.Array, Any, StateT], StateT] | None = None,
) -> tuple[RolloutCarry, RolloutBatch]:
    """Collect a fixed-horizon trajectory completely on device using ``jax.lax.scan``.

    If ``reset_policy_state_fn`` is provided, it resets recurrent policy hidden state on lanes
    where ``step_out.reset_mask`` is True. When ``obs_dtype`` is provided (e.g. ``jnp.bfloat16``),
    stored trajectory ``obs`` and ``info['final_obs']`` floating leaves are cast to ``obs_dtype``
    to halve rollout HBM footprint while keeping ``carry.obs``, ``reward``, and ``policy_aux``
    in their original precision. When ``reset_fn`` is provided, ``step_fn`` is treated as a raw
    (non-auto-resetting) step function and done lanes are reset from a pre-sampled ``B``-lane
    reset pool refilled via ``jax.lax.cond`` only when the pool cursor would exceed ``B``.
    Returns ``(final_carry, trajectory)`` where ``final_carry.obs`` is the post-horizon
    observation for bootstrapping.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")

    def _cast_obs_tree(tree: Any) -> Any:
        if obs_dtype is None:
            return tree
        return jax.tree.map(
            lambda x: x.astype(obs_dtype) if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating) else x,
            tree,
        )

    if reset_fn is not None and _has_per_lane_heterogeneous_params(env_params):
        step_fn = AutoResetStep(step_fn, reset_fn, select_state_fn=select_state_fn)
        reset_fn = None

    if reset_fn is not None:
        return _rollout_scan_pooled(
            key,
            carry,
            policy_params,
            env_params,
            step_fn=step_fn,
            policy_fn=policy_fn,
            horizon=horizon,
            reset_policy_state_fn=reset_policy_state_fn,
            policy_kwargs_fn=policy_kwargs_fn,
            unroll=unroll,
            obs_dtype=obs_dtype,
            reset_fn=reset_fn,
            select_state_fn=select_state_fn,
            cast_obs_tree=_cast_obs_tree,
        )

    step_keys = jax.random.split(key, horizon)

    def _scan_body(loop_carry: RolloutCarry, step_key: PRNGKey) -> tuple[RolloutCarry, RolloutBatch]:
        policy_key, env_key = jax.random.split(step_key)
        extra_kwargs = policy_kwargs_fn(loop_carry.env_state) if policy_kwargs_fn is not None else {}
        action, next_policy_state, policy_aux = policy_fn(
            policy_key, policy_params, loop_carry.policy_state, loop_carry.obs, **extra_kwargs
        )
        next_env_state, step_out = step_fn(env_key, loop_carry.env_state, action, env_params)
        if reset_policy_state_fn is not None:
            next_policy_state = reset_policy_state_fn(next_policy_state, step_out.reset_mask)

        next_carry = RolloutCarry(env_state=next_env_state, obs=step_out.obs, policy_state=next_policy_state)
        stored_info = step_out.info
        if obs_dtype is not None and "final_obs" in stored_info:
            stored_info = dict(stored_info)
            stored_info["final_obs"] = _cast_obs_tree(stored_info["final_obs"])
        transition = RolloutBatch(
            obs=_cast_obs_tree(loop_carry.obs),
            action=action,
            reward=step_out.reward,
            terminated=step_out.terminated,
            truncated=step_out.truncated,
            reset_mask=step_out.reset_mask,
            info=stored_info,
            policy_aux=policy_aux,
        )
        return next_carry, transition

    return jax.lax.scan(_scan_body, carry, step_keys, unroll=unroll)


def _rollout_scan_entry(  # noqa: PLR0917 - positional, so `jax.jit` can mark static and donated args
    key: PRNGKey,
    carry: RolloutCarry,
    policy_params: Any,
    env_params: Any,
    step_fn: Any,
    policy_fn: Any,
    horizon: int,
    reset_policy_state_fn: Any,
    unroll: int | bool,
    obs_dtype: Any | None,
    reset_fn: Any = None,
    select_state_fn: Any = None,
) -> tuple[RolloutCarry, RolloutBatch]:
    return rollout_scan(
        key,
        carry,
        policy_params,
        env_params,
        step_fn=step_fn,
        policy_fn=policy_fn,
        horizon=horizon,
        reset_policy_state_fn=reset_policy_state_fn,
        unroll=unroll,
        obs_dtype=obs_dtype,
        reset_fn=reset_fn,
        select_state_fn=select_state_fn,
    )


_JIT_ROLLOUT_DONATED = jax.jit(_rollout_scan_entry, donate_argnums=(1,), static_argnums=(4, 5, 6, 7, 8, 9, 10, 11))
_JIT_ROLLOUT_KEPT = jax.jit(_rollout_scan_entry, static_argnums=(4, 5, 6, 7, 8, 9, 10, 11))


class _BoundRollout:
    """Binds static rollout configuration to a module-level `jax.jit` rollout while forwarding `lower` and `trace`."""

    __slots__ = ("_fn", "_suffix")

    def __init__(self, fn: Any, *suffix: Any) -> None:
        self._fn = fn
        self._suffix = suffix

    def __call__(self, key: PRNGKey, carry: RolloutCarry, policy_params: Any, env_params: Any) -> Any:
        return self._fn(key, carry, policy_params, env_params, *self._suffix)

    def lower(self, key: PRNGKey, carry: RolloutCarry, policy_params: Any, env_params: Any) -> Any:
        return self._fn.lower(key, carry, policy_params, env_params, *self._suffix)

    def trace(self, key: PRNGKey, carry: RolloutCarry, policy_params: Any, env_params: Any) -> Any:
        return self._fn.trace(key, carry, policy_params, env_params, *self._suffix)


def make_jitted_rollout[StateT, ObsT, ActionT, PolicyStateT, PolicyParamsT, EnvParamsT](
    step_fn: StepFn[StateT, ActionT, EnvParamsT],
    policy_fn: PolicyFn[ObsT, ActionT, PolicyStateT, PolicyParamsT],
    horizon: int,
    *,
    donate_carry: bool = True,
    reset_policy_state_fn: Callable[[PolicyStateT, jax.Array], PolicyStateT] | None = None,
    unroll: int | bool = 1,
    obs_dtype: Any | None = None,
    reset_fn: ResetFn[Any, ObsT, EnvParamsT] | None = None,
    select_state_fn: Callable[[jax.Array, Any, StateT], StateT] | None = None,
) -> Callable[[PRNGKey, RolloutCarry, PolicyParamsT, EnvParamsT], tuple[RolloutCarry, RolloutBatch]]:
    """Build a ``jax.jit``-compiled fixed-horizon rollout with optional ``donate_argnums`` carry reuse."""
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")
    compiled = _JIT_ROLLOUT_DONATED if donate_carry else _JIT_ROLLOUT_KEPT
    return _BoundRollout(
        compiled, step_fn, policy_fn, horizon, reset_policy_state_fn, unroll, obs_dtype, reset_fn, select_state_fn
    )


class GridParams(NamedTuple):
    """Dynamic parameters for :class:`SyntheticGridEnv` (JAX scalars to avoid recompilation)."""

    grid_size: jax.Array
    max_steps: jax.Array
    goal_reward: jax.Array
    step_penalty: jax.Array
    slip_prob: jax.Array


class GridState(NamedTuple):
    """Per-lane state for :class:`SyntheticGridEnv` (leading batch axis when vectorized)."""

    agent_pos: jax.Array  # (..., 2) int32
    goal_pos: jax.Array  # (..., 2) int32
    step_count: jax.Array  # (...) int32
    episode_return: jax.Array  # (...) float32


def _grid_obs(agent_pos: jax.Array, goal_pos: jax.Array, grid_size: jax.Array) -> jax.Array:
    """Build normalized float32 observation ``[ax, ay, gx, gy, dx, dy]`` for one lane."""
    scale = jnp.maximum((grid_size - 1).astype(jnp.float32), jnp.float32(1.0))
    a_norm = agent_pos.astype(jnp.float32) / scale
    g_norm = goal_pos.astype(jnp.float32) / scale
    delta = (goal_pos - agent_pos).astype(jnp.float32) / scale
    return jnp.concatenate([a_norm, g_norm, delta], axis=-1)


def _grid_reset_one(key: PRNGKey, params: GridParams) -> tuple[GridState, jax.Array]:
    """Reset one grid lane with distinct random agent and goal coordinates."""
    k_agent, k_offset = jax.random.split(key)
    size = params.grid_size
    num_cells = size * size
    agent_idx = jax.random.randint(k_agent, (), minval=0, maxval=num_cells, dtype=jnp.int32)
    # Offset in [1, num_cells - 1] guarantees goal != agent whenever grid_size >= 2.
    max_offset = jnp.maximum(num_cells, jnp.int32(2))
    offset = jax.random.randint(k_offset, (), minval=1, maxval=max_offset, dtype=jnp.int32)
    goal_idx = (agent_idx + offset) % num_cells

    agent_pos = jnp.stack([agent_idx % size, agent_idx // size], axis=-1)
    goal_pos = jnp.stack([goal_idx % size, goal_idx // size], axis=-1)
    state = GridState(
        agent_pos=agent_pos,
        goal_pos=goal_pos,
        step_count=jnp.int32(0),
        episode_return=jnp.float32(0.0),
    )
    return state, _grid_obs(agent_pos, goal_pos, size)


def _grid_step_one(key: PRNGKey, state: GridState, action: jax.Array, params: GridParams) -> tuple[GridState, StepOut]:
    """Advance one grid lane by one step without auto-reset."""
    k_slip, k_rand = jax.random.split(key)
    clipped_action = jnp.clip(jnp.asarray(action, dtype=jnp.int32), 0, GRID_NUM_ACTIONS - 1)
    slip = jax.random.uniform(k_slip, (), dtype=jnp.float32) < params.slip_prob
    random_action = jax.random.randint(k_rand, (), minval=0, maxval=GRID_NUM_ACTIONS, dtype=jnp.int32)
    applied_action = jnp.where(slip, random_action, clipped_action)

    deltas = jnp.asarray(_GRID_DELTA_ROWS, dtype=jnp.int32)
    next_pos = jnp.clip(state.agent_pos + deltas[applied_action], jnp.int32(0), params.grid_size - jnp.int32(1))
    next_step = state.step_count + jnp.int32(1)

    reached_goal = jnp.all(next_pos == state.goal_pos)
    terminated = reached_goal
    truncated = jnp.logical_and(next_step >= params.max_steps, jnp.logical_not(terminated))
    reward = jnp.where(terminated, params.goal_reward, params.step_penalty).astype(jnp.float32)
    next_return = state.episode_return + reward

    next_state = GridState(
        agent_pos=next_pos,
        goal_pos=state.goal_pos,
        step_count=next_step,
        episode_return=next_return,
    )
    obs = _grid_obs(next_pos, state.goal_pos, params.grid_size)
    step_out = make_step_out(
        obs=obs,
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        info={"episode_return": next_return, "episode_length": next_step, "reached_goal": reached_goal},
    )
    return next_state, step_out


@dataclass(frozen=True)
class SyntheticGridEnv:
    """Minimal pure-JAX vectorized grid environment implementing the env-trainer contract."""

    batch_size: int
    grid_size: int = 5
    max_episode_steps: int = 20
    goal_reward: float = 1.0
    step_penalty: float = -0.01
    slip_prob: float = 0.0
    auto_reset: bool = True

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.grid_size < 2:
            raise ValueError(f"grid_size must be at least 2, got {self.grid_size}")
        if self.max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be at least 1, got {self.max_episode_steps}")
        if not 0.0 <= self.slip_prob <= 1.0:
            raise ValueError(f"slip_prob must be in [0, 1], got {self.slip_prob}")

    @property
    def spec(self) -> EnvSpec:
        """Static :class:`EnvSpec` for this grid environment."""
        return EnvSpec(
            obs_spec=ArraySpec(shape=(GRID_OBS_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
            action_spec=ArraySpec(shape=(), dtype=jnp.int32, low=0.0, high=float(GRID_NUM_ACTIONS - 1)),
            batch_size=self.batch_size,
            num_agents=1,
            max_episode_steps=self.max_episode_steps,
            feature_mask_dims=(("grid", next_power_of_two(self.grid_size)),),
        )

    def default_params(self) -> GridParams:
        """Return default :class:`GridParams` matching this environment's configuration."""
        return GridParams(
            grid_size=jnp.int32(self.grid_size),
            max_steps=jnp.int32(self.max_episode_steps),
            goal_reward=jnp.float32(self.goal_reward),
            step_penalty=jnp.float32(self.step_penalty),
            slip_prob=jnp.float32(self.slip_prob),
        )

    def reset_one(self, key: PRNGKey, params: GridParams) -> tuple[GridState, jax.Array]:
        """Reset a single environment lane."""
        return _grid_reset_one(key, params)

    def step_one(
        self, key: PRNGKey, state: GridState, action: jax.Array, params: GridParams
    ) -> tuple[GridState, StepOut]:
        """Step a single environment lane without auto-reset."""
        return _grid_step_one(key, state, action, params)

    def reset(self, key: PRNGKey, params: GridParams) -> tuple[GridState, jax.Array]:
        """Reset all ``batch_size`` lanes in parallel via ``jax.vmap``."""
        keys = jax.random.split(key, self.batch_size)
        return jax.vmap(_grid_reset_one, in_axes=(0, None))(keys, params)

    def step_raw(
        self, key: PRNGKey, state: GridState, action: jax.Array, params: GridParams
    ) -> tuple[GridState, StepOut]:
        """Step all ``batch_size`` lanes in parallel without auto-reset."""
        keys = jax.random.split(key, self.batch_size)
        return jax.vmap(_grid_step_one, in_axes=(0, 0, 0, None))(keys, state, action, params)

    def step(self, key: PRNGKey, state: GridState, action: jax.Array, params: GridParams) -> tuple[GridState, StepOut]:
        """Step all ``batch_size`` lanes, auto-resetting done lanes when ``auto_reset`` is True."""
        if self.auto_reset:
            return auto_reset_step(self.step_raw, self.reset)(key, state, action, params)
        return self.step_raw(key, state, action, params)
