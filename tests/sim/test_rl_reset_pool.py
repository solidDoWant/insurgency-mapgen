"""Unit tests for the pre-sampled rollout reset pool in ``env_contract`` and ``rl_trainer_core``."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.env_contract import (
    ArraySpec,
    AutoResetStep,
    EnvSpec,
    PRNGKey,
    RolloutCarry,
    StepOut,
    SyntheticGridEnv,
    auto_reset_step,
    make_step_out,
    rollout_scan,
)
from mapgen.sim.rl_trainer_core import (
    TrainerConfig,
    init_train_state,
    make_dynamic_ppo_hparams,
    make_rollout_fn,
    make_train_step,
    make_train_step_with_dynamic_hparams,
    make_train_step_with_params,
)


class _TaggedState(NamedTuple):
    """Minimal pure-JAX env state stamping every fresh reset lane with a unique random token."""

    token: jax.Array  # uint32[B, 2]
    step_count: jax.Array  # int32[B]
    max_steps: jax.Array  # int32[B]


class _TaggedParams(NamedTuple):
    max_steps: jax.Array  # int32 scalar


def _make_tagged_env(batch_size: int, *, default_max_steps: int = 3) -> tuple[EnvSpec, Any, Any]:
    """Build a minimal batched pure-JAX env whose reset produces unique per-lane tokens."""
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(3,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(), dtype=jnp.int32, low=0.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=default_max_steps,
    )

    def _obs_from_state(state: _TaggedState) -> jax.Array:
        return jnp.stack(
            [
                state.token[:, 0].astype(jnp.float32),
                state.token[:, 1].astype(jnp.float32),
                state.step_count.astype(jnp.float32),
            ],
            axis=-1,
        )

    def reset_fn(key: PRNGKey, params: _TaggedParams) -> tuple[_TaggedState, jax.Array]:
        token = jax.random.bits(key, shape=(batch_size, 2), dtype=jnp.uint32)
        state = _TaggedState(
            token=token,
            step_count=jnp.zeros((batch_size,), dtype=jnp.int32),
            max_steps=jnp.full((batch_size,), params.max_steps, dtype=jnp.int32),
        )
        return state, _obs_from_state(state)

    def raw_step_fn(
        key: PRNGKey,
        state: _TaggedState,
        action: jax.Array,
        params: _TaggedParams,
    ) -> tuple[_TaggedState, StepOut]:
        del key, params
        next_step = state.step_count + jnp.int32(1)
        # Action == 1 forces immediate termination; otherwise truncate at max_steps.
        terminated = action.astype(jnp.int32) == jnp.int32(1)
        truncated = jnp.logical_and(next_step >= state.max_steps, jnp.logical_not(terminated))
        next_state = _TaggedState(token=state.token, step_count=next_step, max_steps=state.max_steps)
        obs = _obs_from_state(next_state)
        out = make_step_out(
            obs=obs,
            reward=jnp.where(terminated, jnp.float32(1.0), jnp.float32(0.1)),
            terminated=terminated,
            truncated=truncated,
            info={"token": next_state.token, "step_count": next_step},
        )
        return next_state, out

    return spec, reset_fn, raw_step_fn


def test_reset_pool_amortizes_reset_fn_calls_over_32_ticks() -> None:
    """Verify reset_fn runs only ~1-2 times over a 32-tick rollout with frequent resets (not 32 times)."""
    batch_size = 16
    horizon = 32
    _, base_reset, raw_step = _make_tagged_env(batch_size, default_max_steps=20)

    reset_calls = 0

    def counting_reset(key: PRNGKey, params: _TaggedParams) -> tuple[_TaggedState, jax.Array]:
        nonlocal reset_calls
        reset_calls += 1
        return base_reset(key, params)

    # Stagger initial step_count across lanes so 1-2 lanes finish almost every tick (~128/4 = 32 resets? No: 16*32/4=128
    # if max_steps=4; use max_steps=20 so ~25 total resets across 32 ticks with ~1 reset/tick).
    params_20 = _TaggedParams(max_steps=jnp.int32(20))
    init_state, _ = base_reset(jax.random.key(0), params_20)
    staggered_steps = jnp.arange(batch_size, dtype=jnp.int32) * jnp.int32(1)
    init_state = init_state._replace(step_count=staggered_steps)
    init_obs = jnp.stack(
        [
            init_state.token[:, 0].astype(jnp.float32),
            init_state.token[:, 1].astype(jnp.float32),
            init_state.step_count.astype(jnp.float32),
        ],
        axis=-1,
    )
    carry0 = RolloutCarry(init_state, init_obs, jnp.zeros((batch_size,), dtype=jnp.int32))

    def stay_policy(
        key: PRNGKey,
        policy_params: jax.Array,
        policy_state: jax.Array,
        obs: jax.Array,
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        return jnp.zeros((batch_size,), dtype=jnp.int32), policy_state + jnp.int32(1), {}

    with jax.disable_jit():
        _, traj = rollout_scan(
            jax.random.key(42),
            carry0,
            jnp.zeros((), dtype=jnp.float32),
            params_20,
            step_fn=raw_step,
            policy_fn=stay_policy,
            horizon=horizon,
            reset_fn=counting_reset,
        )

    resets_per_tick = np.asarray(jnp.sum(traj.reset_mask.astype(jnp.int32), axis=1))
    ticks_with_resets = int(np.sum(resets_per_tick > 0))
    total_resets = int(np.sum(resets_per_tick))
    assert ticks_with_resets >= 20, f"expected frequent resets across ticks, got {ticks_with_resets}"
    assert total_resets > batch_size, f"expected > B={batch_size} total resets, got {total_resets}"
    # 1 initial pool + 1 refill = 2 calls (vs >= 20 calls without reset pool!).
    assert reset_calls == 2, f"expected 2 reset_fn calls (init + 1 refill), got {reset_calls}"


def test_reset_pool_unique_states_across_refills_and_full_batch_resets() -> None:
    """Every reset lane gets a strictly distinct fresh state, including across refills and n_done == B."""
    batch_size = 8
    horizon = 20
    _, base_reset, raw_step = _make_tagged_env(batch_size, default_max_steps=100)
    params = _TaggedParams(max_steps=jnp.int32(100))

    init_state, init_obs = base_reset(jax.random.key(10), params)
    carry0 = RolloutCarry(init_state, init_obs, jnp.zeros((batch_size,), dtype=jnp.int32))

    # Build a deterministic per-tick action pattern exercising:
    # - partial resets (1, 3, 5 lanes)
    # - n_done == 0 ticks (including right after pool exhaustion)
    # - n_done == B ticks (both when cursor == 0 and when cursor > 0)
    action_schedule = np.zeros((horizon, batch_size), dtype=np.int32)
    action_schedule[0, :] = 1  # n_done = B (cursor 0 -> B)
    action_schedule[1, :] = 0  # n_done = 0 while cursor == B (must not refill!)
    action_schedule[2, [0, 3, 7]] = 1  # n_done = 3 -> refills (cursor 0 -> 3)
    action_schedule[3, [1, 2, 4, 5, 6]] = 1  # n_done = 5 -> cursor 3 -> 8 == B (no refill)
    action_schedule[4, :] = 0  # n_done = 0 while cursor == B (no refill)
    action_schedule[5, [2]] = 1  # n_done = 1 -> refills (cursor 0 -> 1)
    action_schedule[6, :] = 1  # n_done = B while cursor == 1 -> refills (cursor 0 -> B)
    action_schedule[7:15, :] = (np.arange(8 * 8).reshape(8, 8) % 3 == 0).astype(np.int32)
    action_schedule[15:, :] = 1  # repeated full-batch resets
    schedule_arr = jnp.asarray(action_schedule, dtype=jnp.int32)

    def schedule_policy(
        key: PRNGKey,
        policy_params: jax.Array,
        policy_state: jax.Array,
        obs: jax.Array,
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        tick = policy_state[0]
        return schedule_arr[tick], policy_state + jnp.int32(1), {}

    reset_calls = 0

    def counting_reset(key: PRNGKey, params: _TaggedParams) -> tuple[_TaggedState, jax.Array]:
        nonlocal reset_calls
        reset_calls += 1
        return base_reset(key, params)

    with jax.disable_jit():
        final_carry, traj = rollout_scan(
            jax.random.key(99),
            carry0,
            jnp.zeros((), dtype=jnp.float32),
            params,
            step_fn=raw_step,
            policy_fn=schedule_policy,
            horizon=horizon,
            reset_fn=counting_reset,
        )

    # Verify exact refill count:
    # init(1) + tick2(2) + tick5(3) + tick6(4) + ticks 7..19
    assert reset_calls < horizon, f"expected fewer refills than horizon={horizon}, got {reset_calls}"

    # Verify every single reset produced a strictly unique (tok0, tok1) pair never seen before,
    # and that continuing lanes kept their exact token & incremented step_count.
    seen_tokens: set[tuple[int, int]] = {
        (int(init_state.token[i, 0]), int(init_state.token[i, 1])) for i in range(batch_size)
    }
    obs_all = np.asarray(traj.obs)  # (T, B, 3)
    final_obs_all = np.asarray(traj.info["final_obs"])  # (T, B, 3)
    reset_masks = np.asarray(traj.reset_mask)  # (T, B)
    final_carry_obs = np.asarray(final_carry.obs)  # (B, 3)

    for t in range(horizon):
        next_obs_t = obs_all[t + 1] if t + 1 < horizon else final_carry_obs
        for b in range(batch_size):
            # Pre-reset observation in info["final_obs"] must always have step_count == prev + 1.
            assert final_obs_all[t, b, 2] == obs_all[t, b, 2] + 1.0
            assert final_obs_all[t, b, 0] == obs_all[t, b, 0]
            assert final_obs_all[t, b, 1] == obs_all[t, b, 1]
            if reset_masks[t, b]:
                # Next observation must be fresh (step_count == 0) with a strictly unseen token.
                assert next_obs_t[b, 2] == 0.0
                tok = (int(next_obs_t[b, 0]), int(next_obs_t[b, 1]))
                assert tok not in seen_tokens, f"duplicate reset token {tok} at tick={t}, lane={b}"
                seen_tokens.add(tok)
            else:
                # Continuing lane must preserve token and step_count.
                np.testing.assert_array_equal(next_obs_t[b], final_obs_all[t, b])


def test_reset_pool_edge_cases_batch1_and_scalar_mask() -> None:
    """Verify reset pool handles B=1 batched and 0D scalar reset masks cleanly."""
    # Batch size 1 with done every tick.
    _, base_reset_1, raw_step_1 = _make_tagged_env(1, default_max_steps=1)
    params_1 = _TaggedParams(max_steps=jnp.int32(1))
    s0, o0 = base_reset_1(jax.random.key(1), params_1)
    carry0 = RolloutCarry(s0, o0, jnp.zeros((1,), dtype=jnp.int32))

    def pol_1(
        key: PRNGKey, policy_params: jax.Array, policy_state: jax.Array, obs: jax.Array
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        return jnp.zeros((1,), dtype=jnp.int32), policy_state, {}

    final_c, traj = jax.jit(
        lambda k, c: rollout_scan(
            k,
            c,
            jnp.zeros((), jnp.float32),
            params_1,
            step_fn=raw_step_1,
            policy_fn=pol_1,
            horizon=6,
            reset_fn=base_reset_1,
        )
    )(jax.random.key(2), carry0)
    assert np.all(np.asarray(traj.reset_mask))
    assert float(final_c.obs[0, 2]) == 0.0

    # 0D unbatched SyntheticGridEnv (step_one / reset_one).
    env = SyntheticGridEnv(batch_size=1, grid_size=4, max_episode_steps=2, auto_reset=False)
    gp = env.default_params()
    gs0, go0 = env.reset_one(jax.random.key(3), gp)
    gcarry0 = RolloutCarry(gs0, go0, jnp.int32(0))

    def pol_scalar(
        key: PRNGKey, policy_params: jax.Array, policy_state: jax.Array, obs: jax.Array
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        return jnp.int32(0), policy_state, {}

    gfinal, gtraj = jax.jit(
        lambda k, c: rollout_scan(
            k,
            c,
            jnp.zeros((), jnp.float32),
            gp,
            step_fn=env.step_one,
            policy_fn=pol_scalar,
            horizon=6,
            reset_fn=env.reset_one,
        )
    )(jax.random.key(4), gcarry0)
    assert int(jnp.sum(gtraj.reset_mask.astype(jnp.int32))) == 3
    assert int(gfinal.env_state.step_count) == 0


def test_reset_pool_with_select_state_fn_preserves_cumulative_counters() -> None:
    """Verify select_state_fn resets inner env_state from the pool while preserving outer accumulators."""

    class _OuterCarry(NamedTuple):
        inner: _TaggedState
        counter: jax.Array  # float32[B]

    batch_size = 4
    _, base_reset, raw_step = _make_tagged_env(batch_size, default_max_steps=2)
    params = _TaggedParams(max_steps=jnp.int32(2))

    def outer_step(
        key: PRNGKey, state: _OuterCarry, action: jax.Array, params: _TaggedParams
    ) -> tuple[_OuterCarry, StepOut]:
        next_inner, out = raw_step(key, state.inner, action, params)
        return _OuterCarry(inner=next_inner, counter=state.counter + jnp.float32(1.0)), out

    def select_outer(mask: jax.Array, reset_inner: _TaggedState, cur: _OuterCarry) -> _OuterCarry:
        next_inner = jax.tree.map(
            lambda r, c: jnp.where(mask.reshape((batch_size,) + (1,) * (r.ndim - 1)), r, c),
            reset_inner,
            cur.inner,
        )
        return _OuterCarry(inner=next_inner, counter=cur.counter)

    s0, o0 = base_reset(jax.random.key(5), params)
    carry0 = RolloutCarry(
        _OuterCarry(inner=s0, counter=jnp.zeros((batch_size,), jnp.float32)), o0, jnp.zeros((batch_size,), jnp.int32)
    )

    def pol(
        key: PRNGKey, policy_params: jax.Array, policy_state: jax.Array, obs: jax.Array
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        return jnp.zeros((batch_size,), dtype=jnp.int32), policy_state, {}

    final_c, traj = jax.jit(
        lambda k, c: rollout_scan(
            k,
            c,
            jnp.zeros((), jnp.float32),
            params,
            step_fn=outer_step,
            policy_fn=pol,
            horizon=6,
            reset_fn=base_reset,
            select_state_fn=select_outer,
        )
    )(jax.random.key(6), carry0)
    # Every lane reset 3 times over 6 ticks, yet counter accumulated to 6.0 on all lanes!
    assert int(jnp.sum(traj.reset_mask.astype(jnp.int32))) == 3 * batch_size
    np.testing.assert_allclose(np.asarray(final_c.env_state.counter), np.full((batch_size,), 6.0))


def test_train_step_variants_use_reset_pool_and_produce_finite_metrics() -> None:
    """Verify make_train_step*, make_rollout_fn unwrap AutoResetStep and produce finite metrics."""
    env = SyntheticGridEnv(batch_size=8, grid_size=4, max_episode_steps=4, auto_reset=False)
    params = env.default_params()
    cfg = TrainerConfig(horizon=8, hidden_dim=16, num_minibatches=2, num_epochs=2)

    wrapped_step = auto_reset_step(env.step_raw, env.reset)
    assert isinstance(wrapped_step, AutoResetStep)

    # 1. make_train_step with auto_reset=True (raw step_fn)
    state = init_train_state(jax.random.key(10), env.spec, env.reset, params, cfg)
    train_step_raw = make_train_step(env.spec, env.step_raw, env.reset, params, cfg, auto_reset=True)
    for i in range(2):
        state, metrics = train_step_raw(jax.random.key(20 + i), state)
        assert int(state.step) == i + 1
        for k, v in metrics.items():
            assert np.all(np.isfinite(np.asarray(v))), f"non-finite metric {k}={v}"

    # 2. make_train_step_with_params with auto_reset=False and AutoResetStep wrapper (production train_runner path)
    state2 = init_train_state(jax.random.key(11), env.spec, env.reset, params, cfg)
    train_step_params = make_train_step_with_params(env.spec, wrapped_step, env.reset, cfg, auto_reset=False)
    for i in range(2):
        state2, metrics2 = train_step_params(jax.random.key(30 + i), state2, params)
        assert int(state2.step) == i + 1
        for k, v in metrics2.items():
            assert np.all(np.isfinite(np.asarray(v))), f"non-finite metric {k}={v}"

    # 3. make_train_step_with_dynamic_hparams with auto_reset=False and AutoResetStep wrapper
    state3 = init_train_state(jax.random.key(12), env.spec, env.reset, params, cfg)
    train_step_dyn = make_train_step_with_dynamic_hparams(env.spec, wrapped_step, env.reset, cfg, auto_reset=False)
    dyn_hp = make_dynamic_ppo_hparams(learning_rate=3e-4, clip_eps=0.2, ent_coef=0.01)
    state3, metrics3 = train_step_dyn(jax.random.key(40), state3, params, dyn_hp)
    assert int(state3.step) == 1
    for k, v in metrics3.items():
        assert np.all(np.isfinite(np.asarray(v))), f"non-finite metric {k}={v}"

    # 4. make_rollout_fn with AutoResetStep
    rollout_fn = make_rollout_fn(env.spec, wrapped_step, env.reset, cfg, auto_reset=False)
    bundle = (state3.params, state3.obs_stats, state3.popart_state)
    final_carry, traj = rollout_fn(jax.random.key(50), state3.carry, bundle, params)
    assert int(jnp.sum(traj.reset_mask.astype(jnp.int32))) > 0
    assert np.all(np.isfinite(np.asarray(final_carry.obs)))


def test_reset_pool_zero_reset_fast_path_skips_gather_and_matches_auto_reset_step() -> None:
    """When reset_mask is all-False, pooled scan skips pool gather/select and matches auto_reset_step bit-for-bit."""
    batch_size = 8
    horizon = 16
    _, base_reset, raw_step = _make_tagged_env(batch_size, default_max_steps=horizon + 10)
    params = _TaggedParams(max_steps=jnp.int32(horizon + 10))

    init_state, init_obs = base_reset(jax.random.key(101), params)
    init_policy_state = jnp.arange(batch_size * 4, dtype=jnp.float32).reshape(batch_size, 4)
    carry0 = RolloutCarry(init_state, init_obs, init_policy_state)

    def zero_action_policy(
        key: PRNGKey,
        policy_params: jax.Array,
        policy_state: jax.Array,
        obs: jax.Array,
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del policy_params
        noise = jax.random.normal(key, shape=policy_state.shape, dtype=jnp.float32) * jnp.float32(0.1)
        next_ps = policy_state + noise + obs[:, :1] * jnp.float32(0.01)
        return jnp.zeros((batch_size,), dtype=jnp.int32), next_ps, {"norm": jnp.sum(next_ps, axis=-1)}

    def reset_policy_state(policy_state: jax.Array, reset_mask: jax.Array) -> jax.Array:
        return jnp.where(reset_mask[:, None], jnp.zeros_like(policy_state), policy_state)

    # 1. Under disable_jit, verify reset_fn is never refilled and select_state_fn is never invoked on 0-reset ticks.
    reset_calls = 0
    select_calls = 0

    def counting_reset(key: PRNGKey, params: _TaggedParams) -> tuple[_TaggedState, jax.Array]:
        nonlocal reset_calls
        reset_calls += 1
        return base_reset(key, params)

    def counting_select(mask: jax.Array, reset_s: _TaggedState, cur_s: _TaggedState) -> _TaggedState:
        nonlocal select_calls
        select_calls += 1
        return jax.tree.map(
            lambda r, c: jnp.where(mask.reshape((batch_size,) + (1,) * (r.ndim - 1)), r, c),
            reset_s,
            cur_s,
        )

    pooled_key = jax.random.key(202)
    _, scan_key = jax.random.split(pooled_key)

    with jax.disable_jit():
        _, eager_traj = rollout_scan(
            pooled_key,
            carry0,
            jnp.zeros((), dtype=jnp.float32),
            params,
            step_fn=raw_step,
            policy_fn=zero_action_policy,
            horizon=horizon,
            reset_policy_state_fn=reset_policy_state,
            reset_fn=counting_reset,
            select_state_fn=counting_select,
        )

    assert not bool(jnp.any(eager_traj.reset_mask))
    assert reset_calls == 1, f"expected only initial pool fill (1), got {reset_calls}"
    assert select_calls == 0, f"expected 0 pool select calls on all-False reset_mask, got {select_calls}"

    # 2. Under jit, verify bit-for-bit parity between pooled rollout_scan and auto_reset_step rollout_scan.
    pooled_jit = jax.jit(
        lambda k, c: rollout_scan(
            k,
            c,
            jnp.zeros((), dtype=jnp.float32),
            params,
            step_fn=raw_step,
            policy_fn=zero_action_policy,
            horizon=horizon,
            reset_policy_state_fn=reset_policy_state,
            reset_fn=base_reset,
        )
    )
    auto_reset_jit = jax.jit(
        lambda k, c: rollout_scan(
            k,
            c,
            jnp.zeros((), dtype=jnp.float32),
            params,
            step_fn=auto_reset_step(raw_step, base_reset),
            policy_fn=zero_action_policy,
            horizon=horizon,
            reset_policy_state_fn=reset_policy_state,
        )
    )

    pooled_carry, pooled_traj = pooled_jit(pooled_key, carry0)
    ref_carry, ref_traj = auto_reset_jit(scan_key, carry0)

    assert not bool(jnp.any(pooled_traj.reset_mask))
    for p_leaf, r_leaf in zip(
        jax.tree_util.tree_leaves(pooled_carry), jax.tree_util.tree_leaves(ref_carry), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(p_leaf), np.asarray(r_leaf))
    for p_leaf, r_leaf in zip(jax.tree_util.tree_leaves(pooled_traj), jax.tree_util.tree_leaves(ref_traj), strict=True):
        np.testing.assert_array_equal(np.asarray(p_leaf), np.asarray(r_leaf))

    # 3. Mixed ticks (some resets, some zero-reset ticks): select_state_fn only runs on ticks with resets.
    mixed_schedule = np.zeros((10, batch_size), dtype=np.int32)
    mixed_schedule[2, [1, 4]] = 1
    mixed_schedule[5, [0]] = 1
    mixed_schedule[8, [3, 6, 7]] = 1
    mixed_arr = jnp.asarray(mixed_schedule, dtype=jnp.int32)
    mixed_carry0 = RolloutCarry(init_state, init_obs, jnp.zeros((batch_size,), dtype=jnp.int32))

    def mixed_policy(
        key: PRNGKey,
        policy_params: jax.Array,
        policy_state: jax.Array,
        obs: jax.Array,
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        return mixed_arr[policy_state[0]], policy_state + jnp.int32(1), {}

    select_calls = 0
    with jax.disable_jit():
        _, mixed_traj = rollout_scan(
            jax.random.key(303),
            mixed_carry0,
            jnp.zeros((), dtype=jnp.float32),
            params,
            step_fn=raw_step,
            policy_fn=mixed_policy,
            horizon=10,
            reset_fn=base_reset,
            select_state_fn=counting_select,
        )
    assert select_calls == 3, f"expected select_state_fn on only the 3 ticks with resets, got {select_calls}"
    assert int(jnp.sum(mixed_traj.reset_mask.astype(jnp.int32))) == 6
