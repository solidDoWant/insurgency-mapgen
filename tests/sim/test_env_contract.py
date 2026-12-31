"""Unit tests for the pure-JAX batched environment and trainer PyTree contract."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    GridState,
    PolicyFn,
    PRNGKey,
    ResetFn,
    RolloutCarry,
    StepFn,
    StepOut,
    SyntheticGridEnv,
    auto_reset_step,
    make_jitted_rollout,
    make_step_out,
    next_power_of_two,
    rollout_scan,
    valid_feature_mask,
)


def _greedy_grid_policy(
    key: PRNGKey,
    policy_params: jax.Array,
    policy_state: jax.Array,
    obs: jax.Array,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """Pure-JAX policy that moves greedily toward the goal with a small policy-state counter."""
    del key, policy_params
    dx = obs[..., 4]
    dy = obs[..., 5]
    move_x = jnp.where(dx > 0.0, jnp.int32(4), jnp.int32(3))
    move_y = jnp.where(dy > 0.0, jnp.int32(2), jnp.int32(1))
    use_x = jnp.abs(dx) >= jnp.abs(dy)
    at_goal = jnp.logical_and(dx == 0.0, dy == 0.0)
    action = jnp.where(at_goal, jnp.int32(0), jnp.where(use_x, move_x, move_y))
    next_policy_state = policy_state + jnp.int32(1)
    aux = {"value": jnp.sum(obs, axis=-1), "policy_steps": next_policy_state}
    return action, next_policy_state, aux


def _reset_counter_state(policy_state: jax.Array, reset_mask: jax.Array) -> jax.Array:
    """Zero out recurrent policy state on lanes that reset."""
    return jnp.where(reset_mask, jnp.zeros_like(policy_state), policy_state)


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    """Recursively collect all JAX primitive names from a ClosedJaxpr and its subjaxprs."""
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param_val in eqn.params.values():
            if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
                names.update(_collect_primitive_names(param_val))
            elif isinstance(param_val, (tuple, list)):
                for item in param_val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names.update(_collect_primitive_names(item))
    return names


def test_env_spec_and_feature_mask_helpers() -> None:
    assert next_power_of_two(0) == 1
    assert next_power_of_two(1) == 1
    assert next_power_of_two(5) == 8
    assert next_power_of_two(16) == 16

    mask = valid_feature_mask(jnp.asarray([2, 0, 4], dtype=jnp.int32), capacity=4)
    expected_mask = np.asarray(
        [
            [True, True, False, False],
            [False, False, False, False],
            [True, True, True, True],
        ],
        dtype=bool,
    )
    np.testing.assert_array_equal(np.asarray(mask), expected_mask)

    env = SyntheticGridEnv(batch_size=6, grid_size=5, max_episode_steps=12)
    spec = env.spec
    assert isinstance(spec, EnvSpec)
    assert isinstance(spec.obs_spec, ArraySpec)
    assert isinstance(spec.action_spec, ArraySpec)
    assert spec.batch_size == 6
    assert spec.num_agents == 1
    assert spec.max_episode_steps == 12
    assert spec.feature_mask_capacity("grid") == 8
    assert hash(spec) == hash(env.spec)

    zeros_obs = spec.obs_spec.zeros(spec.batch_size)
    assert zeros_obs.shape == (6, 6)
    assert zeros_obs.dtype == jnp.float32

    params = env.default_params()
    state, obs = env.reset(jax.random.key(0), params)
    assert obs.shape == spec.obs_spec.batched_shape(spec.batch_size)
    assert obs.dtype == spec.obs_spec.dtype
    assert state.agent_pos.shape == (6, 2)

    assert isinstance(env.reset, ResetFn)
    assert isinstance(env.step, StepFn)
    assert isinstance(_greedy_grid_policy, PolicyFn)

    with pytest.raises(KeyError):
        spec.feature_mask_capacity("missing")
    with pytest.raises(ValueError, match="duplicate"):
        EnvSpec(
            obs_spec=spec.obs_spec,
            action_spec=spec.action_spec,
            batch_size=2,
            num_agents=1,
            max_episode_steps=4,
            feature_mask_dims=(("areas", 16), ("areas", 32)),
        )


def test_jit_vmap_and_scan_compatibility() -> None:
    env = SyntheticGridEnv(batch_size=4, grid_size=5, max_episode_steps=10, slip_prob=0.1)
    params = env.default_params()
    key = jax.random.key(7)

    # Verify jit compatibility on reset and step.
    jitted_reset = jax.jit(env.reset)
    jitted_step = jax.jit(env.step)
    state, obs = jitted_reset(key, params)
    actions = jnp.asarray([1, 2, 3, 4], dtype=jnp.int32)
    next_state, step_out = jitted_step(jax.random.key(8), state, actions, params)
    assert next_state.agent_pos.shape == (4, 2)
    assert step_out.obs.shape == (4, 6)
    assert step_out.reward.shape == (4,)
    assert step_out.reset_mask.shape == (4,)

    # Verify vmap compatibility on single-lane reset_one and auto_reset_step(step_one, reset_one).
    lane_keys = jax.random.split(key, 4)
    vmapped_state, vmapped_obs = jax.vmap(env.reset_one, in_axes=(0, None))(lane_keys, params)
    np.testing.assert_array_equal(np.asarray(vmapped_state.agent_pos), np.asarray(state.agent_pos))
    np.testing.assert_array_equal(np.asarray(vmapped_obs), np.asarray(obs))

    single_auto_step = auto_reset_step(env.step_one, env.reset_one)
    step_lane_keys = jax.random.split(jax.random.key(9), 4)
    vmap_next_state, vmap_step_out = jax.vmap(single_auto_step, in_axes=(0, 0, 0, None))(
        step_lane_keys, vmapped_state, actions, params
    )
    assert vmap_next_state.agent_pos.shape == (4, 2)
    assert vmap_step_out.info["final_obs"].shape == (4, 6)

    # Verify lax.scan compatibility via rollout_scan with recurrent policy-state resets.
    horizon = 16
    carry0 = RolloutCarry(
        env_state=state,
        obs=obs,
        policy_state=jnp.zeros((4,), dtype=jnp.int32),
    )
    final_carry, traj = jax.jit(
        lambda k, c, p, ep: rollout_scan(
            k,
            c,
            p,
            ep,
            step_fn=env.step,
            policy_fn=_greedy_grid_policy,
            horizon=horizon,
            reset_policy_state_fn=_reset_counter_state,
        )
    )(jax.random.key(10), carry0, jnp.zeros((), dtype=jnp.float32), params)

    assert traj.obs.shape == (horizon, 4, 6)
    assert traj.action.shape == (horizon, 4)
    assert traj.reward.shape == (horizon, 4)
    assert traj.terminated.shape == (horizon, 4)
    assert traj.truncated.shape == (horizon, 4)
    assert traj.reset_mask.shape == (horizon, 4)
    assert traj.info["final_obs"].shape == (horizon, 4, 6)
    assert final_carry.obs.shape == (4, 6)
    # Every lane resets multiple times under greedy movement; policy_state must be reset accordingly.
    assert bool(jnp.any(traj.reset_mask))
    assert bool(jnp.all(final_carry.policy_state < horizon))


def test_auto_reset_semantics_and_zero_state_bleed() -> None:
    env = SyntheticGridEnv(
        batch_size=4,
        grid_size=5,
        max_episode_steps=3,
        goal_reward=2.5,
        step_penalty=-0.25,
        slip_prob=0.0,
        auto_reset=True,
    )
    params = env.default_params()

    # Construct 4 controlled lanes:
    # Lane 0: 1 step west of goal at step 0 -> moves right onto goal -> terminated=True, truncated=False
    # Lane 1: far from goal at step 2 -> stays put -> terminated=False, truncated=True (horizon=3)
    # Lane 2: 1 step west of goal at step 2 -> moves onto goal on max_steps -> terminated=True, truncated=False
    # Lane 3: far from goal at step 0 -> stays put -> continuing (terminated=False, truncated=False)
    state = GridState(
        agent_pos=jnp.asarray([[1, 2], [0, 0], [3, 4], [0, 0]], dtype=jnp.int32),
        goal_pos=jnp.asarray([[2, 2], [4, 4], [4, 4], [4, 4]], dtype=jnp.int32),
        step_count=jnp.asarray([0, 2, 2, 0], dtype=jnp.int32),
        episode_return=jnp.asarray([0.0, -0.5, -0.5, 0.0], dtype=jnp.float32),
    )
    actions = jnp.asarray([4, 0, 4, 0], dtype=jnp.int32)  # right, stay, right, stay

    next_state, out = jax.jit(env.step)(jax.random.key(42), state, actions, params)

    np.testing.assert_array_equal(np.asarray(out.terminated), np.asarray([True, False, True, False]))
    np.testing.assert_array_equal(np.asarray(out.truncated), np.asarray([False, True, False, False]))
    np.testing.assert_array_equal(
        np.asarray(out.reset_mask),
        np.asarray(jnp.logical_or(out.terminated, out.truncated)),
    )
    np.testing.assert_array_equal(np.asarray(out.reset_mask), np.asarray([True, True, True, False]))
    np.testing.assert_allclose(np.asarray(out.reward), np.asarray([2.5, -0.25, 2.5, -0.25]), rtol=0, atol=1e-6)

    # Pre-reset final_obs must reflect exact terminal/truncated positions before reset.
    final_obs = np.asarray(out.info["final_obs"])
    # Lanes 0 and 2 reached their goals, so relative delta [dx, dy] in final_obs is [0, 0].
    np.testing.assert_allclose(final_obs[0, 4:6], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(final_obs[2, 4:6], [0.0, 0.0], atol=1e-6)
    # Lane 1 truncated at [0, 0] with goal [4, 4], so normalized delta is [1.0, 1.0].
    np.testing.assert_allclose(final_obs[1, 0:2], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(final_obs[1, 4:6], [1.0, 1.0], atol=1e-6)

    # Post-reset obs for lanes 0, 1, 2 must have fresh distinct agent != goal (delta != [0, 0]).
    post_obs = np.asarray(out.obs)
    for lane in (0, 1, 2):
        assert not np.allclose(post_obs[lane, 4:6], [0.0, 0.0])
    # Lane 3 did not reset: post_obs == final_obs exactly.
    np.testing.assert_array_equal(post_obs[3], final_obs[3])

    # Verify reset lanes have clean state (step_count == 0, episode_return == 0.0) while lane 3 advanced.
    np.testing.assert_array_equal(np.asarray(next_state.step_count), np.asarray([0, 0, 0, 1]))
    np.testing.assert_allclose(np.asarray(next_state.episode_return), np.asarray([0.0, 0.0, 0.0, -0.25]), atol=1e-6)

    # Take one more step (stay on all lanes) and confirm zero state or reward bleed from prior episodes.
    stay_all = jnp.zeros((4,), dtype=jnp.int32)
    state_after, out_after = jax.jit(env.step)(jax.random.key(43), next_state, stay_all, params)
    np.testing.assert_array_equal(np.asarray(out_after.terminated), np.asarray([False, False, False, False]))
    np.testing.assert_array_equal(np.asarray(out_after.truncated), np.asarray([False, False, False, False]))
    np.testing.assert_array_equal(np.asarray(out_after.reset_mask), np.asarray([False, False, False, False]))
    np.testing.assert_allclose(np.asarray(out_after.reward), np.asarray([-0.25, -0.25, -0.25, -0.25]), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(state_after.step_count), np.asarray([1, 1, 1, 2]))
    np.testing.assert_allclose(
        np.asarray(state_after.episode_return),
        np.asarray([-0.25, -0.25, -0.25, -0.5]),
        atol=1e-6,
    )


def test_auto_reset_nested_pytree_observation() -> None:
    """Verify auto_reset_step handles multi-rank nested PyTree observations cleanly."""

    class NestedObs(NamedTuple):
        vec: jax.Array
        grid: jax.Array

    batch = 3

    def reset_fn(key: PRNGKey, params: jax.Array) -> tuple[jax.Array, NestedObs]:
        del params
        vals = jax.random.normal(key, (batch, 2), dtype=jnp.float32)
        state = jnp.zeros((batch,), dtype=jnp.int32)
        obs = NestedObs(vec=vals, grid=jnp.ones((batch, 2, 2), dtype=jnp.float32))
        return state, obs

    def step_fn(key: PRNGKey, state: jax.Array, action: jax.Array, params: jax.Array) -> tuple[jax.Array, StepOut]:
        del key, action, params
        next_state = state + jnp.int32(1)
        terminated = next_state >= jnp.int32(2)
        truncated = jnp.zeros((batch,), dtype=jnp.bool_)
        obs = NestedObs(
            vec=jnp.broadcast_to(next_state[:, None].astype(jnp.float32), (batch, 2)),
            grid=jnp.broadcast_to(next_state[:, None, None].astype(jnp.float32), (batch, 2, 2)),
        )
        return next_state, make_step_out(obs, jnp.ones((batch,), dtype=jnp.float32), terminated, truncated)

    wrapped = auto_reset_step(step_fn, reset_fn)
    state = jnp.asarray([1, 0, 1], dtype=jnp.int32)
    next_state, out = jax.jit(wrapped)(
        jax.random.key(0),
        state,
        jnp.zeros((batch,), dtype=jnp.int32),
        jnp.zeros((), dtype=jnp.float32),
    )

    np.testing.assert_array_equal(np.asarray(out.reset_mask), np.asarray([True, False, True]))
    np.testing.assert_array_equal(np.asarray(next_state), np.asarray([0, 1, 0]))
    # Pre-reset final_obs for lanes 0 and 2 saw state value 2.0 before reset.
    np.testing.assert_allclose(np.asarray(out.info["final_obs"].vec[0]), [2.0, 2.0])
    np.testing.assert_allclose(np.asarray(out.info["final_obs"].grid[2]), np.full((2, 2), 2.0))
    # Post-reset obs for lanes 0 and 2 has fresh grid of ones, while lane 1 kept stepped value 1.0.
    np.testing.assert_allclose(np.asarray(out.obs.grid[0]), np.ones((2, 2)))
    np.testing.assert_allclose(np.asarray(out.obs.vec[1]), [1.0, 1.0])


def test_jitted_rollout_donate_argnums_matches_non_donated() -> None:
    env = SyntheticGridEnv(batch_size=8, grid_size=5, max_episode_steps=7, slip_prob=0.15)
    params = env.default_params()
    policy_params = jnp.zeros((), dtype=jnp.float32)

    state0, obs0 = env.reset(jax.random.key(100), params)
    pstate0 = jnp.zeros((8,), dtype=jnp.int32)

    def _clone_carry(carry: RolloutCarry) -> RolloutCarry:
        return jax.tree.map(lambda x: jnp.array(x, copy=True), carry)

    carry_donated = _clone_carry(RolloutCarry(state0, obs0, pstate0))
    carry_plain = _clone_carry(RolloutCarry(state0, obs0, pstate0))
    orig_donated_leaves = jax.tree.leaves(carry_donated)

    run_donated = make_jitted_rollout(
        env.step,
        _greedy_grid_policy,
        horizon=12,
        donate_carry=True,
        reset_policy_state_fn=_reset_counter_state,
    )
    run_plain = make_jitted_rollout(
        env.step,
        _greedy_grid_policy,
        horizon=12,
        donate_carry=False,
        reset_policy_state_fn=_reset_counter_state,
    )

    # Run two sequential rollout chunks to verify carry hand-off across donated calls.
    carry_donated_1, traj_donated_1 = run_donated(jax.random.key(101), carry_donated, policy_params, params)
    carry_plain_1, traj_plain_1 = run_plain(jax.random.key(101), carry_plain, policy_params, params)

    # On backends supporting donation (CPU and GPU), the donated input buffers are consumed.
    assert all(leaf.is_deleted() for leaf in orig_donated_leaves)
    for d_leaf, p_leaf in zip(
        jax.tree.leaves((carry_donated_1, traj_donated_1)),
        jax.tree.leaves((carry_plain_1, traj_plain_1)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(d_leaf), np.asarray(p_leaf))

    chunk1_donated_leaves = jax.tree.leaves(carry_donated_1)
    carry_donated_2, traj_donated_2 = run_donated(jax.random.key(102), carry_donated_1, policy_params, params)
    carry_plain_2, traj_plain_2 = run_plain(jax.random.key(102), carry_plain_1, policy_params, params)

    assert all(leaf.is_deleted() for leaf in chunk1_donated_leaves)
    for d_leaf, p_leaf in zip(
        jax.tree.leaves((carry_donated_2, traj_donated_2)),
        jax.tree.leaves((carry_plain_2, traj_plain_2)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(d_leaf), np.asarray(p_leaf))


def test_jit_and_disable_jit_parity() -> None:
    env = SyntheticGridEnv(batch_size=6, grid_size=4, max_episode_steps=5, slip_prob=0.25)
    params = env.default_params()
    policy_params = jnp.zeros((), dtype=jnp.float32)
    reset_key = jax.random.key(200)
    rollout_key = jax.random.key(201)

    jitted_rollout = make_jitted_rollout(
        env.step,
        _greedy_grid_policy,
        horizon=14,
        donate_carry=False,
        reset_policy_state_fn=_reset_counter_state,
    )
    jit_state, jit_obs = jax.jit(env.reset)(reset_key, params)
    jit_carry = RolloutCarry(jit_state, jit_obs, jnp.zeros((6,), dtype=jnp.int32))
    jit_final, jit_traj = jitted_rollout(rollout_key, jit_carry, policy_params, params)

    with jax.disable_jit():
        eager_state, eager_obs = env.reset(reset_key, params)
        eager_carry = RolloutCarry(eager_state, eager_obs, jnp.zeros((6,), dtype=jnp.int32))
        eager_final, eager_traj = rollout_scan(
            rollout_key,
            eager_carry,
            policy_params,
            params,
            step_fn=env.step,
            policy_fn=_greedy_grid_policy,
            horizon=14,
            reset_policy_state_fn=_reset_counter_state,
        )

    for j_leaf, e_leaf in zip(
        jax.tree.leaves((jit_final, jit_traj)),
        jax.tree.leaves((eager_final, eager_traj)),
        strict=True,
    ):
        j_arr = np.asarray(j_leaf)
        e_arr = np.asarray(e_leaf)
        assert j_arr.dtype == e_arr.dtype
        assert j_arr.shape == e_arr.shape
        if np.issubdtype(j_arr.dtype, np.floating):
            np.testing.assert_allclose(j_arr, e_arr, rtol=1e-6, atol=1e-6)
        else:
            np.testing.assert_array_equal(j_arr, e_arr)

    # Confirm the trajectory actually exercised both termination and truncation branches.
    assert bool(jnp.any(jit_traj.terminated))
    assert bool(jnp.any(jit_traj.truncated))


def test_determinism_under_same_key_and_divergence_under_different_keys() -> None:
    env = SyntheticGridEnv(batch_size=8, grid_size=5, max_episode_steps=10, slip_prob=0.3)
    params = env.default_params()
    policy_params = jnp.zeros((), dtype=jnp.float32)
    run_fn = make_jitted_rollout(env.step, _greedy_grid_policy, horizon=12, donate_carry=False)

    def _run_once(seed: int) -> tuple[RolloutCarry, Any]:
        k_reset, k_rollout = jax.random.split(jax.random.key(seed))
        state, obs = jax.jit(env.reset)(k_reset, params)
        carry = RolloutCarry(state, obs, jnp.zeros((8,), dtype=jnp.int32))
        return run_fn(k_rollout, carry, policy_params, params)

    out_a = _run_once(314)
    out_b = _run_once(314)
    out_c = _run_once(271)

    for leaf_a, leaf_b in zip(jax.tree.leaves(out_a), jax.tree.leaves(out_b), strict=True):
        assert np.asarray(leaf_a).tobytes() == np.asarray(leaf_b).tobytes()

    assert not np.array_equal(np.asarray(out_a[1].obs), np.asarray(out_c[1].obs))
    assert not np.array_equal(np.asarray(out_a[1].action), np.asarray(out_c[1].action))


def test_zero_host_callbacks_or_device_get_in_step_and_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    env = SyntheticGridEnv(batch_size=4, grid_size=5, max_episode_steps=8, slip_prob=0.1)
    params = env.default_params()
    policy_params = jnp.zeros((), dtype=jnp.float32)

    state, obs = env.reset(jax.random.key(500), params)
    carry = RolloutCarry(state, obs, jnp.zeros((4,), dtype=jnp.int32))
    actions = jnp.zeros((4,), dtype=jnp.int32)

    # Static jaxpr audit: no host/io/pure/debug callbacks anywhere in reset, step, or rollout_scan.
    forbidden = {"io_callback", "pure_callback", "debug_callback", "host_callback", "outside_call"}
    for closed_jaxpr in (
        jax.make_jaxpr(env.reset)(jax.random.key(501), params),
        jax.make_jaxpr(env.step)(jax.random.key(502), state, actions, params),
        jax.make_jaxpr(
            lambda k, c, pp, ep: rollout_scan(
                k,
                c,
                pp,
                ep,
                step_fn=env.step,
                policy_fn=_greedy_grid_policy,
                horizon=6,
                reset_policy_state_fn=_reset_counter_state,
            )
        )(jax.random.key(503), carry, policy_params, params),
    ):
        found = _collect_primitive_names(closed_jaxpr) & forbidden
        assert not found, f"Unexpected host callback primitives in jaxpr: {found}"

    # Runtime audit: forbid jax.device_get during compiled reset, step, and rollout execution.
    def _forbid_device_get(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("device_get must not be called inside pure-JAX env or rollout")

    monkeypatch.setattr(jax, "device_get", _forbid_device_get)

    jitted_reset = jax.jit(env.reset)
    jitted_step = jax.jit(env.step)
    jitted_rollout = make_jitted_rollout(
        env.step,
        _greedy_grid_policy,
        horizon=6,
        donate_carry=False,
        reset_policy_state_fn=_reset_counter_state,
    )

    s1, o1 = jitted_reset(jax.random.key(504), params)
    s2, out2 = jitted_step(jax.random.key(505), s1, actions, params)
    c_final, traj = jitted_rollout(
        jax.random.key(506),
        RolloutCarry(s2, out2.obs, jnp.zeros((4,), dtype=jnp.int32)),
        policy_params,
        params,
    )
    jax.block_until_ready((c_final, traj))
    assert traj.reward.shape == (6, 4)
    assert isinstance(o1, jax.Array)


def _make_unconditional_auto_reset(env: SyntheticGridEnv) -> StepFn[GridState, jax.Array, Any]:
    """Reference unconditional auto-reset matching pre-cond semantics."""

    def _step(key: PRNGKey, state: GridState, action: jax.Array, params: Any) -> tuple[GridState, StepOut]:
        step_key, reset_key = jax.random.split(key)
        stepped_state, step_out = env.step_raw(step_key, state, action, params)
        terminated = jnp.asarray(step_out.terminated, dtype=jnp.bool_)
        truncated = jnp.asarray(step_out.truncated, dtype=jnp.bool_)
        reset_mask = jnp.logical_or(terminated, truncated)
        final_obs = step_out.obs
        reset_state, reset_obs = env.reset(reset_key, params)

        def _pick(mask: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
            expanded = mask.reshape(mask.shape + (1,) * (a.ndim - mask.ndim))
            return jnp.where(expanded, a, b)

        next_state = jax.tree.map(lambda r, s: _pick(reset_mask, r, s), reset_state, stepped_state)
        next_obs = jax.tree.map(lambda r, s: _pick(reset_mask, r, s), reset_obs, final_obs)
        next_info = dict(step_out.info)
        next_info["final_obs"] = final_obs
        return next_state, StepOut(
            obs=next_obs,
            reward=step_out.reward,
            terminated=terminated,
            truncated=truncated,
            reset_mask=reset_mask,
            info=next_info,
        )

    return _step


def test_auto_reset_step_cond_bit_exact_parity_and_skips_when_none_done() -> None:
    """Verify lax.cond auto-reset matches unconditional reset bit-for-bit and skips reset_fn when none done."""
    env = SyntheticGridEnv(
        batch_size=4,
        grid_size=5,
        max_episode_steps=3,
        goal_reward=2.5,
        step_penalty=-0.25,
        slip_prob=0.1,
        auto_reset=False,
    )
    params = env.default_params()
    cond_step = auto_reset_step(env.step_raw, env.reset)
    jitted_cond = jax.jit(cond_step)
    jitted_ref = jax.jit(_make_unconditional_auto_reset(env))

    state_none = GridState(
        agent_pos=jnp.asarray([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32),
        goal_pos=jnp.asarray([[4, 4], [4, 4], [4, 4], [4, 4]], dtype=jnp.int32),
        step_count=jnp.asarray([0, 0, 0, 0], dtype=jnp.int32),
        episode_return=jnp.zeros((4,), dtype=jnp.float32),
    )
    state_subset = GridState(
        agent_pos=jnp.asarray([[3, 4], [0, 0], [3, 4], [0, 0]], dtype=jnp.int32),
        goal_pos=jnp.asarray([[4, 4], [4, 4], [4, 4], [4, 4]], dtype=jnp.int32),
        step_count=jnp.asarray([0, 2, 2, 0], dtype=jnp.int32),
        episode_return=jnp.asarray([0.0, -0.5, -0.5, 0.0], dtype=jnp.float32),
    )
    state_all = GridState(
        agent_pos=jnp.asarray([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32),
        goal_pos=jnp.asarray([[4, 4], [4, 4], [4, 4], [4, 4]], dtype=jnp.int32),
        step_count=jnp.asarray([2, 2, 2, 2], dtype=jnp.int32),
        episode_return=jnp.full((4,), -0.5, dtype=jnp.float32),
    )
    stay = jnp.zeros((4,), dtype=jnp.int32)
    right_and_stay = jnp.asarray([4, 0, 4, 0], dtype=jnp.int32)

    for idx, (st, act, expected_any_done) in enumerate(
        [(state_none, stay, False), (state_subset, right_and_stay, True), (state_all, stay, True)]
    ):
        key = jax.random.key(600 + idx)
        got = jitted_cond(key, st, act, params)
        ref = jitted_ref(key, st, act, params)
        assert bool(jnp.any(got[1].reset_mask)) is expected_any_done
        assert jax.tree.structure(got) == jax.tree.structure(ref)
        for g_leaf, r_leaf in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
            g_arr, r_arr = np.asarray(g_leaf), np.asarray(r_leaf)
            assert g_arr.shape == r_arr.shape
            assert g_arr.dtype == r_arr.dtype
            assert g_arr.tobytes() == r_arr.tobytes()

    # Confirm reset_fn is genuinely skipped when no lane is done (under disable_jit).
    reset_calls = 0

    def _counting_reset(key: PRNGKey, params: Any) -> tuple[GridState, jax.Array]:
        nonlocal reset_calls
        reset_calls += 1
        return env.reset(key, params)

    counting_step = auto_reset_step(env.step_raw, _counting_reset)
    with jax.disable_jit():
        counting_step(jax.random.key(620), state_none, stay, params)
        assert reset_calls == 0
        counting_step(jax.random.key(621), state_subset, right_and_stay, params)
        assert reset_calls == 1


def test_auto_reset_step_cond_traces_in_jit_and_rollout_scan() -> None:
    """Verify lax.cond is present in jit/scan jaxprs and preserves bit-exact rollout parity."""
    env = SyntheticGridEnv(
        batch_size=4,
        grid_size=5,
        max_episode_steps=3,
        goal_reward=2.5,
        step_penalty=-0.25,
        slip_prob=0.1,
        auto_reset=False,
    )
    params = env.default_params()
    cond_step = auto_reset_step(env.step_raw, env.reset)
    ref_step = _make_unconditional_auto_reset(env)

    init_state, init_obs = env.reset(jax.random.key(611), params)
    stay = jnp.zeros((4,), dtype=jnp.int32)
    step_jaxpr = jax.make_jaxpr(cond_step)(jax.random.key(610), init_state, stay, params)
    assert "cond" in _collect_primitive_names(step_jaxpr)

    carry0 = RolloutCarry(init_state, init_obs, jnp.zeros((4,), dtype=jnp.int32))
    policy_params = jnp.zeros((), dtype=jnp.float32)

    def _run(step_fn: StepFn[GridState, jax.Array, Any]) -> Any:
        return lambda k, c: rollout_scan(
            k,
            c,
            policy_params,
            params,
            step_fn=step_fn,
            policy_fn=_greedy_grid_policy,
            horizon=12,
            reset_policy_state_fn=_reset_counter_state,
        )

    scan_jaxpr = jax.make_jaxpr(_run(cond_step))(jax.random.key(612), carry0)
    assert "cond" in _collect_primitive_names(scan_jaxpr)

    got_scan = jax.jit(_run(cond_step))(jax.random.key(612), carry0)
    ref_scan = jax.jit(_run(ref_step))(jax.random.key(612), carry0)
    per_tick_any = np.asarray(jnp.any(got_scan[1].reset_mask, axis=1))
    assert np.any(~per_tick_any)
    assert np.any(per_tick_any)
    for g_leaf, r_leaf in zip(jax.tree.leaves(got_scan), jax.tree.leaves(ref_scan), strict=True):
        assert np.asarray(g_leaf).tobytes() == np.asarray(r_leaf).tobytes()
