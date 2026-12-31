"""End-to-end RL trainer tests over flat L0, L1, and L2 unified-core adapters."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core as core_pkg
import mapgen.sim.core.adapters as adapters_mod
from mapgen.sim.core import (
    FLAT_ACTION_DIM,
    BucketCaps,
    ObjectiveRules,
    SimConfig,
    SimStaticTables,
    decode_flat_action,
    l0_obs_dim,
    make_level0_env,
    make_level1_env,
    make_level2_env,
    obs_dim,
)
from mapgen.sim.core.explosives import ORD_FRAG, ORD_NONE
from mapgen.sim.core.state import (
    OUTCOME_ONGOING,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_SECURITY,
)
from mapgen.sim.env_contract import EnvSpec, PRNGKey, ResetFn, StepFn, rollout_scan
from mapgen.sim.rl_trainer_core import (
    TrainerConfig,
    TrainState,
    init_train_state,
    make_train_step,
)

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_ENV_PRIMITIVES = {
    "while",
    "while_loop",
    "cond",
    "pure_callback",
    "io_callback",
    "debug_callback",
    "host_callback",
    "outside_call",
}
FORBIDDEN_HOST_AND_WHILE = FORBIDDEN_ENV_PRIMITIVES - {"cond"}


def _make_tables(caps: BucketCaps) -> SimStaticTables:
    """Build minimal read-only static map tables for ``caps``."""
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([-200.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([200.0, 0.0, 0.0], dtype=jnp.float32))
    return SimStaticTables(
        area_centers=centers,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(2, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
    )


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    """Recursively collect primitive names from a ClosedJaxpr and nested subjaxprs."""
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


def _assert_no_64bit_leaves(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        dtype = getattr(leaf, "dtype", None)
        if dtype is None or jnp.issubdtype(dtype, jax.dtypes.prng_key):
            continue
        assert np.dtype(dtype) not in FORBIDDEN_64BIT_DTYPES, f"unexpected 64-bit dtype: {dtype}"


def _assert_all_finite(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
            assert bool(jnp.all(jnp.isfinite(leaf))), f"non-finite leaf with shape {leaf.shape} dtype {leaf.dtype}"


def test_exports_and_no_import_time_jax_arrays() -> None:
    for name, value in vars(adapters_mod).items():
        assert not isinstance(value, jax.Array), f"unexpected module-level JAX array: {name}"
    for symbol in (
        "FLAT_ACTION_DIM",
        "decode_flat_action",
        "make_level0_env",
        "make_level1_env",
        "make_level2_env",
    ):
        assert hasattr(core_pkg, symbol), f"missing export {symbol}"


def test_decode_flat_action_mapping_clipping_and_idle_opponents() -> None:
    batch_size = 3
    num_agents = 4
    controlled = 2

    raw = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    # Row 0: saturated out-of-range inputs -> clipped safely, crouch, lean left, fire/throw/detonate.
    raw = raw.at[0, :16].set(
        jnp.asarray(
            [5.0, -3.0, 2.0, -2.0, -0.8, -0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 0.9, 0.0, 0.0],
            dtype=jnp.float32,
        )
    )
    raw = raw.at[0, 16 + ORD_FRAG].set(1.0)
    # Row 1: neutral zeros -> stand, lean center, all booleans False.
    # Row 2: prone, lean right, no throw/detonate.
    raw = raw.at[2, :16].set(
        jnp.asarray(
            [-0.5, 0.25, -0.5, 0.5, 0.8, 0.9, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.2, 0.2, 0.0, 0.0],
            dtype=jnp.float32,
        )
    )
    raw = raw.at[2, 16 + ORD_NONE].set(1.0)

    decoded = decode_flat_action(raw, batch_size, num_agents, controlled_agent=controlled)
    _assert_no_64bit_leaves(decoded)

    np.testing.assert_allclose(np.asarray(decoded.move.move_xy[0, controlled]), [1.0, -1.0])
    np.testing.assert_allclose(np.asarray(decoded.move.yaw_delta[0, controlled]), 15.0)
    np.testing.assert_allclose(np.asarray(decoded.move.pitch_delta[0, controlled]), -10.0)
    assert int(decoded.move.want_stance[0, controlled]) == STANCE_CROUCH
    assert int(decoded.move.want_stance[1, controlled]) == STANCE_STAND
    assert int(decoded.move.want_stance[2, controlled]) == STANCE_PRONE
    assert int(decoded.move.want_lean[0, controlled]) == -1
    assert int(decoded.move.want_lean[1, controlled]) == 0
    assert int(decoded.move.want_lean[2, controlled]) == 1
    assert bool(decoded.move.want_sprint[0, controlled])
    assert bool(decoded.move.want_jump[0, controlled])
    assert bool(decoded.move.want_slide[0, controlled])
    assert bool(decoded.combat.fire[0, controlled])
    assert bool(decoded.combat.reload[0, controlled])
    assert bool(decoded.combat.sights_up[0, controlled])
    assert int(decoded.ordnance.throw_kind[0, controlled]) == ORD_FRAG
    assert int(decoded.ordnance.throw_kind[2, controlled]) == ORD_NONE
    assert bool(decoded.ordnance.detonate_c4[0, controlled])
    assert not bool(decoded.ordnance.detonate_c4[2, controlled])

    # Non-controlled slots stay strictly idle.
    for slot in range(num_agents):
        if slot == controlled:
            continue
        np.testing.assert_array_equal(np.asarray(decoded.move.move_xy[:, slot]), np.zeros((batch_size, 2)))
        np.testing.assert_array_equal(np.asarray(decoded.combat.fire[:, slot]), np.zeros((batch_size,), dtype=bool))
        np.testing.assert_array_equal(
            np.asarray(decoded.ordnance.throw_kind[:, slot]), np.zeros((batch_size,), dtype=np.int8)
        )

    with pytest.raises(ValueError, match="controlled_agent"):
        decode_flat_action(raw, batch_size, num_agents, controlled_agent=num_agents)


def test_level0_requires_rays_enabled() -> None:
    caps = BucketCaps(agents=2, rays=0)
    tables = _make_tables(caps)
    with pytest.raises(ValueError, match="enable_rays"):
        make_level0_env(tables, SimConfig(dt=0.05, caps=caps, enable_rays=False), batch_size=2)


def test_mid_stride_termination_and_truncation_preserve_final_obs() -> None:
    batch_size = 2
    num_agents = 4
    caps = BucketCaps(agents=num_agents, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)
    tables = _make_tables(caps)

    _, reset_fn, step_fn = make_level1_env(
        tables,
        config,
        decision_stride=6,
        batch_size=batch_size,
        rules=rules,
        max_ticks=3,
        controlled_agent=0,
        auto_reset=True,
    )
    state, _ = reset_fn(jax.random.PRNGKey(11), tables)
    # Lane 0: kill attackers -> terminates immediately on sub-tick 0 with reward -1.
    # Lane 1: tick starts at 1 -> truncates mid-stride on sub-tick 2 (tick 3/3) with attacker timeout loss -1.
    is_att = state.agents.team == TEAM_SECURITY
    alive = jnp.where(jnp.arange(batch_size)[:, None] == 0, ~is_att, state.agents.alive)
    health = jnp.where(alive, state.agents.health, jnp.float32(0.0))
    state = state._replace(
        tick=jnp.asarray([0, 1], dtype=jnp.int32),
        agents=state.agents._replace(alive=alive, health=health),
    )

    zero_action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    next_state, out = step_fn(jax.random.PRNGKey(12), state, zero_action, tables)

    assert bool(out.terminated[0])
    assert not bool(out.truncated[0])
    assert not bool(out.terminated[1])
    assert bool(out.truncated[1])
    assert bool(jnp.all(out.reset_mask))
    np.testing.assert_allclose(np.asarray(out.reward), [-1.0, -1.0], atol=1e-6)

    # Both lanes were reset cleanly at the end of the decision step.
    np.testing.assert_array_equal(np.asarray(next_state.tick), np.zeros((batch_size,), dtype=jnp.int32))
    np.testing.assert_array_equal(
        np.asarray(next_state.objectives.outcome),
        np.full((batch_size,), OUTCOME_ONGOING, dtype=np.int8),
    )

    final_obs = out.info["final_obs"]
    assert final_obs.shape == (batch_size, obs_dim(caps))
    assert not np.allclose(np.asarray(final_obs[0]), np.asarray(out.obs[0]))
    assert not np.allclose(np.asarray(final_obs[1]), np.asarray(out.obs[1]))
    # Controlled agent alive flag (index 8) is 0 in final_obs and 1 after reset for lane 0.
    assert float(final_obs[0, 8]) == 0.0
    assert float(out.obs[0, 8]) == 1.0
    # Remaining round clock (trailing macro block offset 5, index -5) ticked down in final_obs and restored after reset.
    assert float(final_obs[1, -5]) < float(out.obs[1, -5])


@pytest.mark.parametrize(
    ("tier", "num_agents", "rays", "stride", "max_ticks"),
    [
        ("level0", 2, 16, 1, 5),
        ("level1", 4, 0, 6, 12),
        ("level2", 4, 0, 10, 20),
    ],
)
def test_rl_trainer_core_e2e_all_tiers(
    tier: str,
    num_agents: int,
    rays: int,
    stride: int,
    max_ticks: int,
) -> None:
    batch_size = 4
    caps = BucketCaps(agents=num_agents, rays=rays)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=(rays > 0))
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)
    tables = _make_tables(caps)

    if tier == "level0":
        spec, reset_fn, step_fn = make_level0_env(
            tables, config, batch_size=batch_size, rules=rules, max_ticks=max_ticks, auto_reset=True
        )
    elif tier == "level1":
        spec, reset_fn, step_fn = make_level1_env(
            tables,
            config,
            decision_stride=stride,
            batch_size=batch_size,
            rules=rules,
            max_ticks=max_ticks,
            auto_reset=True,
        )
    else:
        spec, reset_fn, step_fn = make_level2_env(
            tables,
            config,
            decision_stride=stride,
            batch_size=batch_size,
            rules=rules,
            max_ticks=max_ticks,
            auto_reset=True,
        )

    assert isinstance(spec, EnvSpec)
    assert isinstance(reset_fn, ResetFn)
    assert isinstance(step_fn, StepFn)
    assert spec.action_spec.shape == (FLAT_ACTION_DIM,)
    expected_obs_dim = l0_obs_dim(caps) if tier == "level0" else obs_dim(caps)
    assert spec.obs_spec.shape == (expected_obs_dim,)

    trainer_cfg = TrainerConfig(
        horizon=4,
        hidden_dim=16,
        value_mode="popart",
        action_dist="tanh_gaussian",
        use_bf16=True,
        num_minibatches=2,
        num_epochs=2,
        target_kl=0.05,
        learning_rate=3e-4,
    )

    state0 = init_train_state(jax.random.key(0), spec, reset_fn, tables, trainer_cfg)
    assert isinstance(state0, TrainState)
    _assert_no_64bit_leaves(state0.carry.env_state)

    # Check env step_fn jaxpr contains zero while_loop, lax.cond, or host callbacks.
    sample_act = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    env_jaxpr = jax.make_jaxpr(step_fn)(jax.random.key(1), state0.carry.env_state, sample_act, tables)
    env_bad = _collect_primitive_names(env_jaxpr) & FORBIDDEN_ENV_PRIMITIVES
    assert not env_bad, f"forbidden primitives in {tier} step_fn jaxpr: {sorted(env_bad)}"

    # Check rollout_scan jaxpr has zero while_loop, lax.cond, or host callbacks.
    def _dummy_policy(
        key: PRNGKey,
        policy_params: jax.Array,
        policy_state: jax.Array,
        obs: jax.Array,
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        return sample_act, policy_state, {}

    rollout_jaxpr = jax.make_jaxpr(
        lambda k, c: rollout_scan(
            k, c, jnp.zeros((1,), jnp.float32), tables, step_fn=step_fn, policy_fn=_dummy_policy, horizon=2
        )
    )(jax.random.key(2), state0.carry._replace(policy_state=jnp.zeros((batch_size,), jnp.int32)))
    rollout_bad = _collect_primitive_names(rollout_jaxpr) & FORBIDDEN_ENV_PRIMITIVES
    assert not rollout_bad, f"forbidden primitives in {tier} rollout jaxpr: {sorted(rollout_bad)}"

    train_step = make_train_step(spec, step_fn, reset_fn, tables, trainer_cfg, auto_reset=False)

    # Check train_step jaxpr contains zero while_loop or host callback primitives.
    # Note: rl_trainer_core._run_ppo_epochs uses jax.lax.cond solely for epoch-level KL early stopping.
    train_jaxpr = jax.make_jaxpr(train_step)(jax.random.key(3), state0)
    train_bad = _collect_primitive_names(train_jaxpr) & FORBIDDEN_HOST_AND_WHILE
    assert not train_bad, f"forbidden primitives in {tier} train_step jaxpr: {sorted(train_bad)}"

    state = state0
    for step_idx in range(3):
        state, metrics = train_step(jax.random.key(10 + step_idx), state)
        assert int(state.step) == step_idx + 1
        _assert_all_finite(metrics)
        _assert_all_finite(state.params)
        _assert_all_finite(state.obs_stats)
        _assert_all_finite(state.popart_state)
        _assert_all_finite(state.carry.obs)
        _assert_no_64bit_leaves(state.carry.env_state)
