"""Tests for partial-control team masking and L0 throw policy hooks in core adapters."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core as core_pkg
from mapgen.sim.core import (
    FLAT_ACTION_DIM,
    TEAMMATE_OBS_STRIDE,
    BucketCaps,
    ObjectiveRules,
    OrdnanceAction,
    SimAction,
    SimConfig,
    SimState,
    SimStaticTables,
    decode_flat_action,
    default_training_map_spec,
    idle_sim_action,
    make_level1_env,
    make_level1_env_from_map_spec,
    make_level2_env,
    make_level2_env_from_map_spec,
    obs_dim,
    partial_control_obs_dim,
)
from mapgen.sim.core.adapters import FLAT_DEPLOY_UTILITY_IDX, FLAT_FIRE_IDX
from mapgen.sim.core.explosives import ORD_FLASH, ORD_FRAG, ORD_NONE
from mapgen.sim.core.state import TEAM_SECURITY
from mapgen.sim.env_contract import PRNGKey

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_ENV_PRIMITIVES = {
    "while",
    "while_loop",
    "pure_callback",
    "io_callback",
    "debug_callback",
    "host_callback",
    "outside_call",
}


def _make_tables(caps: BucketCaps) -> SimStaticTables:
    """Build minimal read-only static tables for ``caps``."""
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


def _spaced_six_agent_positions(batch_size: int) -> jax.Array:
    """Return six well-separated agent positions so spawn overlap separation does not trigger."""
    rows = jnp.asarray(
        [
            [-200.0, 0.0, 0.0],
            [-200.0, 200.0, 0.0],
            [-200.0, -200.0, 0.0],
            [200.0, 0.0, 0.0],
            [200.0, 200.0, 0.0],
            [200.0, -200.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    return jnp.broadcast_to(rows[None, :, :], (batch_size, 6, 3))


def _make_fixed_npc_policy(move_y: float) -> Any:
    """Return an NPC policy that pushes every non-controlled agent along +Y/-Y."""

    def _npc(
        key: PRNGKey,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
        *,
        rules: ObjectiveRules | None = None,
    ) -> SimAction:
        del key, tables, config, rules
        batch_size, num_agents = state.agents.alive.shape
        base = idle_sim_action(batch_size, num_agents)
        xy = jnp.broadcast_to(
            jnp.asarray([0.0, move_y], dtype=jnp.float32)[None, None, :],
            (batch_size, num_agents, 2),
        )
        return base._replace(move=base.move._replace(move_xy=xy))

    return _npc


@pytest.fixture(scope="module")
def tables_4() -> SimStaticTables:
    return _make_tables(BucketCaps(agents=4, rays=0))


@pytest.fixture(scope="module")
def tables_6() -> SimStaticTables:
    return _make_tables(BucketCaps(agents=6, rays=0))


@pytest.fixture(scope="module")
def default_map_4() -> Any:
    return default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)


def test_partial_control_and_throw_exports() -> None:
    for symbol in (
        "TEAMMATE_OBS_STRIDE",
        "ControlledMaskFn",
        "ThrowPolicyFn",
        "partial_control_obs_dim",
    ):
        assert hasattr(core_pkg, symbol), f"missing export {symbol}"
    caps = BucketCaps(agents=6, rays=8)
    assert partial_control_obs_dim(caps) == obs_dim(caps) + caps.agents * TEAMMATE_OBS_STRIDE


def test_default_level2_preserves_obs_shape_and_info_keys(tables_4: SimStaticTables) -> None:
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    tables = tables_4
    spec, reset_fn, step_fn = make_level2_env(tables, config, decision_stride=2, batch_size=2)
    assert spec.obs_spec.shape == (obs_dim(caps),)
    state, obs = jax.jit(reset_fn)(jax.random.key(0), tables)
    assert obs.shape == (2, obs_dim(caps))
    assert state.controlled_mask is None
    action = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32)
    next_state, out = jax.jit(step_fn)(jax.random.key(1), state, action, tables)
    assert next_state.controlled_mask is None
    assert "controlled_mask" not in out.info
    assert out.obs.shape == (2, obs_dim(caps))


def test_partial_control_validation_errors(tables_4: SimStaticTables) -> None:
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    tables = tables_4

    def _dummy_mask_fn(
        key: PRNGKey,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
    ) -> jax.Array:
        del key, tables, config
        return jnp.ones_like(state.agents.alive)

    with pytest.raises(ValueError, match="at most one"):
        make_level2_env(
            tables,
            config,
            batch_size=2,
            controlled_mask=jnp.ones((4,), dtype=jnp.bool_),
            controlled_mask_fn=_dummy_mask_fn,
        )

    with pytest.raises(ValueError, match="1D controlled_mask"):
        make_level2_env(
            tables,
            config,
            batch_size=2,
            controlled_mask=jnp.ones((3,), dtype=jnp.bool_),
        )

    with pytest.raises(ValueError, match="2D controlled_mask"):
        make_level2_env(
            tables,
            config,
            batch_size=2,
            controlled_mask=jnp.ones((5, 4), dtype=jnp.bool_),
        )

    with pytest.raises(ValueError, match="1D \\(A,\\) or 2D \\(B, A\\)"):
        decode_flat_action(
            jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32),
            2,
            4,
            controlled_mask=jnp.ones((1, 2, 4), dtype=jnp.bool_),
        )


def test_decode_flat_action_with_controlled_mask_1d_and_2d() -> None:
    batch_size, num_agents = 2, 4
    act = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    act = act.at[:, 0].set(1.0)
    act = act.at[:, FLAT_FIRE_IDX].set(1.0)

    mask_1d = jnp.asarray([True, True, False, False], dtype=jnp.bool_)
    decoded_1d = decode_flat_action(act, batch_size, num_agents, controlled_mask=mask_1d)
    _assert_no_64bit_leaves(decoded_1d)
    np.testing.assert_allclose(np.asarray(decoded_1d.move.move_xy[:, :2, 0]), 1.0)
    np.testing.assert_allclose(np.asarray(decoded_1d.move.move_xy[:, 2:, 0]), 0.0)
    assert bool(jnp.all(decoded_1d.combat.fire[:, :2]))
    assert not bool(jnp.any(decoded_1d.combat.fire[:, 2:]))

    mask_2d = jnp.asarray(
        [
            [True, False, False, False],
            [False, True, False, False],
        ],
        dtype=jnp.bool_,
    )
    decoded_2d = decode_flat_action(act, batch_size, num_agents, controlled_mask=mask_2d)
    np.testing.assert_array_equal(np.asarray(decoded_2d.combat.fire), np.asarray(mask_2d))


def test_partial_control_level2_masks_uncontrolled_teammates_and_exposes_obs_and_reward(
    tables_6: SimStaticTables,
) -> None:
    batch_size = 2
    num_agents = 6
    caps = BucketCaps(agents=num_agents, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)
    tables = tables_6

    # Slots 0, 1, 2 are attackers (commander's team). Slots 0, 1 controlled; slot 2 uncontrolled teammate.
    ctrl_mask = jnp.asarray([True, True, False, False, False, False], dtype=jnp.bool_)
    npc_policy = _make_fixed_npc_policy(move_y=-1.0)

    spec, reset_fn, step_fn = make_level2_env(
        tables,
        config,
        decision_stride=2,
        batch_size=batch_size,
        rules=rules,
        max_ticks=40,
        controlled_agent=0,
        auto_reset=False,
        npc_policy=npc_policy,
        controlled_mask=ctrl_mask,
    )
    expected_obs_dim = partial_control_obs_dim(caps)
    assert spec.obs_spec.shape == (expected_obs_dim,)

    # Commander commands +X movement; NPC commands -Y movement.
    cmd_action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, 0].set(1.0)

    def _run_once() -> tuple[SimState, SimState, Any]:
        state0, _ = reset_fn(jax.random.key(5), tables)
        # Space agents apart and align yaw along +X so motion isolates action masking from spawn separation.
        state0 = state0._replace(
            agents=state0.agents._replace(
                pos=_spaced_six_agent_positions(batch_size),
                yaw=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            )
        )
        next_state, out = step_fn(jax.random.key(6), state0, cmd_action, tables)
        return state0, next_state, out

    with jax.disable_jit():
        state0_eager, next_eager, out_eager = _run_once()
    state0_jit, next_jit, out_jit = jax.jit(_run_once)()

    np.testing.assert_allclose(np.asarray(out_eager.obs), np.asarray(out_jit.obs), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(next_eager.agents.pos), np.asarray(next_jit.agents.pos), rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(
        np.asarray(out_eager.info["controlled_mask"]),
        np.asarray(out_jit.info["controlled_mask"]),
    )

    # Zero forbidden primitives and zero 64-bit leaves in step jaxpr.
    step_jaxpr = jax.make_jaxpr(step_fn)(jax.random.key(6), state0_eager, cmd_action, tables)
    assert not (_collect_primitive_names(step_jaxpr) & FORBIDDEN_ENV_PRIMITIVES)
    _assert_no_64bit_leaves(next_jit)
    _assert_no_64bit_leaves(out_jit.info["controlled_mask"])

    # Controlled slots moved +X (not -Y); uncontrolled teammate slot 2 moved -Y (ignoring commander +X).
    delta = np.asarray(next_jit.agents.pos - state0_jit.agents.pos, dtype=np.float32)
    assert np.all(delta[:, 0, 0] > 1.0)
    assert np.all(delta[:, 1, 0] > 1.0)
    assert np.all(np.abs(delta[:, 0, 1]) < 1e-3)
    assert np.all(np.abs(delta[:, 1, 1]) < 1e-3)
    assert np.all(delta[:, 2, 1] < -1.0)
    assert np.all(np.abs(delta[:, 2, 0]) < 1e-3)

    # info["controlled_mask"] matches static mask broadcast to (B, A).
    expected_mask = np.broadcast_to(np.asarray(ctrl_mask)[None, :], (batch_size, num_agents))
    np.testing.assert_array_equal(np.asarray(out_jit.info["controlled_mask"]), expected_mask)

    # Verify teammate observation blocks: [pos_x, pos_y, pos_z, alive, is_controlled].
    base_w = obs_dim(caps)
    tm_obs = np.asarray(out_jit.obs[:, base_w:], dtype=np.float32).reshape(batch_size, num_agents, TEAMMATE_OBS_STRIDE)
    pos_np = np.asarray(next_jit.agents.pos, dtype=np.float32)
    alive_np = np.asarray(next_jit.agents.alive, dtype=np.float32)
    for slot in (0, 1, 2):
        np.testing.assert_allclose(tm_obs[:, slot, :3], pos_np[:, slot, :], atol=1e-5)
        np.testing.assert_allclose(tm_obs[:, slot, 3], alive_np[:, slot], atol=1e-6)
        expected_ctrl = 1.0 if slot in (0, 1) else 0.0
        np.testing.assert_allclose(tm_obs[:, slot, 4], expected_ctrl, atol=1e-6)
    # Enemy slots (3, 4, 5) are completely zeroed out.
    np.testing.assert_array_equal(tm_obs[:, 3:, :], np.zeros((batch_size, 3, TEAMMATE_OBS_STRIDE), dtype=np.float32))

    # Team outcome reward is shared across the whole attacking team (attackers eliminated -> -1.0).
    is_att = next_jit.agents.team == TEAM_SECURITY
    att_dead_state = next_jit._replace(
        agents=next_jit.agents._replace(
            alive=~is_att,
            health=jnp.where(~is_att, next_jit.agents.health, jnp.float32(0.0)),
        )
    )
    _, lose_out = jax.jit(step_fn)(jax.random.key(9), att_dead_state, jnp.zeros_like(cmd_action), tables)
    assert bool(jnp.all(lose_out.terminated))
    np.testing.assert_allclose(np.asarray(lose_out.reward), [-1.0, -1.0], atol=1e-6)


def test_partial_control_without_npc_policy_keeps_uncontrolled_teammate_idle(tables_6: SimStaticTables) -> None:
    batch_size = 2
    num_agents = 6
    caps = BucketCaps(agents=num_agents, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)
    tables = tables_6
    ctrl_mask = jnp.asarray([True, True, False, False, False, False], dtype=jnp.bool_)
    cmd_action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, 0].set(1.0)

    _, reset_idle, step_idle = make_level2_env(
        tables,
        config,
        decision_stride=2,
        batch_size=batch_size,
        rules=rules,
        max_ticks=40,
        controlled_agent=0,
        auto_reset=False,
        npc_policy=None,
        controlled_mask=ctrl_mask,
    )
    s0_idle, _ = jax.jit(reset_idle)(jax.random.key(5), tables)
    s0_idle = s0_idle._replace(agents=s0_idle.agents._replace(pos=_spaced_six_agent_positions(batch_size)))
    s1_idle, _ = jax.jit(step_idle)(jax.random.key(6), s0_idle, cmd_action, tables)
    idle_delta = np.asarray(s1_idle.agents.pos - s0_idle.agents.pos, dtype=np.float32)
    assert np.all(idle_delta[:, 0, 0] > 1.0)
    assert np.all(idle_delta[:, 1, 0] > 1.0)
    np.testing.assert_allclose(idle_delta[:, 2, :2], 0.0, atol=1e-5)


def test_partial_control_dynamic_mask_fn_persists_and_resamples_on_reset(tables_4: SimStaticTables) -> None:
    batch_size, num_agents = 2, 4
    caps = BucketCaps(agents=num_agents, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)
    tables = tables_4

    def _sample_mask(
        key: PRNGKey,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
    ) -> jax.Array:
        del tables, config
        is_att = state.agents.team == TEAM_SECURITY
        # Flip a coin per lane to decide whether teammate slot 1 is controlled or uncontrolled.
        ctrl_slot1 = jax.random.bernoulli(key, p=0.5, shape=(batch_size,))
        slot_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
        mask = (slot_idx == 0) | ((slot_idx == 1) & ctrl_slot1[:, None])
        return mask & is_att

    _, reset_fn, step_fn = make_level2_env(
        tables,
        config,
        decision_stride=2,
        batch_size=batch_size,
        rules=rules,
        max_ticks=4,
        controlled_agent=0,
        auto_reset=True,
        controlled_mask_fn=_sample_mask,
    )

    state0, obs0 = jax.jit(reset_fn)(jax.random.key(101), tables)
    assert state0.controlled_mask is not None
    step_jaxpr = jax.make_jaxpr(step_fn)(
        jax.random.key(102),
        state0,
        jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32),
        tables,
    )
    assert not (_collect_primitive_names(step_jaxpr) & FORBIDDEN_ENV_PRIMITIVES)

    # First decision step (ticks 0 -> 2): ongoing, mask stays identical to reset mask.
    zero_act = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    with jax.disable_jit():
        state1_e, out1_e = step_fn(jax.random.key(103), state0, zero_act, tables)
    state1_j, out1_j = jax.jit(step_fn)(jax.random.key(103), state0, zero_act, tables)
    np.testing.assert_array_equal(
        np.asarray(state1_e.controlled_mask),
        np.asarray(state0.controlled_mask),
    )
    np.testing.assert_array_equal(
        np.asarray(state1_j.controlled_mask),
        np.asarray(state0.controlled_mask),
    )
    np.testing.assert_array_equal(
        np.asarray(out1_j.info["controlled_mask"]),
        np.asarray(state0.controlled_mask),
    )
    np.testing.assert_allclose(np.asarray(out1_e.obs), np.asarray(out1_j.obs), atol=1e-5)

    # Verify reset_fn rejects stepping an unmasked state when controlled_mask_fn is active.
    with pytest.raises(ValueError, match=r"state\.controlled_mask is None"):
        step_fn(jax.random.key(104), state0._replace(controlled_mask=None), zero_act, tables)

    # Trigger auto-reset via truncation (ticks 2 -> 4): info retains episode mask while state gets fresh sample.
    _, out2 = jax.jit(step_fn)(jax.random.key(105), state1_j, zero_act, tables)
    assert bool(jnp.all(out2.truncated))
    np.testing.assert_array_equal(
        np.asarray(out2.info["controlled_mask"]),
        np.asarray(state0.controlled_mask),
    )
    # Check that obs0's slot-1 control flag matches state0.controlled_mask[:, 1].
    base_w = obs_dim(caps)
    np.testing.assert_allclose(
        np.asarray(obs0[:, base_w + 1 * TEAMMATE_OBS_STRIDE + 4]),
        np.asarray(state0.controlled_mask[:, 1], dtype=np.float32),
        atol=1e-6,
    )


@pytest.mark.parametrize("tier", ["level1", "level2"])
@pytest.mark.parametrize("use_jit", [False, True])
def test_throw_policy_overrides_ordnance_kind_velocity_and_cook_delay(
    tier: str,
    use_jit: bool,
    tables_4: SimStaticTables,
) -> None:
    batch_size, num_agents = 2, 4
    caps = BucketCaps(agents=num_agents, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False, enable_explosives=True)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)
    tables = tables_4
    stride = 2

    custom_vel = jnp.asarray([125.0, -250.0, 310.0], dtype=jnp.float32)

    # Hold back (cook/delay) on tick 0, release custom ORD_FLASH with custom velocity on tick 1.
    def _custom_throw_policy(
        state: SimState,
        key: PRNGKey,
        agent_indices: jax.Array,
        target_xy: jax.Array,
    ) -> OrdnanceAction:
        del key
        assert agent_indices.shape == (num_agents,)
        assert target_xy.shape == (batch_size, num_agents, 2)
        release = state.tick == jnp.int32(1)
        kind = jnp.where(
            release[:, None],
            jnp.full((batch_size, num_agents), ORD_FLASH, dtype=jnp.int8),
            jnp.full((batch_size, num_agents), ORD_NONE, dtype=jnp.int8),
        )
        vel = jnp.broadcast_to(custom_vel[None, None, :], (batch_size, num_agents, 3))
        detonate = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
        return OrdnanceAction(throw_kind=kind, throw_vel=vel, detonate_c4=detonate)

    def _build(throw_policy: Any) -> tuple[Any, Any, Any]:
        if tier == "level1":
            return make_level1_env(
                tables,
                config,
                decision_stride=stride,
                batch_size=batch_size,
                rules=rules,
                max_ticks=40,
                controlled_agent=0,
                auto_reset=False,
                throw_policy=throw_policy,
            )
        return make_level2_env(
            tables,
            config,
            decision_stride=stride,
            batch_size=batch_size,
            rules=rules,
            max_ticks=40,
            controlled_agent=0,
            auto_reset=False,
            throw_policy=throw_policy,
        )

    _, reset_def, step_def = _build(None)
    _, reset_hook, step_hook = _build(_custom_throw_policy)

    # Action asks agent 0 to throw; default emits a single ORD_FRAG along agent 0's view direction.
    throw_action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    throw_action = throw_action.at[:, 0].set(1.0)
    throw_action = throw_action.at[:, FLAT_DEPLOY_UTILITY_IDX].set(1.0)

    def _run(reset_fn: Any, step_fn: Any) -> tuple[SimState, SimState]:
        s0, _ = reset_fn(jax.random.key(21), tables)
        s0 = s0._replace(agents=s0.agents._replace(frag_stock=jnp.ones_like(s0.agents.frag_stock)))
        s1, _ = step_fn(jax.random.key(22), s0, throw_action, tables)
        return s0, s1

    if use_jit:
        s0_def, s1_def = jax.jit(lambda: _run(reset_def, step_def))()
        s0_hook, s1_hook = jax.jit(lambda: _run(reset_hook, step_hook))()
    else:
        with jax.disable_jit():
            s0_def, s1_def = _run(reset_def, step_def)
            s0_hook, s1_hook = _run(reset_hook, step_hook)

    # Verify step jaxpr has no forbidden primitives and no 64-bit leaves.
    step_jaxpr = jax.make_jaxpr(step_hook)(jax.random.key(22), s0_hook, throw_action, tables)
    assert not (_collect_primitive_names(step_jaxpr) & FORBIDDEN_ENV_PRIMITIVES)
    _assert_no_64bit_leaves(s1_hook)

    # Default spawns exactly one ORD_FRAG across the stride (finite stock + throw cooldown) along view yaw.
    assert int(jnp.sum(s1_def.world.ordnance_active[0])) == 1
    assert int(s1_def.world.ordnance_kind[0, 0]) == ORD_FRAG
    yaw0_rad = float(jnp.deg2rad(s0_def.agents.yaw[0, 0]))
    vel_xy = np.asarray(s1_def.world.ordnance_vel[0, 0, :2], dtype=np.float32)
    vel_xy_unit = vel_xy / np.linalg.norm(vel_xy)
    np.testing.assert_allclose(vel_xy_unit, np.array([np.cos(yaw0_rad), np.sin(yaw0_rad)]), atol=1e-2)

    # Hooked run spawned exactly one ORD_FLASH per lane (non-throwing slots unaffected).
    for lane in range(batch_size):
        assert int(jnp.sum(s1_hook.world.ordnance_active[lane])) == 1
        assert int(s1_hook.world.ordnance_kind[lane, 0]) == ORD_FLASH
        assert int(s1_hook.world.ordnance_owner[lane, 0]) == 0
        # Horizontal velocity matches custom throw_policy exactly (no floor bounce in 2 ticks).
        np.testing.assert_allclose(
            np.asarray(s1_hook.world.ordnance_vel[lane, 0, :2]),
            np.asarray(custom_vel[:2]),
            atol=1e-4,
        )
    # Initial state matches default run identically.
    np.testing.assert_allclose(np.asarray(s0_def.agents.pos), np.asarray(s0_hook.agents.pos), atol=1e-5)

    # Non-throwing action must NOT spawn any ordnance even with throw_policy attached.
    no_throw = throw_action.at[:, FLAT_DEPLOY_UTILITY_IDX].set(0.0)
    s_none, _ = jax.jit(step_hook)(jax.random.key(22), s0_hook, no_throw, tables)
    assert int(jnp.sum(s_none.world.ordnance_active)) == 0


def test_map_spec_wrappers_forward_partial_control_and_throw_policy(default_map_4: Any) -> None:
    map_spec = default_map_4
    ctrl_mask = jnp.asarray([True, False, False, False], dtype=jnp.bool_)

    def _custom_throw(
        state: SimState,
        key: PRNGKey,
        agent_indices: jax.Array,
        target_xy: jax.Array,
    ) -> OrdnanceAction:
        del key, agent_indices, target_xy
        shape = state.agents.alive.shape
        return OrdnanceAction(
            throw_kind=jnp.full(shape, ORD_FLASH, dtype=jnp.int8),
            throw_vel=jnp.broadcast_to(
                jnp.asarray([90.0, 110.0, 180.0], dtype=jnp.float32)[None, None, :],
                (*shape, 3),
            ),
            detonate_c4=jnp.zeros(shape, dtype=jnp.bool_),
        )

    spec1, reset1, step1 = make_level1_env_from_map_spec(
        map_spec, decision_stride=2, batch_size=2, throw_policy=_custom_throw
    )
    assert spec1.obs_spec.shape == (obs_dim(map_spec.config.caps),)
    s1, _ = jax.jit(reset1)(jax.random.key(31), map_spec.tables)
    throw_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_DEPLOY_UTILITY_IDX].set(1.0)
    s1_next, _ = jax.jit(step1)(jax.random.key(32), s1, throw_act, map_spec.tables)
    assert int(s1_next.world.ordnance_kind[0, 0]) == ORD_FLASH

    spec2, reset2, step2 = make_level2_env_from_map_spec(
        map_spec,
        decision_stride=2,
        batch_size=2,
        controlled_mask=ctrl_mask,
        throw_policy=_custom_throw,
    )
    assert spec2.obs_spec.shape == (partial_control_obs_dim(map_spec.config.caps),)
    s2, obs2 = jax.jit(reset2)(jax.random.key(33), map_spec.tables)
    assert obs2.shape == (2, partial_control_obs_dim(map_spec.config.caps))
    s2_next, out2 = jax.jit(step2)(jax.random.key(34), s2, throw_act, map_spec.tables)
    assert "controlled_mask" in out2.info
    np.testing.assert_array_equal(
        np.asarray(out2.info["controlled_mask"]),
        np.broadcast_to(np.asarray(ctrl_mask)[None, :], (2, 4)),
    )
    assert int(s2_next.world.ordnance_kind[0, 0]) == ORD_FLASH
