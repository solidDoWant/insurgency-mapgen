"""Tests for ground-item pickups, L0 pickup orders, and completion-rate logging in core."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core as core_pkg
from mapgen.sim.core import (
    DEFAULT_GRENADE_CARRY_LIMITS,
    FLAT_ACTION_DIM,
    PICKUP_ACTION_DIM,
    PICKUP_FIREARM,
    PICKUP_GRENADE,
    PICKUP_NONE,
    PICKUP_ORDER_OBS_DIM,
    PICKUP_RANGE,
    BucketCaps,
    CoreTrainConfig,
    ObjectiveRules,
    PickupState,
    SimConfig,
    SimState,
    SimStaticTables,
    default_training_map_spec,
    idle_sim_action,
    init_empty_state,
    init_pickup_state,
    l0_obs_dim,
    make_level0_env,
    make_level0_env_from_map_spec,
    pickup_order_obs_dim,
    scripted_sim_action,
    sim_reset,
    sim_step,
    step_pickups,
    train_level0_core,
)
from mapgen.sim.core.explosives import NUM_ORD_KINDS, ORD_C4, ORD_FLASH, ORD_FRAG, ORD_INCENDIARY, ORD_SMOKE
from mapgen.sim.core.state import NO_INDEX, TEAM_INSURGENT, TEAM_SECURITY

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


def _make_active_state(batch_size: int, caps: BucketCaps) -> SimState:
    """Create a live state with two teams separated well beyond pickup range."""
    state = init_empty_state(jax.random.key(0), batch_size, caps)
    positions = jnp.zeros((batch_size, caps.agents, 3), dtype=jnp.float32)
    for slot in range(caps.agents):
        positions = positions.at[:, slot, :].set(jnp.asarray([float(slot) * 300.0, 0.0, 0.0], dtype=jnp.float32))
    teams = jnp.full((batch_size, caps.agents), TEAM_SECURITY, dtype=jnp.int8)
    if caps.agents >= 2:
        teams = teams.at[:, caps.agents // 2 :].set(TEAM_INSURGENT)
    agents = state.agents._replace(
        pos=positions,
        alive=jnp.ones((batch_size, caps.agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, caps.agents), dtype=jnp.bool_),
        team=teams,
    )
    return state._replace(agents=agents)


def _with_single_grenade_item(
    pickups: PickupState,
    *,
    item_pos: jax.Array,
    ord_kind: int = ORD_FRAG,
    ordered: bool = True,
) -> PickupState:
    """Populate slot 0 with a single active grenade pickup item across all lanes."""
    batch_size = int(pickups.item_active.shape[0])
    return pickups._replace(
        item_pos=pickups.item_pos.at[:, 0, :].set(item_pos),
        item_kind=pickups.item_kind.at[:, 0].set(jnp.int8(PICKUP_GRENADE)),
        item_ordnance_kind=pickups.item_ordnance_kind.at[:, 0].set(jnp.int8(ord_kind)),
        item_active=pickups.item_active.at[:, 0].set(jnp.bool_(True)),
        order_active=jnp.full((batch_size,), ordered, dtype=jnp.bool_),
        order_item_idx=jnp.full((batch_size,), 0 if ordered else NO_INDEX, dtype=jnp.int32),
        order_pos=item_pos if ordered else jnp.zeros((batch_size, 3), dtype=jnp.float32),
        order_item_kind=jnp.full((batch_size,), PICKUP_GRENADE if ordered else PICKUP_NONE, dtype=jnp.int8),
        order_ordnance_kind=jnp.full((batch_size,), ord_kind if ordered else 0, dtype=jnp.int8),
    )


def test_pickup_exports_and_default_caps() -> None:
    for symbol in (
        "PICKUP_ACTION_DIM",
        "PICKUP_ORDER_OBS_DIM",
        "PICKUP_FIREARM",
        "PICKUP_GRENADE",
        "PICKUP_NONE",
        "PICKUP_RANGE",
        "PickupState",
        "PickupStepOut",
        "init_pickup_state",
        "pickup_order_obs_dim",
        "step_pickups",
    ):
        assert hasattr(core_pkg, symbol), f"missing export {symbol}"
    caps = BucketCaps()
    assert caps.pickups >= 1
    assert PICKUP_ACTION_DIM == FLAT_ACTION_DIM + 1
    assert pickup_order_obs_dim(caps) == l0_obs_dim(caps) + PICKUP_ORDER_OBS_DIM


def test_step_pickups_in_range_out_of_range_and_no_double_pick() -> None:
    caps = BucketCaps(agents=4, rays=8, pickups=4)
    state = _make_active_state(batch_size=3, caps=caps)
    pickups = init_pickup_state(3, caps, num_ord_kinds=NUM_ORD_KINDS)
    item_pos = jnp.asarray(
        [
            [20.0, 0.0, 0.0],  # lane 0: within range of agent 0
            [PICKUP_RANGE + 5.0, 0.0, 0.0],  # lane 1: outside range of agent 0
            [10.0, 0.0, 0.0],  # lane 2: within range of agent 0 (smoke grenade)
        ],
        dtype=jnp.float32,
    )
    pickups = _with_single_grenade_item(pickups, item_pos=item_pos, ord_kind=ORD_FRAG, ordered=True)
    pickups = pickups._replace(
        item_ordnance_kind=pickups.item_ordnance_kind.at[2, 0].set(jnp.int8(ORD_SMOKE)),
        order_ordnance_kind=pickups.order_ordnance_kind.at[2].set(jnp.int8(ORD_SMOKE)),
    )
    want_pickup = jnp.zeros((3, 4), dtype=jnp.bool_).at[:, 0].set(True)

    out1 = step_pickups(state.agents, pickups, want_pickup)
    _assert_no_64bit_leaves(out1)

    # First tick announces all three orders once.
    np.testing.assert_array_equal(np.asarray(out1.pickup_ordered), np.array([True, True, True]))
    # Lanes 0 and 2 succeed; lane 1 is out of range.
    np.testing.assert_array_equal(np.asarray(out1.pickup_completed), np.array([True, False, True]))
    np.testing.assert_array_equal(np.asarray(out1.picked_up[:, 0]), np.array([True, False, True]))
    np.testing.assert_array_equal(np.asarray(out1.pickups.item_active[:, 0]), np.array([False, True, False]))
    assert int(out1.pickups.grenade_stock[0, 0, ORD_FRAG]) == 1
    assert int(out1.pickups.grenade_stock[1, 0, ORD_FRAG]) == 0
    assert int(out1.pickups.grenade_stock[2, 0, ORD_SMOKE]) == 1

    # Second tick: already-picked items cannot be double-picked and orders are not re-announced.
    out2 = step_pickups(state.agents, out1.pickups, want_pickup)
    np.testing.assert_array_equal(np.asarray(out2.pickup_ordered), np.array([False, False, False]))
    np.testing.assert_array_equal(np.asarray(out2.pickup_completed), np.array([False, False, False]))
    np.testing.assert_array_equal(np.asarray(out2.picked_up[:, 0]), np.array([False, False, False]))
    assert int(out2.pickups.grenade_stock[0, 0, ORD_FRAG]) == 1
    assert int(out2.pickups.grenade_stock[2, 0, ORD_SMOKE]) == 1


def test_step_pickups_contested_item_dead_agent_and_carry_limit() -> None:
    caps = BucketCaps(agents=4, rays=8, pickups=4)
    state = _make_active_state(batch_size=3, caps=caps)
    # Place agent 1 on top of agent 0 in lane 0 so both contend for item 0.
    pos = state.agents.pos.at[0, 1, :].set(state.agents.pos[0, 0, :])
    # Kill agent 0 in lane 1.
    alive = state.agents.alive.at[1, 0].set(False)
    agents = state.agents._replace(pos=pos, alive=alive)

    item_pos = jnp.zeros((3, 3), dtype=jnp.float32)
    pickups = _with_single_grenade_item(
        init_pickup_state(3, caps, num_ord_kinds=NUM_ORD_KINDS),
        item_pos=item_pos,
        ord_kind=ORD_FRAG,
        ordered=True,
    )
    # Lane 2: agent 0 already carries the max number of frags.
    pickups = pickups._replace(
        grenade_stock=pickups.grenade_stock.at[2, 0, ORD_FRAG].set(jnp.int16(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG]))
    )
    want_pickup = jnp.zeros((3, 4), dtype=jnp.bool_).at[:, 0].set(True).at[0, 1].set(True)

    out = step_pickups(agents, pickups, want_pickup)
    # Lane 0: lower agent index (0) wins; agent 1 does not double-pick.
    assert bool(out.picked_up[0, 0])
    assert not bool(out.picked_up[0, 1])
    assert int(out.pickups.grenade_stock[0, 0, ORD_FRAG]) == 1
    assert int(out.pickups.grenade_stock[0, 1, ORD_FRAG]) == 0
    # Lane 1: dead agent cannot pick up.
    assert not bool(out.picked_up[1, 0])
    assert bool(out.pickups.item_active[1, 0])
    # Lane 2: full carry limit prevents pickup and leaves the item active.
    assert not bool(out.picked_up[2, 0])
    assert bool(out.pickups.item_active[2, 0])
    assert int(out.pickups.grenade_stock[2, 0, ORD_FRAG]) == DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG]


def test_step_pickups_non_ordered_item_does_not_complete_order() -> None:
    caps = BucketCaps(agents=2, rays=8, pickups=4)
    state = _make_active_state(batch_size=1, caps=caps)
    pickups = init_pickup_state(1, caps, num_ord_kinds=NUM_ORD_KINDS)
    # Item 0 is ordered far away; item 1 is an unordered frag right at agent 0's feet.
    pickups = pickups._replace(
        item_pos=pickups.item_pos.at[0, 0]
        .set(jnp.asarray([300.0, 0.0, 0.0], dtype=jnp.float32))
        .at[0, 1]
        .set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
        item_kind=pickups.item_kind.at[0, 0].set(jnp.int8(PICKUP_FIREARM)).at[0, 1].set(jnp.int8(PICKUP_GRENADE)),
        item_ordnance_kind=pickups.item_ordnance_kind.at[0, 1].set(jnp.int8(ORD_FRAG)),
        item_active=pickups.item_active.at[0, 0].set(True).at[0, 1].set(True),
        order_active=jnp.asarray([True], dtype=jnp.bool_),
        order_item_idx=jnp.asarray([0], dtype=jnp.int32),
        order_pos=jnp.asarray([[300.0, 0.0, 0.0]], dtype=jnp.float32),
        order_item_kind=jnp.asarray([PICKUP_FIREARM], dtype=jnp.int8),
    )
    want_pickup = jnp.asarray([[True, False]], dtype=jnp.bool_)
    out = step_pickups(state.agents, pickups, want_pickup)
    assert bool(out.picked_up[0, 0])
    assert not bool(out.pickups.item_active[0, 1])
    assert bool(out.pickups.item_active[0, 0])
    assert int(out.pickups.grenade_stock[0, 0, ORD_FRAG]) == 1
    assert bool(out.pickup_ordered[0])
    assert not bool(out.pickup_completed[0])


@pytest.fixture(scope="module")
def default_map_4() -> Any:
    return default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)


@pytest.fixture(scope="module")
def pickup_caps_tables_config() -> tuple[BucketCaps, SimStaticTables, SimConfig]:
    caps = BucketCaps(agents=4, rays=8, pickups=4)
    tables = _make_tables(caps)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=True)
    return caps, tables, config


def test_sim_step_backward_compat_and_pickup_state_x64_safety(
    pickup_caps_tables_config: tuple[BucketCaps, SimStaticTables, SimConfig],
) -> None:
    caps, tables, config = pickup_caps_tables_config
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)
    state, _ = sim_reset(jax.random.key(5), tables, config, batch_size=2, rules=rules)
    assert state.pickups is None

    idle_act = idle_sim_action(2, 4)
    next_state, out = sim_step(jax.random.key(6), state, idle_act, tables, config, rules=rules, max_ticks=100)
    assert next_state.pickups is None
    assert "pickup_ordered" not in out.info
    assert "pickup_completed" not in out.info

    with jax.enable_x64(True):
        pickups = init_pickup_state(2, caps, num_ord_kinds=NUM_ORD_KINDS)
        pickups = _with_single_grenade_item(pickups, item_pos=state.agents.pos[:, 0, :], ord_kind=ORD_FRAG)
        state_with_pickups = state._replace(pickups=pickups)
        trigger = idle_act._replace(
            pickup=jnp.asarray([[True, False, False, False], [True, False, False, False]], dtype=jnp.bool_)
        )
        stepped, p_out = sim_step(
            jax.random.key(7), state_with_pickups, trigger, tables, config, rules=rules, max_ticks=100
        )
    _assert_no_64bit_leaves(stepped)
    assert bool(jnp.all(p_out.info["pickup_ordered"]))
    assert bool(jnp.all(p_out.info["pickup_completed"]))


def test_level0_adapter_defaults_unchanged_and_validates_params() -> None:
    caps = BucketCaps(agents=4, rays=8, pickups=4)
    tables = _make_tables(caps)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=True)

    spec, reset_fn, _ = make_level0_env(tables, config, batch_size=2)
    assert spec.obs_spec.shape == (l0_obs_dim(caps),)
    assert spec.action_spec.shape == (FLAT_ACTION_DIM,)
    state, _ = reset_fn(jax.random.key(0), tables)
    assert state.pickups is None

    with pytest.raises(ValueError, match="pickup_order_prob"):
        make_level0_env(tables, config, pickup_order_prob=1.5)
    with pytest.raises(ValueError, match="pickup_grenade_prob"):
        make_level0_env(tables, config, pickup_order_prob=0.5, pickup_grenade_prob=-0.1)
    with pytest.raises(ValueError, match="pickup_spawn_radius"):
        make_level0_env(tables, config, pickup_order_prob=0.5, pickup_spawn_radius=-1.0)
    no_pick_caps = BucketCaps(agents=4, rays=8, pickups=0)
    no_pick_tables = _make_tables(no_pick_caps)
    no_pick_config = SimConfig(caps=no_pick_caps, enable_rays=True)
    with pytest.raises(ValueError, match=r"caps\.pickups"):
        make_level0_env(no_pick_tables, no_pick_config, pickup_order_prob=0.5)


def test_level0_adapter_pickup_order_sampling_obs_reward_and_metrics() -> None:
    caps = BucketCaps(agents=4, rays=8, pickups=4)
    tables = _make_tables(caps)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=True)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=200)
    batch_size = 16

    spec, reset_fn, step_fn = make_level0_env(
        tables,
        config,
        batch_size=batch_size,
        rules=rules,
        max_ticks=200,
        auto_reset=False,
        pickup_order_prob=1.0,
        pickup_grenade_prob=1.0,
        pickup_spawn_radius=0.0,
        pickup_reward=1.0,
    )
    assert spec.obs_spec.shape == (pickup_order_obs_dim(caps),)
    assert spec.action_spec.shape == (PICKUP_ACTION_DIM,)

    state0, obs0 = reset_fn(jax.random.key(12), tables)
    assert state0.pickups is not None
    # Verify grenade orders include all expected ordnance kinds including frag (64 total samples across 4 keys).
    ord_kinds: set[int] = set(np.asarray(state0.pickups.order_ordnance_kind).tolist())
    for extra_seed in (112, 212, 312):
        st_extra, _ = reset_fn(jax.random.key(extra_seed), tables)
        assert st_extra.pickups is not None
        ord_kinds.update(np.asarray(st_extra.pickups.order_ordnance_kind).tolist())
    assert {ORD_FRAG, ORD_SMOKE, ORD_FLASH, ORD_INCENDIARY, ORD_C4}.issubset(ord_kinds)
    # Order obs channels: has_order=1, rel=0, is_grenade=1, ord_kind_norm>0, in_range=1.
    tail0 = np.asarray(obs0[:, -PICKUP_ORDER_OBS_DIM:])
    assert np.allclose(tail0[:, 0], 1.0)
    assert np.allclose(tail0[:, 1:4], 0.0)
    assert np.allclose(tail0[:, 4], 1.0)
    assert np.all(tail0[:, 5] > 0.0)
    assert np.allclose(tail0[:, 6], 1.0)

    # Tick 1 without pressing pickup: outcome-only reward stays strictly 0.0.
    no_pickup_act = jnp.zeros((batch_size, PICKUP_ACTION_DIM), dtype=jnp.float32)
    state1, out1 = step_fn(jax.random.key(13), state0, no_pickup_act, tables)
    np.testing.assert_allclose(np.asarray(out1.reward), 0.0)
    assert bool(jnp.all(out1.info["pickup_ordered"]))
    assert not bool(jnp.any(out1.info["pickup_completed"]))
    assert bool(jnp.all(out1.info["pickup_grenade_ordered"]))
    assert not bool(jnp.any(out1.info["pickup_grenade_completed"]))
    assert bool(jnp.all(out1.info["pickup_active"]))

    # Tick 2 pressing pickup: every lane completes its ordered grenade pickup and gets +1.0 once.
    do_pickup_act = jnp.zeros((batch_size, PICKUP_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_ACTION_DIM].set(1.0)
    state2, out2 = step_fn(jax.random.key(14), state1, do_pickup_act, tables)
    np.testing.assert_allclose(np.asarray(out2.reward), 1.0)
    assert not bool(jnp.any(out2.info["pickup_ordered"]))
    assert bool(jnp.all(out2.info["pickup_completed"]))
    assert bool(jnp.all(out2.info["pickup_grenade_completed"]))
    assert not bool(jnp.any(out2.info["pickup_active"]))
    # Order obs channels are zeroed once completed.
    np.testing.assert_allclose(np.asarray(out2.obs[:, -PICKUP_ORDER_OBS_DIM:]), 0.0)

    # Tick 3 pressing pickup again: zero extra reward and zero double-completion.
    _, out3 = step_fn(jax.random.key(15), state2, do_pickup_act, tables)
    np.testing.assert_allclose(np.asarray(out3.reward), 0.0)
    assert not bool(jnp.any(out3.info["pickup_completed"]))


@pytest.mark.parametrize("use_jit", [False, True])
def test_level0_pickup_jit_parity_and_npc_policy_compat(use_jit: bool, default_map_4: Any) -> None:
    map_spec = default_map_4
    _, reset_fn, step_fn = make_level0_env_from_map_spec(
        map_spec,
        batch_size=2,
        max_ticks=20,
        auto_reset=True,
        npc_policy=scripted_sim_action,
        pickup_order_prob=1.0,
        pickup_grenade_prob=0.8,
        pickup_spawn_radius=120.0,
    )
    act = jnp.zeros((2, PICKUP_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_ACTION_DIM].set(1.0)

    if use_jit:
        st, _ = jax.jit(reset_fn)(jax.random.key(21), map_spec.tables)
        _, out = jax.jit(step_fn)(jax.random.key(22), st, act, map_spec.tables)
        assert np.all(np.isfinite(np.asarray(out.obs)))
        assert np.all(np.isfinite(np.asarray(out.reward)))
        assert bool(jnp.all(out.info["pickup_ordered"]))
    else:
        with jax.disable_jit():
            st, _ = reset_fn(jax.random.key(21), map_spec.tables)
            _, out = step_fn(jax.random.key(22), st, act, map_spec.tables)
        assert np.all(np.isfinite(np.asarray(out.obs)))
        assert np.all(np.isfinite(np.asarray(out.reward)))
        assert bool(jnp.all(out.info["pickup_ordered"]))


def test_level0_pickup_jit_matches_eager_and_has_no_forbidden_primitives(
    pickup_caps_tables_config: tuple[BucketCaps, SimStaticTables, SimConfig],
) -> None:
    _caps, tables, config = pickup_caps_tables_config
    _, reset_fn, step_fn = make_level0_env(
        tables,
        config,
        batch_size=2,
        max_ticks=20,
        auto_reset=True,
        npc_policy=scripted_sim_action,
        pickup_order_prob=0.75,
        pickup_grenade_prob=0.75,
        pickup_spawn_radius=80.0,
    )
    act = jnp.zeros((2, PICKUP_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_ACTION_DIM].set(1.0)
    k_r, k_s = jax.random.key(31), jax.random.key(32)

    with jax.disable_jit():
        e_st, _ = reset_fn(k_r, tables)
        _, e_out = step_fn(k_s, e_st, act, tables)
        e_obs, e_rew, e_ord, e_comp = (
            e_out.obs,
            e_out.reward,
            e_out.info["pickup_ordered"],
            e_out.info["pickup_completed"],
        )

    j_st, _ = jax.jit(reset_fn)(k_r, tables)
    _, j_out = jax.jit(step_fn)(k_s, j_st, act, tables)
    j_obs, j_rew, j_ord, j_comp = (
        j_out.obs,
        j_out.reward,
        j_out.info["pickup_ordered"],
        j_out.info["pickup_completed"],
    )

    np.testing.assert_allclose(np.asarray(j_obs), np.asarray(e_obs), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(j_rew), np.asarray(e_rew), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(j_ord), np.asarray(e_ord))
    np.testing.assert_array_equal(np.asarray(j_comp), np.asarray(e_comp))

    jaxpr = jax.make_jaxpr(step_fn)(k_s, j_st, act, tables)
    bad = _collect_primitive_names(jaxpr) & FORBIDDEN_ENV_PRIMITIVES
    assert not bad, f"forbidden primitives in pickup step_fn jaxpr: {sorted(bad)}"
    _assert_no_64bit_leaves(j_st)


def test_level0_pickup_auto_reset_counts_every_order_once(
    pickup_caps_tables_config: tuple[BucketCaps, SimStaticTables, SimConfig],
) -> None:
    _caps, tables, config = pickup_caps_tables_config
    _, reset_fn, step_fn = make_level0_env(
        tables,
        config,
        batch_size=2,
        max_ticks=2,
        auto_reset=True,
        pickup_order_prob=1.0,
        pickup_grenade_prob=1.0,
        pickup_spawn_radius=0.0,
    )
    jit_step = jax.jit(step_fn)
    st, _ = jax.jit(reset_fn)(jax.random.key(41), tables)
    act = jnp.zeros((2, PICKUP_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_ACTION_DIM].set(1.0)
    total_ordered = 0
    total_completed = 0
    key = jax.random.key(42)
    for _ in range(4):
        key, sk = jax.random.split(key)
        st, out = jit_step(sk, st, act, tables)
        total_ordered += int(jnp.sum(out.info["pickup_ordered"]))
        total_completed += int(jnp.sum(out.info["pickup_completed"]))
    # Two episodes of length 2 ticks across 2 lanes -> exactly 4 orders and 4 completions.
    assert total_ordered == 4
    assert total_completed == 4


def test_core_train_runner_level0_reports_pickup_completion_rate(tmp_path: Path, default_map_4: Any) -> None:
    run_dir = tmp_path / "l0_pickup"
    cfg = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=1,
        pickup_order_prob=1.0,
        pickup_grenade_prob=0.75,
        pickup_spawn_radius=0.0,
        max_ticks=2,
        seed=17,
    )
    result = train_level0_core(default_map_4, run_dir, cfg)
    run_info = json.loads(result.run_info_path.read_text(encoding="utf-8"))
    assert run_info["pickup_order_prob"] == 1.0

    rows = [json.loads(line) for line in result.metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    for row in rows:
        for field in (
            "pickup_ordered",
            "pickup_completed",
            "pickup_ordered_total",
            "pickup_completed_total",
            "pickup_completion_rate",
        ):
            assert field in row
            assert np.isfinite(row[field])
        assert 0.0 <= row["pickup_completion_rate"] <= 1.0
    # Two full 2-tick episodes per lane across 2 lanes -> 4 ordered pickups total.
    assert rows[-1]["pickup_ordered_total"] == 4.0
    assert rows[-1]["pickup_completed_total"] <= rows[-1]["pickup_ordered_total"]

    # Default run with pickup orders disabled keeps metrics schema unchanged.
    run_dir_off = tmp_path / "l0_no_pickup"
    cfg_off = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=1,
        seed=17,
    )
    result_off = train_level0_core(default_map_4, run_dir_off, cfg_off)
    rows_off = [
        json.loads(line) for line in result_off.metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert "pickup_completion_rate" not in rows_off[-1]
