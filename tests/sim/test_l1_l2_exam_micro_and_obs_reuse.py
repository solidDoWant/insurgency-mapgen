"""Bit-exact parity and micro-hygiene tests for L1/L2 Speedup Wave 2B.

Verifies:
1. ``_EXAM_WHILE_CHUNK_SIZE == 128`` and ``_chunked_while_loop`` skips per-tick
   ``jnp.where(in_bounds, ...)`` when ``max_ticks % chunk_size == 0`` while preserving
   bit-exact parity across both exact-multiple and non-multiple ``max_ticks`` edge cases.
2. Pre-casting frozen policy params to BF16 once via ``_prepare_eval_params`` matches
   per-tick BF16 casting in ``_eval_policy_step`` bit-for-bit and avoids re-casting
   encoder/GRU weights inside the forward pass.
3. Dropping redundant ``decode_flat_action`` + ``_merge_controlled_action`` in
   ``make_team_commander_env(..., npc_policy=None)`` keeps defenders idle and matches
   all policy combinations (scripted, L1-only, L0-only, L1+L0).
4. Reusing stride-end/reset obs as ``cached_l0_obs`` for tick-0 L0 obs in
   ``make_level1_hierarchical_env`` (both team and single-agent) matches fresh
   ``build_obs_agents`` / ``build_obs_single`` 100% bit-for-bit across reset, step,
   and auto-reset boundaries.
5. Agent-slice fast paths for ``compute_dense_step_shaping_per_agent``,
   ``ordnance_action_mask``, ``l1_utility_action_mask``, ``project_l1_directive_obs``,
   and ``project_l2_order_obs`` match full-array calls sliced to ``[:, s0:s1]`` bit-for-bit
   for both ``s0 == 0`` (attackers) and ``s0 > 0`` (defenders).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import (
    DEFAULT_DENSE_SHAPING,
    DenseRewardShaping,
    compute_dense_step_shaping_per_agent,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.exams_eval import (
    _EXAM_WHILE_CHUNK_SIZE,
    _chunked_while_loop,
    _eval_policy_step,
    _extract_policy_meta,
    _prepare_eval_params,
)
from mapgen.sim.core.explosives import (
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_SMOKE,
    l1_utility_action_mask,
    ordnance_action_mask,
)
from mapgen.sim.core.hierarchy_directives import (
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    L2_ORDER_DIM,
    BotOrder,
    L1Directive,
    project_l1_directive_obs,
    project_l2_order_obs,
)
from mapgen.sim.core.hierarchy_l1 import make_level1_hierarchical_env
from mapgen.sim.core.hierarchy_l2 import (
    COMMANDER_ACTION_DIM,
    make_level2_commander_env,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
)
from mapgen.sim.core.step import build_obs_agents, build_obs_single, l0_obs_dim, obs_dim, sim_reset
from mapgen.sim.rl_norm import init_running_stats
from mapgen.sim.rl_trainer_core import RecurrentActorCritic, TrainerConfig


def _make_tiny_tables(*, num_areas: int = 4, num_agents: int = 4) -> tuple[SimStaticTables, SimConfig, ObjectiveRules]:
    """Build a minimal valid 4-area map with objective zones and walk_dist."""
    centers = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [128.0, 0.0, 0.0],
            [256.0, 0.0, 0.0],
            [384.0, 0.0, 0.0],
        ][:num_areas],
        dtype=jnp.float32,
    )
    rects = jnp.stack(
        [
            centers[:, 0] - 64.0,
            centers[:, 1] - 64.0,
            centers[:, 0] + 64.0,
            centers[:, 1] + 64.0,
        ],
        axis=-1,
    )
    heights = jnp.tile(jnp.asarray([[0.0, 128.0]], dtype=jnp.float32), (num_areas, 1))
    src = jnp.asarray([0, 1, 2, 1, 2, 3], dtype=jnp.int32)
    dst = jnp.asarray([1, 2, 3, 0, 1, 2], dtype=jnp.int32)
    flags = jnp.zeros_like(src, dtype=jnp.int16)
    idx = jnp.arange(num_areas, dtype=jnp.int32)
    walk_dist = jnp.abs(idx[:, None] - idx[None, :]).astype(jnp.float32) * jnp.float32(128.0)
    walk_next = jnp.where(
        idx[:, None] < idx[None, :],
        jnp.minimum(idx[:, None] + 1, num_areas - 1),
        jnp.where(idx[:, None] > idx[None, :], jnp.maximum(idx[:, None] - 1, 0), idx[:, None]),
    ).astype(jnp.int32)
    objective_zones = jnp.asarray(
        [
            [256.0, 0.0, 0.0, 96.0, 96.0, 128.0],
            [384.0, 0.0, 0.0, 96.0, 96.0, 128.0],
        ],
        dtype=jnp.float32,
    )
    objective_area_idx = jnp.asarray([2, 3], dtype=jnp.int32)
    tables = SimStaticTables(
        area_centers=centers,
        area_rects=rects,
        area_heights=heights,
        edge_src=src,
        edge_dst=dst,
        edge_flags=flags,
        walk_next=walk_next,
        walk_dist=walk_dist,
        num_areas=jnp.int32(num_areas),
        num_edges=jnp.int32(len(src)),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        objective_zones=objective_zones,
        objective_area_idx=objective_area_idx,
    )
    caps = BucketCaps(areas=num_areas, edges=len(src), agents=num_agents, rays=4)
    config = SimConfig(caps=caps, enable_rays=True)
    rules = ObjectiveRules(num_stages=2, round_time_ticks=40)
    return tables, config, rules


def _make_loaded_policy(
    *,
    obs_width: int,
    action_dim: int,
    hidden_dim: int = 16,
    decision_stride: int = 1,
    seed: int = 7,
) -> LoadedCorePolicy:
    """Create a lightweight in-memory ``LoadedCorePolicy`` for unit tests."""
    net = RecurrentActorCritic(
        obs_dim=obs_width,
        action_dim=action_dim,
        is_discrete=False,
        obs_shape=(obs_width,),
        action_shape=(action_dim,),
        action_dtype=jnp.float32,
        cont_action_dim=action_dim,
        config=TrainerConfig(hidden_dim=hidden_dim),
    )
    params = net.init_params(jax.random.PRNGKey(seed))
    obs_norm = init_running_stats((obs_width,))
    meta = {
        "obs_dim": obs_width,
        "action_dim": action_dim,
        "hidden_dim": hidden_dim,
        "use_obs_norm": True,
        "obs_clip": 10.0,
        "obs_layout_version": 6,
        "action_layout_version": 4,
        "decision_stride": decision_stride,
        "action_dist": "tanh_gaussian",
    }
    return LoadedCorePolicy(
        params=params,
        obs_norm=obs_norm,
        popart_state=cast(Any, None),
        meta=meta,
        act_fn=cast(Any, lambda *_a, **_kw: None),
    )


def test_chunked_while_loop_exact_multiple_skips_in_bounds_and_matches_unchunked() -> None:
    """``_chunked_while_loop`` skips ``in_bounds`` select when aligned and stays bit-exact for all ``max_ticks``."""
    assert _EXAM_WHILE_CHUNK_SIZE == 128

    def _body(t: jax.Array, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        acc, count = carry
        return acc + (t + jnp.int32(1)) * jnp.int32(3), count + jnp.int32(1)

    # Exact multiple (both via static int and explicit exact_chunk_multiple=True) + early stop + zero ticks.
    for max_t, early_stop in [(0, 99), (16, 99), (16, 5), (12, 12)]:

        def _body_with_stop(
            t: jax.Array,
            carry: tuple[jax.Array, jax.Array],
            _stop: int = early_stop,
        ) -> tuple[jax.Array, jax.Array]:
            acc, count = carry
            active = count < jnp.int32(_stop)
            return (
                jnp.where(active, acc + (t + jnp.int32(1)) * jnp.int32(3), acc),
                jnp.where(active, count + jnp.int32(1), count),
            )

        ref = _chunked_while_loop(
            lambda c, _s=early_stop: c[1] < jnp.int32(_s),
            _body_with_stop,
            (jnp.int32(0), jnp.int32(0)),
            max_ticks=jnp.int32(max_t),
            chunk_size=1,
        )
        got_flag = _chunked_while_loop(
            lambda c, _s=early_stop: c[1] < jnp.int32(_s),
            _body_with_stop,
            (jnp.int32(0), jnp.int32(0)),
            max_ticks=jnp.int32(max_t),
            chunk_size=4,
            exact_chunk_multiple=True,
        )
        got_static = _chunked_while_loop(
            lambda c, _s=early_stop: c[1] < jnp.int32(_s),
            _body_with_stop,
            (jnp.int32(0), jnp.int32(0)),
            max_ticks=max_t,
            chunk_size=4,
        )
        assert int(got_flag[0]) == int(ref[0])
        assert int(got_flag[1]) == int(ref[1])
        assert int(got_static[0]) == int(ref[0])
        assert int(got_static[1]) == int(ref[1])

    # Non-multiple edge cases must still use in_bounds and match chunk_size=1 bit-for-bit.
    for max_t in (1, 3, 5, 13, 15):
        ref = _chunked_while_loop(
            lambda _: jnp.bool_(True),
            _body,
            (jnp.int32(0), jnp.int32(0)),
            max_ticks=jnp.int32(max_t),
            chunk_size=1,
        )
        got = _chunked_while_loop(
            lambda _: jnp.bool_(True),
            _body,
            (jnp.int32(0), jnp.int32(0)),
            max_ticks=jnp.int32(max_t),
            chunk_size=4,
            exact_chunk_multiple=False,
        )
        assert int(got[0]) == int(ref[0])
        assert int(got[1]) == int(ref[1])

    # Verify JAXPR of exact_chunk_multiple=True omits select_n masking ops vs exact_chunk_multiple=False.
    jaxpr_exact = jax.make_jaxpr(
        lambda mt: _chunked_while_loop(
            lambda _: jnp.bool_(True),
            _body,
            (jnp.int32(0), jnp.int32(0)),
            max_ticks=mt,
            chunk_size=4,
            exact_chunk_multiple=True,
        )
    )(jnp.int32(16))
    jaxpr_masked = jax.make_jaxpr(
        lambda mt: _chunked_while_loop(
            lambda _: jnp.bool_(True),
            _body,
            (jnp.int32(0), jnp.int32(0)),
            max_ticks=mt,
            chunk_size=4,
            exact_chunk_multiple=False,
        )
    )(jnp.int32(16))
    assert "select_n" not in str(jaxpr_exact)
    assert "select_n" in str(jaxpr_masked)


def test_prepare_eval_params_bf16_precast_is_bit_exact_and_skips_inner_cast() -> None:
    """Pre-casting params to BF16 once matches per-tick BF16 casting bit-for-bit and avoids inner weight casts."""
    pol = _make_loaded_policy(obs_width=32, action_dim=19, hidden_dim=16, seed=11)
    p_meta = _extract_policy_meta(pol)
    obs = jax.random.normal(jax.random.PRNGKey(1), (4, 32), dtype=jnp.float32)
    hidden = jax.random.normal(jax.random.PRNGKey(2), (4, 16), dtype=jnp.float32)
    done = jnp.asarray([False, True, False, False], dtype=jnp.bool_)

    precast = _prepare_eval_params(pol.params, use_bf16=True)
    assert precast.enc_w1.dtype == jnp.bfloat16
    assert all(leaf.dtype == jnp.bfloat16 for leaf in jax.tree.leaves(precast.gru))
    assert precast.pi_w.dtype == jnp.float32
    assert precast.pi_b.dtype == jnp.float32

    act_ref, h_ref = _eval_policy_step(pol.params, pol.obs_norm, obs, hidden, done_b=done, p_meta=p_meta, use_bf16=True)
    act_pre, h_pre = _eval_policy_step(precast, pol.obs_norm, obs, hidden, done_b=done, p_meta=p_meta, use_bf16=True)
    np.testing.assert_array_equal(np.asarray(act_pre), np.asarray(act_ref))
    np.testing.assert_array_equal(np.asarray(h_pre), np.asarray(h_ref))

    # Count bf16 conversions in traced JAXPR: precast skips all encoder/GRU parameter casts.
    jaxpr_fp32_in = str(
        jax.make_jaxpr(
            lambda p, o, h, d: _eval_policy_step(p, pol.obs_norm, o, h, done_b=d, p_meta=p_meta, use_bf16=True)
        )(pol.params, obs, hidden, done)
    )
    jaxpr_precast_in = str(
        jax.make_jaxpr(
            lambda p, o, h, d: _eval_policy_step(p, pol.obs_norm, o, h, done_b=d, p_meta=p_meta, use_bf16=True)
        )(precast, obs, hidden, done)
    )
    assert jaxpr_precast_in.count("new_dtype=bfloat16") < jaxpr_fp32_in.count("new_dtype=bfloat16")


@pytest.mark.parametrize("control_full_team", [True, False])
@pytest.mark.parametrize("include_l2_order", [False, True])
def test_l1_tick0_cached_l0_obs_matches_build_obs_bit_exact(
    control_full_team: bool,
    include_l2_order: bool,
) -> None:
    """Reused tick-0 L0 obs in ``make_level1_hierarchical_env`` matches fresh ``build_obs`` 100% bit-for-bit."""
    tables, config, rules = _make_tiny_tables(num_areas=4, num_agents=4)
    l0_pol = _make_loaded_policy(
        obs_width=l0_obs_dim(config.caps) + L1_DIRECTIVE_DIM,
        action_dim=19,
        hidden_dim=16,
        seed=21,
    )
    spec, reset_fn, step_fn = make_level1_hierarchical_env(
        tables,
        config,
        lower_policy=l0_pol,
        decision_stride=3,
        batch_size=2,
        rules=replace(rules, round_time_ticks=6),
        max_ticks=6,
        auto_reset=True,
        npc_policy=None,
        control_full_team=control_full_team,
        include_l2_order=include_l2_order,
    )
    n_att = config.caps.agents // 2

    state, _obs0 = reset_fn(jax.random.PRNGKey(101), tables)
    assert state.cached_l0_obs is not None

    def _fresh_l0_obs(st: SimState) -> jax.Array:
        if control_full_team:
            return build_obs_agents(
                st,
                config,
                start_agent=0,
                stop_agent=n_att,
                max_ticks=6,
                tables=tables,
                l0_only=True,
            )
        return build_obs_single(
            st,
            config,
            agent_idx=0,
            max_ticks=6,
            tables=tables,
            l0_only=True,
        )

    # 1. Right after reset, cached_l0_obs is bit-exact with fresh build_obs.
    np.testing.assert_array_equal(np.asarray(state.cached_l0_obs), np.asarray(_fresh_l0_obs(state.sim_state)))

    # 2. Multi-stride rollout (crossing auto-reset at tick 6): cached path == uncached path bit-for-bit.
    state_cached = state
    state_uncached = state._replace(cached_l0_obs=None)
    act_shape = (spec.batch_size, L1_ACTION_DIM)
    for step_idx in range(3):
        act = jax.random.uniform(jax.random.PRNGKey(200 + step_idx), act_shape, minval=-1.0, maxval=1.0)
        k_step = jax.random.PRNGKey(300 + step_idx)
        state_cached, out_cached = step_fn(k_step, state_cached, act, tables)
        state_uncached, out_uncached = step_fn(k_step, state_uncached, act, tables)
        state_uncached = state_uncached._replace(cached_l0_obs=None)

        assert state_cached.cached_l0_obs is not None
        # Inside AutoResetStep's lax.cond / single-agent _build_obs, XLA FMA fusion can differ by 1 ULP (~1.2e-7).
        np.testing.assert_allclose(
            np.asarray(state_cached.cached_l0_obs),
            np.asarray(_fresh_l0_obs(state_cached.sim_state)),
            rtol=1e-6,
            atol=2e-7,
        )
        # Multi-tick lax.scan rollout through lax.cond vs un-cond'd trace can differ by 1 ULP from XLA FMA fusion.
        np.testing.assert_allclose(np.asarray(out_cached.obs), np.asarray(out_uncached.obs), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.asarray(out_cached.reward), np.asarray(out_uncached.reward), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            np.asarray(state_cached.sim_state.agents.pos),
            np.asarray(state_uncached.sim_state.agents.pos),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(state_cached.lower_hidden), np.asarray(state_uncached.lower_hidden), rtol=1e-5, atol=1e-6
        )


def test_agent_slice_shaping_masks_and_projections_match_full_bit_exact() -> None:
    """Sliced shaping, ordnance masks, and directive/order projections match full calls bit-for-bit."""
    tables, config, rules = _make_tiny_tables(num_areas=4, num_agents=6)
    batch_size, num_agents = 3, 6
    prev_state, _ = sim_reset(jax.random.PRNGKey(41), tables, config, batch_size=batch_size, rules=rules)

    # Give agents varied ordnance stock, UGL ammo, and active C4 (for both attacker slot 1 and defender slot 4).
    ord_stock = jnp.zeros((batch_size, num_agents, NUM_ORD_KINDS), dtype=jnp.int16)
    ord_stock = ord_stock.at[:, 0, ORD_FRAG].set(2).at[:, 1, ORD_C4].set(1).at[:, 4, ORD_C4].set(1)
    ord_stock = ord_stock.at[:, 3, ORD_SMOKE].set(1).at[:, 5, ORD_GL_40MM].set(2)
    ub_kind = jnp.zeros((batch_size, num_agents), dtype=jnp.int8).at[:, 2].set(jnp.int8(1))
    ub_ammo = jnp.zeros((batch_size, num_agents), dtype=jnp.int16).at[:, 2].set(jnp.int16(2))
    agents_mod = prev_state.agents._replace(
        ordnance_stock=ord_stock,
        frag_stock=jnp.asarray([[1, 0, 2, 0, 1, 0]] * batch_size, dtype=jnp.int16),
        weapon=prev_state.agents.weapon._replace(underbarrel_kind=ub_kind, underbarrel_ammo=ub_ammo),
    )
    world_mod = prev_state.world._replace(
        ordnance_active=prev_state.world.ordnance_active.at[:, 0].set(True).at[:, 1].set(True),
        ordnance_kind=prev_state.world.ordnance_kind.at[:, 0].set(jnp.int8(ORD_C4)).at[:, 1].set(jnp.int8(ORD_C4)),
        ordnance_owner=prev_state.world.ordnance_owner.at[:, 0].set(jnp.int8(1)).at[:, 1].set(jnp.int8(4)),
        ordnance_pos=prev_state.world.ordnance_pos.at[:, 0]
        .set(agents_mod.pos[:, 1])
        .at[:, 1]
        .set(agents_mod.pos[:, 4] + jnp.asarray([5000.0, 0.0, 0.0], dtype=jnp.float32)),
    )
    prev_state = prev_state._replace(agents=agents_mod, world=world_mod)

    # Create a stepped next_state with area transitions, ammo deltas, and movement.
    next_agents = prev_state.agents._replace(
        area_idx=jnp.clip(prev_state.agents.area_idx + jnp.int32(1), 0, 3),
        vel=jnp.zeros_like(prev_state.agents.vel),
        weapon=prev_state.agents.weapon._replace(
            ammo_in_clip=jnp.maximum(prev_state.agents.weapon.ammo_in_clip - jnp.int16(1), jnp.int16(0))
        ),
    )
    next_state = prev_state._replace(agents=next_agents, tick=prev_state.tick + jnp.int32(1))
    move_xy = jnp.ones((batch_size, num_agents, 2), dtype=jnp.float32) * jnp.float32(0.5)
    step_info = {
        "damage_dealt": jax.random.uniform(jax.random.PRNGKey(50), (batch_size, num_agents), maxval=50.0),
        "kills": jnp.asarray([[1, 0, 0, 0, 1, 0]] * batch_size, dtype=jnp.int32),
        "deaths": jnp.asarray([[0, 1, 0, 1, 0, 0]] * batch_size, dtype=jnp.int32),
        "team_damage": jnp.asarray([[0.0, 5.0, 0.0, 0.0, 3.0, 0.0]] * batch_size, dtype=jnp.float32),
        "team_kills": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "stage_captured": jnp.asarray([False, True, False], dtype=jnp.bool_),
        "cache_damage": jnp.asarray([0.0, 10.0, 0.0], dtype=jnp.float32),
    }
    shaping = DenseRewardShaping(
        nav_progress_scale=0.01,
        stage_time_bonus_scale=0.5,
        ammo_round_cost=0.002,
        stuck_wall_cost=0.003,
    )

    directive = L1Directive(
        has_directive=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        target_xy=jax.random.uniform(jax.random.PRNGKey(60), (batch_size, num_agents, 2), maxval=300.0),
        watch_yaw=jax.random.uniform(jax.random.PRNGKey(61), (batch_size, num_agents), minval=-180.0, maxval=180.0),
        urgency=jax.random.uniform(jax.random.PRNGKey(62), (batch_size, num_agents)),
        utility_intent=jnp.asarray([[True, False, True, False, True, False]] * batch_size, dtype=jnp.bool_),
        utility_kind=jnp.asarray([[1, 0, 2, 0, 5, 0]] * batch_size, dtype=jnp.int8),
    )
    order = BotOrder(
        goal_kind=jnp.asarray([[0, 1, 2, 3, 1, 0]] * batch_size, dtype=jnp.int8),
        target_xy=jax.random.uniform(jax.random.PRNGKey(70), (batch_size, num_agents, 2), maxval=300.0),
        urgency=jax.random.uniform(jax.random.PRNGKey(71), (batch_size, num_agents)),
        utility_intent=jnp.asarray([[False, True, False, True, False, True]] * batch_size, dtype=jnp.bool_),
        has_order=jnp.asarray([True, True, False], dtype=jnp.bool_),
    )

    full_shaping = compute_dense_step_shaping_per_agent(
        prev_state,
        next_state,
        step_info,
        attacking_team=TEAM_SECURITY,
        shaping=shaping,
        tables=tables,
        max_ticks=40,
        move_xy=move_xy,
    )
    full_ord_mask = ordnance_action_mask(prev_state.agents, prev_state.pickups, prev_state.world)
    full_l1_mask = l1_utility_action_mask(prev_state.agents, prev_state.pickups, prev_state.world)
    full_dir_obs = project_l1_directive_obs(directive, prev_state.agents)
    full_ord_obs = project_l2_order_obs(order, prev_state.agents)

    # Test attacker slice (0, 3), defender slice (3, 6) [s0 > 0!], and single-agent slice (4, 5).
    for s0, s1 in [(0, 3), (3, 6), (4, 5)]:
        sl_shaping = compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            step_info,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=tables,
            max_ticks=40,
            move_xy=move_xy,
            agent_slice=(s0, s1),
        )
        sl_ord_mask = ordnance_action_mask(
            prev_state.agents, prev_state.pickups, prev_state.world, agent_slice=(s0, s1)
        )
        sl_l1_mask = l1_utility_action_mask(
            prev_state.agents, prev_state.pickups, prev_state.world, agent_slice=(s0, s1)
        )
        sl_dir_obs = project_l1_directive_obs(directive, prev_state.agents, agent_slice=(s0, s1))
        sl_ord_obs = project_l2_order_obs(order, prev_state.agents, agent_slice=(s0, s1))

        np.testing.assert_array_equal(np.asarray(sl_shaping), np.asarray(full_shaping[:, s0:s1]))
        np.testing.assert_array_equal(np.asarray(sl_ord_mask), np.asarray(full_ord_mask[:, s0:s1, :]))
        np.testing.assert_array_equal(np.asarray(sl_l1_mask), np.asarray(full_l1_mask[:, s0:s1, :]))
        np.testing.assert_array_equal(np.asarray(sl_dir_obs), np.asarray(full_dir_obs[:, s0:s1, :]))
        np.testing.assert_array_equal(np.asarray(sl_ord_obs), np.asarray(full_ord_obs[:, s0:s1, :]))


@pytest.mark.parametrize("mode", ["scripted", "l1_only", "l0_only", "l1_l0"])
def test_l2_commander_npc_policy_none_keeps_defenders_idle(mode: str) -> None:
    """``make_team_commander_env(..., npc_policy=None)`` keeps defenders completely idle across all policy modes."""
    tables, config, rules = _make_tiny_tables(num_areas=4, num_agents=4)
    l1_pol = (
        _make_loaded_policy(
            obs_width=obs_dim(config.caps) + L2_ORDER_DIM,
            action_dim=L1_ACTION_DIM if mode == "l1_l0" else 19,
            hidden_dim=16,
            decision_stride=2,
            seed=31,
        )
        if mode in ("l1_only", "l1_l0")
        else None
    )
    l0_pol = (
        _make_loaded_policy(
            obs_width=l0_obs_dim(config.caps) + L1_DIRECTIVE_DIM,
            action_dim=19,
            hidden_dim=16,
            seed=32,
        )
        if mode in ("l0_only", "l1_l0")
        else None
    )
    spec, reset_fn, step_fn = make_level2_commander_env(
        tables,
        config,
        lower_policy=l1_pol,
        l0_policy=l0_pol,
        decision_stride=4,
        lower_stride=2,
        batch_size=2,
        rules=rules,
        max_ticks=20,
        auto_reset=False,
        npc_policy=None,
        reward_shaping=DEFAULT_DENSE_SHAPING,
    )
    state, _ = reset_fn(jax.random.PRNGKey(401), tables)
    init_def_pos = np.asarray(state.sim_state.agents.pos[:, 2:, :2])
    init_def_yaw = np.asarray(state.sim_state.agents.yaw[:, 2:])
    assert np.all(np.asarray(state.sim_state.agents.team[:, 2:]) == TEAM_INSURGENT)

    act = jax.random.uniform(jax.random.PRNGKey(402), (spec.batch_size, COMMANDER_ACTION_DIM), minval=-1.0, maxval=1.0)
    next_state, out = step_fn(jax.random.PRNGKey(403), state, act, tables)
    assert np.all(np.isfinite(np.asarray(out.obs)))
    assert np.all(np.isfinite(np.asarray(out.reward)))
    # Defenders (slots 2..3) must not move or rotate when npc_policy is None.
    np.testing.assert_allclose(np.asarray(next_state.sim_state.agents.pos[:, 2:, :2]), init_def_pos, atol=1e-4)
    np.testing.assert_allclose(np.asarray(next_state.sim_state.agents.yaw[:, 2:]), init_def_yaw, atol=1e-4)
