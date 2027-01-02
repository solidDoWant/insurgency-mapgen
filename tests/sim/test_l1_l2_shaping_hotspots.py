"""Unit tests for L1/L2 per-inner-tick shaping & order-renewal hotspot optimizations.

Verifies bit-exact parity (both eager and ``jax.jit``) and confirms fast-path skipping for:
1. ``_objective_nav_progress_per_agent`` gating the ``O(B * area_cap)`` fallback ``argmin``.
2. ``compute_dense_step_shaping`` / ``compute_dense_step_shaping_per_agent`` gating dynamic
   ``tables.nav_progress_scale == 0.0`` via ``jax.lax.cond``.
3. ``_maybe_renew_l2_orders`` gating ``sample_synthetic_l2_orders`` via ``jax.lax.cond``.
4. ``_classify_route_distance_bm`` gating ``_straight_line_is_free_bm`` via ``jax.lax.cond``,
   plus pre-resolved ``target_area`` parity in ``_order_route_progress`` and
   ``_l2_order_progress_reward``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core.adapters_shaping as shaping_mod
import mapgen.sim.core.hierarchy_directives as hd_mod
from mapgen.sim.core.adapters_shaping import (
    _NAV_DIST_FINITE_LIMIT,
    _NAV_PROGRESS_DELTA_CLIP,
    DenseRewardShaping,
    _objective_nav_progress_per_agent,
    compute_dense_step_shaping,
    compute_dense_step_shaping_per_agent,
)
from mapgen.sim.core.hierarchy_directives import (
    _L2_ORDER_RENEW_TICKS,
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_TAKE,
    BotOrder,
    _classify_route_distance_bm,
    _l2_order_progress_reward,
    _maybe_renew_l2_orders,
    _order_route_progress,
    _resolve_target_area_xy,
    _select_lane_mask,
    project_l2_order_obs,
    sample_synthetic_l2_orders,
)
from mapgen.sim.core.state import (
    NO_INDEX,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.train_runner import default_training_map_spec


def _ref_objective_nav_progress_per_agent(
    prev_state: SimState,
    next_state: SimState,
    tables: SimStaticTables,
) -> jax.Array:
    """Reference unconditional implementation of ``_objective_nav_progress_per_agent``."""
    zones = tables.objective_zones
    if zones is None:
        return jnp.zeros(prev_state.agents.alive.shape, dtype=jnp.float32)
    batch_size = int(prev_state.agents.alive.shape[0])
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    if zones.ndim == 3:
        safe_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[1]) - 1)
        obj_xyz = zones[b_idx, safe_stage, :3].astype(jnp.float32)
    else:
        safe_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[0]) - 1)
        obj_xyz = zones[safe_stage, :3].astype(jnp.float32)

    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    if area_cap == 0:
        return jnp.zeros(prev_state.agents.alive.shape, dtype=jnp.float32)
    area_ids = jnp.arange(area_cap, dtype=jnp.int32)
    if centers.ndim == 3:
        valid_area = area_ids[None, :] < tables.num_areas[:, None]
        diff = centers - obj_xyz[:, None, :]
    else:
        valid_area = area_ids[None, :] < jnp.broadcast_to(tables.num_areas, (batch_size,))[:, None]
        diff = centers[None, :, :] - obj_xyz[:, None, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    fallback_obj_area = jnp.argmin(jnp.where(valid_area, d2, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
    if tables.objective_area_idx is not None and int(tables.objective_area_idx.shape[-1]) > 0:
        obj_areas = tables.objective_area_idx
        if obj_areas.ndim == 2:
            o_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(obj_areas.shape[1]) - 1)
            precomputed_obj = obj_areas[b_idx, o_stage].astype(jnp.int32)
        else:
            o_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(obj_areas.shape[0]) - 1)
            precomputed_obj = obj_areas[o_stage].astype(jnp.int32)
        obj_area = jnp.where(
            (precomputed_obj >= 0) & (precomputed_obj < area_cap),
            precomputed_obj,
            fallback_obj_area,
        )
    else:
        obj_area = fallback_obj_area

    prev_area = prev_state.agents.area_idx.astype(jnp.int32)
    next_area = next_state.agents.area_idx.astype(jnp.int32)
    safe_prev = jnp.clip(prev_area, 0, area_cap - 1)
    safe_next = jnp.clip(next_area, 0, area_cap - 1)
    if tables.walk_dist.ndim == 3:
        prev_d = tables.walk_dist[b_idx[:, None], safe_prev, obj_area[:, None]].astype(jnp.float32)
        next_d = tables.walk_dist[b_idx[:, None], safe_next, obj_area[:, None]].astype(jnp.float32)
    else:
        prev_d = tables.walk_dist[safe_prev, obj_area[:, None]].astype(jnp.float32)
        next_d = tables.walk_dist[safe_next, obj_area[:, None]].astype(jnp.float32)

    same_stage = (prev_state.objectives.stage == next_state.objectives.stage)[:, None]
    both_alive = prev_state.agents.alive & next_state.agents.alive
    valid = (
        both_alive
        & same_stage
        & (prev_area >= 0)
        & (next_area >= 0)
        & jnp.isfinite(prev_d)
        & jnp.isfinite(next_d)
        & (prev_d < jnp.float32(_NAV_DIST_FINITE_LIMIT))
        & (next_d < jnp.float32(_NAV_DIST_FINITE_LIMIT))
    )
    delta = jnp.clip(prev_d - next_d, jnp.float32(-_NAV_PROGRESS_DELTA_CLIP), jnp.float32(_NAV_PROGRESS_DELTA_CLIP))
    return jnp.where(valid, delta, jnp.float32(0.0)).astype(jnp.float32)


def _make_nav_tables(
    *,
    batch_size: int = 3,
    batched: bool = False,
    objective_area_idx: jax.Array | None = None,
    nav_progress_scale: jax.Array | None = None,
    hull_sdf_stand: jax.Array | None = None,
) -> SimStaticTables:
    """Build a small 5-area nav graph (areas 0-3 connected, area 4 disconnected)."""
    base_spec = default_training_map_spec(num_agents=4, num_rays=4)
    area_cap = 6
    centers_np = np.zeros((area_cap, 3), dtype=np.float32)
    centers_np[0] = [32.0, 32.0, 0.0]
    centers_np[1] = [32.0, 160.0, 0.0]
    centers_np[2] = [160.0, 160.0, 0.0]
    centers_np[3] = [160.0, 32.0, 0.0]
    centers_np[4] = [96.0, 32.0, 0.0]  # disconnected in walk_dist, short straight-line distance from 0/3

    walk_dist_np = np.full((area_cap, area_cap), np.float32(np.inf), dtype=np.float32)
    walk_next_np = np.full((area_cap, area_cap), NO_INDEX, dtype=np.int32)
    for i in range(5):
        walk_dist_np[i, i] = 0.0
        walk_next_np[i, i] = i
    for u, v, d in [(0, 1, 128.0), (1, 2, 128.0), (2, 3, 128.0)]:
        walk_dist_np[u, v] = d
        walk_dist_np[v, u] = d
        walk_next_np[u, v] = v
        walk_next_np[v, u] = u
    for k in range(4):
        for i in range(4):
            for j in range(4):
                cand = walk_dist_np[i, k] + walk_dist_np[k, j]
                if cand < walk_dist_np[i, j]:
                    walk_dist_np[i, j] = cand
                    walk_next_np[i, j] = walk_next_np[i, k]

    zones_np = np.asarray(
        [
            [160.0, 32.0, 0.0, 64.0],
            [32.0, 160.0, 0.0, 64.0],
        ],
        dtype=np.float32,
    )
    centers = jnp.asarray(centers_np, dtype=jnp.float32)
    walk_dist = jnp.asarray(walk_dist_np, dtype=jnp.float32)
    walk_next = jnp.asarray(walk_next_np, dtype=jnp.int32)
    zones = jnp.asarray(zones_np, dtype=jnp.float32)
    num_areas = jnp.int32(5)

    if batched:
        centers = jnp.broadcast_to(centers[None, ...], (batch_size, area_cap, 3))
        walk_dist = jnp.broadcast_to(walk_dist[None, ...], (batch_size, area_cap, area_cap))
        walk_next = jnp.broadcast_to(walk_next[None, ...], (batch_size, area_cap, area_cap))
        zones = jnp.broadcast_to(zones[None, ...], (batch_size, 2, 4))
        num_areas = jnp.full((batch_size,), 5, dtype=jnp.int32)

    return base_spec.tables._replace(
        area_centers=centers,
        walk_dist=walk_dist,
        walk_next=walk_next,
        num_areas=num_areas,
        objective_zones=zones,
        objective_area_idx=objective_area_idx,
        nav_progress_scale=nav_progress_scale,
        hull_sdf_stand=hull_sdf_stand,
        area_grid=None,
        area_grid_meta=None,
    )


def _make_states(batch_size: int = 3, num_agents: int = 4) -> tuple[SimState, SimState]:
    caps = BucketCaps(agents=num_agents, areas=6, rays=0)
    base = init_empty_state(jax.random.PRNGKey(0), batch_size=batch_size, caps=caps)
    team = jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT]] * batch_size, dtype=jnp.int8)
    prev_area = jnp.asarray([[0, 1, 2, 3], [1, 2, 0, 3], [0, 3, 2, 1]][:batch_size], dtype=jnp.int32)
    next_area = jnp.asarray([[1, 2, 2, 3], [2, 3, 1, 2], [1, 2, 1, 0]][:batch_size], dtype=jnp.int32)
    prev_pos = jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32).at[:, :, 0].set(32.0).at[:, :, 1].set(32.0)
    next_pos = jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32).at[:, :, 0].set(32.0).at[:, :, 1].set(64.0)
    stage = jnp.asarray([0, 1, 0][:batch_size], dtype=jnp.int8)

    prev_ag = base.agents._replace(
        alive=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        team=team,
        pos=prev_pos,
        area_idx=prev_area,
    )
    next_ag = prev_ag._replace(pos=next_pos, area_idx=next_area)
    prev_state = base._replace(agents=prev_ag, objectives=base.objectives._replace(stage=stage))
    next_state = base._replace(agents=next_ag, objectives=base.objectives._replace(stage=stage))
    return prev_state, next_state


def _zero_step_info(batch_size: int, num_agents: int) -> dict[str, jax.Array]:
    return {
        "damage_dealt": jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        "kills": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "deaths": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "team_damage": jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        "team_kills": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "stage_captured": jnp.zeros((batch_size,), dtype=jnp.bool_),
    }


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("mode", ["all_valid", "partial_invalid_neg", "partial_invalid_oob", "none"])
@pytest.mark.parametrize("use_jit", [False, True])
def test_objective_nav_progress_fallback_cond_parity(batched: bool, mode: str, use_jit: bool) -> None:
    """_objective_nav_progress_per_agent matches unconditional reference for valid, invalid, and None indices."""
    batch_size = 3
    if mode == "none":
        obj_area_idx: jax.Array | None = None
    elif mode == "all_valid":
        base_idx = jnp.asarray([3, 1], dtype=jnp.int32)
        obj_area_idx = jnp.broadcast_to(base_idx[None, :], (batch_size, 2)) if batched else base_idx
    elif mode == "partial_invalid_neg":
        if batched:
            obj_area_idx = jnp.asarray([[3, 1], [3, -1], [3, 1]], dtype=jnp.int32)
        else:
            obj_area_idx = jnp.asarray([3, -1], dtype=jnp.int32)
    elif batched:  # partial_invalid_oob
        obj_area_idx = jnp.asarray([[3, 1], [3, 99], [3, 1]], dtype=jnp.int32)
    else:  # partial_invalid_oob
        obj_area_idx = jnp.asarray([3, 99], dtype=jnp.int32)

    tables = _make_nav_tables(batch_size=batch_size, batched=batched, objective_area_idx=obj_area_idx)
    prev_state, next_state = _make_states(batch_size=batch_size)

    fn = jax.jit(_objective_nav_progress_per_agent) if use_jit else _objective_nav_progress_per_agent
    got = np.asarray(fn(prev_state, next_state, tables))
    expected = np.asarray(_ref_objective_nav_progress_per_agent(prev_state, next_state, tables))
    np.testing.assert_array_equal(got, expected)
    assert np.any(got != 0.0)

    if mode != "none" and not use_jit:
        jaxpr = jax.make_jaxpr(_objective_nav_progress_per_agent)(prev_state, next_state, tables)
        cond_eqns = [eqn for eqn in jaxpr.jaxpr.eqns if eqn.primitive.name == "cond"]
        assert len(cond_eqns) == 1
        # True branch (all precomputed_obj valid) must be a no-op identity without argmin/sub.
        branches = cond_eqns[0].params["branches"]
        true_branch_ops = [e.primitive.name for e in branches[1].jaxpr.eqns]
        assert "argmin" not in true_branch_ops
        assert len(true_branch_ops) == 0


@pytest.mark.parametrize("scale_val", [0.0, 0.002])
@pytest.mark.parametrize("use_jit", [False, True])
def test_dynamic_nav_progress_scale_gate_parity_and_skip(
    scale_val: float,
    use_jit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dynamic tables.nav_progress_scale == 0.0 skips _objective_nav_progress_per_agent and matches reference."""
    batch_size, num_agents = 3, 4
    prev_state, next_state = _make_states(batch_size=batch_size, num_agents=num_agents)
    info = _zero_step_info(batch_size, num_agents)
    shaping = DenseRewardShaping(
        nav_progress_scale=0.005,  # overridden by tables.nav_progress_scale
        ammo_round_cost=0.0,
        stuck_wall_cost=0.0,
    )
    tables = _make_nav_tables(
        batch_size=batch_size,
        objective_area_idx=jnp.asarray([3, 1], dtype=jnp.int32),
        nav_progress_scale=jnp.float32(scale_val),
    )

    runtime_calls: list[int] = []
    orig_fn = shaping_mod._objective_nav_progress_per_agent

    def _counting_nav(p: SimState, n: SimState, t: SimStaticTables) -> jax.Array:
        jax.debug.callback(lambda: runtime_calls.append(1))
        return orig_fn(p, n, t)

    monkeypatch.setattr(shaping_mod, "_objective_nav_progress_per_agent", _counting_nav)

    def _single(p: SimState, n: SimState, t: SimStaticTables) -> jax.Array:
        return compute_dense_step_shaping(
            p,
            n,
            info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=t,
        )

    def _per_agent(p: SimState, n: SimState, t: SimStaticTables) -> jax.Array:
        return compute_dense_step_shaping_per_agent(
            p,
            n,
            info,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=t,
        )

    single_fn = jax.jit(_single) if use_jit else _single
    per_agent_fn = jax.jit(_per_agent) if use_jit else _per_agent

    got_single = np.asarray(single_fn(prev_state, next_state, tables))
    got_per_agent = np.asarray(per_agent_fn(prev_state, next_state, tables))
    jax.effects_barrier()

    expected_calls = 0 if scale_val == 0.0 else 2
    assert len(runtime_calls) == expected_calls

    if scale_val == 0.0:
        np.testing.assert_array_equal(got_single, np.zeros((batch_size,), dtype=np.float32))
        np.testing.assert_array_equal(got_per_agent, np.zeros((batch_size, num_agents), dtype=np.float32))
    else:
        ref_delta = np.asarray(_ref_objective_nav_progress_per_agent(prev_state, next_state, tables))
        is_att = np.asarray(prev_state.agents.team == jnp.int8(TEAM_SECURITY))
        expected_pa = np.float32(scale_val) * np.where(is_att, ref_delta, np.float32(0.0))
        np.testing.assert_allclose(got_per_agent, expected_pa, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got_single, expected_pa[:, 0], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("renew_case", ["none", "partial", "all"])
@pytest.mark.parametrize("n_att", [None, 2])
@pytest.mark.parametrize("use_jit", [False, True])
def test_maybe_renew_l2_orders_cond_parity_and_skip(
    renew_case: str,
    n_att: int | None,
    use_jit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_maybe_renew_l2_orders skips sample_synthetic_l2_orders when no lane renews and matches reference."""
    batch_size, num_agents = 3, 4
    tables = _make_nav_tables(batch_size=batch_size, objective_area_idx=jnp.asarray([3, 1], dtype=jnp.int32))
    prev_state, next_state = _make_states(batch_size=batch_size, num_agents=num_agents)

    r = _L2_ORDER_RENEW_TICKS
    if renew_case == "none":
        prev_tick = jnp.asarray([10, 12, 15], dtype=jnp.int32)
        next_tick = jnp.asarray([16, 18, 21], dtype=jnp.int32)
    elif renew_case == "partial":
        prev_tick = jnp.asarray([10, r - 2, 15], dtype=jnp.int32)
        next_tick = jnp.asarray([16, r + 4, 21], dtype=jnp.int32)
    else:
        prev_tick = jnp.asarray([r - 1, r - 3, 2 * r - 2], dtype=jnp.int32)
        next_tick = jnp.asarray([r + 5, r + 3, 2 * r + 4], dtype=jnp.int32)

    next_state = next_state._replace(tick=next_tick)
    prev_orders = sample_synthetic_l2_orders(jax.random.PRNGKey(101), prev_state, tables, dropout_prob=0.0)
    base_obs_dim = 8
    obs_shape = (batch_size, n_att, base_obs_dim + 10) if n_att is not None else (batch_size, base_obs_dim + 10)
    final_obs = jnp.ones(obs_shape, dtype=jnp.float32) * jnp.float32(2.5)
    key = jax.random.PRNGKey(202)

    # Reference unconditional result.
    renew_mask = (next_state.tick > jnp.int32(0)) & ((next_state.tick // jnp.int32(r)) != (prev_tick // jnp.int32(r)))
    ref_fresh = sample_synthetic_l2_orders(key, next_state, tables, dropout_prob=0.25)
    ref_orders = _select_lane_mask(renew_mask, ref_fresh, prev_orders)
    ref_proj = project_l2_order_obs(ref_orders, next_state.agents, tables=tables)
    ref_ord_obs = ref_proj[:, :n_att, :] if n_att is not None else ref_proj[:, 0, :]
    ref_obs = jnp.concatenate([final_obs[..., :base_obs_dim], ref_ord_obs], axis=-1)

    runtime_calls: list[int] = []
    orig_sample = hd_mod.sample_synthetic_l2_orders

    def _counting_sample(
        k: jax.Array,
        st: SimState,
        t: SimStaticTables,
        *,
        dropout_prob: float | jax.Array = 0.25,
    ) -> BotOrder:
        jax.debug.callback(lambda: runtime_calls.append(1))
        return orig_sample(k, st, t, dropout_prob=dropout_prob)

    monkeypatch.setattr(hd_mod, "sample_synthetic_l2_orders", _counting_sample)

    def _run(k: jax.Array, st: SimState, orders: BotOrder, pt: jax.Array, obs: jax.Array) -> tuple[BotOrder, jax.Array]:
        return _maybe_renew_l2_orders(
            k,
            st,
            orders,
            prev_tick=pt,
            final_obs=obs,
            tables=tables,
            base_obs_dim=base_obs_dim,
            dropout_prob=0.25,
            n_att=n_att,
            controlled_agent=0,
        )

    fn = jax.jit(_run) if use_jit else _run
    got_orders, got_obs = fn(key, next_state, prev_orders, prev_tick, final_obs)
    jax.effects_barrier()

    assert len(runtime_calls) == (0 if renew_case == "none" else 1)

    for got_leaf, ref_leaf in zip(jax.tree.leaves(got_orders), jax.tree.leaves(ref_orders), strict=True):
        np.testing.assert_array_equal(np.asarray(got_leaf), np.asarray(ref_leaf))
    np.testing.assert_array_equal(np.asarray(got_obs), np.asarray(ref_obs))


@pytest.mark.parametrize("case", ["all_routed", "mixed_free", "mixed_blocked", "no_sdf"])
@pytest.mark.parametrize("use_jit", [False, True])
def test_classify_route_distance_straight_line_cond_parity_and_skip(
    case: str,
    use_jit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_classify_route_distance_bm skips _straight_line_is_free_bm when all pairs are routed/same-area."""
    if case == "no_sdf":
        sdf: jax.Array | None = None
    elif case == "mixed_blocked":
        sdf = jnp.full((32, 32), -10.0, dtype=jnp.float32)
    else:
        sdf = jnp.full((32, 32), 20.0, dtype=jnp.float32)

    tables = _make_nav_tables(batch_size=2, hull_sdf_stand=sdf)
    pos_xy = jnp.asarray([[[32.0, 32.0], [160.0, 32.0]], [[32.0, 160.0], [160.0, 160.0]]], dtype=jnp.float32)
    cur_area = jnp.asarray([[0, 3], [1, 2]], dtype=jnp.int32)

    if case == "all_routed":
        # (0->3 walk_ok, 3->3 same_area, 1->0 walk_ok, 2->3 walk_ok)
        target_area = jnp.asarray([[3, 3], [0, 3]], dtype=jnp.int32)
        target_xy = jnp.asarray([[[160.0, 32.0], [165.0, 32.0]], [[32.0, 32.0], [160.0, 32.0]]], dtype=jnp.float32)
    else:
        # Pair (0, 0): 0 -> 4 (disconnected in walk_dist, 64u straight-line distance!)
        target_area = jnp.asarray([[4, 3], [0, 3]], dtype=jnp.int32)
        target_xy = jnp.asarray([[[96.0, 32.0], [165.0, 32.0]], [[32.0, 32.0], [160.0, 32.0]]], dtype=jnp.float32)

    runtime_calls: list[int] = []
    orig_free = hd_mod._straight_line_is_free_bm

    def _counting_free(
        p: jax.Array,
        ca: jax.Array,
        txy: jax.Array,
        ta: jax.Array,
        t: SimStaticTables,
    ) -> jax.Array:
        jax.debug.callback(lambda: runtime_calls.append(1))
        return orig_free(p, ca, txy, ta, t)

    monkeypatch.setattr(hd_mod, "_straight_line_is_free_bm", _counting_free)

    def _classify(
        p: jax.Array,
        ca: jax.Array,
        txy: jax.Array,
        ta: jax.Array,
        t: SimStaticTables,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return _classify_route_distance_bm(p, ca, txy, ta, t)

    fn = jax.jit(_classify) if use_jit else _classify
    route_dist, reachable, same_area, walk_ok, straight_free = fn(pos_xy, cur_area, target_xy, target_area, tables)
    jax.effects_barrier()

    expected_calls = 0 if case in ("all_routed", "no_sdf") else 1
    assert len(runtime_calls) == expected_calls

    # Verify exact expected straight_free values against unconditional _straight_line_is_free_bm.
    ref_free = (~same_area) & (~walk_ok) & orig_free(pos_xy, cur_area, target_xy, target_area, tables)
    np.testing.assert_array_equal(np.asarray(straight_free), np.asarray(ref_free))
    if case == "mixed_free":
        assert bool(straight_free[0, 0])
        assert bool(reachable[0, 0])
        assert float(route_dist[0, 0]) == pytest.approx(64.0, abs=1e-5)
    elif case in ("mixed_blocked", "no_sdf"):
        assert not bool(straight_free[0, 0])
        assert not bool(reachable[0, 0])
        assert float(route_dist[0, 0]) == 0.0


@pytest.mark.parametrize("n_att", [None, 2])
@pytest.mark.parametrize("use_jit", [False, True])
def test_precomputed_target_area_matches_default_and_skips_resolve(
    n_att: int | None,
    use_jit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing pre-resolved target_area to _l2_order_progress_reward/_order_route_progress is bit-exact."""
    batch_size, num_agents = 3, 4
    tables = _make_nav_tables(batch_size=batch_size, hull_sdf_stand=jnp.full((32, 32), 20.0, dtype=jnp.float32))
    prev_state, next_state = _make_states(batch_size=batch_size, num_agents=num_agents)
    target_xy = jnp.broadcast_to(jnp.asarray([160.0, 32.0], dtype=jnp.float32), (batch_size, num_agents, 2))
    orders = BotOrder(
        goal_kind=jnp.asarray(
            [
                [GOAL_MOVE, GOAL_TAKE, GOAL_HOLD, GOAL_LEAVE],
                [GOAL_HOLD, GOAL_LEAVE, GOAL_MOVE, GOAL_TAKE],
                [GOAL_TAKE, GOAL_MOVE, GOAL_LEAVE, GOAL_HOLD],
            ],
            dtype=jnp.int8,
        ),
        target_xy=target_xy,
        urgency=jnp.full((batch_size, num_agents), 0.75, dtype=jnp.float32),
        utility_intent=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        has_order=jnp.asarray([True, True, False], dtype=jnp.bool_),
    )

    ref_rew = _l2_order_progress_reward(
        prev_state,
        next_state,
        orders,
        tables=tables,
        n_att=n_att,
        controlled_agent=0,
    )
    if n_att is not None:
        pre_ta = _resolve_target_area_xy(orders.target_xy[:, :n_att, :], tables)
    else:
        pre_ta = _resolve_target_area_xy(orders.target_xy[:, :1, :], tables)[:, 0]

    resolve_calls = 0
    orig_resolve = hd_mod._resolve_target_area_xy

    def _counting_resolve(txy: jax.Array, t: SimStaticTables) -> jax.Array:
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(txy, t)

    if not use_jit:
        monkeypatch.setattr(hd_mod, "_resolve_target_area_xy", _counting_resolve)

    def _run(p: SimState, n: SimState, o: BotOrder, ta: jax.Array) -> jax.Array:
        return _l2_order_progress_reward(
            p,
            n,
            o,
            tables=tables,
            n_att=n_att,
            controlled_agent=0,
            target_area=ta,
        )

    fn = jax.jit(_run) if use_jit else _run
    got_rew = fn(prev_state, next_state, orders, pre_ta)

    if not use_jit:
        assert resolve_calls == 0
    np.testing.assert_array_equal(np.asarray(got_rew), np.asarray(ref_rew))

    # Also verify _order_route_progress directly with target_area.
    p_xy = prev_state.agents.pos[:, :2, :2] if n_att is not None else prev_state.agents.pos[:, 0, :2]
    n_xy = next_state.agents.pos[:, :2, :2] if n_att is not None else next_state.agents.pos[:, 0, :2]
    p_a = prev_state.agents.area_idx[:, :2] if n_att is not None else prev_state.agents.area_idx[:, 0]
    n_a = next_state.agents.area_idx[:, :2] if n_att is not None else next_state.agents.area_idx[:, 0]
    t_xy = orders.target_xy[:, :2, :] if n_att is not None else orders.target_xy[:, 0, :]
    ref_prog = _order_route_progress(p_xy, n_xy, p_a, n_a, t_xy, tables=tables, delta_clip=80.0)
    got_prog = _order_route_progress(p_xy, n_xy, p_a, n_a, t_xy, tables=tables, delta_clip=80.0, target_area=pre_ta)
    for g, r in zip(got_prog, ref_prog, strict=True):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(r))
