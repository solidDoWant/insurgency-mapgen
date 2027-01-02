"""Tests for compact sparse walk tables (walk_dist / walk_next) and heap trimming."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core._cuda_ballistics import _prepare_sight_table_buf
from mapgen.sim.core.adapters_shaping import _objective_nav_progress_per_agent
from mapgen.sim.core.exams_l0_multi_threat import _reset_multi_threat_scenarios
from mapgen.sim.core.exams_l0_spawn import (
    _broadcast_area_tables,
    _extract_walk_target_areas,
    _select_engagement_areas,
    _select_scattered_enemy_areas,
)
from mapgen.sim.core.hierarchy_directives import _smooth_route_distance_bm
from mapgen.sim.core.map_bridge import (
    compute_common_map_pad_target,
    map_spec_from_simmap,
    pad_sim_static_tables,
    pad_single_map_spec,
)
from mapgen.sim.core.map_bridge_nav import (
    DEFAULT_MAX_ALL_PAIRS_AREAS,
    DEFAULT_MIN_WALK_COLS,
    _compute_compact_walk_matrices,
    _compute_walk_matrices,
)
from mapgen.sim.core.scripted_policy import default_scripted_params, scripted_sim_action
from mapgen.sim.core.sight import _lookup_area_sight
from mapgen.sim.core.state import (
    NO_INDEX,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    SimStaticTables,
    is_packed_sight_table,
    lookup_sight_table,
    lookup_walk_dist,
    lookup_walk_next,
)
from mapgen.sim.core.step import build_obs_agents, build_obs_single, sim_reset
from mapgen.sim.core.step_waypoints import advance_waypoint_state
from mapgen.sim.map import (
    SimArea,
    SimEdge,
    SimMap,
    SimObjective,
    SimStage,
    SimZone,
    visibility_matrix,
)


def _make_chain_simmap(num_areas: int, *, map_name: str = "chain_test") -> SimMap:
    """Build a synthetic linear chain ``SimMap`` with ``num_areas`` walkable nav areas."""
    areas: list[SimArea] = []
    for i in range(num_areas):
        x0 = float(i * 128.0)
        x1 = x0 + 128.0
        y0 = 0.0
        y1 = 128.0
        corners = ((x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0))
        areas.append(
            SimArea(
                id=1000 + i,
                center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0),
                attributes=0,
                corners=corners,
                place=f"cell_{i}",
            )
        )
    edges: list[SimEdge] = []
    for i in range(num_areas - 1):
        edges.append(SimEdge(source=1000 + i, target=1001 + i, distance=128.0, seconds=0.8, kind="walk"))
        edges.append(SimEdge(source=1001 + i, target=1000 + i, distance=128.0, seconds=0.8, kind="walk"))

    area_ids = [a.id for a in areas]
    # Keep visibility compact to build fast: each area sees itself and neighbors within 4 hops.
    sees = {a.id: [areas[j].id for j in range(max(0, i - 4), min(num_areas, i + 5))] for i, a in enumerate(areas)}
    vis = visibility_matrix(area_ids, sees)

    mid = num_areas // 2
    end = num_areas - 1
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[mid].center, nav_areas=(areas[mid].id,)),
            attacker_spawn=SimZone(
                name="att0", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(areas[0].id,)
            ),
            defender_spawn=SimZone(
                name="def0", team=TEAM_INSURGENT, spawn_points=(areas[end].center,), nav_areas=(areas[end].id,)
            ),
        ),
        SimStage(
            index=1,
            objective=SimObjective(kind="cache", position=areas[end].center, nav_areas=(areas[end].id,)),
            attacker_spawn=SimZone(
                name="att1",
                team=TEAM_SECURITY,
                spawn_points=(areas[mid // 2].center,),
                nav_areas=(areas[mid // 2].id,),
            ),
            defender_spawn=SimZone(
                name="def1", team=TEAM_INSURGENT, spawn_points=(areas[end].center,), nav_areas=(areas[end].id,)
            ),
        ),
    )
    return SimMap(
        map_name=map_name,
        attacking_team=TEAM_SECURITY,
        areas=tuple(areas),
        edges=tuple(edges),
        stages=stages,
        visibility=vis,
    )


def _compactify_tables(tables: SimStaticTables, target_areas: list[int], *, walk_cols: int = 8) -> SimStaticTables:
    """Convert a dense ``SimStaticTables`` into an equivalent compact table for ``target_areas``."""
    area_cap = int(tables.area_centers.shape[-2])
    walk_next_np = np.asarray(tables.walk_next, dtype=np.int32)
    walk_dist_np = np.asarray(tables.walk_dist, dtype=np.float32)

    compact_next = np.full((area_cap, walk_cols), NO_INDEX, dtype=np.int32)
    compact_dist = np.full((area_cap, walk_cols), np.float32(np.inf), dtype=np.float32)
    wtc = np.full((area_cap,), NO_INDEX, dtype=np.int32)
    wta = np.full((walk_cols,), NO_INDEX, dtype=np.int32)
    for col, tgt in enumerate(target_areas):
        wtc[tgt] = np.int32(col)
        wta[col] = np.int32(tgt)
        compact_next[:, col] = walk_next_np[:, tgt]
        compact_dist[:, col] = walk_dist_np[:, tgt]

    return tables._replace(
        walk_next=jnp.asarray(compact_next, dtype=jnp.int32),
        walk_dist=jnp.asarray(compact_dist, dtype=jnp.float32),
        walk_target_col=jnp.asarray(wtc, dtype=jnp.int32),
        walk_target_areas=jnp.asarray(wta, dtype=jnp.int32),
    )


def test_lookup_walk_dense_vs_compact_exact_parity() -> None:
    """Dense and compact walk lookups agree exactly on routed targets, diagonal, unrouted, and OOB."""
    sim_map = _make_chain_simmap(12, map_name="chain_12")
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=8)
    dense_tables = spec.tables
    targets = [0, 3, 6, 11]
    compact_tables = _compactify_tables(dense_tables, targets, walk_cols=8)

    # Routed targets: 100% bit-exact for all sources (including padded area indices >= num_areas).
    area_cap = int(dense_tables.area_centers.shape[-2])
    src = jnp.arange(area_cap, dtype=jnp.int32)[:, None]
    dst_routed = jnp.asarray(targets, dtype=jnp.int32)[None, :]
    np.testing.assert_array_equal(
        np.asarray(lookup_walk_next(compact_tables, src, dst_routed)),
        np.asarray(lookup_walk_next(dense_tables, src, dst_routed)),
    )
    np.testing.assert_allclose(
        np.asarray(lookup_walk_dist(compact_tables, src, dst_routed)),
        np.asarray(lookup_walk_dist(dense_tables, src, dst_routed)),
        rtol=0.0,
        atol=0.0,
    )

    # Diagonal: valid areas return 0.0 / self; padded areas (>= num_areas) return inf / -1.
    diag = jnp.arange(area_cap, dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(lookup_walk_next(compact_tables, diag, diag)),
        np.asarray(lookup_walk_next(dense_tables, diag, diag)),
    )
    np.testing.assert_allclose(
        np.asarray(lookup_walk_dist(compact_tables, diag, diag)),
        np.asarray(lookup_walk_dist(dense_tables, diag, diag)),
        rtol=0.0,
        atol=0.0,
    )

    # Unrouted non-self target returns inf / NO_INDEX.
    unrouted_dst = jnp.asarray([2, 5, 8], dtype=jnp.int32)[None, :]
    src_other = jnp.asarray([0, 1, 9], dtype=jnp.int32)[:, None]
    got_dist = np.asarray(lookup_walk_dist(compact_tables, src_other, unrouted_dst))
    got_next = np.asarray(lookup_walk_next(compact_tables, src_other, unrouted_dst))
    assert np.all(np.isinf(got_dist))
    assert np.all(got_next == NO_INDEX)

    # Out-of-bounds indices return inf / NO_INDEX.
    oob = jnp.asarray([-1, area_cap, 999], dtype=jnp.int32)
    assert np.all(np.isinf(np.asarray(lookup_walk_dist(compact_tables, oob, jnp.zeros_like(oob)))))
    assert np.all(np.asarray(lookup_walk_next(compact_tables, jnp.zeros_like(oob), oob)) == NO_INDEX)


def test_compact_walk_tables_subsystem_parity() -> None:
    """Waypoints, obs, scripted policy, hierarchy directives, and nav shaping match dense tables."""
    sim_map = _make_chain_simmap(12, map_name="chain_subsys")
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=8)
    dense_tables = spec.tables
    targets = sorted(
        {
            0,
            3,
            6,
            11,
            *[int(x) for x in np.asarray(dense_tables.objective_area_idx).tolist() if int(x) >= 0],
        }
    )
    compact_tables = _compactify_tables(dense_tables, targets, walk_cols=8)

    key = jax.random.PRNGKey(7)
    state, _ = sim_reset(key, batch_size=2, config=spec.config, tables=dense_tables, rules=spec.rules)
    # Place agents on distinct nav areas.
    areas_ba = jnp.asarray([[0, 2, 8, 10], [1, 4, 9, 11]], dtype=jnp.int32)
    pos_ba = dense_tables.area_centers[areas_ba]
    state = state._replace(agents=state.agents._replace(area_idx=areas_ba, pos=pos_ba))

    # 1. Waypoints (vectorized + Pallas interpret mode)
    wp_dense = advance_waypoint_state(state.agents, dense_tables, state.objectives.stage, use_pallas=False)
    wp_compact = advance_waypoint_state(state.agents, compact_tables, state.objectives.stage, use_pallas=False)
    wp_compact_pl = advance_waypoint_state(
        state.agents, compact_tables, state.objectives.stage, use_pallas=True, pallas_interpret=True
    )
    np.testing.assert_array_equal(np.asarray(wp_compact.waypoint_area_idx), np.asarray(wp_dense.waypoint_area_idx))
    np.testing.assert_array_equal(np.asarray(wp_compact_pl.waypoint_area_idx), np.asarray(wp_dense.waypoint_area_idx))

    # 2. Waypoint obs + full obs (vectorized + Pallas interpret mode)
    obs_dense = build_obs_agents(state, spec.config, max_ticks=600, tables=dense_tables)
    obs_compact = build_obs_agents(state, spec.config, max_ticks=600, tables=compact_tables)
    np.testing.assert_allclose(np.asarray(obs_compact), np.asarray(obs_dense), rtol=0.0, atol=1e-6)

    obs0_dense = build_obs_single(state, spec.config, agent_idx=0, max_ticks=600, tables=dense_tables, use_pallas=False)
    obs0_compact = build_obs_single(
        state, spec.config, agent_idx=0, max_ticks=600, tables=compact_tables, use_pallas=False
    )
    obs0_compact_pl = build_obs_single(
        state, spec.config, agent_idx=0, max_ticks=600, tables=compact_tables, use_pallas=True, pallas_interpret=True
    )
    np.testing.assert_allclose(np.asarray(obs0_compact), np.asarray(obs0_dense), rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(obs0_compact_pl), np.asarray(obs0_dense), rtol=0.0, atol=1e-5)

    # 3. Hierarchy smooth route distance on routed targets
    assert dense_tables.objective_area_idx is not None
    tgt_area = jnp.broadcast_to(dense_tables.objective_area_idx[0], areas_ba.shape)
    tgt_xy = dense_tables.area_centers[tgt_area, :2]
    d_dense, r_dense = _smooth_route_distance_bm(pos_ba[..., :2], areas_ba, tgt_xy, tgt_area, dense_tables)
    d_compact, r_compact = _smooth_route_distance_bm(pos_ba[..., :2], areas_ba, tgt_xy, tgt_area, compact_tables)
    np.testing.assert_array_equal(np.asarray(r_compact), np.asarray(r_dense))
    np.testing.assert_allclose(np.asarray(d_compact), np.asarray(d_dense), rtol=0.0, atol=1e-6)

    # 4. Objective nav progress shaping
    next_areas_ba = jnp.asarray([[1, 3, 7, 9], [2, 5, 8, 10]], dtype=jnp.int32)
    next_state = state._replace(agents=state.agents._replace(area_idx=next_areas_ba))
    sh_dense = _objective_nav_progress_per_agent(state, next_state, dense_tables)
    sh_compact = _objective_nav_progress_per_agent(state, next_state, compact_tables)
    np.testing.assert_allclose(np.asarray(sh_compact), np.asarray(sh_dense), rtol=0.0, atol=1e-6)

    # 5. Scripted policy (vectorized + Pallas interpret mode)
    params_dense = default_scripted_params(dense_tables, spec.rules)
    params_compact = default_scripted_params(compact_tables, spec.rules)
    act_dense = scripted_sim_action(key, state, dense_tables, spec.config, params=params_dense, use_pallas=False)
    act_compact = scripted_sim_action(key, state, compact_tables, spec.config, params=params_compact, use_pallas=False)
    act_compact_pl = scripted_sim_action(
        key,
        state,
        compact_tables,
        spec.config,
        params=params_compact,
        use_pallas=True,
        pallas_interpret=True,
    )
    np.testing.assert_allclose(np.asarray(act_compact.move.move_xy), np.asarray(act_dense.move.move_xy), atol=1e-5)
    np.testing.assert_allclose(np.asarray(act_compact_pl.move.move_xy), np.asarray(act_compact.move.move_xy), atol=1e-5)


def test_compact_walk_tables_l0_combat_spawn() -> None:
    """L0 combat spawn selection works cleanly on compact walk tables."""
    sim_map = _make_chain_simmap(12, map_name="chain_spawn")
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=8)
    compact_tables = _compactify_tables(spec.tables, [0, 3, 6, 11], walk_cols=8)
    key = jax.random.PRNGKey(11)
    _c, _r, wd, av, sight_b = _broadcast_area_tables(compact_tables, batch_size=2)
    wta = _extract_walk_target_areas(compact_tables)
    ctrl_a, enemy_a = _select_engagement_areas(
        key, wd, av, sight_b, batch_size=2, lo=128.0, hi=1000.0, walk_target_areas=wta
    )
    sc_a = _select_scattered_enemy_areas(
        key,
        ctrl_a,
        wd,
        av,
        sight_b,
        batch_size=2,
        num_agents=4,
        lo=128.0,
        hi=1000.0,
        occluded_prob=0.25,
        long_range_prob=0.25,
        walk_target_areas=wta,
    )
    assert ctrl_a.shape == (2,)
    assert enemy_a.shape == (2,)
    assert sc_a.shape == (2, 4)
    assert np.all((np.asarray(enemy_a) >= 0) & (np.asarray(enemy_a) < 12))
    assert np.all((np.asarray(sc_a) >= 0) & (np.asarray(sc_a) < 12))


def test_sparse_large_map_uses_compact_walk_tables_and_low_memory() -> None:
    """A 600-area sparse map (> DEFAULT_MAX_ALL_PAIRS_AREAS) builds compact (1024, <=512) walk tables."""
    num_areas = 600
    assert num_areas > DEFAULT_MAX_ALL_PAIRS_AREAS
    sim_map = _make_chain_simmap(num_areas, map_name="chain_600")
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=8)
    tables = spec.tables

    assert spec.config.caps.areas == 1024
    assert tables.walk_target_col is not None
    assert tables.walk_target_areas is not None
    walk_cols = int(tables.walk_dist.shape[-1])
    assert tables.walk_dist.shape == (1024, walk_cols)
    assert tables.walk_next.shape == (1024, walk_cols)
    assert walk_cols <= 512
    assert walk_cols < spec.config.caps.areas
    assert tables.walk_target_col.shape == (1024,)
    assert tables.walk_target_areas.shape == (walk_cols,)

    # With extra_routed_order_areas=0, sparse maps bucket down to DEFAULT_MIN_WALK_COLS (64).
    spec_min = map_spec_from_simmap(sim_map, num_agents=4, num_rays=8, extra_routed_order_areas=0)
    assert spec_min.tables.walk_dist.shape == (1024, DEFAULT_MIN_WALK_COLS)
    assert spec_min.tables.walk_next.shape == (1024, DEFAULT_MIN_WALK_COLS)

    # Verify exact parity with dense _compute_walk_matrices on every routed target column.
    edge_src = np.asarray(tables.edge_src[: int(tables.num_edges)], dtype=np.int32)
    edge_dst = np.asarray(tables.edge_dst[: int(tables.num_edges)], dtype=np.int32)
    edge_dist = np.full((int(tables.num_edges),), np.float32(128.0), dtype=np.float32)
    routed_targets = [int(t) for t in np.asarray(tables.walk_target_areas).tolist() if int(t) >= 0]
    assert len(routed_targets) >= 3

    ref_next, ref_dist = _compute_walk_matrices(
        num_areas,
        edge_src,
        edge_dst,
        edge_dist,
        spec.config.caps.areas,
        max_all_pairs_areas=DEFAULT_MAX_ALL_PAIRS_AREAS,
        target_indices=routed_targets,
    )
    src = jnp.arange(num_areas, dtype=jnp.int32)[:, None]
    dst = jnp.asarray(routed_targets, dtype=jnp.int32)[None, :]
    np.testing.assert_array_equal(
        np.asarray(lookup_walk_next(tables, src, dst)),
        ref_next[:num_areas, routed_targets],
    )
    np.testing.assert_allclose(
        np.asarray(lookup_walk_dist(tables, src, dst)),
        ref_dist[:num_areas, routed_targets],
        rtol=0.0,
        atol=1e-5,
    )


def test_batched_and_padded_compact_walk_tables_across_maps() -> None:
    """CommonMapPadTarget pads compact+compact and dense+compact maps cleanly without dense blowup."""
    small_spec = map_spec_from_simmap(_make_chain_simmap(12, map_name="small_12"), num_agents=4, num_rays=8)
    large_spec = map_spec_from_simmap(
        _make_chain_simmap(300, map_name="large_300"), num_agents=4, num_rays=8, extra_routed_order_areas=0
    )

    assert small_spec.tables.walk_target_col is None
    assert large_spec.tables.walk_target_col is not None
    assert large_spec.tables.walk_dist.shape == (512, 64)

    # Compact + dense mix: walk_cols = max(16, 64) = 64 (NOT 512!).
    target = compute_common_map_pad_target([small_spec, large_spec], unify_rules=True)
    assert target.caps.areas == 512
    assert target.walk_cols == 64

    padded_small = pad_single_map_spec(small_spec, target)
    padded_large = pad_single_map_spec(large_spec, target)
    assert padded_small.tables.walk_dist.shape == (512, 64)
    assert padded_large.tables.walk_dist.shape == (512, 64)
    assert padded_small.tables.walk_target_col is not None
    assert padded_small.tables.walk_target_col.shape == (512,)
    assert padded_large.tables.walk_target_areas is not None
    assert padded_large.tables.walk_target_areas.shape == (64,)

    # Batched [B, N, K] lookup across stacked tables.
    assert small_spec.tables.objective_area_idx is not None
    assert large_spec.tables.objective_area_idx is not None
    batched_tables = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), padded_small.tables, padded_large.tables)
    src_b = jnp.asarray([[0, 2], [0, 10]], dtype=jnp.int32)
    dst_b = jnp.asarray(
        [
            [int(small_spec.tables.objective_area_idx[0]), int(small_spec.tables.objective_area_idx[1])],
            [int(large_spec.tables.objective_area_idx[0]), int(large_spec.tables.objective_area_idx[1])],
        ],
        dtype=jnp.int32,
    )
    got_d = np.asarray(lookup_walk_dist(batched_tables, src_b, dst_b))
    got_n = np.asarray(lookup_walk_next(batched_tables, src_b, dst_b))
    exp_d0 = np.asarray(lookup_walk_dist(small_spec.tables, src_b[0], dst_b[0]))
    exp_d1 = np.asarray(lookup_walk_dist(large_spec.tables, src_b[1], dst_b[1]))
    exp_n0 = np.asarray(lookup_walk_next(small_spec.tables, src_b[0], dst_b[0]))
    exp_n1 = np.asarray(lookup_walk_next(large_spec.tables, src_b[1], dst_b[1]))
    np.testing.assert_allclose(got_d[0], exp_d0, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(got_d[1], exp_d1, rtol=0.0, atol=1e-6)
    np.testing.assert_array_equal(got_n[0], exp_n0)
    np.testing.assert_array_equal(got_n[1], exp_n1)

    # Direct _compute_compact_walk_matrices bucketing check for > 64 targets.
    wn, wd, wtc, wta = _compute_compact_walk_matrices(
        300,
        np.arange(299, dtype=np.int32),
        np.arange(1, 300, dtype=np.int32),
        np.full((299,), np.float32(100.0), dtype=np.float32),
        512,
        target_indices=list(range(80)),
    )
    assert wn.shape == (512, 128)
    assert wd.shape == (512, 128)
    assert wtc.shape == (512,)
    assert wta.shape == (128,)
    # pad_sim_static_tables on compact-only target preserves compact width.
    t2 = pad_sim_static_tables(large_spec.tables, target)
    assert t2.walk_dist.shape == (512, 64)


def test_bitpacked_sight_table_parity_and_8x_memory_reduction() -> None:
    """Bit-packed uint8 sight_table matches dense bool[N, N] bit-for-bit and uses 8x less memory."""
    num_areas = 400
    sim_map = _make_chain_simmap(num_areas, map_name="chain_400_sight")
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=8)
    packed_sight = spec.tables.sight_table
    assert packed_sight is not None
    assert is_packed_sight_table(packed_sight)
    assert packed_sight.dtype == jnp.uint8
    assert packed_sight.shape == (512, 64)
    assert packed_sight.nbytes == 512 * 64
    assert packed_sight.nbytes * 8 == 512 * 512

    # Unpack dense reference and verify 100% bit-exact parity via lookup_sight_table, _lookup_area_sight,
    # _prepare_sight_table_buf (CUDA FFI mode 5/6), and L0 combat spawn selection.
    dense_sight = jnp.asarray(np.unpackbits(np.asarray(packed_sight), axis=1).view(np.bool_))
    dense_tables = spec.tables._replace(sight_table=dense_sight)

    src = jnp.arange(512, dtype=jnp.int32)[:, None]
    dst = jnp.arange(512, dtype=jnp.int32)[None, :]
    np.testing.assert_array_equal(
        np.asarray(lookup_sight_table(packed_sight, src, dst, area_cap=512)),
        np.asarray(dense_sight),
    )

    # _lookup_area_sight parity (2D and batched 3D)
    key = jax.random.PRNGKey(21)
    state, _ = sim_reset(key, batch_size=2, config=spec.config, tables=spec.tables, rules=spec.rules)
    areas_ba = jnp.asarray([[0, 2, 100, 399], [1, 5, 200, 398]], dtype=jnp.int32)
    agents = state.agents._replace(area_idx=areas_ba)
    np.testing.assert_array_equal(
        np.asarray(_lookup_area_sight(agents, spec.tables)),
        np.asarray(_lookup_area_sight(agents, dense_tables)),
    )
    batched_packed = spec.tables._replace(sight_table=jnp.stack([packed_sight, packed_sight], axis=0))
    batched_dense = dense_tables._replace(sight_table=jnp.stack([dense_sight, dense_sight], axis=0))
    np.testing.assert_array_equal(
        np.asarray(_lookup_area_sight(agents, batched_packed)),
        np.asarray(_lookup_area_sight(agents, batched_dense)),
    )

    # CUDA FFI sight_mode 5 (unbatched packed) and 6 (batched packed)
    mode_2d, cap_2d, row_bytes_2d, _, buf_2d, _ = _prepare_sight_table_buf(spec.tables)
    assert (mode_2d, cap_2d, row_bytes_2d, int(buf_2d.size)) == (5, 512, 64, 512 * 64)
    mode_3d, cap_3d, row_bytes_3d, _, buf_3d, _ = _prepare_sight_table_buf(batched_packed)
    assert (mode_3d, cap_3d, row_bytes_3d, int(buf_3d.size)) == (6, 512, 64, 2 * 512 * 64)

    # L0 combat spawn selection parity between packed and dense sight_table (including elevated_prob > 0)
    c_p, _r, wd_p, av_p, sb_p = _broadcast_area_tables(spec.tables, batch_size=2)
    _c_d, _r2, wd_d, av_d, sb_d = _broadcast_area_tables(dense_tables, batch_size=2)
    wta = _extract_walk_target_areas(spec.tables)
    az_elev = c_p[:1, :, 2].at[0, 0].set(48.0).at[0, 1].set(48.0)
    ctrl_p, enemy_p = _select_engagement_areas(
        key,
        wd_p,
        av_p,
        sb_p,
        batch_size=2,
        lo=128.0,
        hi=2000.0,
        elevated_prob=0.25,
        walk_target_areas=wta,
        area_z=az_elev,
    )
    ctrl_d, enemy_d = _select_engagement_areas(
        key,
        wd_d,
        av_d,
        sb_d,
        batch_size=2,
        lo=128.0,
        hi=2000.0,
        elevated_prob=0.25,
        walk_target_areas=wta,
        area_z=az_elev,
    )
    np.testing.assert_array_equal(np.asarray(ctrl_p), np.asarray(ctrl_d))
    np.testing.assert_array_equal(np.asarray(enemy_p), np.asarray(enemy_d))

    # Multi-threat scenario reset also works cleanly with compact walk tables + packed sight_table
    mt_state = _reset_multi_threat_scenarios(
        key,
        spec.tables,
        spec.config,
        spec.rules,
        batch_size=2,
        controlled_agent=0,
    )
    assert np.all(np.isfinite(np.asarray(mt_state.agents.pos)))


def test_trim_process_heap_smoke() -> None:
    """``trim_process_heap()`` runs cleanly without raising on all platforms."""
    common_path = Path(__file__).resolve().parents[2] / "scripts" / "train" / "_common.py"
    spec = importlib.util.spec_from_file_location("_train_common_for_trim_test", common_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        mod.trim_process_heap()
    finally:
        sys.modules.pop(spec.name, None)
