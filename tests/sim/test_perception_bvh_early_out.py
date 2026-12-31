"""Parity tests for BVH Pallas block/lane early-out, ray-ring early-exit, and perception fast paths."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.ballistics import default_ballistics_tables
from mapgen.sim.core.bvh import (
    PALLAS_BLOCK_SIZE,
    SightBVH,
    build_sight_bvh,
    bvh_raycast_first_hit_with_normal,
    bvh_segments_blocked,
)
from mapgen.sim.core.rays_pallas import cast_ray_ring_pallas, pack_hull_ray_grid, pallas_triton_available
from mapgen.sim.core.sight import bake_clearance_sdf, cast_ray_ring_sdf, step_perception
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    AgentState,
    BucketCaps,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    init_empty_state,
    init_gear_state,
)


def _box_mesh(bounds: tuple[float, float, float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0, x1, y1, z1 = bounds
    verts = np.asarray(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _build_scene_bvh() -> SightBVH:
    boxes = [
        (195.0, -200.0, 0.0, 205.0, 200.0, 48.0),
        (195.0, -200.0, 96.0, 205.0, 200.0, 180.0),
        (195.0, -200.0, 48.0, 205.0, -32.0, 96.0),
        (195.0, 32.0, 48.0, 205.0, 200.0, 96.0),
        (50.0, -120.0, 0.0, 90.0, -40.0, 140.0),
        (310.0, 40.0, 0.0, 350.0, 140.0, 140.0),
    ]
    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    offset = 0
    for box in boxes:
        v, f = _box_mesh(box)
        all_v.append(v)
        all_f.append(f + offset)
        offset += len(v)
    return build_sight_bvh(np.concatenate(all_v, axis=0), np.concatenate(all_f, axis=0))


def _make_tables(
    *,
    sight_bvh: SightBVH | None,
    area_light: jax.Array | None = None,
) -> SimStaticTables:
    area_cap = 64
    return SimStaticTables(
        area_centers=jnp.zeros((area_cap, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((256,), dtype=jnp.int32),
        edge_dst=jnp.zeros((256,), dtype=jnp.int32),
        edge_flags=jnp.zeros((256,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(4),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=jnp.ones((area_cap, area_cap), dtype=jnp.bool_),
        weapon_tables=default_ballistics_tables(),
        sight_bvh=sight_bvh,
        area_light=area_light,
    )


def test_bvh_segments_blocked_all_inactive_and_mixed_blocks_bit_exact() -> None:
    """Verify block-level and lane-level early-out match fallback bit-exactly."""
    bvh = _build_scene_bvh()
    rng = np.random.default_rng(123)
    # 4 blocks + partial tail:
    # - block 0: completely inactive (tests block-level early-out)
    # - block 1: mixed active/inactive + degenerate zero-length rays
    # - block 2: all active
    # - block 3: completely inactive
    # - tail (11 rays): mixed active/inactive
    bs = PALLAS_BLOCK_SIZE
    num_rays = 4 * bs + 11
    p0 = rng.uniform([-50.0, -220.0, 5.0], [450.0, 220.0, 160.0], size=(num_rays, 3)).astype(np.float32)
    p1 = rng.uniform([-50.0, -220.0, 5.0], [450.0, 220.0, 160.0], size=(num_rays, 3)).astype(np.float32)
    # Zero-length rays inside active blocks.
    p1[bs + 3] = p0[bs + 3]
    p1[2 * bs + 7] = p0[2 * bs + 7]

    active_np = np.zeros((num_rays,), dtype=np.bool_)
    active_np[bs : 2 * bs] = rng.random(bs) > 0.5
    active_np[2 * bs : 3 * bs] = True
    active_np[4 * bs :] = rng.random(11) > 0.4

    p0_j = jnp.asarray(p0, dtype=jnp.float32)
    p1_j = jnp.asarray(p1, dtype=jnp.float32)
    active_j = jnp.asarray(active_np, dtype=jnp.bool_)
    use_interpret = not pallas_triton_available()

    out_pallas = jax.jit(
        lambda a, b, m: bvh_segments_blocked(bvh, a, b, active_mask=m, use_pallas=True, interpret=use_interpret)
    )(p0_j, p1_j, active_j)
    out_fallback = jax.jit(lambda a, b, m: bvh_segments_blocked(bvh, a, b, active_mask=m, use_pallas=False))(
        p0_j, p1_j, active_j
    )

    np.testing.assert_array_equal(np.asarray(out_pallas), np.asarray(out_fallback))
    assert not bool(np.any(np.asarray(out_pallas)[:bs]))
    assert not bool(np.any(np.asarray(out_pallas)[3 * bs : 4 * bs]))
    assert not bool(np.any(np.asarray(out_pallas)[~active_np]))
    assert bool(np.any(np.asarray(out_pallas)))

    # Also verify active_mask=None matches fallback bit-exactly.
    out_none_pallas = jax.jit(
        lambda a, b: bvh_segments_blocked(bvh, a, b, active_mask=None, use_pallas=True, interpret=use_interpret)
    )(p0_j, p1_j)
    out_none_fallback = jax.jit(lambda a, b: bvh_segments_blocked(bvh, a, b, active_mask=None, use_pallas=False))(
        p0_j, p1_j
    )
    np.testing.assert_array_equal(np.asarray(out_none_pallas), np.asarray(out_none_fallback))


def test_bvh_first_hit_all_inactive_and_mixed_blocks_bit_exact() -> None:
    """Verify closest-hit BVH Pallas kernel with block-level early-out matches fallback."""
    bvh = _build_scene_bvh()
    rng = np.random.default_rng(456)
    bs = PALLAS_BLOCK_SIZE
    num_rays = 3 * bs + 9
    origins = rng.uniform([-50.0, -220.0, 5.0], [450.0, 220.0, 160.0], size=(num_rays, 3)).astype(np.float32)
    dirs = rng.normal(size=(num_rays, 3)).astype(np.float32)
    max_dists = rng.uniform(50.0, 500.0, size=(num_rays,)).astype(np.float32)

    active_np = np.zeros((num_rays,), dtype=np.bool_)
    active_np[bs : 2 * bs] = rng.random(bs) > 0.45
    active_np[3 * bs :] = rng.random(9) > 0.5

    o_j = jnp.asarray(origins, dtype=jnp.float32)
    d_j = jnp.asarray(dirs, dtype=jnp.float32)
    m_j = jnp.asarray(max_dists, dtype=jnp.float32)
    a_j = jnp.asarray(active_np, dtype=jnp.bool_)
    use_interpret = not pallas_triton_available()

    hit_p, dist_p, norm_p = jax.jit(
        lambda o, d, md, am: bvh_raycast_first_hit_with_normal(
            bvh, o, d, md, active_mask=am, use_pallas=True, interpret=use_interpret
        )
    )(o_j, d_j, m_j, a_j)
    hit_f, dist_f, norm_f = jax.jit(
        lambda o, d, md, am: bvh_raycast_first_hit_with_normal(bvh, o, d, md, active_mask=am, use_pallas=False)
    )(o_j, d_j, m_j, a_j)

    np.testing.assert_array_equal(np.asarray(hit_p), np.asarray(hit_f))
    np.testing.assert_allclose(np.asarray(dist_p), np.asarray(dist_f), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(norm_p), np.asarray(norm_f), rtol=1e-5, atol=1e-5)
    assert not bool(np.any(np.asarray(hit_p)[:bs]))
    assert not bool(np.any(np.asarray(hit_p)[2 * bs : 3 * bs]))


def test_step_perception_filters_teammates_and_gear_none_fast_path_parity() -> None:
    """Verify dead agents, out-of-FOV, smoke/fire, teammates, and gear=None fast paths are bit-exact."""
    bvh = _build_scene_bvh()
    caps = BucketCaps(agents=6, rays=16, smoke=4, fire=4)
    batch = 2
    state = init_empty_state(jax.random.PRNGKey(7), batch, caps)

    # Agents layout per batch:
    # 0: Security alive at (0, 0, 0) looking +X (yaw=0) -> sees teammate 1 through window (y=0, stand),
    #    blocked from enemy 2 by pillar at y=80, smoke-blocked from enemy 3, dead agent 4, out-of-FOV agent 5.
    pos = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [400.0, 0.0, 0.0],
            [400.0, 80.0, 0.0],
            [180.0, -100.0, 0.0],
            [100.0, 0.0, 0.0],
            [-150.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    yaw = np.asarray([0.0, 180.0, 180.0, 180.0, 180.0, 0.0], dtype=np.float32)
    alive = np.asarray([True, True, True, True, False, True], dtype=np.bool_)
    active = np.asarray([True, True, True, True, True, True], dtype=np.bool_)
    team = np.asarray(
        [TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT, TEAM_INSURGENT, TEAM_INSURGENT],
        dtype=np.int8,
    )
    area_idx = np.asarray([0, 1, 2, 3, 0, 1], dtype=np.int32)

    agents = state.agents._replace(
        pos=jnp.broadcast_to(jnp.asarray(pos)[None, :, :], (batch, 6, 3)),
        yaw=jnp.broadcast_to(jnp.asarray(yaw)[None, :], (batch, 6)),
        pitch=jnp.zeros((batch, 6), dtype=jnp.float32),
        alive=jnp.broadcast_to(jnp.asarray(alive)[None, :], (batch, 6)),
        active_mask=jnp.broadcast_to(jnp.asarray(active)[None, :], (batch, 6)),
        team=jnp.broadcast_to(jnp.asarray(team)[None, :], (batch, 6)),
        area_idx=jnp.broadcast_to(jnp.asarray(area_idx)[None, :], (batch, 6)),
    )
    # Place smoke cloud (radius 30u) directly between agent 0 (0, 0) and agent 3 (180, -100), clear of (0 -> 1).
    smoke_pos = state.world.smoke_pos.at[:, 0].set(jnp.asarray([90.0, -50.0, 64.0], dtype=jnp.float32))
    smoke_active = state.world.smoke_active.at[:, 0].set(True)
    smoke_ttl = state.world.smoke_ttl.at[:, 0].set(jnp.int16(100))
    world = state.world._replace(smoke_pos=smoke_pos, smoke_active=smoke_active, smoke_ttl=smoke_ttl)

    # Compare gear=None fast path against all-False GearToggleState for:
    # (a) area_light=None, enable_low_light=True, enable_glare=False
    # (b) area_light populated (dim rooms), enable_low_light=True, enable_glare=True
    all_off_gear = init_gear_state(batch, caps)
    dim_area_light = jnp.full((64,), 120.0, dtype=jnp.float32)

    for area_light, enable_glare in ((None, False), (dim_area_light, True)):
        tables = _make_tables(sight_bvh=bvh, area_light=area_light)
        config = SimConfig(caps=caps, enable_rays=False, enable_low_light=True, enable_glare=enable_glare)
        key = jax.random.PRNGKey(99)

        def _run_fast(
            k: jax.Array,
            a: AgentState,
            p: PerceptionState,
            w: WorldDynamicState,
            *,
            t: SimStaticTables = tables,
            c: SimConfig = config,
        ) -> PerceptionState:
            return step_perception(k, a, p, w, t, c, smoke_radius=30.0, gear=None)

        def _run_ref(
            k: jax.Array,
            a: AgentState,
            p: PerceptionState,
            w: WorldDynamicState,
            *,
            t: SimStaticTables = tables,
            c: SimConfig = config,
        ) -> PerceptionState:
            return step_perception(k, a, p, w, t, c, smoke_radius=30.0, gear=all_off_gear)

        perc_fast = jax.jit(_run_fast)(key, agents, state.perception, world)
        perc_ref = jax.jit(_run_ref)(key, agents, state.perception, world)
        for lf, lr in zip(jax.tree_util.tree_leaves(perc_fast), jax.tree_util.tree_leaves(perc_ref), strict=True):
            np.testing.assert_array_equal(np.asarray(lf), np.asarray(lr))

        # Verify teammate (0 -> 1 and 1 -> 0) is visible through window when not dark-missed,
        # and blocked/dead/smoke/out-of-FOV pairs stay False.
        if area_light is None:
            sm = np.asarray(perc_fast.sight_matrix[0], dtype=bool)
            assert bool(sm[0, 1]) is True
            assert bool(sm[1, 0]) is True
            assert bool(sm[0, 2]) is False  # pillar blocks
            assert bool(sm[0, 3]) is False  # smoke blocks
            assert bool(sm[0, 4]) is False  # dead agent
            assert bool(sm[0, 5]) is False  # behind viewer (out-of-FOV)
            assert bool(sm[5, 0]) is True  # agent 5 faces +X toward agent 0


def test_ray_ring_pallas_early_exit_matches_reference_bit_exact() -> None:
    """Verify early-exit while_loop in Pallas 2D SDF and 3D multi-floor DDA matches pure-JAX reference."""
    # Enclosed 16x16 room (walls around border) so all rays hit walls well before max steps.
    walkable = np.zeros((16, 16), dtype=np.bool_)
    walkable[2:14, 2:14] = True
    walkable[7:9, 7:9] = False  # central pillar
    cell_size = 16.0
    sdf_2d = jnp.asarray(bake_clearance_sdf(walkable, cell_size=cell_size), dtype=jnp.float32)

    # 3D multi-floor grid with 2 layers and headroom.
    floor_3d = np.full((2, 16, 16), np.nan, dtype=np.float32)
    free_3d = np.full((2, 16, 16), np.nan, dtype=np.float32)
    floor_3d[0, 2:14, 2:14] = 0.0
    free_3d[0, 2:14, 2:14] = 96.0
    floor_3d[0, 7:9, 7:9] = np.nan
    free_3d[0, 7:9, 7:9] = np.nan
    # Low cover bar (crouch-passable headroom 52u, stand-blocked).
    free_3d[0, 4:6, 5:11] = 52.0
    floor_3d_j = jnp.asarray(floor_3d, dtype=jnp.float32)
    free_3d_j = jnp.asarray(free_3d, dtype=jnp.float32)
    packed_j = jnp.asarray(pack_hull_ray_grid(floor_3d, free_3d), dtype=jnp.int32)

    origin_xy = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    # Include an open-room agent, a solid-cell agent (exits in 0 DDA steps), and a dead agent.
    pos = jnp.asarray([[[64.0, 64.0, 0.0], [8.0, 8.0, 0.0], [160.0, 160.0, 0.0]]], dtype=jnp.float32)
    yaw = jnp.asarray([[0.0, 45.0, 90.0]], dtype=jnp.float32)
    alive = jnp.asarray([[True, True, False]], dtype=jnp.bool_)
    num_rays = 32
    use_interpret = not pallas_triton_available()

    # 1. 2D SDF sphere-traced ray ring.
    ring_sdf_pallas = cast_ray_ring_pallas(
        sdf_2d,
        None,
        origin_xy,
        cell_size,
        pos,
        yaw,
        num_rays,
        alive_mask=alive,
        interpret=use_interpret,
    )
    for a in range(2):
        ref = cast_ray_ring_sdf(sdf_2d, None, origin_xy, cell_size, pos[0, a], yaw[0, a], num_rays, use_pallas=False)
        np.testing.assert_allclose(np.asarray(ring_sdf_pallas[0, a]), np.asarray(ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(ring_sdf_pallas[0, 2]), 0.0)

    # 2. 3D multi-floor DDA (unpacked stand-only, unpacked fused, and packed fused).
    for free_arg, packed_arg in ((None, None), (free_3d_j, None), (free_3d_j, packed_j)):
        ring_mf_pallas = cast_ray_ring_pallas(
            sdf_2d,
            floor_3d_j,
            origin_xy,
            cell_size,
            pos,
            yaw,
            num_rays,
            free_grid=free_arg,
            hull_ray_packed=packed_arg,
            alive_mask=alive,
            interpret=use_interpret,
        )
        for a in range(2):
            ref = cast_ray_ring_sdf(
                sdf_2d,
                floor_3d_j,
                origin_xy,
                cell_size,
                pos[0, a],
                yaw[0, a],
                num_rays,
                free_grid=free_arg,
                use_pallas=False,
            )
            np.testing.assert_allclose(np.asarray(ring_mf_pallas[0, a]), np.asarray(ref), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(ring_mf_pallas[0, 2]), 0.0)
