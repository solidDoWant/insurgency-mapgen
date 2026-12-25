"""Unit tests for pure-JAX perception, obscurants, and SDF sphere-traced ray rings."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.sight import (
    DEFAULT_FLASH_FULL_TICKS,
    DEFAULT_SDF_STEPS,
    bake_clearance_sdf,
    cast_ray_ring_sdf,
    step_perception,
)
from mapgen.sim.core.state import (
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
)


def _make_tables(
    *,
    num_areas: int = 4,
    area_cap: int = 64,
    sight_table: jax.Array | None = None,
    hull_sdf_stand: jax.Array | None = None,
    hull_grid: jax.Array | None = None,
) -> SimStaticTables:
    return SimStaticTables(
        area_centers=jnp.zeros((area_cap, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((256,), dtype=jnp.int32),
        edge_dst=jnp.zeros((256,), dtype=jnp.int32),
        edge_flags=jnp.zeros((256,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(num_areas),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        hull_grid=hull_grid,
        hull_sdf_stand=hull_sdf_stand,
        sight_table=sight_table,
    )


def _assert_no_float64(tree: object) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "dtype"):
            assert leaf.dtype != jnp.float64, f"unexpected float64 leaf with shape {leaf.shape}"


def test_bake_clearance_sdf_open_and_wall() -> None:
    grid = np.ones((32, 32), dtype=bool)
    grid[20:, :] = False
    cell_size = 16.0
    sdf = bake_clearance_sdf(grid, cell_size=cell_size)

    assert sdf.dtype == np.float32
    assert sdf.shape == (32, 32)
    # Cell 19 center sits 0.5 * cell_size from wall face at x = 20 * cell_size.
    assert sdf[19, 16] == pytest.approx(0.5 * cell_size, abs=1e-4)
    # Cell 10 center sits 9.5 * cell_size from wall face.
    assert sdf[10, 16] == pytest.approx(9.5 * cell_size, abs=1e-4)
    # Solid cell 20 sits -0.5 * cell_size inside wall.
    assert sdf[20, 16] == pytest.approx(-0.5 * cell_size, abs=1e-4)

    all_open = bake_clearance_sdf(np.ones((8, 8), dtype=bool), cell_size=16.0)
    assert np.all(all_open > 0.0)
    all_solid = bake_clearance_sdf(np.zeros((8, 8), dtype=bool), cell_size=16.0)
    assert np.all(all_solid < 0.0)


def test_cast_ray_ring_sdf_accuracy_and_open_corridor() -> None:
    # Corridor spanning x in [0, 64), y in [4, 28) (half-width 12 cells = 192u >> 48u).
    cell_size = 16.0
    grid = np.zeros((64, 32), dtype=bool)
    grid[:, 4:28] = True
    # Add a transverse wall at x = 35 cells (world x = 560.0).
    grid[35:, :] = False
    sdf = jnp.asarray(bake_clearance_sdf(grid, cell_size=cell_size))
    floor_grid = jnp.zeros((64, 32), dtype=jnp.float32)

    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    # Bot stands at (x=400, y=256) facing +X (yaw=0): exact distance to wall at x=560 is 160u.
    # Behind it (-X), corridor is open past max_range=384u.
    pos = jnp.asarray([400.0, 256.0, 0.0], dtype=jnp.float32)
    max_range = 384.0
    ring = cast_ray_ring_sdf(
        sdf,
        floor_grid,
        origin,
        cell_size,
        pos,
        jnp.float32(0.0),
        num_rays=4,
        max_range=max_range,
        steps=DEFAULT_SDF_STEPS,
    )
    assert ring.shape == (4, 3)
    assert ring.dtype == jnp.float32

    dist_front = float(ring[0, 0]) * max_range
    dist_back = float(ring[2, 0]) * max_range
    assert dist_front == pytest.approx(160.0, abs=2.0)
    assert dist_back == pytest.approx(max_range, abs=1.0)
    assert np.allclose(np.asarray(ring[:, 1]), 0.0, atol=1e-5)
    assert np.allclose(np.asarray(ring[:, 2]), 0.0, atol=1e-5)


def test_smoke_blocks_sight_between_agents() -> None:
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=False)
    state = init_empty_state(jax.random.PRNGKey(1), 1, caps)
    agents = state.agents._replace(
        pos=jnp.asarray([[[0.0, 0.0, 0.0], [400.0, 0.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 180.0]], dtype=jnp.float32),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
    )
    vis = jnp.ones((64, 64), dtype=jnp.bool_)
    tables = _make_tables(num_areas=2, sight_table=vis)

    # Clear sight first.
    clear_p = step_perception(
        jax.random.PRNGKey(2),
        agents,
        state.perception,
        state.world,
        tables,
        config,
        tick=jnp.asarray([1], dtype=jnp.int32),
    )
    assert bool(clear_p.sight_matrix[0, 0, 1])
    assert bool(clear_p.sight_matrix[0, 1, 0])
    np.testing.assert_allclose(np.asarray(clear_p.last_seen_pos[0, 0, 1]), [400.0, 0.0, 0.0])
    assert int(clear_p.last_seen_tick[0, 0, 1]) == 1

    # Drop an active smoke cloud centered on the sight line midpoint.
    smoked_world = state.world._replace(
        smoke_active=state.world.smoke_active.at[0, 0].set(True),
        smoke_pos=state.world.smoke_pos.at[0, 0].set(jnp.asarray([200.0, 0.0, 69.0], dtype=jnp.float32)),
        smoke_ttl=state.world.smoke_ttl.at[0, 0].set(jnp.int16(150)),
    )
    blocked_p = step_perception(
        jax.random.PRNGKey(3),
        agents,
        clear_p,
        smoked_world,
        tables,
        config,
        tick=jnp.asarray([2], dtype=jnp.int32),
    )
    assert not bool(blocked_p.sight_matrix[0, 0, 1])
    assert not bool(blocked_p.sight_matrix[0, 1, 0])
    # Memory retains previous sighting position and tick.
    np.testing.assert_allclose(np.asarray(blocked_p.last_seen_pos[0, 0, 1]), [400.0, 0.0, 0.0])
    assert int(blocked_p.last_seen_tick[0, 0, 1]) == 1


def test_flash_blind_deaf_suppression_and_fov() -> None:
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=False)
    state = init_empty_state(jax.random.PRNGKey(4), 1, caps)
    # Agent 0 faces +X (sees agent 1 at +400); agent 1 faces +X (away from agent 0).
    agents = state.agents._replace(
        pos=jnp.asarray([[[0.0, 0.0, 0.0], [400.0, 0.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 0.0]], dtype=jnp.float32),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
    )
    tables = _make_tables(num_areas=2, sight_table=jnp.ones((64, 64), dtype=jnp.bool_))

    p_fov = step_perception(
        jax.random.PRNGKey(5),
        agents,
        state.perception,
        state.world,
        tables,
        config,
        tick=jnp.asarray([3], dtype=jnp.int32),
    )
    assert bool(p_fov.sight_matrix[0, 0, 1])
    assert not bool(p_fov.sight_matrix[0, 1, 0])

    # Apply full flash blindness, deafness, and suppression to agent 0.
    impaired = p_fov._replace(
        blind_ticks=jnp.asarray([[DEFAULT_FLASH_FULL_TICKS + 5, 0]], dtype=jnp.int16),
        deaf_ticks=jnp.asarray([[10, 0]], dtype=jnp.int16),
        suppression=jnp.asarray([[50.0, 0.0]], dtype=jnp.float32),
    )
    p_blind = step_perception(
        jax.random.PRNGKey(6),
        agents,
        impaired,
        state.world,
        tables,
        config,
        tick=jnp.asarray([4], dtype=jnp.int32),
    )
    assert not bool(p_blind.sight_matrix[0, 0, 1])
    assert int(p_blind.blind_ticks[0, 0]) == DEFAULT_FLASH_FULL_TICKS + 4
    assert int(p_blind.deaf_ticks[0, 0]) == 9
    assert float(p_blind.suppression[0, 0]) < 50.0


def test_staggered_ray_refresh_jit_parity_and_no_callbacks() -> None:
    grid = np.ones((32, 32), dtype=bool)
    grid[25:, :] = False
    sdf = jnp.asarray(bake_clearance_sdf(grid, cell_size=16.0))
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=True)
    state = init_empty_state(jax.random.PRNGKey(7), 2, caps)
    agents = state.agents._replace(
        pos=jnp.broadcast_to(
            jnp.asarray([[200.0, 200.0, 0.0], [240.0, 200.0, 0.0]], dtype=jnp.float32)[None],
            (2, 2, 3),
        ).copy(),
        alive=jnp.ones((2, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((2, 2), dtype=jnp.bool_),
        area_idx=jnp.zeros((2, 2), dtype=jnp.int32),
    )
    tables = _make_tables(num_areas=2, hull_sdf_stand=sdf)
    key = jax.random.PRNGKey(8)
    tick = jnp.asarray([0, 1], dtype=jnp.int32)

    jaxpr = jax.make_jaxpr(
        lambda k, a, p, w: step_perception(k, a, p, w, tables, config, tick=tick, ray_refresh_stride=4, cell_size=16.0)
    )(key, agents, state.perception, state.world)
    text = str(jaxpr)
    assert "while" not in text
    assert "pure_callback" not in text
    assert "io_callback" not in text
    assert "float64" not in text

    fn_jit = jax.jit(
        lambda k, a, p, w: step_perception(k, a, p, w, tables, config, tick=tick, ray_refresh_stride=4, cell_size=16.0)
    )
    out_jit = fn_jit(key, agents, state.perception, state.world)
    with jax.disable_jit():
        out_eager = step_perception(
            key, agents, state.perception, state.world, tables, config, tick=tick, ray_refresh_stride=4, cell_size=16.0
        )

    _assert_no_float64(out_jit)
    for l_jit, l_eager in zip(jax.tree_util.tree_leaves(out_jit), jax.tree_util.tree_leaves(out_eager), strict=True):
        np.testing.assert_allclose(np.asarray(l_jit), np.asarray(l_eager), rtol=1e-5, atol=1e-5)

    # Staggered refresh updates slots matching tick % 4 only.
    lane0_nonzero = np.nonzero(np.asarray(out_jit.ray_ring[0, 0, :, 0]) > 0.0)[0]
    lane1_nonzero = np.nonzero(np.asarray(out_jit.ray_ring[1, 0, :, 0]) > 0.0)[0]
    np.testing.assert_array_equal(lane0_nonzero, np.asarray([0, 4, 8, 12]))
    np.testing.assert_array_equal(lane1_nonzero, np.asarray([1, 5, 9, 13]))
