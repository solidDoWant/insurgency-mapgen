"""Unit tests for pure-JAX perception, obscurants, and SDF sphere-traced ray rings."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import RAY_KINDS as CORE_RAY_KINDS
from mapgen.sim.core import RayKind as CoreRayKind
from mapgen.sim.core import ray_open as core_ray_open
from mapgen.sim.core.adapters import FLAT_ACTION_DIM, make_level0_env, make_level2_env
from mapgen.sim.core.exams_eval import _BASELINE_IDLE, _BASELINE_SCRIPTED, _exam_reset_scripted_mask
from mapgen.sim.core.scripted_policy import is_scripted_npc_policy, scripted_sim_action
from mapgen.sim.core.sight import (
    DEFAULT_FLASH_FULL_TICKS,
    DEFAULT_SDF_STEPS,
    FOLIAGE_SCRIPTED_RANGE,
    LONG_LINE_RANGE,
    RAY_KINDS,
    RayKind,
    bake_clearance_sdf,
    cast_ray_ring_sdf,
    geometric_los_pairs,
    ray_open,
    step_perception,
)
from mapgen.sim.core.state import (
    STANCE_CROUCH,
    STANCE_STAND,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step import sim_step
from mapgen.sim.core.step_actions import idle_sim_action


def _make_tables(
    *,
    num_areas: int = 4,
    area_cap: int = 64,
    sight_table: jax.Array | None = None,
    hull_sdf_stand: jax.Array | None = None,
    hull_grid: jax.Array | None = None,
    foliage_spheres: jax.Array | None = None,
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
        foliage_spheres=foliage_spheres,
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


def test_npc_ray_refresh_stride_and_full_refresh_mask() -> None:
    """Controlled agents refresh all rays while NPCs stagger at npc_ray_refresh_stride."""
    grid = np.ones((32, 32), dtype=bool)
    grid[25:, :] = False
    sdf = jnp.asarray(bake_clearance_sdf(grid, cell_size=16.0))
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=True, npc_ray_refresh_stride=4)
    state = init_empty_state(jax.random.PRNGKey(11), 2, caps)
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
    key = jax.random.PRNGKey(12)
    tick = jnp.asarray([0, 1], dtype=jnp.int32)
    full_mask = jnp.asarray([[True, False], [False, True]], dtype=jnp.bool_)

    out = jax.jit(
        lambda k, a, p, w, fm: step_perception(
            k, a, p, w, tables, config, tick=tick, full_refresh_mask=fm, cell_size=16.0
        )
    )(key, agents, state.perception, state.world, full_mask)

    # Controlled agents (lane 0 agent 0, lane 1 agent 1) get all 16 rays refreshed.
    assert np.all(np.asarray(out.ray_ring[0, 0, :, 0]) > 0.0)
    assert np.all(np.asarray(out.ray_ring[1, 1, :, 0]) > 0.0)
    # NPC agents (lane 0 agent 1, lane 1 agent 0) only refresh tick % 4 slots.
    np.testing.assert_array_equal(np.nonzero(np.asarray(out.ray_ring[0, 1, :, 0]) > 0.0)[0], np.asarray([0, 4, 8, 12]))
    np.testing.assert_array_equal(np.nonzero(np.asarray(out.ray_ring[1, 0, :, 0]) > 0.0)[0], np.asarray([1, 5, 9, 13]))

    # Without full_refresh_mask, npc_ray_refresh_stride safely stays at full refresh (stride=1).
    out_unmasked = step_perception(
        key, agents, state.perception, state.world, tables, config, tick=tick, cell_size=16.0
    )
    assert np.all(np.asarray(out_unmasked.ray_ring[:, :, :, 0]) > 0.0)

    # SimConfig rejects non-power-of-2 strides.
    with pytest.raises(ValueError, match="ray_refresh_stride"):
        SimConfig(caps=caps, ray_refresh_stride=3)
    with pytest.raises(ValueError, match="npc_ray_refresh_stride"):
        SimConfig(caps=caps, npc_ray_refresh_stride=0)


def test_ray_open_requires_valid_keyword_kind_and_exports_match() -> None:
    assert CORE_RAY_KINDS == RAY_KINDS
    assert core_ray_open is ray_open
    assert CoreRayKind is RayKind
    assert RAY_KINDS == ("view", "walk", "bullet", "blast", "thing", "sound")

    sdf = jnp.asarray(bake_clearance_sdf(np.ones((16, 16), dtype=bool), cell_size=16.0))
    start = jnp.asarray([32.0, 128.0], dtype=jnp.float32)
    end = jnp.asarray([192.0, 128.0], dtype=jnp.float32)

    with pytest.raises(TypeError):
        ray_open(sdf, start, end)  # ty: ignore[missing-argument]

    with pytest.raises(ValueError, match="Unknown ray kind"):
        ray_open(sdf, start, end, kind="invalid")  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="cell_size must be > 0"):
        ray_open(sdf, start, end, kind="view", cell_size=0.0)

    bad_mask = jnp.zeros((8, 8), dtype=jnp.bool_)
    with pytest.raises(ValueError, match="glass_mask shape"):
        ray_open(sdf, start, end, kind="blast", glass_mask=bad_mask)
    with pytest.raises(ValueError, match="grate_mask shape"):
        ray_open(sdf, start, end, kind="thing", grate_mask=bad_mask)


@pytest.mark.parametrize(
    ("kind", "passes_wall", "passes_glass", "passes_grate"),
    [
        ("view", False, True, True),
        ("walk", False, False, False),
        ("bullet", False, False, True),
        ("blast", False, False, True),
        ("thing", False, False, False),
        ("sound", False, False, True),
    ],
)
def test_ray_open_respects_wall_glass_and_grate_masks_per_kind(
    kind: RayKind,
    passes_wall: bool,
    passes_glass: bool,
    passes_grate: bool,
) -> None:
    cell_size = 16.0
    shape = (24, 16)
    open_grid = np.ones(shape, dtype=bool)
    wall_grid = open_grid.copy()
    wall_grid[12, :] = False

    sdf_open = jnp.asarray(bake_clearance_sdf(open_grid, cell_size=cell_size))
    sdf_wall = jnp.asarray(bake_clearance_sdf(wall_grid, cell_size=cell_size))
    glass_mask = jnp.zeros(shape, dtype=jnp.bool_).at[12, :].set(True)
    grate_mask = jnp.zeros(shape, dtype=jnp.bool_).at[12, :].set(True)
    empty_mask = jnp.zeros(shape, dtype=jnp.bool_)

    # Endpoints sit well inside open space on opposite sides of x = 12 cells.
    start = jnp.asarray([48.0, 128.0], dtype=jnp.float32)
    end = jnp.asarray([336.0, 128.0], dtype=jnp.float32)

    fn_jit = jax.jit(
        lambda sdf, g, r: ray_open(sdf, start, end, kind=kind, cell_size=cell_size, glass_mask=g, grate_mask=r)
    )
    assert bool(fn_jit(sdf_open, empty_mask, empty_mask)) is True
    assert bool(fn_jit(sdf_wall, empty_mask, empty_mask)) is passes_wall
    assert bool(fn_jit(sdf_open, glass_mask, empty_mask)) is passes_glass
    assert bool(fn_jit(sdf_open, empty_mask, grate_mask)) is passes_grate

    if kind in {"view", "thing"}:
        with jax.disable_jit():
            assert bool(ray_open(sdf_open, start, end, kind=kind, cell_size=cell_size, glass_mask=glass_mask)) is (
                passes_glass
            )
            assert bool(ray_open(sdf_open, start, end, kind=kind, cell_size=cell_size, grate_mask=grate_mask)) is (
                passes_grate
            )


def test_ray_open_walk_hull_clearance_and_batched_endpoints() -> None:
    cell_size = 16.0
    # Two horizontal corridors: y=3 (1 cell = 16u wide) and y=9..12 (3 cells = 48u wide).
    grid = np.zeros((32, 16), dtype=bool)
    grid[2:30, 3] = True
    grid[2:30, 9:12] = True
    sdf = jnp.asarray(bake_clearance_sdf(grid, cell_size=cell_size))

    narrow_y = 3.5 * cell_size
    wide_y = 10.5 * cell_size
    starts = jnp.asarray([[64.0, narrow_y, 0.0], [64.0, wide_y, 0.0]], dtype=jnp.float32)
    ends = jnp.asarray([[448.0, narrow_y, 0.0], [448.0, wide_y, 0.0]], dtype=jnp.float32)

    view_out = jax.jit(lambda s, a, b: ray_open(s, a, b, kind="view", cell_size=cell_size))(sdf, starts, ends)
    walk_out = jax.jit(lambda s, a, b: ray_open(s, a, b, kind="walk", cell_size=cell_size))(sdf, starts, ends)

    np.testing.assert_array_equal(np.asarray(view_out), np.asarray([True, True]))
    np.testing.assert_array_equal(np.asarray(walk_out), np.asarray([False, True]))
    assert view_out.dtype == jnp.bool_
    assert walk_out.dtype == jnp.bool_

    # Zero-length rays reflect local clearance.
    zero_open = bool(ray_open(sdf, starts[1], starts[1], kind="view", cell_size=cell_size))
    solid_pt = jnp.asarray([48.0, 0.0], dtype=jnp.float32)
    zero_solid = bool(ray_open(sdf, solid_pt, solid_pt, kind="view", cell_size=cell_size))
    assert zero_open is True
    assert zero_solid is False


def test_long_line_corridors_and_grazing_walls_jit_and_eager() -> None:
    cell_size = 16.0
    width = 180  # 2880u long.
    height = 24
    # Three isolated corridors:
    # - 1-cell wide (16u) at y=3
    # - 2-cell wide (32u) at y=8..10
    # - 4-cell wide (64u) at y=15..19
    grid = np.zeros((width, height), dtype=bool)
    grid[2 : width - 2, 3] = True
    grid[2 : width - 2, 8:10] = True
    grid[2 : width - 2, 15:19] = True
    sdf = jnp.asarray(bake_clearance_sdf(grid, cell_size=cell_size))

    # Clear spans from 800u to 2500u across narrow corridors and grazing a wall at +0.25u/+1.0u.
    lengths = [850.0, 1200.0, 1800.0, 2500.0]
    start_x = 64.0
    starts_list: list[list[float]] = []
    ends_list: list[list[float]] = []
    for length in lengths:
        for y in (
            3.5 * cell_size,  # 1-cell center
            9.0 * cell_size,  # 2-cell center
            17.0 * cell_size,  # 4-cell center
            15.0 * cell_size + 0.25,  # grazing 0.25u off wall
            19.0 * cell_size - 1.0,  # grazing 1.0u off wall
        ):
            starts_list.append([start_x, y])
            ends_list.append([start_x + length, y])

    starts = jnp.asarray(starts_list, dtype=jnp.float32)
    ends = jnp.asarray(ends_list, dtype=jnp.float32)

    # Confirm the legacy fixed 8-step budget falsely blocks most long narrow lines.
    legacy_open = jax.jit(lambda s, a, b: ray_open(s, a, b, kind="view", cell_size=cell_size, steps=DEFAULT_SDF_STEPS))(
        sdf, starts, ends
    )
    legacy_false_block_rate = 1.0 - float(np.mean(np.asarray(legacy_open)))
    assert legacy_false_block_rate > 0.7

    # Adaptive pure-JAX long-line tracing passes all clear corridors and grazing lines.
    jaxpr = jax.make_jaxpr(lambda s, a, b: ray_open(s, a, b, kind="view", cell_size=cell_size))(sdf, starts, ends)
    text = str(jaxpr)
    assert "while" not in text
    assert "pure_callback" not in text
    assert "io_callback" not in text
    assert "float64" not in text

    adaptive_jit = jax.jit(lambda s, a, b: ray_open(s, a, b, kind="view", cell_size=cell_size))(sdf, starts, ends)
    with jax.disable_jit():
        adaptive_eager = ray_open(sdf, starts, ends, kind="view", cell_size=cell_size)

    np.testing.assert_array_equal(np.asarray(adaptive_jit), np.asarray(adaptive_eager))
    assert float(np.mean(np.asarray(adaptive_jit))) == 1.0

    # A single 1-cell transverse wall in the middle must still block every corridor.
    blocked_grid = grid.copy()
    blocked_grid[90, :] = False
    sdf_blocked = jnp.asarray(bake_clearance_sdf(blocked_grid, cell_size=cell_size))
    blocked_out = jax.jit(lambda s, a, b: ray_open(s, a, b, kind="view", cell_size=cell_size))(
        sdf_blocked,
        jnp.asarray([[64.0, 3.5 * cell_size], [64.0, 9.0 * cell_size], [64.0, 17.0 * cell_size]], dtype=jnp.float32),
        jnp.asarray(
            [[2564.0, 3.5 * cell_size], [2564.0, 9.0 * cell_size], [2564.0, 17.0 * cell_size]], dtype=jnp.float32
        ),
    )
    np.testing.assert_array_equal(np.asarray(blocked_out), np.asarray([False, False, False]))


def test_long_line_cast_ray_ring_sdf_reaches_2500u() -> None:
    cell_size = 16.0
    width = 180
    height = 16
    grid = np.zeros((width, height), dtype=bool)
    grid[2 : width - 2, 6:10] = True  # 4-cell (64u) corridor
    sdf = jnp.asarray(bake_clearance_sdf(grid, cell_size=cell_size))
    floor_grid = jnp.zeros((width, height), dtype=jnp.float32)
    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    pos = jnp.asarray([64.0, 8.0 * cell_size, 0.0], dtype=jnp.float32)
    max_range = 2500.0
    assert max_range > LONG_LINE_RANGE

    # With fixed 8 steps, the 64u corridor stops far short of 2500u.
    short_ring = cast_ray_ring_sdf(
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
    assert float(short_ring[0, 0]) * max_range < 500.0

    # Adaptive default tracing reaches full 2500u under both JIT and eager mode.
    long_jit = jax.jit(
        lambda s, fl, p: cast_ray_ring_sdf(
            s, fl, origin, cell_size, p, jnp.float32(0.0), num_rays=4, max_range=max_range
        )
    )(sdf, floor_grid, pos)
    with jax.disable_jit():
        long_eager = cast_ray_ring_sdf(
            sdf, floor_grid, origin, cell_size, pos, jnp.float32(0.0), num_rays=4, max_range=max_range
        )
    assert float(long_jit[0, 0]) * max_range == pytest.approx(max_range, abs=1.0)
    np.testing.assert_allclose(np.asarray(long_jit), np.asarray(long_eager), atol=1e-5, rtol=1e-5)


def test_ray_open_dda_catches_diagonal_thin_glass_and_grate() -> None:
    cell_size = 16.0
    shape = (32, 32)
    sdf_open = jnp.asarray(bake_clearance_sdf(np.ones(shape, dtype=bool), cell_size=cell_size))
    diag_mask = jnp.zeros(shape, dtype=jnp.bool_).at[np.arange(shape[0]), shape[1] - 1 - np.arange(shape[0])].set(True)
    start = jnp.asarray([32.0, 32.0], dtype=jnp.float32)
    end = jnp.asarray([464.0, 464.0], dtype=jnp.float32)

    assert bool(ray_open(sdf_open, start, end, kind="view", cell_size=cell_size, glass_mask=diag_mask)) is True
    assert bool(ray_open(sdf_open, start, end, kind="blast", cell_size=cell_size, glass_mask=diag_mask)) is False
    assert bool(ray_open(sdf_open, start, end, kind="bullet", cell_size=cell_size, grate_mask=diag_mask)) is True
    assert bool(ray_open(sdf_open, start, end, kind="thing", cell_size=cell_size, grate_mask=diag_mask)) is False


@pytest.mark.parametrize("sep", [200.0, 240.0, 260.0, 400.0])
def test_foliage_bush100small_visible_standing_and_hidden_crouching(sep: float) -> None:
    """A standing player behind a low bush100small (center z=28.05, r=39.51, top 67.56u < 69u) stays visible."""
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=False)
    state = init_empty_state(jax.random.PRNGKey(10), 1, caps)
    vis = jnp.ones((64, 64), dtype=jnp.bool_)
    # Real upright bush100small ball parameters relative to its origin on level ground.
    bush_small = jnp.asarray([[0.5 * sep, 0.0, 28.05, 39.51]], dtype=jnp.float32)
    tables = _make_tables(num_areas=2, sight_table=vis, foliage_spheres=bush_small)

    standing_agents = state.agents._replace(
        pos=jnp.asarray([[[0.0, 0.0, 0.0], [sep, 0.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 180.0]], dtype=jnp.float32),
        stance=jnp.full((1, 2), STANCE_STAND, dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
    )
    perc_stand = step_perception(
        jax.random.PRNGKey(11),
        standing_agents,
        state.perception,
        state.world,
        tables,
        config,
        tick=jnp.asarray([1], dtype=jnp.int32),
    )
    assert bool(perc_stand.sight_matrix[0, 0, 1])
    assert bool(perc_stand.sight_matrix[0, 1, 0])
    _assert_no_float64(perc_stand)

    # Crouching eye height (44u) passes through the low bush and is blocked for trained viewers.
    crouch_agents = standing_agents._replace(stance=jnp.full((1, 2), STANCE_CROUCH, dtype=jnp.int8))
    perc_crouch = step_perception(
        jax.random.PRNGKey(12),
        crouch_agents,
        state.perception,
        state.world,
        tables,
        config,
        tick=jnp.asarray([2], dtype=jnp.int32),
    )
    assert not bool(perc_crouch.sight_matrix[0, 0, 1])
    assert not bool(perc_crouch.sight_matrix[0, 1, 0])


@pytest.mark.parametrize(
    ("sep", "expected_scripted_sees"),
    [
        (200.0, True),  # feet-to-eye = hypot(200, 69) ~= 211.6 < 250
        (240.0, True),  # feet-to-eye = hypot(240, 69) ~= 249.7 < 250
        (260.0, False),  # feet-to-eye = hypot(260, 69) ~= 269.0 >= 250
        (400.0, False),  # feet-to-eye = hypot(400, 69) ~= 405.9 >= 250
    ],
)
def test_foliage_bush100medium_hides_trained_all_ranges_and_scripted_beyond_250u(
    sep: float,
    expected_scripted_sees: bool,
) -> None:
    """A standing player behind bush100medium is hidden at all ranges for trained bots, and >=250u for scripted."""
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=False)
    state = init_empty_state(jax.random.PRNGKey(20), 1, caps)
    vis = jnp.ones((64, 64), dtype=jnp.bool_)
    # Real upright bush100medium ball (center z=42.62, r=55.44, top 98.06u) plus 191 padded rows
    # to exercise the chunked fori_loop path at realistic 192-sphere map scale.
    spheres_np = np.zeros((192, 4), dtype=np.float32)
    spheres_np[173] = [0.5 * sep, 0.0, 42.62, 55.44]
    bush_medium = jnp.asarray(spheres_np, dtype=jnp.float32)
    tables = _make_tables(num_areas=2, sight_table=vis, foliage_spheres=bush_medium)
    agents = state.agents._replace(
        pos=jnp.asarray([[[0.0, 0.0, 0.0], [sep, 0.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 180.0]], dtype=jnp.float32),
        stance=jnp.full((1, 2), STANCE_STAND, dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
    )

    # Agent 0 is trained (scripted=False), Agent 1 is a scripted defender (scripted=True).
    scripted_mask = jnp.asarray([[False, True]], dtype=jnp.bool_)
    step_jit = jax.jit(
        lambda ag, tbl, sm: step_perception(
            jax.random.PRNGKey(21),
            ag,
            state.perception,
            state.world,
            tbl,
            config,
            tick=jnp.asarray([1], dtype=jnp.int32),
            scripted_viewer_mask=sm,
        )
    )
    perc = step_jit(agents, tables, scripted_mask)
    assert not bool(perc.sight_matrix[0, 0, 1])
    assert bool(perc.sight_matrix[0, 1, 0]) is expected_scripted_sees

    # A sight line beside the bush stays clear for both viewers.
    beside_agents = agents._replace(
        pos=jnp.asarray([[[0.0, 120.0, 0.0], [sep, 120.0, 0.0]]], dtype=jnp.float32),
    )
    perc_beside = step_jit(beside_agents, tables, scripted_mask)
    assert bool(perc_beside.sight_matrix[0, 0, 1])
    assert bool(perc_beside.sight_matrix[0, 1, 0])


def test_foliage_tilted_plant_geometry() -> None:
    """Tilting a plant rotates its sphere center around its origin; standing eye clears tilted bush100small."""
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=False)
    state = init_empty_state(jax.random.PRNGKey(25), 1, caps)
    vis = jnp.ones((64, 64), dtype=jnp.bool_)
    # Tilt bush100small (center z=28.05, r=39.51) by 30 deg about X: center moves to (y=-28.05*sin30, z=28.05*cos30).
    tilt_rad = np.deg2rad(30.0)
    tilted_small = jnp.asarray(
        [[200.0, -28.05 * np.sin(tilt_rad), 28.05 * np.cos(tilt_rad), 39.51]],
        dtype=jnp.float32,
    )
    # Tilt bush100medium (center z=42.62, r=55.44) by 30 deg about X: top still reaches 42.62*cos30 + 55.44 = 92.35u.
    tilted_med = jnp.asarray(
        [[200.0, -42.62 * np.sin(tilt_rad), 42.62 * np.cos(tilt_rad), 55.44]],
        dtype=jnp.float32,
    )
    agents = state.agents._replace(
        pos=jnp.asarray([[[0.0, 0.0, 0.0], [400.0, 0.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 180.0]], dtype=jnp.float32),
        stance=jnp.full((1, 2), STANCE_STAND, dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
    )

    perc_small = step_perception(
        jax.random.PRNGKey(26),
        agents,
        state.perception,
        state.world,
        _make_tables(num_areas=2, sight_table=vis, foliage_spheres=tilted_small),
        config,
        tick=jnp.asarray([1], dtype=jnp.int32),
    )
    assert bool(perc_small.sight_matrix[0, 0, 1])

    perc_med = step_perception(
        jax.random.PRNGKey(27),
        agents,
        state.perception,
        state.world,
        _make_tables(num_areas=2, sight_table=vis, foliage_spheres=tilted_med),
        config,
        tick=jnp.asarray([1], dtype=jnp.int32),
    )
    assert not bool(perc_med.sight_matrix[0, 0, 1])


def test_foliage_bullets_pass_through_and_adapter_scripted_mask_with_none_controlled_mask() -> None:
    """Bullets pass through plants, and make_level0_env gives scripted bots <250u sight with controlled_mask=None."""
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=False, enable_objectives=False, enable_explosives=False)
    state = init_empty_state(jax.random.PRNGKey(30), 1, caps)
    vis = jnp.ones((64, 64), dtype=jnp.bool_)

    # Place players 200u apart (feet-to-eye ~= 211.6u < FOLIAGE_SCRIPTED_RANGE = 250u) with bush100medium between them.
    assert FOLIAGE_SCRIPTED_RANGE == 250.0
    bush = jnp.asarray([[100.0, 0.0, 42.62, 55.44]], dtype=jnp.float32)
    spawn_zones = jnp.asarray([[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]]], dtype=jnp.float32)
    tables = _make_tables(num_areas=2, sight_table=vis, foliage_spheres=bush)._replace(spawn_zones=spawn_zones)
    agents = state.agents._replace(
        pos=jnp.asarray([[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 180.0]], dtype=jnp.float32),
        stance=jnp.full((1, 2), STANCE_STAND, dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
    )

    # Bullets ignore plants completely.
    geom_los = geometric_los_pairs(agents, tables)
    assert bool(geom_los[0, 0, 1])
    assert bool(geom_los[0, 1, 0])

    # Direct sim_step without explicit scripted_viewer_mask blocks both viewers even if controlled_mask is set
    # (so learned PFSP opponents are never mistakenly given scripted-bot sight).
    sim_state = state._replace(agents=agents, controlled_mask=jnp.asarray([[True, False]], dtype=jnp.bool_))
    next_learned, _ = sim_step(
        jax.random.PRNGKey(31),
        sim_state,
        idle_sim_action(1, caps.agents),
        tables,
        config,
        skip_obs=True,
    )
    assert not bool(next_learned.perception.sight_matrix[0, 0, 1])
    assert not bool(next_learned.perception.sight_matrix[0, 1, 0])

    # Standard make_level0_env with npc_policy=scripted_sim_action has controlled_mask=None,
    # yet explicitly passes scripted_viewer_mask on both tick-0 reset and step.
    l0_config = SimConfig(caps=caps, enable_rays=True, enable_objectives=False, enable_explosives=False)
    _, reset_fn, step_fn = make_level0_env(
        tables,
        l0_config,
        batch_size=1,
        controlled_agent=0,
        npc_policy=scripted_sim_action,
        auto_reset=False,
    )
    env_state, _ = reset_fn(jax.random.PRNGKey(32), tables)
    assert env_state.controlled_mask is None
    assert not bool(env_state.perception.sight_matrix[0, 0, 1])
    assert bool(env_state.perception.sight_matrix[0, 1, 0])

    stepped_state, _ = step_fn(
        jax.random.PRNGKey(33),
        env_state,
        jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32),
        tables,
    )
    assert not bool(stepped_state.perception.sight_matrix[0, 0, 1])
    assert bool(stepped_state.perception.sight_matrix[0, 1, 0])

    # A learned checkpoint passed as npc_policy is NOT scripted: both sides stay blocked at 200u.
    def _learned_npc_stub(
        key: jax.Array, state_in: object, params_in: object, cfg_in: object, *, rules: object = None
    ) -> object:
        del key, state_in, params_in, cfg_in, rules
        return idle_sim_action(1, caps.agents)

    assert is_scripted_npc_policy(scripted_sim_action) is True
    assert is_scripted_npc_policy(_learned_npc_stub) is False
    _, learned_reset_fn, learned_step_fn = make_level0_env(
        tables,
        l0_config,
        batch_size=1,
        controlled_agent=0,
        npc_policy=_learned_npc_stub,  # ty: ignore[invalid-argument-type]
        auto_reset=False,
    )
    learned_state, _ = learned_reset_fn(jax.random.PRNGKey(34), tables)
    assert not bool(learned_state.perception.sight_matrix[0, 0, 1])
    assert not bool(learned_state.perception.sight_matrix[0, 1, 0])
    learned_after, _ = learned_step_fn(
        jax.random.PRNGKey(35),
        learned_state,
        jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32),
        tables,
    )
    assert not bool(learned_after.perception.sight_matrix[0, 0, 1])
    assert not bool(learned_after.perception.sight_matrix[0, 1, 0])

    # controlled_mask_fn picking defender (agent 1) makes agent 1 trained (blocked at 200u)
    # and agent 0 scripted (sees through bush at 200u) right at tick 0!
    _, def_ctrl_reset, _ = make_level2_env(
        tables,
        config,
        batch_size=1,
        controlled_agent=1,
        controlled_mask_fn=lambda key, state, tables, config: jnp.asarray([[False, True]], dtype=jnp.bool_),
        npc_policy=scripted_sim_action,
        auto_reset=False,
    )
    def_ctrl_state, _ = def_ctrl_reset(jax.random.PRNGKey(36), tables)
    assert bool(def_ctrl_state.perception.sight_matrix[0, 0, 1])
    assert not bool(def_ctrl_state.perception.sight_matrix[0, 1, 0])

    # Scripted exam baseline marks ALL slots scripted; idle baseline marks only non-controlled slots.
    scripted_bl = _exam_reset_scripted_mask(
        1,
        2,
        controlled_agent=0,
        control_full_team=False,
        all_scripted=(jnp.int32(_BASELINE_SCRIPTED) == jnp.int32(_BASELINE_SCRIPTED)),
    )
    assert bool(jnp.all(scripted_bl))
    idle_bl = _exam_reset_scripted_mask(
        1,
        2,
        controlled_agent=0,
        control_full_team=False,
        all_scripted=(jnp.int32(_BASELINE_IDLE) == jnp.int32(_BASELINE_SCRIPTED)),
    )
    assert not bool(idle_bl[0, 0])
    assert bool(idle_bl[0, 1])
