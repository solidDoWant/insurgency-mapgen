"""Unit tests for pure-JAX 3D collision-mesh BVH eye-to-eye sight and ballistics gating."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.ballistics import CombatAction, default_ballistics_tables, step_ballistics
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh, bvh_segments_blocked
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.map_cache import (
    MAPSPEC_CACHE_SCHEMA_VERSION,
    load_map_spec_cache,
    save_map_spec_cache,
)
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    AgentState,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.map import DEFAULT_SIM_CACHE, SIM_CACHE_ENV, SimArea, SimMap, build_sim_map, read_sim_map

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
EMBASSY_PAIRS_FIXTURE = FIXTURES_DIR / "embassy_sight_pairs.json"
CHECKPOINT_BSP_FIXTURE = FIXTURES_DIR / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _box_mesh(bounds: tuple[float, float, float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(vertices[8, 3], faces[12, 3])`` for an axis-aligned solid box."""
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


def _merge_boxes(boxes: list[tuple[float, float, float, float, float, float]]) -> SightBVH:
    """Merge multiple axis-aligned boxes into a single :class:`SightBVH`."""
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
    sight_bvh: SightBVH | None = None,
    sight_table: jax.Array | None = None,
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
        num_areas=jnp.int32(2),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=jnp.ones((area_cap, area_cap), dtype=jnp.bool_) if sight_table is None else sight_table,
        weapon_tables=default_ballistics_tables(),
        sight_bvh=sight_bvh,
    )


def _assert_only_32bit_or_narrower(tree: object) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "dtype"):
            assert leaf.dtype not in (jnp.float64, jnp.int64, jnp.uint64), (
                f"unexpected 64-bit leaf with dtype={leaf.dtype}, shape={leaf.shape}"
            )


def _two_agent_state(
    pos0: tuple[float, float, float],
    pos1: tuple[float, float, float],
    *,
    stance0: int = STANCE_STAND,
    stance1: int = STANCE_STAND,
    yaw0: float = 0.0,
    yaw1: float = 180.0,
    team0: int = TEAM_SECURITY,
    team1: int = TEAM_INSURGENT,
) -> tuple[SimConfig, SimState]:
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=False)
    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)
    agents = state.agents._replace(
        pos=jnp.asarray([[list(pos0), list(pos1)]], dtype=jnp.float32),
        yaw=jnp.asarray([[yaw0, yaw1]], dtype=jnp.float32),
        pitch=jnp.zeros((1, 2), dtype=jnp.float32),
        stance=jnp.asarray([[stance0, stance1]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
        team=jnp.asarray([[team0, team1]], dtype=jnp.int8),
        weapon=state.agents.weapon._replace(
            weapon_id=jnp.zeros((1, 2), dtype=jnp.int32),
            ammo_in_clip=jnp.full((1, 2), 30, dtype=jnp.int16),
            ammo_reserve=jnp.full((1, 2), 90, dtype=jnp.int16),
            spread=jnp.zeros((1, 2), dtype=jnp.float32),
        ),
    )
    return config, state._replace(agents=agents)


def test_thin_wall_blocks_eye_to_eye_even_when_area_table_visible() -> None:
    # Thin full-height wall at x in [198, 202], y in [-200, 200], z in [0, 160].
    wall_bvh = _merge_boxes([(198.0, -200.0, 0.0, 202.0, 200.0, 160.0)])
    _assert_only_32bit_or_narrower(wall_bvh)

    config, state = _two_agent_state((0.0, 0.0, 0.0), (400.0, 0.0, 0.0))
    tables_wall = _make_tables(sight_bvh=wall_bvh)
    tables_open = _make_tables(sight_bvh=None)

    perc_open = step_perception(jax.random.PRNGKey(1), state.agents, state.perception, state.world, tables_open, config)
    assert bool(perc_open.sight_matrix[0, 0, 1]) is True
    assert bool(perc_open.sight_matrix[0, 1, 0]) is True

    perc_wall = step_perception(jax.random.PRNGKey(1), state.agents, state.perception, state.world, tables_wall, config)
    assert bool(perc_wall.sight_matrix[0, 0, 1]) is False
    assert bool(perc_wall.sight_matrix[0, 1, 0]) is False


def test_low_wall_blocks_prone_and_crouch_but_allows_standing() -> None:
    # Low cover wall of height 50u (above crouch eye 44u and prone eye 16u, below stand eye 69u).
    low_wall_bvh = _merge_boxes([(190.0, -200.0, 0.0, 210.0, 200.0, 50.0)])
    tables = _make_tables(sight_bvh=low_wall_bvh)

    # Standing sees over low wall.
    cfg_stand, st_stand = _two_agent_state(
        (0.0, 0.0, 0.0), (400.0, 0.0, 0.0), stance0=STANCE_STAND, stance1=STANCE_STAND
    )
    perc_stand = step_perception(
        jax.random.PRNGKey(2), st_stand.agents, st_stand.perception, st_stand.world, tables, cfg_stand
    )
    assert bool(perc_stand.sight_matrix[0, 0, 1]) is True
    assert bool(perc_stand.sight_matrix[0, 1, 0]) is True

    # Crouched behind low wall is blocked.
    cfg_crouch, st_crouch = _two_agent_state(
        (0.0, 0.0, 0.0), (400.0, 0.0, 0.0), stance0=STANCE_CROUCH, stance1=STANCE_CROUCH
    )
    perc_crouch = step_perception(
        jax.random.PRNGKey(3), st_crouch.agents, st_crouch.perception, st_crouch.world, tables, cfg_crouch
    )
    assert bool(perc_crouch.sight_matrix[0, 0, 1]) is False
    assert bool(perc_crouch.sight_matrix[0, 1, 0]) is False

    # Prone behind low wall is blocked.
    cfg_prone, st_prone = _two_agent_state(
        (0.0, 0.0, 0.0), (400.0, 0.0, 0.0), stance0=STANCE_PRONE, stance1=STANCE_PRONE
    )
    perc_prone = step_perception(
        jax.random.PRNGKey(4), st_prone.agents, st_prone.perception, st_prone.world, tables, cfg_prone
    )
    assert bool(perc_prone.sight_matrix[0, 0, 1]) is False
    assert bool(perc_prone.sight_matrix[0, 1, 0]) is False


def test_window_allows_standing_line_and_blocks_prone_or_wall_sides() -> None:
    # Wall at x in [195, 205] with a window opening at y in [-32, 32], z in [48, 96].
    window_wall_bvh = _merge_boxes(
        [
            (195.0, -200.0, 0.0, 205.0, 200.0, 48.0),  # sill below window
            (195.0, -200.0, 96.0, 205.0, 200.0, 180.0),  # lintel above window
            (195.0, -200.0, 48.0, 205.0, -32.0, 96.0),  # left solid pillar
            (195.0, 32.0, 48.0, 205.0, 200.0, 96.0),  # right solid pillar
        ]
    )
    tables = _make_tables(sight_bvh=window_wall_bvh)

    # Standing aligned with the window sees through.
    cfg_win, st_win = _two_agent_state((0.0, 0.0, 0.0), (400.0, 0.0, 0.0), stance0=STANCE_STAND, stance1=STANCE_STAND)
    p_win = step_perception(jax.random.PRNGKey(5), st_win.agents, st_win.perception, st_win.world, tables, cfg_win)
    assert bool(p_win.sight_matrix[0, 0, 1]) is True

    # Prone aligned with the window is blocked by the sill.
    cfg_sill, st_sill = _two_agent_state((0.0, 0.0, 0.0), (400.0, 0.0, 0.0), stance0=STANCE_PRONE, stance1=STANCE_PRONE)
    p_sill = step_perception(jax.random.PRNGKey(6), st_sill.agents, st_sill.perception, st_sill.world, tables, cfg_sill)
    assert bool(p_sill.sight_matrix[0, 0, 1]) is False

    # Standing shifted to y=80 hits the solid pillar beside the window.
    cfg_side, st_side = _two_agent_state(
        (0.0, 80.0, 0.0), (400.0, 80.0, 0.0), stance0=STANCE_STAND, stance1=STANCE_STAND
    )
    p_side = step_perception(jax.random.PRNGKey(7), st_side.agents, st_side.perception, st_side.world, tables, cfg_side)
    assert bool(p_side.sight_matrix[0, 0, 1]) is False


def test_corner_occlusion_and_jit_eager_parity() -> None:
    # Solid pillar forming a corner at x in [100, 220], y in [0, 120], z in [0, 160].
    corner_bvh = _merge_boxes([(100.0, 0.0, 0.0, 220.0, 120.0, 160.0)])
    tables = _make_tables(sight_bvh=corner_bvh)

    # Agent 0 tucked behind corner at (50, 60); agent 1 around the corner at (260, 60) -> blocked.
    cfg_blk, st_blk = _two_agent_state((50.0, 60.0, 0.0), (260.0, 60.0, 0.0))
    # Agent 0 peeking past the corner at (50, -30) -> clear diagonal to (260, -30).
    cfg_clr, st_clr = _two_agent_state((50.0, -30.0, 0.0), (260.0, -30.0, 0.0))

    key = jax.random.PRNGKey(8)
    fn_jit = jax.jit(lambda k, a, p, w: step_perception(k, a, p, w, tables, cfg_blk))

    jit_blk = fn_jit(key, st_blk.agents, st_blk.perception, st_blk.world)
    with jax.disable_jit():
        eager_blk = step_perception(key, st_blk.agents, st_blk.perception, st_blk.world, tables, cfg_blk)
    assert bool(jit_blk.sight_matrix[0, 0, 1]) is False
    assert bool(eager_blk.sight_matrix[0, 0, 1]) is False

    jit_clr = jax.jit(lambda k, a, p, w: step_perception(k, a, p, w, tables, cfg_clr))(
        key, st_clr.agents, st_clr.perception, st_clr.world
    )
    with jax.disable_jit():
        eager_clr = step_perception(key, st_clr.agents, st_clr.perception, st_clr.world, tables, cfg_clr)
    assert bool(jit_clr.sight_matrix[0, 0, 1]) is True
    assert bool(eager_clr.sight_matrix[0, 0, 1]) is True

    _assert_only_32bit_or_narrower(jit_blk)
    _assert_only_32bit_or_narrower(jit_clr)
    for l_jit, l_eager in zip(jax.tree_util.tree_leaves(jit_clr), jax.tree_util.tree_leaves(eager_clr), strict=True):
        np.testing.assert_allclose(np.asarray(l_jit), np.asarray(l_eager), rtol=1e-5, atol=1e-5)

    jaxpr = jax.make_jaxpr(lambda k, a, p, w: step_perception(k, a, p, w, tables, cfg_blk))(
        key, st_blk.agents, st_blk.perception, st_blk.world
    )
    text = str(jaxpr)
    assert "pure_callback" not in text
    assert "io_callback" not in text
    assert "float64" not in text


def test_bvh_pallas_matches_fallback_bit_exact() -> None:
    # Multi-box scene spanning multiple BVH nodes/leaves, tested with a non-multiple-of-64 ray batch.
    bvh = _merge_boxes(
        [
            (195.0, -200.0, 0.0, 205.0, 200.0, 48.0),
            (195.0, -200.0, 96.0, 205.0, 200.0, 180.0),
            (195.0, -200.0, 48.0, 205.0, -32.0, 96.0),
            (195.0, 32.0, 48.0, 205.0, 200.0, 96.0),
            (50.0, -120.0, 0.0, 90.0, -40.0, 140.0),
            (310.0, 40.0, 0.0, 350.0, 140.0, 140.0),
        ]
    )
    rng = np.random.default_rng(42)
    num_rays = 150
    p0 = jnp.asarray(rng.uniform([-50.0, -220.0, 5.0], [450.0, 220.0, 160.0], size=(num_rays, 3)), dtype=jnp.float32)
    p1 = jnp.asarray(rng.uniform([-50.0, -220.0, 5.0], [450.0, 220.0, 160.0], size=(num_rays, 3)), dtype=jnp.float32)
    # Include degenerate zero-length rays and masked-out rays.
    p1 = p1.at[0].set(p0[0])
    p1 = p1.at[73].set(p0[73])
    active_mask = jnp.asarray(rng.random(num_rays) > 0.35, dtype=jnp.bool_)

    use_interpret = not pallas_triton_available()
    fn_fallback = jax.jit(lambda a, b, m: bvh_segments_blocked(bvh, a, b, active_mask=m, use_pallas=False))
    fn_pallas = jax.jit(
        lambda a, b, m: bvh_segments_blocked(bvh, a, b, active_mask=m, use_pallas=True, interpret=use_interpret)
    )
    out_fallback = fn_fallback(p0, p1, active_mask)
    out_pallas = fn_pallas(p0, p1, active_mask)

    _assert_only_32bit_or_narrower(out_pallas)
    assert out_pallas.dtype == jnp.bool_
    assert out_pallas.shape == (num_rays,)
    np.testing.assert_array_equal(np.asarray(out_pallas), np.asarray(out_fallback))
    # Verify both blocked and unblocked rays are exercised, and all inactive rays report False.
    assert bool(np.any(np.asarray(out_pallas)))
    assert bool(np.any(~np.asarray(out_pallas) & np.asarray(active_mask)))
    assert not bool(np.any(np.asarray(out_pallas)[~np.asarray(active_mask)]))


def test_bvh_empty_and_active_mask_skip() -> None:
    empty_bvh = build_sight_bvh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    _assert_only_32bit_or_narrower(empty_bvh)
    p0 = jnp.asarray([[0.0, 0.0, 64.0]], dtype=jnp.float32)
    p1 = jnp.asarray([[400.0, 0.0, 64.0]], dtype=jnp.float32)
    assert not bool(bvh_segments_blocked(empty_bvh, p0, p1)[0])

    # With a wall present, active_mask=False skips traversal and returns False.
    wall_bvh = _merge_boxes([(195.0, -200.0, 0.0, 205.0, 200.0, 160.0)])
    assert bool(bvh_segments_blocked(wall_bvh, p0, p1, active_mask=jnp.asarray([True]))[0]) is True
    assert bool(bvh_segments_blocked(wall_bvh, p0, p1, active_mask=jnp.asarray([False]))[0]) is False


def test_ballistics_hit_and_suppression_blocked_by_exact_wall() -> None:
    wall_bvh = _merge_boxes([(195.0, -200.0, 0.0, 205.0, 200.0, 160.0)])
    tables_wall = _make_tables(sight_bvh=wall_bvh)
    tables_open = _make_tables(sight_bvh=None)

    # Direct hit scenario: agent 0 aims straight at agent 1 (+X, yaw=0).
    config, state = _two_agent_state((0.0, 0.0, 0.0), (400.0, 0.0, 0.0), yaw0=0.0, yaw1=180.0)
    action = CombatAction(
        fire=jnp.asarray([[True, False]], dtype=jnp.bool_),
        reload=jnp.zeros((1, 2), dtype=jnp.bool_),
        switch_slot=jnp.full((1, 2), -1, dtype=jnp.int8),
        sights_up=jnp.ones((1, 2), dtype=jnp.bool_),
        aim_group=jnp.zeros((1, 2), dtype=jnp.int8),
    )

    # With wall: zero hits, zero damage, zero suppression.
    perc_wall = step_perception(
        jax.random.PRNGKey(10), state.agents, state.perception, state.world, tables_wall, config
    )
    out_wall = step_ballistics(
        jax.random.PRNGKey(11), state.agents, perc_wall, action, tables_wall, config, world=state.world
    )
    assert bool(out_wall.fired[0, 0]) is True
    assert float(out_wall.damage_dealt[0, 0]) == 0.0
    assert float(out_wall.damage_taken[0, 1]) == 0.0
    assert float(out_wall.suppression_added[0, 1]) == 0.0

    # Without wall: shot lands and suppresses target.
    perc_open = step_perception(
        jax.random.PRNGKey(10), state.agents, state.perception, state.world, tables_open, config
    )
    out_open = step_ballistics(
        jax.random.PRNGKey(11), state.agents, perc_open, action, tables_open, config, world=state.world
    )
    assert float(out_open.damage_dealt[0, 0]) > 0.0
    assert float(out_open.suppression_added[0, 1]) > 0.0

    # Near-miss suppression scenario: agent 0 aims 5 degrees off target (misses cylinder, within NEAR_MISS_RADIUS).
    near_agents = state.agents._replace(yaw=jnp.asarray([[5.0, 180.0]], dtype=jnp.float32))
    perc_near_wall = step_perception(
        jax.random.PRNGKey(12), near_agents, state.perception, state.world, tables_wall, config
    )
    out_near_wall = step_ballistics(
        jax.random.PRNGKey(13), near_agents, perc_near_wall, action, tables_wall, config, world=state.world
    )
    assert float(out_near_wall.suppression_added[0, 1]) == 0.0

    perc_near_open = step_perception(
        jax.random.PRNGKey(12), near_agents, state.perception, state.world, tables_open, config
    )
    out_near_open = step_ballistics(
        jax.random.PRNGKey(13), near_agents, perc_near_open, action, tables_open, config, world=state.world
    )
    assert float(out_near_open.suppression_added[0, 1]) > 0.0


def test_map_bridge_builds_bvh_and_map_cache_round_trips(tmp_path: Path) -> None:
    if not CHECKPOINT_BSP_FIXTURE.is_file():
        pytest.skip("fixture_checkpoint.bsp not present")

    sim_map = build_sim_map(CHECKPOINT_BSP_FIXTURE)
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=16)
    bvh = spec.tables.sight_bvh
    assert bvh is not None
    assert int(bvh.bmin.shape[0]) > 0
    _assert_only_32bit_or_narrower(bvh)

    prefix = tmp_path / "fixture_checkpoint"
    _, meta_path = save_map_spec_cache(spec, prefix, cache_key="test-key")
    loaded = load_map_spec_cache(prefix, expected_cache_key="test-key")
    assert loaded.tables.sight_bvh is not None
    for orig_leaf, loaded_leaf in zip(
        jax.tree_util.tree_leaves(bvh), jax.tree_util.tree_leaves(loaded.tables.sight_bvh), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(orig_leaf), np.asarray(loaded_leaf))

    # Stale schema version must be rejected cleanly so old caches rebuild.
    meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_doc["schema_version"] == MAPSPEC_CACHE_SCHEMA_VERSION
    meta_doc["schema_version"] = MAPSPEC_CACHE_SCHEMA_VERSION - 1
    meta_path.write_text(json.dumps(meta_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_map_spec_cache(prefix)


def test_map_bridge_loads_simmesh_npz_sidecar_and_filters_see_through(tmp_path: Path) -> None:
    # Synthetic two-area map shifted far from origin (x ~ 1000..1400) with no BSP on disk.
    area0 = SimArea(
        id=1,
        center=(1000.0, 500.0, 0.0),
        attributes=0,
        corners=((950.0, 450.0, 0.0), (1050.0, 450.0, 0.0), (1050.0, 550.0, 0.0), (950.0, 550.0, 0.0)),
        place=None,
    )
    area1 = SimArea(
        id=2,
        center=(1400.0, 500.0, 0.0),
        attributes=0,
        corners=((1350.0, 450.0, 0.0), (1450.0, 450.0, 0.0), (1450.0, 550.0, 0.0), (1350.0, 550.0, 0.0)),
        place=None,
    )
    vis = np.packbits(np.ones((2, 2), dtype=np.uint8), axis=1)
    sim_map = SimMap(
        map_name="sidecar_test",
        nav_sha256="0" * 64,
        areas=(area0, area1),
        edges=(),
        visibility=vis,
        stages=(),
        attacking_team=TEAM_SECURITY,
        bsp_path=None,
    )

    # Box 0 (solid wall at y in [400, 600], x in [1195, 1205], z in [0, 160]) blocks lane y=500.
    # Boxes 1..4 (clip, glass, grate, pane at y in [650, 750]) must be filtered out so y=700 stays clear.
    v_solid, f_solid = _box_mesh((1195.0, 400.0, 0.0, 1205.0, 600.0, 160.0))
    v_clip, f_clip = _box_mesh((1195.0, 650.0, 0.0, 1205.0, 750.0, 160.0))
    v_glass, f_glass = _box_mesh((1195.0, 650.0, 0.0, 1205.0, 750.0, 160.0))
    v_grate, f_grate = _box_mesh((1195.0, 650.0, 0.0, 1205.0, 750.0, 160.0))
    v_pane, f_pane = _box_mesh((1195.0, 650.0, 0.0, 1205.0, 750.0, 160.0))

    verts = np.concatenate([v_solid, v_clip, v_glass, v_grate, v_pane], axis=0)
    faces = np.concatenate(
        [f_solid, f_clip + 8, f_glass + 16, f_grate + 24, f_pane + 32],
        axis=0,
    )
    n_f = len(faces)
    clip_faces = np.zeros(n_f, dtype=np.bool_)
    glass_faces = np.zeros(n_f, dtype=np.bool_)
    grate_faces = np.zeros(n_f, dtype=np.bool_)
    pane_faces = np.zeros(n_f, dtype=np.bool_)
    clip_faces[12:24] = True
    glass_faces[24:36] = True
    grate_faces[36:48] = True
    pane_faces[48:60] = True

    np.savez(
        tmp_path / "sidecar_test.simmesh.npz",
        vertices=verts,
        faces=faces,
        clip_faces=clip_faces,
        glass_faces=glass_faces,
        grate_faces=grate_faces,
        pane_faces=pane_faces,
        sheet_faces=np.zeros(n_f, dtype=np.bool_),
        prop_faces=np.zeros(n_f, dtype=np.bool_),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=16, sim_cache=tmp_path)
    bvh = spec.tables.sight_bvh
    assert bvh is not None
    assert int(bvh.bmin.shape[0]) > 0
    _assert_only_32bit_or_narrower(bvh)

    origin_xy = np.asarray(spec.origin_xy, dtype=np.float32)
    # Segment across the solid wall at world y=500 (shifted by -origin_xy) is blocked.
    p0_blk = jnp.asarray([[1000.0 - origin_xy[0], 500.0 - origin_xy[1], 64.0]], dtype=jnp.float32)
    p1_blk = jnp.asarray([[1400.0 - origin_xy[0], 500.0 - origin_xy[1], 64.0]], dtype=jnp.float32)
    assert bool(bvh_segments_blocked(bvh, p0_blk, p1_blk)[0]) is True

    # Segment across the clip/glass/grate/pane boxes at world y=700 is clear.
    p0_clr = jnp.asarray([[1000.0 - origin_xy[0], 700.0 - origin_xy[1], 64.0]], dtype=jnp.float32)
    p1_clr = jnp.asarray([[1400.0 - origin_xy[0], 700.0 - origin_xy[1], 64.0]], dtype=jnp.float32)
    assert bool(bvh_segments_blocked(bvh, p0_clr, p1_clr)[0]) is False


def _find_embassy_simmap() -> Path | None:
    candidates: list[Path] = []
    for env_var in ("MAPGEN_TEST_MAPS_DIR", SIM_CACHE_ENV):
        raw = os.environ.get(env_var, "").strip()
        if raw:
            candidates.append(Path(raw) / "embassy_coop.simmap.json")
    candidates.append(DEFAULT_SIM_CACHE / "embassy_coop.simmap.json")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _build_moment_agents(
    empty_agents: AgentState,
    moment: dict[str, Any],
    *,
    origin_xy: np.ndarray,
    area_centers: np.ndarray,
    eye_heights_map: dict[int, float],
) -> tuple[AgentState, dict[int, int]]:
    """Populate a single-lane ``AgentState`` for one recorded match moment."""
    own_list: list[dict[str, Any]] = moment["own"]
    enemy_dict: dict[str, list[float]] = moment["enemies"]
    enemy_items = sorted((int(k), v) for k, v in enemy_dict.items())
    n_own = len(own_list)

    def _nearest_area(local_xyz: np.ndarray) -> int:
        diff = area_centers - local_xyz[None, :]
        return int(np.argmin(diff[:, 0] ** 2 + diff[:, 1] ** 2 + (2.0 * diff[:, 2]) ** 2))

    pos = np.zeros((1, 16, 3), dtype=np.float32)
    eye_h = np.zeros((1, 16), dtype=np.float32)
    stance = np.zeros((1, 16), dtype=np.int8)
    alive = np.zeros((1, 16), dtype=np.bool_)
    active = np.zeros((1, 16), dtype=np.bool_)
    area_idx = np.full((1, 16), -1, dtype=np.int32)
    team = np.zeros((1, 16), dtype=np.int8)

    for i, entry in enumerate(own_list):
        p = np.asarray(entry["pos"], dtype=np.float32)
        p[0] -= origin_xy[0]
        p[1] -= origin_xy[1]
        st = int(entry["stance"])
        pos[0, i] = p
        stance[0, i] = st
        eye_h[0, i] = eye_heights_map.get(st, 64.0)
        alive[0, i] = True
        active[0, i] = True
        area_idx[0, i] = _nearest_area(p)
        team[0, i] = TEAM_SECURITY

    for j, (_, e_pos) in enumerate(enemy_items):
        slot = n_own + j
        p = np.asarray(e_pos, dtype=np.float32)
        p[0] -= origin_xy[0]
        p[1] -= origin_xy[1]
        pos[0, slot] = p
        stance[0, slot] = STANCE_STAND
        eye_h[0, slot] = 64.0
        alive[0, slot] = True
        active[0, slot] = True
        area_idx[0, slot] = _nearest_area(p)
        team[0, slot] = TEAM_INSURGENT

    # Non-finite yaw disables FOV cone filtering to match omnidirectional line-of-sight in the fixture.
    agents = empty_agents._replace(
        pos=jnp.asarray(pos, dtype=jnp.float32),
        yaw=jnp.full((1, 16), jnp.nan, dtype=jnp.float32),
        pitch=jnp.zeros((1, 16), dtype=jnp.float32),
        stance=jnp.asarray(stance, dtype=jnp.int8),
        alive=jnp.asarray(alive, dtype=jnp.bool_),
        active_mask=jnp.asarray(active, dtype=jnp.bool_),
        area_idx=jnp.asarray(area_idx, dtype=jnp.int32),
        team=jnp.asarray(team, dtype=jnp.int8),
        motor=empty_agents.motor._replace(eye_height=jnp.asarray(eye_h, dtype=jnp.float32)),
    )
    enemy_id_to_slot = {eid: n_own + j for j, (eid, _) in enumerate(enemy_items)}
    return agents, enemy_id_to_slot


def test_embassy_real_game_sight_pairs_parity() -> None:
    simmap_path = _find_embassy_simmap()
    if simmap_path is None:
        pytest.skip("embassy_coop.simmap.json not available in MAPGEN_TEST_MAPS_DIR / MAPGEN_SIM_CACHE")

    fixture = json.loads(EMBASSY_PAIRS_FIXTURE.read_text(encoding="utf-8"))
    eye_heights_map: dict[int, float] = {int(k): float(v) for k, v in fixture["eye_heights_used"].items()}
    sim_map = read_sim_map(simmap_path)
    spec = map_spec_from_simmap(sim_map, num_agents=16, num_rays=16, sim_cache=simmap_path.parent)
    assert spec.tables.sight_bvh is not None
    assert int(spec.tables.sight_bvh.bmin.shape[0]) > 0

    origin_xy = np.asarray(spec.origin_xy, dtype=np.float32)
    area_centers = np.asarray(spec.tables.area_centers[: spec.valid_area_count], dtype=np.float32)
    config = dataclasses.replace(spec.config, enable_rays=False, enable_low_light=False)
    empty_state = init_empty_state(jax.random.PRNGKey(0), 1, config.caps)
    step_fn = jax.jit(lambda k, a, p, w: step_perception(k, a, p, w, spec.tables, config))

    total_pairs = 0
    core_visible = 0
    freeze_visible = 0
    real_visible_total = 0
    real_visible_matched = 0

    for idx, moment in enumerate(fixture["moments"]):
        t_sec = float(moment["t"])
        agents, enemy_id_to_slot = _build_moment_agents(
            empty_state.agents,
            moment,
            origin_xy=origin_xy,
            area_centers=area_centers,
            eye_heights_map=eye_heights_map,
        )
        perc = step_fn(jax.random.PRNGKey(idx + 1), agents, empty_state.perception, empty_state.world)
        sight = np.asarray(perc.sight_matrix[0], dtype=bool)
        for i, entry in enumerate(moment["own"]):
            real_sees = {int(eid) for eid in entry["sees"]}
            for eid, slot in enemy_id_to_slot.items():
                total_pairs += 1
                vis = bool(sight[i, slot])
                core_visible += int(vis)
                freeze_visible += int(vis and t_sec < 16.0)
                if eid in real_sees:
                    real_visible_total += 1
                    real_visible_matched += int(vis)

    assert total_pairs == 5845
    assert real_visible_total == 302
    visible_share = core_visible / total_pairs
    assert 0.045 <= visible_share <= 0.065, f"visible share {visible_share:.4f} outside [0.045, 0.065]"
    assert freeze_visible <= 5, f"freeze-time visible pairs {freeze_visible} > 5"
    assert real_visible_matched >= 230, f"matched only {real_visible_matched}/{real_visible_total} real-game pairs"
