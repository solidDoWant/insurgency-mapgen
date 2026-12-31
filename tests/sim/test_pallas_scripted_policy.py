"""Parity tests for fused Pallas-Triton scripted policy kernels vs XLA reference."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.ballistics import default_ballistics_tables
from mapgen.sim.core.map_bridge_nav import build_area_spatial_grid
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.scripted_policy import (
    ScriptedPolicyParams,
    default_scripted_params,
    scripted_sim_action,
)
from mapgen.sim.core.scripted_policy_pallas import (
    PALLAS_BLOCK_SIZE,
    supports_pallas_scripted_policy,
)
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step import SimAction


def _build_nav_tables(
    *,
    batched_batch: int | None = None,
    with_area_grid: bool = True,
    with_shotgun_table: bool = True,
) -> SimStaticTables:
    """Build a multi-area 2-storey nav graph with touching rects, walk_next/walk_dist, and area_grid."""
    area_cap = 20
    centers = np.zeros((area_cap, 3), dtype=np.float32)
    rects = np.zeros((area_cap, 4), dtype=np.float32)

    # 4x4 grid on ground floor (z=0), spacing 200u, touching 200x200 rects.
    for r in range(4):
        for c in range(4):
            idx = r * 4 + c
            cx = float(c) * 200.0 + 100.0
            cy = float(r) * 200.0 + 100.0
            centers[idx] = [cx, cy, 0.0]
            rects[idx] = [cx - 100.0, cy - 100.0, cx + 100.0, cy + 100.0]

    # 2 elevated ledge areas (z=24, > _LEDGE_JUMP_DELTA_Z=14) and 1 upper floor area (z=120, > 64).
    centers[16] = [500.0, 700.0, 24.0]
    rects[16] = [400.0, 600.0, 600.0, 800.0]
    centers[17] = [700.0, 700.0, 120.0]
    rects[17] = [600.0, 600.0, 800.0, 800.0]
    num_areas = 18

    walk_dist = np.full((area_cap, area_cap), np.inf, dtype=np.float32)
    walk_next = np.full((area_cap, area_cap), NO_INDEX, dtype=np.int32)
    for i in range(num_areas):
        walk_dist[i, i] = 0.0
        walk_next[i, i] = i

    def _add_edge(u: int, v: int) -> None:
        d = float(np.linalg.norm(centers[u] - centers[v]))
        walk_dist[u, v] = d
        walk_dist[v, u] = d
        walk_next[u, v] = v
        walk_next[v, u] = u

    for r in range(4):
        for c in range(4):
            u = r * 4 + c
            if c + 1 < 4:
                _add_edge(u, r * 4 + (c + 1))
            if r + 1 < 4:
                _add_edge(u, (r + 1) * 4 + c)
    _add_edge(14, 16)
    _add_edge(16, 17)

    # Floyd-Warshall for valid shortest paths.
    for k in range(num_areas):
        for i in range(num_areas):
            for j in range(num_areas):
                cand = walk_dist[i, k] + walk_dist[k, j]
                if cand < walk_dist[i, j]:
                    walk_dist[i, j] = cand
                    walk_next[i, j] = walk_next[i, k]

    # Intentionally clear one non-objective walk_next entry to exercise objective-fallback routing.
    walk_next[0, 5] = NO_INDEX

    # Stage 0: normal capture at area 15; Stage 1: weapon cache at area 10.
    obj_zones = np.asarray(
        [
            [centers[15, 0], centers[15, 1], centers[15, 2], 120.0, 0.0],
            [centers[10, 0], centers[10, 1], centers[10, 2], 120.0, 1.0],
        ],
        dtype=np.float32,
    )
    spawn_zones = np.asarray(
        [
            [[centers[0, 0], centers[0, 1], 0.0], [centers[15, 0], centers[15, 1], 0.0]],
            [[centers[1, 0], centers[1, 1], 0.0], [centers[14, 0], centers[14, 1], 0.0]],
        ],
        dtype=np.float32,
    )
    obj_area_idx = np.asarray([15, 10], dtype=np.int32)

    area_grid_np, area_meta_np = build_area_spatial_grid(centers, num_areas)

    def _maybe_batch(arr: np.ndarray, dtype: Any) -> jax.Array:
        j = jnp.asarray(arr, dtype=dtype)
        return j if batched_batch is None else jnp.broadcast_to(j[None, ...], (batched_batch, *j.shape))

    num_areas_arr = jnp.int32(num_areas) if batched_batch is None else jnp.full((batched_batch,), num_areas, jnp.int32)
    weapon_tables = None
    if with_shotgun_table:
        weapon_tables = default_ballistics_tables()._replace(
            is_shotgun=jnp.asarray([False, True], dtype=jnp.bool_),
        )

    return SimStaticTables(
        area_centers=_maybe_batch(centers, jnp.float32),
        area_rects=_maybe_batch(rects, jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((16,), dtype=jnp.int32),
        edge_dst=jnp.zeros((16,), dtype=jnp.int32),
        edge_flags=jnp.zeros((16,), dtype=jnp.int16),
        walk_next=_maybe_batch(walk_next, jnp.int32),
        walk_dist=_maybe_batch(walk_dist, jnp.float32),
        num_areas=num_areas_arr,
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        objective_zones=_maybe_batch(obj_zones, jnp.float32),
        spawn_zones=_maybe_batch(spawn_zones, jnp.float32),
        objective_area_idx=jnp.asarray(obj_area_idx, dtype=jnp.int32),
        weapon_tables=weapon_tables,
        area_grid=_maybe_batch(area_grid_np, jnp.int32) if with_area_grid else None,
        area_grid_meta=_maybe_batch(area_meta_np, jnp.float32) if with_area_grid else None,
    )


def _populate_lane_buffers(
    bufs: dict[str, np.ndarray],
    b: int,
    *,
    batch: int,
    num_agents: int,
    num_rays: int,
    tick_val: int,
) -> None:
    """Populate one batch lane of synthetic combat/nav/patrol test buffers."""
    j = float(b) * 3.0
    bufs["stage"][b] = 1 if (b % 3 == 2) else 0
    if b % 4 == 3:
        bufs["cap_prog"][b] = 0.35

    bufs["pos"][b, 0], bufs["vel"][b, 0], bufs["area_idx"][b, 0], bufs["wp_idx"][b, 0] = (
        [100.0 + j, 100.0, 0.0],
        [100.0, 0.0, 0.0],
        0,
        1,
    )
    bufs["weapon_id"][b, 0] = 1 if (b % 2 == 1) else 0
    bufs["pos"][b, 1], bufs["vel"][b, 1], bufs["area_idx"][b, 1] = [250.0 + j, 100.0, 0.0], [0.0, 0.0, 0.0], 1
    bufs["fire_cd"][b, 1] = 0.08
    bufs["suppressed_wpn"][b, 1] = b % 2 == 0
    bufs["pos"][b, 2], bufs["vel"][b, 2], bufs["area_idx"][b, 2], bufs["stance"][b, 2] = (
        [500.0, 680.0, 0.0],
        [1.0, 0.0, 0.0],
        14,
        STANCE_CROUCH,
    )
    if num_rays > 0:
        bufs["ray_ring"][b, 2, 0, 0] = 0.05
        bufs["ray_ring"][b, 2, 1, 0] = 0.10
    bufs["pos"][b, 3], bufs["area_idx"][b, 3], bufs["health"][b, 3], bufs["suppression"][b, 3] = (
        [480.0, 480.0, 0.0],
        10,
        30.0,
        60.0,
    )

    bufs["team"][b, 4:] = TEAM_INSURGENT
    bufs["pos"][b, 4], bufs["yaw"][b, 4], bufs["area_idx"][b, 4], bufs["stance"][b, 4] = (
        [400.0 + j, 100.0, 0.0],
        180.0,
        2,
        STANCE_PRONE,
    )
    bufs["pos"][b, 5], bufs["area_idx"][b, 5] = [120.0, 220.0, 0.0], 0
    bufs["pos"][b, 6], bufs["area_idx"][b, 6] = [650.0, 650.0, 0.0], 15
    bufs["pos"][b, 7], bufs["area_idx"][b, 7] = [300.0, 300.0, 0.0], 5
    if b % 3 == 0:
        bufs["last_seen_tick"][b, 7, 0] = tick_val - 20
        bufs["last_seen_pos"][b, 7, 0] = [110.0, 110.0, 0.0]
    elif b % 3 == 1:
        bufs["ord_active"][b, 0] = True
        bufs["ord_pos"][b, 0] = [350.0, 350.0, 0.0]
        bufs["ord_owner"][b, 0] = 0
    if b % 2 == 0:
        bufs["alive"][b, 8] = False
        bufs["pos"][b, 8], bufs["area_idx"][b, 8] = [500.0, 500.0, 0.0], 10
    else:
        bufs["pos"][b, 8], bufs["area_idx"][b, 8] = [300.0, 500.0, 0.0], NO_INDEX
    if num_agents > 9:
        bufs["alive"][b, 9] = False
        bufs["active"][b, 9] = False
        bufs["area_idx"][b, 9] = NO_INDEX

    bufs["sight"][b, 0, 4] = True
    bufs["sight"][b, 4, 0] = True
    if b % 2 == 1 and num_agents > 7:
        bufs["sight"][b, 7, 1] = True
    if batch >= 5 and b == batch - 1:
        bufs["alive"][b, :] = False


def _build_comprehensive_state(
    batch: int,
    num_agents: int,
    *,
    num_rays: int = 16,
    num_ord: int = 4,
    tick_val: int = 35,
) -> tuple[SimState, SimConfig]:
    """Build a rich multi-agent SimState exercising all scripted_sim_action branches."""
    caps = BucketCaps(agents=num_agents, ordnance=num_ord, rays=num_rays)
    config = SimConfig(caps=caps, enable_sound_perception=True)
    state = init_empty_state(jax.random.PRNGKey(123), batch, caps)
    bufs: dict[str, np.ndarray] = {
        "pos": np.zeros((batch, num_agents, 3), dtype=np.float32),
        "vel": np.zeros((batch, num_agents, 3), dtype=np.float32),
        "yaw": np.zeros((batch, num_agents), dtype=np.float32),
        "pitch": np.zeros((batch, num_agents), dtype=np.float32),
        "health": np.full((batch, num_agents), 100.0, dtype=np.float32),
        "stance": np.full((batch, num_agents), STANCE_STAND, dtype=np.int8),
        "team": np.full((batch, num_agents), TEAM_SECURITY, dtype=np.int8),
        "alive": np.ones((batch, num_agents), dtype=bool),
        "active": np.ones((batch, num_agents), dtype=bool),
        "on_ground": np.ones((batch, num_agents), dtype=bool),
        "area_idx": np.zeros((batch, num_agents), dtype=np.int32),
        "wp_idx": np.full((batch, num_agents), NO_INDEX, dtype=np.int32),
        "weapon_id": np.zeros((batch, num_agents), dtype=np.int32),
        "ammo_clip": np.full((batch, num_agents), 20, dtype=np.int16),
        "ammo_res": np.full((batch, num_agents), 60, dtype=np.int16),
        "fire_cd": np.zeros((batch, num_agents), dtype=np.float32),
        "suppressed_wpn": np.zeros((batch, num_agents), dtype=bool),
        "sight": np.zeros((batch, num_agents, num_agents), dtype=bool),
        "last_seen_tick": np.full((batch, num_agents, num_agents), -1, dtype=np.int32),
        "last_seen_pos": np.zeros((batch, num_agents, num_agents, 3), dtype=np.float32),
        "suppression": np.zeros((batch, num_agents), dtype=np.float32),
        "deaf_ticks": np.zeros((batch, num_agents), dtype=np.int16),
        "deaf_scale": np.ones((batch, num_agents), dtype=np.float32),
        "ray_ring": np.ones((batch, num_agents, num_rays, 3), dtype=np.float32),
        "ord_active": np.zeros((batch, num_ord), dtype=bool),
        "ord_pos": np.zeros((batch, num_ord, 3), dtype=np.float32),
        "ord_owner": np.full((batch, num_ord), NO_INDEX, dtype=np.int32),
        "stage": np.zeros((batch,), dtype=np.int32),
        "cap_prog": np.zeros((batch,), dtype=np.float32),
    }
    for b in range(batch):
        _populate_lane_buffers(bufs, b, batch=batch, num_agents=num_agents, num_rays=num_rays, tick_val=tick_val)

    weapon = state.agents.weapon._replace(
        weapon_id=jnp.asarray(bufs["weapon_id"]),
        ammo_in_clip=jnp.asarray(bufs["ammo_clip"]),
        ammo_reserve=jnp.asarray(bufs["ammo_res"]),
        fire_cooldown=jnp.asarray(bufs["fire_cd"]),
        suppressed_weapon=jnp.asarray(bufs["suppressed_wpn"]),
    )
    agents = state.agents._replace(
        pos=jnp.asarray(bufs["pos"]),
        vel=jnp.asarray(bufs["vel"]),
        yaw=jnp.asarray(bufs["yaw"]),
        pitch=jnp.asarray(bufs["pitch"]),
        health=jnp.asarray(bufs["health"]),
        stance=jnp.asarray(bufs["stance"]),
        team=jnp.asarray(bufs["team"]),
        alive=jnp.asarray(bufs["alive"]),
        active_mask=jnp.asarray(bufs["active"]),
        on_ground=jnp.asarray(bufs["on_ground"]),
        area_idx=jnp.asarray(bufs["area_idx"]),
        waypoint_area_idx=jnp.asarray(bufs["wp_idx"]),
        weapon=weapon,
    )
    perception = state.perception._replace(
        sight_matrix=jnp.asarray(bufs["sight"]),
        last_seen_tick=jnp.asarray(bufs["last_seen_tick"]),
        last_seen_pos=jnp.asarray(bufs["last_seen_pos"]),
        suppression=jnp.asarray(bufs["suppression"]),
        deaf_ticks=jnp.asarray(bufs["deaf_ticks"]),
        deaf_hearing_scale=jnp.asarray(bufs["deaf_scale"]),
        ray_ring=jnp.asarray(bufs["ray_ring"]),
    )
    world = state.world._replace(
        ordnance_active=jnp.asarray(bufs["ord_active"]),
        ordnance_pos=jnp.asarray(bufs["ord_pos"]),
        ordnance_owner=jnp.asarray(bufs["ord_owner"]),
    )
    objectives = state.objectives._replace(
        stage=jnp.asarray(bufs["stage"]),
        capture_progress=jnp.asarray(bufs["cap_prog"]),
    )
    return (
        state._replace(
            tick=jnp.full((batch,), tick_val, dtype=jnp.int32),
            agents=agents,
            perception=perception,
            world=world,
            objectives=objectives,
        ),
        config,
    )


def _assert_action_parity(got: SimAction, ref: SimAction) -> None:
    """Assert float parity (atol=1e-5) and exact discrete equality across full SimAction PyTrees."""
    np.testing.assert_allclose(np.asarray(got.move.move_xy), np.asarray(ref.move.move_xy), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got.move.yaw_delta), np.asarray(ref.move.yaw_delta), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got.move.pitch_delta), np.asarray(ref.move.pitch_delta), atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(got.move.want_stance), np.asarray(ref.move.want_stance))
    np.testing.assert_array_equal(np.asarray(got.move.want_sprint), np.asarray(ref.move.want_sprint))
    np.testing.assert_array_equal(np.asarray(got.move.want_jump), np.asarray(ref.move.want_jump))
    np.testing.assert_array_equal(np.asarray(got.move.want_slide), np.asarray(ref.move.want_slide))
    np.testing.assert_array_equal(np.asarray(got.move.want_lean), np.asarray(ref.move.want_lean))

    np.testing.assert_array_equal(np.asarray(got.combat.fire), np.asarray(ref.combat.fire))
    np.testing.assert_array_equal(np.asarray(got.combat.reload), np.asarray(ref.combat.reload))
    np.testing.assert_array_equal(np.asarray(got.combat.switch_slot), np.asarray(ref.combat.switch_slot))
    np.testing.assert_array_equal(np.asarray(got.combat.sights_up), np.asarray(ref.combat.sights_up))
    np.testing.assert_array_equal(np.asarray(got.combat.aim_group), np.asarray(ref.combat.aim_group))

    np.testing.assert_array_equal(np.asarray(got.ordnance.throw_kind), np.asarray(ref.ordnance.throw_kind))
    np.testing.assert_allclose(
        np.asarray(got.ordnance.throw_vel), np.asarray(ref.ordnance.throw_vel), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_array_equal(np.asarray(got.ordnance.detonate_c4), np.asarray(ref.ordnance.detonate_c4))
    if ref.gear_toggles is None:
        assert got.gear_toggles is None
    else:
        assert got.gear_toggles is not None
        np.testing.assert_array_equal(np.asarray(got.gear_toggles), np.asarray(ref.gear_toggles))

    for leaf in jax.tree_util.tree_leaves(got):
        if hasattr(leaf, "dtype"):
            assert leaf.dtype != jnp.float64


@pytest.mark.parametrize("shape", [(1, 10), (7, 10)])
@pytest.mark.parametrize("batched_tables", [False, True])
def test_scripted_sim_action_pallas_interpret_parity(
    shape: tuple[int, int],
    batched_tables: bool,
) -> None:
    """Verify full scripted_sim_action Pallas interpret vs XLA parity across shapes and table layouts."""
    batch, num_agents = shape
    assert (batch * num_agents) % PALLAS_BLOCK_SIZE != 0
    tables = _build_nav_tables(batched_batch=batch if batched_tables else None)
    assert supports_pallas_scripted_policy(tables)
    rules = ObjectiveRules(attacking_team=TEAM_SECURITY)
    params = default_scripted_params(tables, rules)

    # Test both held-waypoint phase (tick=35) and non-held-waypoint phase (tick=10).
    for tick_val in (10, 35):
        state, config = _build_comprehensive_state(batch, num_agents, tick_val=tick_val)
        key = jax.random.PRNGKey(99 + tick_val)
        fn_xla = jax.jit(
            lambda k, s, cfg=config: scripted_sim_action(
                k, s, tables, cfg, rules=rules, params=params, use_pallas=False
            )
        )
        fn_pallas = jax.jit(
            lambda k, s, cfg=config: scripted_sim_action(
                k, s, tables, cfg, rules=rules, params=params, use_pallas=True, pallas_interpret=True
            )
        )
        ref = fn_xla(key, state)
        got = fn_pallas(key, state)
        _assert_action_parity(got, ref)

        # Sanity-check behavioral invariants: dead agents do nothing, LOF blocks agent 0, defender 4 fires.
        assert not bool(got.combat.fire[0, 0])  # teammate 1 in LOF
        assert bool(got.combat.fire[0, 4])  # defender 4 has clear LOS on attacker 0
        np.testing.assert_allclose(np.asarray(got.move.move_xy[0, 9]), 0.0, atol=1e-6)


def test_scripted_sim_action_pallas_all_dead_and_zero_rays_ordnance() -> None:
    """Verify parity on all-dead blocks (early-out), zero rays, zero ordnance, and disabled patrol/sound."""
    batch, num_agents = 8, 10  # 80 agents -> 2 blocks, second block all dead
    tables = _build_nav_tables()
    rules = ObjectiveRules(attacking_team=TEAM_SECURITY)
    state, config = _build_comprehensive_state(batch, num_agents, num_rays=0, num_ord=1, tick_val=20)
    # Kill lanes 6 and 7 so the entire second 64-agent block is dead.
    alive = np.asarray(state.agents.alive).copy()
    alive[6:, :] = False
    state = state._replace(agents=state.agents._replace(alive=jnp.asarray(alive)))

    for patrol_enabled, sound_enabled in ((True, True), (False, False)):
        cfg_i = SimConfig(caps=config.caps, enable_sound_perception=sound_enabled)
        params: ScriptedPolicyParams = default_scripted_params(tables, rules)._replace(
            defender_patrol_enabled=patrol_enabled,
        )
        key = jax.random.PRNGKey(7)
        ref = scripted_sim_action(key, state, tables, cfg_i, rules=rules, params=params, use_pallas=False)
        got = scripted_sim_action(
            key, state, tables, cfg_i, rules=rules, params=params, use_pallas=True, pallas_interpret=True
        )
        _assert_action_parity(got, ref)
        np.testing.assert_allclose(np.asarray(got.move.move_xy[6:]), 0.0, atol=1e-6)


def test_scripted_sim_action_use_pallas_strict_errors_and_auto_fallback() -> None:
    """Explicit use_pallas=True raises ValueError on unsupported tables/backend; use_pallas=None falls back cleanly."""
    state, config = _build_comprehensive_state(2, 10)
    tables_no_grid = _build_nav_tables(with_area_grid=False)
    assert not supports_pallas_scripted_policy(tables_no_grid)
    key = jax.random.PRNGKey(11)

    with pytest.raises(ValueError, match="use_pallas=True requires SimStaticTables"):
        scripted_sim_action(key, state, tables_no_grid, config, use_pallas=True, pallas_interpret=True)

    # Default use_pallas=None silently falls back to XLA on unsupported tables and CPU.
    act_fallback = scripted_sim_action(key, state, tables_no_grid, config)
    act_xla = scripted_sim_action(key, state, tables_no_grid, config, use_pallas=False)
    _assert_action_parity(act_fallback, act_xla)

    if not pallas_triton_available():
        tables_ok = _build_nav_tables(with_area_grid=True)
        with pytest.raises(ValueError, match="without Pallas-Triton GPU support"):
            scripted_sim_action(key, state, tables_ok, config, use_pallas=True, pallas_interpret=False)
