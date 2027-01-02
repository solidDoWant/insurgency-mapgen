"""Unit and GPU parity tests for the ``jax.ffi`` + NVRTC fused scripted policy kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim._cuda_nvrtc import compile_module, cuda_available
from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_scripted_policy import (
    CUDA_SCRIPTED_POLICY_KERNEL_NAME,
    CUDA_SCRIPTED_POLICY_SOURCE,
    MAX_CUDA_SCRIPTED_AGENTS,
    supports_cuda_scripted_policy,
)
from mapgen.sim.core.ballistics import default_ballistics_tables
from mapgen.sim.core.explosives import ORD_C4
from mapgen.sim.core.map_bridge_nav import build_area_spatial_grid
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import (
    default_l1_opponent_mix,
    default_scripted_params,
    make_opponent_mix_npc_policy,
    scripted_sim_action,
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
) -> SimStaticTables:
    """Build a multi-area 2-storey nav graph with touching rects, walk tables, and area_grid."""
    area_cap = 20
    centers = np.zeros((area_cap, 3), dtype=np.float32)
    rects = np.zeros((area_cap, 4), dtype=np.float32)

    for r in range(4):
        for c in range(4):
            idx = r * 4 + c
            cx = float(c) * 200.0 + 100.0
            cy = float(r) * 200.0 + 100.0
            centers[idx] = [cx, cy, 0.0]
            rects[idx] = [cx - 100.0, cy - 100.0, cx + 100.0, cy + 100.0]

    # Elevated ledge (z=24, triggers ledge jump) and upper floor (z=120, triggers wrong-floor).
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

    for k in range(num_areas):
        for i in range(num_areas):
            for j in range(num_areas):
                cand = walk_dist[i, k] + walk_dist[k, j]
                if cand < walk_dist[i, j]:
                    walk_dist[i, j] = cand
                    walk_next[i, j] = walk_next[i, k]

    # Exercise objective-fallback routing when a spread anchor has no direct walk_next entry.
    walk_next[0, 5] = NO_INDEX

    # Stage 0: capture at area 15; Stage 1: weapon cache at area 10.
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


@dataclass(frozen=True)
class _ScriptedScenarioCfg:
    seed: int
    batch: int
    num_agents: int
    batched_tables: bool
    patrol_enabled: bool
    sound_enabled: bool
    num_rays: int
    num_ord: int
    tick_val: int


def _populate_lane_attackers(
    bufs: dict[str, np.ndarray],
    b: int,
    *,
    half: int,
    num_rays: int,
    j: float,
) -> None:
    bufs["pos"][b, 0] = [100.0 + j, 100.0, 0.0]
    bufs["vel"][b, 0] = [90.0, 0.0, 0.0]
    bufs["area_idx"][b, 0] = 0
    bufs["wp_idx"][b, 0] = 1
    bufs["weapon_id"][b, 0] = 1 if (b % 2 == 1) else 0

    if half > 1:
        bufs["pos"][b, 1] = [250.0 + j, 100.0, 0.0] if (b % 2 == 0) else [480.0, 480.0, 0.0]
        bufs["area_idx"][b, 1] = 1 if (b % 2 == 0) else 10
        bufs["fire_cd"][b, 1] = 0.08
        bufs["suppressed_wpn"][b, 1] = b % 2 == 0

    if half > 2:
        bufs["pos"][b, 2] = [500.0, 680.0, 0.0]
        bufs["vel"][b, 2] = [1.0, 0.0, 0.0]
        bufs["area_idx"][b, 2] = 14
        bufs["ammo_clip"][b, 2] = 0
        if num_rays > 0:
            bufs["ray_ring"][b, 2, 0, 0] = 0.05
            bufs["ray_ring"][b, 2, 1, 0] = 0.10

    if half > 3:
        bufs["pos"][b, 3] = [490.0, 490.0, 0.0]
        bufs["area_idx"][b, 3] = 10
        bufs["health"][b, 3] = 28.0
        bufs["suppression"][b, 3] = 55.0
        bufs["ammo_clip"][b, 3] = 4


def _populate_lane_defenders(
    bufs: dict[str, np.ndarray],
    b: int,
    *,
    half: int,
    num_agents: int,
    tick_val: int,
    j: float,
) -> None:
    bufs["pos"][b, half] = [400.0 + j, 100.0, 0.0]
    bufs["yaw"][b, half] = 180.0
    bufs["area_idx"][b, half] = 2
    bufs["stance"][b, half] = STANCE_PRONE if (b % 2 == 0) else STANCE_CROUCH
    bufs["sight"][b, 0, half] = True
    bufs["sight"][b, half, 0] = True

    for d in range(half + 1, num_agents):
        role = d - half
        if role == 1:
            bufs["pos"][b, d], bufs["area_idx"][b, d] = [120.0, 220.0, 0.0], 0
        elif role == 2:
            bufs["pos"][b, d], bufs["area_idx"][b, d] = [650.0, 650.0, 0.0], 15
        elif role == 3:
            bufs["pos"][b, d], bufs["area_idx"][b, d] = [300.0, 300.0, 0.0], 5
            if b % 3 == 0:
                bufs["last_seen_tick"][b, d, 0] = tick_val - 15
                bufs["last_seen_pos"][b, d, 0] = [110.0, 110.0, 0.0]
        elif role == 4:
            bufs["alive"][b, d] = False
            bufs["health"][b, d] = 0.0
            bufs["pos"][b, d], bufs["area_idx"][b, d] = [500.0, 500.0, 0.0], 10
        elif role == 5:
            bufs["alive"][b, d] = False
            bufs["active"][b, d] = False
            bufs["area_idx"][b, d] = NO_INDEX
        else:
            bufs["pos"][b, d], bufs["area_idx"][b, d] = [300.0 + 20.0 * role, 500.0, 0.0], 9


def _populate_lane(
    bufs: dict[str, np.ndarray],
    b: int,
    *,
    num_agents: int,
    num_rays: int,
    num_ord: int,
    tick_val: int,
) -> None:
    """Populate one lane with combat, reload, cover, patrol, cache C4, LOF, and dead agents."""
    half = max(1, num_agents // 2)
    j = float(b) * 3.0
    bufs["stage"][b] = 1 if (b % 2 == 1) else 0
    if b % 4 == 3:
        bufs["cap_prog"][b] = 0.4

    bufs["team"][b, :half] = TEAM_SECURITY
    bufs["team"][b, half:] = TEAM_INSURGENT
    _populate_lane_attackers(bufs, b, half=half, num_rays=num_rays, j=j)
    _populate_lane_defenders(bufs, b, half=half, num_agents=num_agents, tick_val=tick_val, j=j)

    if num_ord > 0 and b % 3 == 1:
        bufs["ord_active"][b, 0] = True
        bufs["ord_kind"][b, 0] = ORD_C4
        bufs["ord_pos"][b, 0] = [505.0, 505.0, 0.0]
        bufs["ord_vel"][b, 0] = [5.0, 0.0, 0.0]
        bufs["ord_owner"][b, 0] = 0


def _build_scenario(cfg: _ScriptedScenarioCfg) -> tuple[SimState, SimStaticTables, SimConfig]:
    caps = BucketCaps(agents=cfg.num_agents, ordnance=cfg.num_ord, rays=cfg.num_rays)
    config = SimConfig(caps=caps, enable_sound_perception=cfg.sound_enabled)
    state = init_empty_state(jax.random.PRNGKey(cfg.seed), cfg.batch, caps)
    tables = _build_nav_tables(batched_batch=cfg.batch if cfg.batched_tables else None)
    b, a = cfg.batch, cfg.num_agents

    bufs: dict[str, np.ndarray] = {
        "pos": np.zeros((b, a, 3), dtype=np.float32),
        "vel": np.zeros((b, a, 3), dtype=np.float32),
        "yaw": np.zeros((b, a), dtype=np.float32),
        "pitch": np.zeros((b, a), dtype=np.float32),
        "health": np.full((b, a), 100.0, dtype=np.float32),
        "stance": np.full((b, a), STANCE_STAND, dtype=np.int8),
        "team": np.full((b, a), TEAM_SECURITY, dtype=np.int8),
        "alive": np.ones((b, a), dtype=bool),
        "active": np.ones((b, a), dtype=bool),
        "on_ground": np.ones((b, a), dtype=bool),
        "area_idx": np.zeros((b, a), dtype=np.int32),
        "wp_idx": np.full((b, a), NO_INDEX, dtype=np.int32),
        "weapon_id": np.zeros((b, a), dtype=np.int32),
        "ammo_clip": np.full((b, a), 20, dtype=np.int16),
        "ammo_res": np.full((b, a), 60, dtype=np.int16),
        "fire_cd": np.zeros((b, a), dtype=np.float32),
        "suppressed_wpn": np.zeros((b, a), dtype=bool),
        "sight": np.zeros((b, a, a), dtype=bool),
        "last_seen_tick": np.full((b, a, a), -1, dtype=np.int32),
        "last_seen_pos": np.zeros((b, a, a, 3), dtype=np.float32),
        "suppression": np.zeros((b, a), dtype=np.float32),
        "deaf_ticks": np.zeros((b, a), dtype=np.int16),
        "deaf_scale": np.ones((b, a), dtype=np.float32),
        "ray_ring": np.ones((b, a, cfg.num_rays, 3), dtype=np.float32),
        "ord_active": np.zeros((b, cfg.num_ord), dtype=bool),
        "ord_kind": np.zeros((b, cfg.num_ord), dtype=np.int8),
        "ord_pos": np.zeros((b, cfg.num_ord, 3), dtype=np.float32),
        "ord_vel": np.zeros((b, cfg.num_ord, 3), dtype=np.float32),
        "ord_owner": np.full((b, cfg.num_ord), NO_INDEX, dtype=np.int32),
        "stage": np.zeros((b,), dtype=np.int32),
        "cap_prog": np.zeros((b,), dtype=np.float32),
    }
    for bi in range(b):
        _populate_lane(
            bufs,
            bi,
            num_agents=a,
            num_rays=cfg.num_rays,
            num_ord=cfg.num_ord,
            tick_val=cfg.tick_val,
        )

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
        ordnance_kind=jnp.asarray(bufs["ord_kind"]),
        ordnance_pos=jnp.asarray(bufs["ord_pos"]),
        ordnance_vel=jnp.asarray(bufs["ord_vel"]),
        ordnance_owner=jnp.asarray(bufs["ord_owner"]),
    )
    objectives = state.objectives._replace(
        stage=jnp.asarray(bufs["stage"]),
        capture_progress=jnp.asarray(bufs["cap_prog"]),
    )
    return (
        state._replace(
            tick=jnp.full((b,), cfg.tick_val, dtype=jnp.int32),
            agents=agents,
            perception=perception,
            world=world,
            objectives=objectives,
        ),
        tables,
        config,
    )


def _assert_action_parity(got: SimAction, ref: SimAction, *, atol: float = 1e-4) -> None:
    """Assert float32 parity within ``atol`` and exact int/bool parity across full SimAction PyTrees."""
    np.testing.assert_allclose(np.asarray(got.move.move_xy), np.asarray(ref.move.move_xy), atol=atol, rtol=atol)
    np.testing.assert_allclose(np.asarray(got.move.yaw_delta), np.asarray(ref.move.yaw_delta), atol=atol, rtol=atol)
    np.testing.assert_allclose(np.asarray(got.move.pitch_delta), np.asarray(ref.move.pitch_delta), atol=atol, rtol=atol)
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
        np.asarray(got.ordnance.throw_vel), np.asarray(ref.ordnance.throw_vel), atol=atol, rtol=atol
    )
    np.testing.assert_array_equal(np.asarray(got.ordnance.detonate_c4), np.asarray(ref.ordnance.detonate_c4))
    if ref.gear_toggles is None:
        assert got.gear_toggles is None
    else:
        assert got.gear_toggles is not None
        np.testing.assert_array_equal(np.asarray(got.gear_toggles), np.asarray(ref.gear_toggles))


def test_scripted_policy_kernel_source_valid() -> None:
    """Verify CUDA scripted policy source has typedefs before constants and compiles if NVRTC is present."""
    typedef_idx = CUDA_SCRIPTED_POLICY_SOURCE.index("typedef int int32_t;")
    const_idx = CUDA_SCRIPTED_POLICY_SOURCE.index("K_NO_INDEX")
    assert typedef_idx < const_idx
    assert f"void {CUDA_SCRIPTED_POLICY_KERNEL_NAME}(" in CUDA_SCRIPTED_POLICY_SOURCE
    assert "__syncthreads();" in CUDA_SCRIPTED_POLICY_SOURCE
    assert "eval_area_candidate" in CUDA_SCRIPTED_POLICY_SOURCE
    assert "wrap_yawf" in CUDA_SCRIPTED_POLICY_SOURCE
    if cuda_available():
        mod = compile_module(CUDA_SCRIPTED_POLICY_SOURCE, (CUDA_SCRIPTED_POLICY_KERNEL_NAME,))
        assert mod[CUDA_SCRIPTED_POLICY_KERNEL_NAME].name == CUDA_SCRIPTED_POLICY_KERNEL_NAME


def test_supports_cuda_scripted_policy_eligibility() -> None:
    """Check agent count and nav table eligibility for fused CUDA scripted policy."""
    tables = _build_nav_tables()
    assert supports_cuda_scripted_policy(tables, 1) is True
    assert supports_cuda_scripted_policy(tables, 2) is True
    assert supports_cuda_scripted_policy(tables, 16) is True
    assert supports_cuda_scripted_policy(tables, MAX_CUDA_SCRIPTED_AGENTS) is True
    assert supports_cuda_scripted_policy(tables, 0) is False
    assert supports_cuda_scripted_policy(tables, MAX_CUDA_SCRIPTED_AGENTS + 1) is False
    assert supports_cuda_scripted_policy(_build_nav_tables(with_area_grid=False), 8) is False


def test_scripted_sim_action_cpu_fallback_and_opt_out_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``MAPGEN_CUDA_FFI=0`` (or on CPU), ``scripted_sim_action`` matches pure-JAX reference."""
    cfg = _ScriptedScenarioCfg(
        seed=17,
        batch=4,
        num_agents=12,
        batched_tables=False,
        patrol_enabled=True,
        sound_enabled=True,
        num_rays=16,
        num_ord=4,
        tick_val=35,
    )
    state, tables, config = _build_scenario(cfg)
    rules = ObjectiveRules(attacking_team=TEAM_SECURITY)
    params = default_scripted_params(tables, rules)
    key = jax.random.PRNGKey(42)

    ref = scripted_sim_action(key, state, tables, config, rules=rules, params=params, use_pallas=False)
    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    assert cuda_ffi_available() is False
    out = scripted_sim_action(key, state, tables, config, rules=rules, params=params)
    _assert_action_parity(out, ref, atol=1e-5)

    # Opponent mix helper also falls back cleanly under MAPGEN_CUDA_FFI=0.
    mix_fn = make_opponent_mix_npc_policy(default_l1_opponent_mix())
    mix_out = mix_fn(key, state, tables, config, rules=rules)
    assert mix_out.move.move_xy.shape == (cfg.batch, cfg.num_agents, 2)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
@pytest.mark.parametrize(
    "cfg",
    [
        _ScriptedScenarioCfg(1, 4, 2, False, True, True, 16, 4, 10),
        _ScriptedScenarioCfg(2, 4, 8, False, True, True, 16, 4, 35),
        _ScriptedScenarioCfg(3, 7, 16, False, True, True, 16, 4, 35),
        _ScriptedScenarioCfg(4, 4, 12, True, True, True, 16, 4, 10),
        _ScriptedScenarioCfg(5, 4, 10, False, False, False, 0, 1, 20),
    ],
)
def test_cuda_ffi_scripted_policy_gpu_parity(cfg: _ScriptedScenarioCfg) -> None:
    """Fused CUDA FFI ``scripted_sim_action`` matches pure-JAX reference across scenarios."""
    state, tables, config = _build_scenario(cfg)
    rules = ObjectiveRules(attacking_team=TEAM_SECURITY)
    params = default_scripted_params(tables, rules)._replace(defender_patrol_enabled=cfg.patrol_enabled)
    key = jax.random.PRNGKey(100 + cfg.seed)

    @jax.jit
    def _run_ffi(k: jax.Array, s: SimState) -> SimAction:
        return scripted_sim_action(k, s, tables, config, rules=rules, params=params)

    @jax.jit
    def _run_ref(k: jax.Array, s: SimState) -> SimAction:
        return scripted_sim_action(k, s, tables, config, rules=rules, params=params, use_pallas=False)

    got = _run_ffi(key, state)
    ref = _run_ref(key, state)
    _assert_action_parity(got, ref, atol=1e-4)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
def test_cuda_ffi_opponent_mix_gpu_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fused CUDA FFI ``make_opponent_mix_npc_policy`` matches pure-JAX reference with per-lane overrides."""
    cfg = _ScriptedScenarioCfg(
        seed=99,
        batch=6,
        num_agents=16,
        batched_tables=False,
        patrol_enabled=True,
        sound_enabled=True,
        num_rays=16,
        num_ord=4,
        tick_val=35,
    )
    state, tables, config = _build_scenario(cfg)
    rules = ObjectiveRules(attacking_team=TEAM_SECURITY)
    mix_fn = make_opponent_mix_npc_policy(default_l1_opponent_mix())
    key = jax.random.PRNGKey(314)

    got = jax.jit(lambda k, s: mix_fn(k, s, tables, config, rules=rules))(key, state)
    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    ref = jax.jit(lambda k, s: mix_fn(k, s, tables, config, rules=rules))(key, state)
    _assert_action_parity(got, ref, atol=1e-4)
