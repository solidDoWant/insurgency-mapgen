"""Unit and GPU parity tests for the ``jax.ffi`` + NVRTC fused ballistics kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim._cuda_nvrtc import compile_module, cuda_available
from mapgen.sim.core._cuda_ballistics import (
    CUDA_BALLISTICS_STEP_KERNEL_NAME,
    MAX_CUDA_BALLISTICS_AGENTS,
    get_cuda_ballistics_source,
    supports_cuda_ballistics,
)
from mapgen.sim.core._cuda_ffi import cuda_ffi_available, stable_kernel_id
from mapgen.sim.core.ballistics import (
    RELOAD_NONE,
    BallisticsTables,
    CombatAction,
    CombatStepOut,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    BREAKABLE_WINDOW,
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    AgentState,
    BucketCaps,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    init_empty_state,
)


def _build_test_bvh(*, empty: bool = False) -> SightBVH:
    """Build a small 3D BVH containing a vertical wall at x=250 (y in [-100, 100], z in [0, 120])."""
    if empty:
        return build_sight_bvh(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64))
    verts = np.asarray(
        [
            # Occluding wall at x=250, y in [-80, 80], z in [0, 120]
            [250.0, -80.0, 0.0],
            [250.0, 80.0, 0.0],
            [250.0, 80.0, 120.0],
            [250.0, -80.0, 120.0],
            # Barrel-block wall at x=-40, y in [180, 240], z in [0, 120]
            [-40.0, 180.0, 0.0],
            [-40.0, 240.0, 0.0],
            [-40.0, 240.0, 120.0],
            [-40.0, 180.0, 120.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
        ],
        dtype=np.int64,
    )
    return build_sight_bvh(verts, faces)


def _build_weapon_tables(*, with_agent_armour: bool = False, batch: int = 1, num_agents: int = 2) -> BallisticsTables:
    """Build a 3-weapon table covering rifle, pistol, and round-by-round shotgun."""
    base = default_ballistics_tables()
    agent_armour = jnp.full((batch, num_agents), 20.0, dtype=jnp.float32) if with_agent_armour else None
    return base._replace(
        clip_size=jnp.asarray([30, 15, 6], dtype=jnp.int16),
        fire_interval=jnp.asarray([0.1, 0.15, 0.5], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([0.3, 0.25, 0.4], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([0.4, 0.35, 0.5], dtype=jnp.float32),
        draw_time=jnp.asarray([0.3, 0.2, 0.4], dtype=jnp.float32),
        sights_time=jnp.asarray([0.2, 0.15, 0.25], dtype=jnp.float32),
        base_damage=jnp.asarray([55.0, 35.0, 80.0], dtype=jnp.float32),
        min_damage=jnp.asarray([25.0, 15.0, 30.0], dtype=jnp.float32),
        falloff_start=jnp.asarray([400.0, 250.0, 200.0], dtype=jnp.float32),
        falloff_end=jnp.asarray([2000.0, 1200.0, 900.0], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 4.0, 0.7], [1.0, 3.0, 0.7], [1.0, 2.5, 0.8]], dtype=jnp.float32),
        penetration_power=jnp.asarray([90.0, 40.0, 60.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([1.2, 0.8, 2.5], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.4, 0.25, 0.7], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([6.0, 8.0, 5.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.005, 0.008, 0.015], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.001, 0.002, 0.008], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.008, 0.006, 0.015], dtype=jnp.float32),
        spread_recover_rate=jnp.asarray([0.08, 0.1, 0.06], dtype=jnp.float32),
        suppression_increment=jnp.asarray([35.0, 20.0, 45.0], dtype=jnp.float32),
        armour_loss=jnp.asarray(15.0, dtype=jnp.float32),
        armour_hitgroup_mult=jnp.asarray([0.85, 1.0, 0.95], dtype=jnp.float32),
        armour_pen_damage_scale=jnp.asarray(0.9, dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(0.25, dtype=jnp.float32),
        friendly_fire_spawn_scale=jnp.asarray(0.0, dtype=jnp.float32),
        agent_armour_loss=agent_armour,
        defender_damage_scale=jnp.asarray(0.9, dtype=jnp.float32),
        defender_spread_scale=jnp.asarray(1.2, dtype=jnp.float32),
        closed_bolt=jnp.asarray([True, True, False], dtype=jnp.bool_),
        single_round=jnp.asarray([False, False, True], dtype=jnp.bool_),
        is_shotgun=jnp.asarray([False, False, True], dtype=jnp.bool_),
        can_reload_crawl=jnp.asarray([False, True, False], dtype=jnp.bool_),
        can_reload_sprint=jnp.asarray([True, True, False], dtype=jnp.bool_),
        can_reload_jump=jnp.asarray([False, False, False], dtype=jnp.bool_),
        recoil_aim_punch=jnp.asarray([0.55, 0.4, 0.6], dtype=jnp.float32),
        recoil_base_scale=jnp.asarray([1.0, 1.0, 1.1], dtype=jnp.float32),
        recoil_move_scale=jnp.asarray([1.5, 1.2, 1.4], dtype=jnp.float32),
        recoil_stand_scale=jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float32),
        recoil_crouch_scale=jnp.asarray([0.75, 0.8, 0.75], dtype=jnp.float32),
        recoil_prone_scale=jnp.asarray([0.4, 0.5, 0.45], dtype=jnp.float32),
        recoil_max_scale=jnp.asarray([2.0, 1.8, 2.2], dtype=jnp.float32),
        recoil_bipod_scale=jnp.asarray([0.35, 0.5, 0.5], dtype=jnp.float32),
        put_away_time=jnp.asarray([0.1, 0.05, 0.15], dtype=jnp.float32),
        first_draw_time=jnp.asarray([0.4, 0.3, 0.5], dtype=jnp.float32),
        put_away_empty_time=jnp.asarray([0.12, 0.08, 0.15], dtype=jnp.float32),
        draw_empty_time=jnp.asarray([0.35, 0.25, 0.45], dtype=jnp.float32),
        reload_fire_gap_tactical=jnp.asarray([0.1, 0.05, 0.0], dtype=jnp.float32),
        reload_fire_gap_dry=jnp.asarray([0.15, 0.1, 0.0], dtype=jnp.float32),
        reload_first_round=jnp.asarray([0.0, 0.0, 0.2], dtype=jnp.float32),
        reload_per_round=jnp.asarray([0.0, 0.0, 0.15], dtype=jnp.float32),
        reload_finish=jnp.asarray([0.0, 0.0, 0.1], dtype=jnp.float32),
        reload_interrupt=jnp.asarray([0.0, 0.0, 0.05], dtype=jnp.float32),
        cocking_time=jnp.asarray([0.0, 0.0, 0.2], dtype=jnp.float32),
        has_melee=jnp.asarray(True, dtype=jnp.bool_),
    )


def _build_tables(
    *,
    batch: int = 2,
    num_agents: int = 8,
    batched_obstacles: bool = False,
    with_obstacles: bool = True,
    with_spawn_zones: bool = True,
    with_agent_armour: bool = False,
    sight_table_ndim: int = 2,
    empty_bvh: bool = False,
) -> SimStaticTables:
    area_cap = 4
    centers = np.asarray(
        [[0.0, 0.0, 0.0], [150.0, 0.0, 0.0], [0.0, 300.0, 0.0], [350.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    rects = np.asarray(
        [
            [-100.0, -100.0, 100.0, 100.0],
            [100.0, -100.0, 240.0, 100.0],
            [-100.0, 200.0, 100.0, 400.0],
            [260.0, -100.0, 460.0, 100.0],
        ],
        dtype=np.float32,
    )
    sight_table: jax.Array | None = None
    if sight_table_ndim == 2:
        sight_table = jnp.ones((area_cap, area_cap), dtype=jnp.bool_)
    elif sight_table_ndim == 3:
        sight_table = jnp.ones((batch, area_cap, area_cap), dtype=jnp.bool_)
    elif sight_table_ndim == 4:
        sight_table = jnp.ones((area_cap, area_cap, 2, 2), dtype=jnp.bool_)
    elif sight_table_ndim == 5:
        sight_table = jnp.ones((batch, area_cap, area_cap, 2, 2), dtype=jnp.bool_)

    def _maybe_batch(arr: np.ndarray, dtype: Any) -> jax.Array:
        j = jnp.asarray(arr, dtype=dtype)
        return jnp.broadcast_to(j[None, ...], (batch, *j.shape)) if batched_obstacles else j

    door_bounds = door_valid = brk_bounds = brk_valid = brk_kind = None
    if with_obstacles:
        door_np = np.asarray(
            [
                [90.0, -25.0, 0.0, 105.0, 25.0, 90.0],
                [90.0, 480.0, 0.0, 105.0, 520.0, 90.0],
            ],
            dtype=np.float32,
        )
        brk_np = np.asarray(
            [
                [120.0, 275.0, 0.0, 145.0, 325.0, 80.0],
                [120.0, 575.0, 0.0, 145.0, 625.0, 80.0],
            ],
            dtype=np.float32,
        )
        door_bounds = _maybe_batch(door_np, jnp.float32)
        door_valid = _maybe_batch(np.ones((2,), dtype=bool), jnp.bool_)
        brk_bounds = _maybe_batch(brk_np, jnp.float32)
        brk_valid = _maybe_batch(np.ones((2,), dtype=bool), jnp.bool_)
        brk_kind = _maybe_batch(np.asarray([BREAKABLE_CRATE, BREAKABLE_WINDOW], dtype=np.int8), jnp.int8)

    spawn_zones = (
        jnp.asarray(
            [
                [
                    [-500.0, -500.0, 0.0, 100.0],
                    [500.0, 500.0, 0.0, 100.0],
                ]
            ],
            dtype=jnp.float32,
        )
        if with_spawn_zones
        else None
    )

    return SimStaticTables(
        area_centers=jnp.asarray(centers),
        area_rects=jnp.asarray(rects),
        area_heights=jnp.tile(jnp.asarray([0.0, 128.0], dtype=jnp.float32), (area_cap, 1)),
        edge_src=jnp.zeros((8,), dtype=jnp.int32),
        edge_dst=jnp.zeros((8,), dtype=jnp.int32),
        edge_flags=jnp.zeros((8,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(area_cap),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(2 if with_obstacles else 0),
        num_breakables=jnp.int32(2 if with_obstacles else 0),
        sight_table=sight_table,
        sight_bvh=_build_test_bvh(empty=empty_bvh),
        weapon_tables=_build_weapon_tables(with_agent_armour=with_agent_armour, batch=batch, num_agents=num_agents),
        door_bounds=door_bounds,
        door_valid=door_valid,
        breakable_bounds=brk_bounds,
        breakable_valid=brk_valid,
        breakable_kind=brk_kind,
        spawn_zones=spawn_zones,
    )


@dataclass(frozen=True)
class _BallisticsScenarioCfg:
    seed: int
    batch: int
    num_agents: int
    batched_obstacles: bool
    with_obstacles: bool
    with_spawn_zones: bool
    with_agent_armour: bool
    sight_table_ndim: int


def _populate_combat_roles(b: int, a: int, arrays: dict[str, np.ndarray]) -> None:
    """Assign diverse combat roles across agents in every batch lane."""
    for bi in range(b):
        for ai in range(a):
            role = ai % 8
            if role == 0:
                arrays["pos"][bi, ai] = [0.0, 0.0, 0.0]
                arrays["fire_act"][bi, ai] = True
                arrays["sights_act"][bi, ai] = True
            elif role == 1:
                arrays["pos"][bi, ai] = [0.0, 300.0, 0.0]
                arrays["fire_act"][bi, ai] = True
            elif role == 2:
                arrays["pos"][bi, ai] = [0.0, 150.0, 0.0]
                arrays["wid"][bi, ai], arrays["clip"][bi, ai], arrays["reserve"][bi, ai] = 2, 2, 8
                arrays["reload_act"][bi, ai] = True
            elif role == 3:
                arrays["pos"][bi, ai] = [-500.0, -500.0, 0.0]
                arrays["switch_act"][bi, ai] = 1
            elif role == 4:
                arrays["pos"][bi, ai] = [180.0, 0.0, 0.0]
                arrays["yaw"][bi, ai], arrays["health"][bi, ai] = 180.0, 40.0
                arrays["stance"][bi, ai], arrays["fire_act"][bi, ai] = STANCE_CROUCH, True
            elif role == 5:
                arrays["pos"][bi, ai] = [200.0, 300.0, 0.0]
                arrays["yaw"][bi, ai], arrays["fire_act"][bi, ai] = 180.0, True
            elif role == 6:
                arrays["pos"][bi, ai] = [0.0, 450.0, 0.0]
                arrays["slot"][bi, ai], arrays["swing_timer"][bi, ai] = WEAPON_SLOT_KNIFE, 0.05
            else:
                arrays["pos"][bi, ai] = [50.0, 450.0, 0.0]
                arrays["stance"][bi, ai] = STANCE_PRONE


def _build_scenario(
    cfg: _BallisticsScenarioCfg,
) -> tuple[AgentState, PerceptionState, CombatAction, WorldDynamicState | None, SimStaticTables, SimConfig]:
    """Build a rich multi-agent combat scenario exercising firing, reload, switch, melee, doors, crates, FF, BVH."""
    b, a = cfg.batch, cfg.num_agents
    caps = BucketCaps(agents=a, areas=4, doors=2, breakables=2)
    config = SimConfig(caps=caps, dt=0.1, enable_sights=True, enable_bipod=True, enable_weapon_lowering=True)
    state = init_empty_state(jax.random.PRNGKey(cfg.seed), b, caps)
    tables = _build_tables(
        batch=b,
        num_agents=a,
        batched_obstacles=cfg.batched_obstacles,
        with_obstacles=cfg.with_obstacles,
        with_spawn_zones=cfg.with_spawn_zones,
        with_agent_armour=cfg.with_agent_armour,
        sight_table_ndim=cfg.sight_table_ndim,
    )

    arrays: dict[str, np.ndarray] = {
        "pos": np.zeros((b, a, 3), dtype=np.float32),
        "yaw": np.zeros((b, a), dtype=np.float32),
        "stance": np.full((b, a), STANCE_STAND, dtype=np.int8),
        "health": np.full((b, a), 100.0, dtype=np.float32),
        "slot": np.zeros((b, a), dtype=np.int8),
        "wid": np.zeros((b, a), dtype=np.int32),
        "clip": np.full((b, a), 30, dtype=np.int16),
        "reserve": np.full((b, a), 60, dtype=np.int16),
        "swing_timer": np.zeros((b, a), dtype=np.float32),
        "fire_act": np.zeros((b, a), dtype=bool),
        "reload_act": np.zeros((b, a), dtype=bool),
        "switch_act": np.full((b, a), NO_INDEX, dtype=np.int8),
        "sights_act": np.zeros((b, a), dtype=bool),
    }
    _populate_combat_roles(b, a, arrays)

    team = np.tile(np.where(np.arange(a) < max(1, a // 2), TEAM_SECURITY, TEAM_INSURGENT), (b, 1)).astype(np.int8)
    agents = state.agents._replace(
        pos=jnp.asarray(arrays["pos"]),
        vel=jnp.zeros((b, a, 3), dtype=jnp.float32),
        yaw=jnp.asarray(arrays["yaw"]),
        pitch=jnp.zeros((b, a), dtype=jnp.float32),
        stance=jnp.asarray(arrays["stance"]),
        health=jnp.asarray(arrays["health"]),
        alive=jnp.ones((b, a), dtype=jnp.bool_),
        active_mask=jnp.ones((b, a), dtype=jnp.bool_),
        on_ground=jnp.ones((b, a), dtype=jnp.bool_),
        area_idx=jnp.zeros((b, a), dtype=jnp.int32),
        team=jnp.asarray(team),
        weapon=state.agents.weapon._replace(
            slot=jnp.asarray(arrays["slot"]),
            weapon_id=jnp.asarray(arrays["wid"]),
            other_slot_weapon_id=jnp.ones((b, a), dtype=jnp.int32),
            ammo_in_clip=jnp.asarray(arrays["clip"]),
            ammo_reserve=jnp.asarray(arrays["reserve"]),
            other_slot_clip=jnp.full((b, a), 15, dtype=jnp.int16),
            other_slot_reserve=jnp.full((b, a), 45, dtype=jnp.int16),
            draw_timer=jnp.zeros((b, a), dtype=jnp.float32),
            swing_timer=jnp.asarray(arrays["swing_timer"]),
            reload_kind=jnp.full((b, a), RELOAD_NONE, dtype=jnp.int8),
        ),
    )
    action = CombatAction(
        fire=jnp.asarray(arrays["fire_act"]),
        reload=jnp.asarray(arrays["reload_act"]),
        switch_slot=jnp.asarray(arrays["switch_act"]),
        sights_up=jnp.asarray(arrays["sights_act"]),
        aim_group=jnp.zeros((b, a), dtype=jnp.int8),
    )
    world: WorldDynamicState | None = None
    if cfg.with_obstacles:
        world = state.world._replace(
            door_open=jnp.broadcast_to(jnp.asarray([False, True], dtype=jnp.bool_)[None, :], (b, 2)),
            breakable_hp=jnp.broadcast_to(jnp.asarray([80.0, 50.0], dtype=jnp.float32)[None, :], (b, 2)),
        )
    return agents, state.perception, action, world, tables, config


def _assert_ballistics_parity(got: CombatStepOut, ref: CombatStepOut, *, atol: float = 1e-4) -> None:
    """Assert float32 parity within ``atol`` and exact int/bool parity across all ballistics outputs."""
    float_pairs = [
        ("yaw", got.agents.yaw, ref.agents.yaw),
        ("pitch", got.agents.pitch, ref.agents.pitch),
        ("health", got.agents.health, ref.agents.health),
        ("stamina", got.agents.stamina, ref.agents.stamina),
        ("fire_cooldown", got.agents.weapon.fire_cooldown, ref.agents.weapon.fire_cooldown),
        ("reload_timer", got.agents.weapon.reload_timer, ref.agents.weapon.reload_timer),
        ("reload_elapsed", got.agents.weapon.reload_elapsed, ref.agents.weapon.reload_elapsed),
        ("draw_timer", got.agents.weapon.draw_timer, ref.agents.weapon.draw_timer),
        ("recoil_pitch", got.agents.weapon.recoil_pitch, ref.agents.weapon.recoil_pitch),
        ("recoil_yaw", got.agents.weapon.recoil_yaw, ref.agents.weapon.recoil_yaw),
        ("spread", got.agents.weapon.spread, ref.agents.weapon.spread),
        ("sights_up", got.agents.weapon.sights_up, ref.agents.weapon.sights_up),
        ("swing_timer", got.agents.weapon.swing_timer, ref.agents.weapon.swing_timer),
        ("melee_cooldown", got.agents.weapon.melee_cooldown, ref.agents.weapon.melee_cooldown),
        ("damage_dealt", got.damage_dealt, ref.damage_dealt),
        ("damage_taken", got.damage_taken, ref.damage_taken),
        ("team_damage", got.team_damage, ref.team_damage),
        ("suppression_added", got.suppression_added, ref.suppression_added),
    ]
    for name, a_val, b_val in float_pairs:
        np.testing.assert_allclose(
            np.asarray(a_val),
            np.asarray(b_val),
            atol=atol,
            rtol=atol,
            equal_nan=True,
            err_msg=f"float mismatch in {name}",
        )

    if ref.breakable_damage is None:
        assert got.breakable_damage is None
    else:
        assert got.breakable_damage is not None
        np.testing.assert_allclose(
            np.asarray(got.breakable_damage),
            np.asarray(ref.breakable_damage),
            atol=atol,
            rtol=atol,
            err_msg="float mismatch in breakable_damage",
        )

    exact_pairs = [
        ("alive", got.agents.alive, ref.agents.alive),
        ("slot", got.agents.weapon.slot, ref.agents.weapon.slot),
        ("weapon_id", got.agents.weapon.weapon_id, ref.agents.weapon.weapon_id),
        ("ammo_in_clip", got.agents.weapon.ammo_in_clip, ref.agents.weapon.ammo_in_clip),
        ("ammo_reserve", got.agents.weapon.ammo_reserve, ref.agents.weapon.ammo_reserve),
        ("spare_mags", got.agents.weapon.spare_mags, ref.agents.weapon.spare_mags),
        ("reload_kind", got.agents.weapon.reload_kind, ref.agents.weapon.reload_kind),
        ("other_slot_weapon_id", got.agents.weapon.other_slot_weapon_id, ref.agents.weapon.other_slot_weapon_id),
        ("other_slot_clip", got.agents.weapon.other_slot_clip, ref.agents.weapon.other_slot_clip),
        ("other_slot_reserve", got.agents.weapon.other_slot_reserve, ref.agents.weapon.other_slot_reserve),
        ("other_slot_spare_mags", got.agents.weapon.other_slot_spare_mags, ref.agents.weapon.other_slot_spare_mags),
        ("bipod_deployed", got.agents.weapon.bipod_deployed, ref.agents.weapon.bipod_deployed),
        ("trigger_held", got.agents.weapon.trigger_held, ref.agents.weapon.trigger_held),
        ("load_stop", got.agents.weapon.load_stop, ref.agents.weapon.load_stop),
        ("racked", got.agents.weapon.racked, ref.agents.weapon.racked),
        ("other_slot_racked", got.agents.weapon.other_slot_racked, ref.agents.weapon.other_slot_racked),
        ("uncocked", got.agents.weapon.uncocked, ref.agents.weapon.uncocked),
        ("other_slot_uncocked", got.agents.weapon.other_slot_uncocked, ref.agents.weapon.other_slot_uncocked),
        ("kills", got.kills, ref.kills),
        ("team_kills", got.team_kills, ref.team_kills),
        ("deaths", got.deaths, ref.deaths),
        ("fired", got.fired, ref.fired),
    ]
    for name, a_val, b_val in exact_pairs:
        np.testing.assert_array_equal(np.asarray(a_val), np.asarray(b_val), err_msg=f"exact mismatch in {name}")


def test_ballistics_kernel_source_valid() -> None:
    """Verify CUDA ballistics kernel source has typedefs before constants and compiles when NVRTC is available."""
    src = get_cuda_ballistics_source()
    assert src.index("typedef int int32_t;") < src.index("static constexpr int32_t")
    assert f"void {CUDA_BALLISTICS_STEP_KERNEL_NAME}(" in src
    assert "bvh_segment_blocked" in src
    assert "intersect_body_cylinders" in src
    assert "ray_hits_aabb_f" in src
    assert "lookup_area_sight_ij" in src
    assert "__syncthreads();" in src
    kid1 = stable_kernel_id(src, CUDA_BALLISTICS_STEP_KERNEL_NAME)
    kid2 = stable_kernel_id(src, CUDA_BALLISTICS_STEP_KERNEL_NAME)
    assert kid1 == kid2
    assert kid1 != 0
    if cuda_available():
        mod = compile_module(src, (CUDA_BALLISTICS_STEP_KERNEL_NAME,))
        assert mod[CUDA_BALLISTICS_STEP_KERNEL_NAME].name == CUDA_BALLISTICS_STEP_KERNEL_NAME


def test_supports_cuda_ballistics_eligibility() -> None:
    """Check agent count, BVH, and sight_table requirements for fused CUDA ballistics eligibility."""
    tables = _build_tables(batch=2, num_agents=8)
    assert supports_cuda_ballistics(tables, 2) is True
    assert supports_cuda_ballistics(tables, 16) is True
    assert supports_cuda_ballistics(tables, MAX_CUDA_BALLISTICS_AGENTS) is True
    assert supports_cuda_ballistics(tables, 0) is False
    assert supports_cuda_ballistics(tables, MAX_CUDA_BALLISTICS_AGENTS + 1) is False
    assert supports_cuda_ballistics(None, 8) is False
    assert supports_cuda_ballistics(tables._replace(sight_bvh=None), 8) is False
    assert supports_cuda_ballistics(tables._replace(sight_bvh=_build_test_bvh(empty=True)), 8) is False
    assert supports_cuda_ballistics(tables._replace(sight_table=None), 8) is True
    assert supports_cuda_ballistics(_build_tables(batch=2, num_agents=8, sight_table_ndim=4), 8) is True


def test_step_ballistics_cpu_fallback_and_opt_out_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``MAPGEN_CUDA_FFI=0`` (or on CPU), ``step_ballistics`` matches pure-JAX reference."""
    cfg = _BallisticsScenarioCfg(
        seed=7,
        batch=2,
        num_agents=8,
        batched_obstacles=False,
        with_obstacles=True,
        with_spawn_zones=True,
        with_agent_armour=True,
        sight_table_ndim=2,
    )
    agents, perc, action, world, tables, sim_cfg = _build_scenario(cfg)
    key = jax.random.PRNGKey(101)
    ref = step_ballistics(key, agents, perc, action, tables, sim_cfg, world=world, use_pallas=False)
    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    assert cuda_ffi_available() is False
    out = step_ballistics(key, agents, perc, action, tables, sim_cfg, world=world)
    _assert_ballistics_parity(out, ref, atol=1e-5)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
@pytest.mark.parametrize(
    "cfg",
    [
        _BallisticsScenarioCfg(1, 2, 2, False, True, True, False, 2),
        _BallisticsScenarioCfg(2, 4, 8, False, True, True, True, 2),
        _BallisticsScenarioCfg(3, 4, 16, False, True, True, False, 4),
        _BallisticsScenarioCfg(4, 3, 8, True, True, False, False, 3),
        _BallisticsScenarioCfg(5, 4, 8, False, False, False, False, 0),
    ],
)
def test_cuda_ffi_ballistics_gpu_parity_multi_tick(cfg: _BallisticsScenarioCfg) -> None:
    """Fused CUDA FFI ``step_ballistics`` matches pure-JAX reference across multi-tick rollouts."""
    agents, perc, action, world, tables, sim_cfg = _build_scenario(cfg)

    @jax.jit
    def _run_ffi(k: jax.Array, ag: AgentState, act: CombatAction) -> CombatStepOut:
        return step_ballistics(k, ag, perc, act, tables, sim_cfg, world=world)

    @jax.jit
    def _run_ref(k: jax.Array, ag: AgentState, act: CombatAction) -> CombatStepOut:
        return step_ballistics(k, ag, perc, act, tables, sim_cfg, world=world, use_pallas=False)

    ag_ffi = agents
    ag_ref = agents
    for tick in range(6):
        k = jax.random.PRNGKey(cfg.seed * 100 + tick)
        # On tick 1, request another switch while draw_timer > 0 to exercise draw commitment.
        act = action
        if tick == 1:
            act = action._replace(switch_slot=jnp.full(action.switch_slot.shape, 0, dtype=jnp.int8))
        out_ffi = _run_ffi(k, ag_ffi, act)
        out_ref = _run_ref(k, ag_ref, act)
        _assert_ballistics_parity(out_ffi, out_ref, atol=1e-4)
        ag_ffi = out_ffi.agents
        ag_ref = out_ref.agents


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
def test_cuda_ffi_ballistics_team_kill_and_spawn_ff_parity() -> None:
    """Verify friendly-fire quarter-damage, team-kill attribution, and spawn-zone FF immunity on GPU."""
    cfg = _BallisticsScenarioCfg(
        seed=42,
        batch=2,
        num_agents=4,
        batched_obstacles=False,
        with_obstacles=False,
        with_spawn_zones=True,
        with_agent_armour=False,
        sight_table_ndim=2,
    )
    agents, perc, action, world, tables, sim_cfg = _build_scenario(cfg)
    # Agents 0 & 1 are same team outside spawn (FF kill), agents 2 & 3 are same team inside spawn (0 FF).
    pos = jnp.asarray(
        [
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [-500.0, -500.0, 0.0], [-460.0, -500.0, 0.0]],
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [-500.0, -500.0, 0.0], [-460.0, -500.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    team = jnp.full((2, 4), TEAM_SECURITY, dtype=jnp.int8)
    health = jnp.asarray([[100.0, 10.0, 100.0, 10.0], [100.0, 10.0, 100.0, 10.0]], dtype=jnp.float32)
    yaw = jnp.zeros((2, 4), dtype=jnp.float32)
    agents = agents._replace(pos=pos, team=team, health=health, yaw=yaw)
    fire = jnp.asarray([[True, False, True, False], [True, False, True, False]], dtype=jnp.bool_)
    act = action._replace(fire=fire, reload=jnp.zeros_like(fire), switch_slot=jnp.full((2, 4), NO_INDEX, jnp.int8))

    key = jax.random.PRNGKey(999)
    out_ffi = jax.jit(lambda k, ag: step_ballistics(k, ag, perc, act, tables, sim_cfg, world=world))(key, agents)
    out_ref = jax.jit(lambda k, ag: step_ballistics(k, ag, perc, act, tables, sim_cfg, world=world, use_pallas=False))(
        key, agents
    )
    _assert_ballistics_parity(out_ffi, out_ref, atol=1e-4)
    assert int(out_ffi.team_kills[0, 0]) == 1
    assert float(out_ffi.team_damage[0, 2]) == 0.0
