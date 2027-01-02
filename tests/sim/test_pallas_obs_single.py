"""Parity and Triton lowering tests for the fused Pallas-Triton ``build_obs_single`` kernel."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.triton import lowering as triton_lowering
from jax._src.state.types import AbstractRef

from mapgen.sim.core import (
    BucketCaps,
    ObjectiveRules,
    SimConfig,
    SimState,
    SimStaticTables,
    build_obs,
    build_obs_single,
    l0_obs_dim,
    obs_dim,
    sim_reset,
    slice_l0_obs,
)
from mapgen.sim.core._obs_single_pallas import OBS_SINGLE_BLOCK_B, build_obs_single_pallas
from mapgen.sim.core.ballistics import (
    LAUNCHER_CLASS_ROCKET,
    LauncherTables,
    default_ballistics_tables,
)
from mapgen.sim.core.explosives import (
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FLASH,
    ORD_FRAG,
    ORD_ROCKET,
    ORD_SMOKE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_INCID,
    UNDERBARREL_M203_SMOKE,
)
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    WEAPON_SLOT_PRIMARY,
    WEAPON_SLOT_SECONDARY,
    init_gear_state,
    init_pickup_state,
)
from mapgen.sim.core.step_obs import OBS_WEAPON_SLOT_IDX, _build_pallas_weapon_tables


def _make_rich_tables(
    rng: np.random.Generator,
    caps: BucketCaps,
    *,
    batch_size: int,
    batched_tables: bool,
    with_obj_area_idx: bool,
    with_obj_area_mask: bool,
    with_launchers: bool,
) -> SimStaticTables:
    """Build randomized static nav/objective/weapon tables for parity tests."""
    centers_np = rng.uniform(-600.0, 600.0, size=(caps.areas, 3)).astype(np.float32)
    walk_next_np = rng.integers(0, caps.areas, size=(caps.areas, caps.areas)).astype(np.int32)
    obj_zones_np = np.asarray(
        [[200.0, 100.0, 0.0, 180.0, 0.0], [-200.0, -100.0, 0.0, 180.0, 1.0]],
        dtype=np.float32,
    )

    def _maybe_batch(arr: np.ndarray, dtype: Any) -> jax.Array:
        j = jnp.asarray(arr, dtype=dtype)
        return j if not batched_tables else jnp.broadcast_to(j[None, ...], (batch_size, *j.shape))

    obj_area_idx = _maybe_batch(np.asarray([2, 5], dtype=np.int32), jnp.int32) if with_obj_area_idx else None
    obj_area_mask = None
    if with_obj_area_mask:
        mask_np = np.zeros((2, caps.areas), dtype=np.bool_)
        mask_np[0, [0, 1, 2]] = True
        mask_np[1, [4, 5]] = True
        obj_area_mask = _maybe_batch(mask_np, jnp.bool_)

    weapon_tables = default_ballistics_tables()
    if with_launchers:
        lt = LauncherTables(
            carry_kind=jnp.asarray([0], dtype=jnp.int8),
            underbarrel_kind=jnp.asarray([0], dtype=jnp.int8),
            ordnance_class=jnp.asarray([LAUNCHER_CLASS_ROCKET], dtype=jnp.int8),
            single_use=jnp.asarray([False], dtype=jnp.bool_),
            clip_rounds=jnp.asarray([1], dtype=jnp.int16),
            clips_carried=jnp.asarray([2], dtype=jnp.int16),
            start_speed=jnp.asarray([1500.0], dtype=jnp.float32),
            top_speed=jnp.asarray([2000.0], dtype=jnp.float32),
            gravity=jnp.asarray([0.0], dtype=jnp.float32),
            arming_distance=jnp.asarray([0.0], dtype=jnp.float32),
            arming_delay=jnp.asarray([0.0], dtype=jnp.float32),
            blast_damage=jnp.asarray([250.0], dtype=jnp.float32),
            blast_radius=jnp.asarray([350.0], dtype=jnp.float32),
            switch_time=jnp.asarray([0.5], dtype=jnp.float32),
            switch_out_time=jnp.asarray([0.5], dtype=jnp.float32),
            reload_time=jnp.asarray([4.5], dtype=jnp.float32),
        )
        weapon_tables = weapon_tables._replace(launcher_tables=lt)

    num_areas_arr = (
        jnp.full((batch_size,), caps.areas, dtype=jnp.int32)
        if batched_tables
        else jnp.asarray(caps.areas, dtype=jnp.int32)
    )
    return SimStaticTables(
        area_centers=_maybe_batch(centers_np, jnp.float32),
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=_maybe_batch(walk_next_np, jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), 100.0, dtype=jnp.float32),
        num_areas=num_areas_arr,
        num_edges=jnp.asarray(caps.edges, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        objective_zones=_maybe_batch(obj_zones_np, jnp.float32),
        objective_area_idx=obj_area_idx,
        objective_area_mask=obj_area_mask,
        weapon_tables=weapon_tables,
    )


def _make_rich_state(
    seed: int = 123,
    *,
    batch_size: int = 4,
    num_agents: int = 10,
    num_rays: int = 16,
    aim_obs_noise_scale: float = 1.0,
    enemy_weapon_unknown_prob: float = 0.5,
    batched_tables: bool = False,
    with_obj_area_idx: bool = False,
    with_obj_area_mask: bool = False,
    with_launchers: bool = False,
) -> tuple[SimState, SimStaticTables, SimConfig, jax.Array, jax.Array]:
    """Construct a rich randomized SimState exercising every observation channel."""
    rng = np.random.default_rng(seed)
    caps = BucketCaps(
        areas=8,
        edges=16,
        doors=2,
        breakables=2,
        agents=num_agents,
        ordnance=8,
        smoke=4,
        fire=4,
        rays=num_rays,
        pickups=4,
    )
    tables = _make_rich_tables(
        rng,
        caps,
        batch_size=batch_size,
        batched_tables=batched_tables,
        with_obj_area_idx=with_obj_area_idx,
        with_obj_area_mask=with_obj_area_mask,
        with_launchers=with_launchers,
    )
    config = SimConfig(
        caps=caps,
        enable_rays=num_rays > 0,
        enable_sound_perception=True,
        enable_explosives=True,
        enable_gear_toggles=True,
        aim_obs_noise_scale=aim_obs_noise_scale,
        enemy_weapon_unknown_prob=enemy_weapon_unknown_prob,
    )
    state, _ = sim_reset(
        jax.random.key(seed), tables, config, batch_size=batch_size, rules=ObjectiveRules(num_stages=2)
    )

    pos = jnp.asarray(rng.uniform(-500.0, 500.0, size=(batch_size, num_agents, 3)), dtype=jnp.float32)
    vel = jnp.asarray(rng.uniform(-250.0, 250.0, size=(batch_size, num_agents, 3)), dtype=jnp.float32)
    yaw = jnp.asarray(rng.uniform(-180.0, 180.0, size=(batch_size, num_agents)), dtype=jnp.float32)
    pitch = jnp.asarray(rng.uniform(-60.0, 60.0, size=(batch_size, num_agents)), dtype=jnp.float32)
    stance = jnp.asarray(rng.integers(0, 3, size=(batch_size, num_agents)), dtype=jnp.int8)
    health = jnp.asarray(rng.uniform(10.0, 100.0, size=(batch_size, num_agents)), dtype=jnp.float32)
    alive = jnp.asarray(rng.random((batch_size, num_agents)) > 0.15, dtype=jnp.bool_)
    active_mask = jnp.ones((batch_size, num_agents), dtype=jnp.bool_).at[:, -1].set(False)
    team = jnp.where(
        jnp.arange(num_agents)[None, :] < num_agents // 2,
        jnp.int8(TEAM_SECURITY),
        jnp.int8(TEAM_INSURGENT),
    )
    team = jnp.broadcast_to(team, (batch_size, num_agents))
    area_idx = jnp.asarray(rng.integers(0, caps.areas, size=(batch_size, num_agents)), dtype=jnp.int32)
    wp_idx = jnp.asarray(rng.integers(-1, caps.areas, size=(batch_size, num_agents)), dtype=jnp.int32)

    ub_choices = np.asarray([0, UNDERBARREL_M203_HE, UNDERBARREL_M203_SMOKE, UNDERBARREL_M203_INCID], dtype=np.int8)
    weapon = state.agents.weapon._replace(
        weapon_id=jnp.asarray(rng.integers(-1, 5, size=(batch_size, num_agents)), dtype=jnp.int32),
        ammo_in_clip=jnp.asarray(rng.integers(0, 30, size=(batch_size, num_agents)), dtype=jnp.int16),
        ammo_reserve=jnp.asarray(rng.integers(0, 120, size=(batch_size, num_agents)), dtype=jnp.int16),
        fire_cooldown=jnp.asarray(rng.uniform(0.0, 0.5, size=(batch_size, num_agents)), dtype=jnp.float32),
        suppressed_weapon=jnp.asarray(rng.random((batch_size, num_agents)) > 0.5, dtype=jnp.bool_),
        sights_up=jnp.asarray(rng.uniform(0.0, 1.0, size=(batch_size, num_agents)), dtype=jnp.float32),
        reload_kind=jnp.asarray(rng.integers(0, 3, size=(batch_size, num_agents)), dtype=jnp.int8),
        reload_elapsed=jnp.asarray(rng.uniform(0.0, 2.5, size=(batch_size, num_agents)), dtype=jnp.float32),
        draw_timer=jnp.asarray(rng.uniform(0.0, 0.8, size=(batch_size, num_agents)), dtype=jnp.float32),
        other_slot_weapon_id=jnp.asarray(rng.integers(-1, 4, size=(batch_size, num_agents)), dtype=jnp.int32),
        other_slot_clip=jnp.asarray(rng.integers(0, 20, size=(batch_size, num_agents)), dtype=jnp.int16),
        slot=jnp.asarray(rng.integers(0, WEAPON_SLOT_KNIFE + 1, size=(batch_size, num_agents)), dtype=jnp.int8),
        melee_cooldown=jnp.asarray(rng.uniform(0.0, 1.0, size=(batch_size, num_agents)), dtype=jnp.float32),
        underbarrel_kind=jnp.asarray(rng.choice(ub_choices, size=(batch_size, num_agents)), dtype=jnp.int8),
        underbarrel_ammo=jnp.asarray(rng.integers(0, 3, size=(batch_size, num_agents)), dtype=jnp.int16),
    )
    motor = state.agents.motor._replace(
        lean=jnp.asarray(rng.uniform(-1.0, 1.0, size=(batch_size, num_agents)), dtype=jnp.float32),
        crouch_frac=jnp.asarray(rng.uniform(0.0, 1.0, size=(batch_size, num_agents)), dtype=jnp.float32),
        crawl_time=jnp.asarray(rng.uniform(0.0, 1.0, size=(batch_size, num_agents)), dtype=jnp.float32),
        weapon_ready_timer=jnp.asarray(rng.uniform(0.0, 0.5, size=(batch_size, num_agents)), dtype=jnp.float32),
        sprint_time=jnp.asarray(rng.uniform(0.0, 0.5, size=(batch_size, num_agents)), dtype=jnp.float32),
        stance_timer=jnp.asarray(rng.uniform(0.0, 0.5, size=(batch_size, num_agents)), dtype=jnp.float32),
        wall_blocked=jnp.asarray(rng.random((batch_size, num_agents)) > 0.7, dtype=jnp.bool_),
    )
    cooking_kind = jnp.asarray(
        rng.choice([0, ORD_FRAG, ORD_FLASH, ORD_SMOKE], size=(batch_size, num_agents)), dtype=jnp.int8
    )
    cooking_hold = jnp.where(
        cooking_kind > 0,
        jnp.asarray(rng.integers(0, 45, size=(batch_size, num_agents)), dtype=jnp.int16),
        jnp.int16(0),
    )
    cooking_underhand = jnp.asarray(rng.random((batch_size, num_agents)) > 0.5, dtype=jnp.bool_) & (cooking_kind > 0)
    ord_stock = jnp.asarray(rng.integers(0, 3, size=(batch_size, num_agents, NUM_ORD_KINDS)), dtype=jnp.int16)
    if with_launchers:
        ord_stock = ord_stock.at[:, :, ORD_ROCKET].set(jnp.int16(1))

    agents = state.agents._replace(
        pos=pos,
        vel=vel,
        yaw=yaw,
        pitch=pitch,
        stance=stance,
        health=health,
        alive=alive,
        active_mask=active_mask,
        team=team,
        area_idx=area_idx,
        waypoint_area_idx=wp_idx,
        on_ground=jnp.asarray(rng.random((batch_size, num_agents)) > 0.2, dtype=jnp.bool_),
        on_ladder=jnp.asarray(rng.random((batch_size, num_agents)) > 0.85, dtype=jnp.bool_),
        frag_stock=jnp.asarray(rng.integers(0, 3, size=(batch_size, num_agents)), dtype=jnp.int16),
        throw_busy_timer=jnp.asarray(rng.uniform(0.0, 2.5, size=(batch_size, num_agents)), dtype=jnp.float32),
        cooking_kind=cooking_kind,
        cooking_hold_ticks=cooking_hold,
        cooking_underhand=cooking_underhand,
        incendiary_impact_detonate=jnp.asarray(rng.random((batch_size, num_agents)) > 0.5, dtype=jnp.bool_),
        ordnance_stock=ord_stock,
        weapon=weapon,
        motor=motor,
    )

    sight_matrix = jnp.asarray(rng.random((batch_size, num_agents, num_agents)) > 0.35, dtype=jnp.bool_)
    ray_ring = jnp.asarray(rng.uniform(0.0, 1.0, size=(batch_size, num_agents, num_rays, 3)), dtype=jnp.float32)
    perception = state.perception._replace(
        sight_matrix=sight_matrix,
        ray_ring=ray_ring,
        blind_ticks=jnp.asarray(rng.integers(0, 10, size=(batch_size, num_agents)), dtype=jnp.int16),
        deaf_ticks=jnp.asarray(rng.integers(0, 10, size=(batch_size, num_agents)), dtype=jnp.int16),
        deaf_hearing_scale=jnp.asarray(rng.uniform(0.0, 1.0, size=(batch_size, num_agents)), dtype=jnp.float32),
        suppression=jnp.asarray(rng.uniform(0.0, 1.0, size=(batch_size, num_agents)), dtype=jnp.float32),
    )

    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, 0].set(True).at[:, 1].set(True),
        ordnance_kind=state.world.ordnance_kind.at[:, 0].set(jnp.int8(ORD_C4)).at[:, 1].set(jnp.int8(ORD_C4)),
        ordnance_owner=state.world.ordnance_owner.at[:, 0].set(jnp.int16(0)).at[:, 1].set(jnp.int16(3)),
        ordnance_pos=state.world.ordnance_pos.at[:, 0, :]
        .set(pos[:, 0, :] + 100.0)
        .at[:, 1, :]
        .set(pos[:, 3, :] + 3000.0),
    )
    gear = init_gear_state(
        batch_size,
        caps,
        has_light=jnp.asarray(rng.random((batch_size, num_agents)) > 0.5, dtype=jnp.bool_),
        has_laser=jnp.asarray(rng.random((batch_size, num_agents)) > 0.5, dtype=jnp.bool_),
        has_nvg=jnp.asarray(rng.random((batch_size, num_agents)) > 0.5, dtype=jnp.bool_),
    )
    gear = gear._replace(
        light_on=gear.has_light & jnp.asarray(rng.random((batch_size, num_agents)) > 0.5, dtype=jnp.bool_),
        laser_on=gear.has_laser & jnp.asarray(rng.random((batch_size, num_agents)) > 0.5, dtype=jnp.bool_),
    )
    pickups = init_pickup_state(batch_size, caps, num_ord_kinds=NUM_ORD_KINDS)
    pickups = pickups._replace(
        grenade_stock=jnp.asarray(rng.integers(0, 3, size=(batch_size, num_agents, NUM_ORD_KINDS)), dtype=jnp.int16)
    )
    stage_vals = jnp.asarray([i % 2 for i in range(batch_size)], dtype=jnp.int32)
    ctr_vals = jnp.asarray([(i % 2) == 1 for i in range(batch_size)], dtype=jnp.bool_)
    ctr_ticks = jnp.asarray([60 + (i * 97) % 800 for i in range(batch_size)], dtype=jnp.int32)
    objectives = state.objectives._replace(
        stage=stage_vals,
        counterattack=ctr_vals,
        counter_ticks=ctr_ticks,
    )
    state = state._replace(
        tick=jnp.asarray([5 + i * 13 for i in range(batch_size)], dtype=jnp.int32),
        agents=agents,
        perception=perception,
        world=world,
        objectives=objectives,
        gear=gear,
        pickups=pickups,
    )
    fired = jnp.asarray(rng.random((batch_size, num_agents)) > 0.6, dtype=jnp.bool_)
    enemy_yaw_known = jnp.asarray(rng.random((batch_size, num_agents)) > 0.4, dtype=jnp.bool_)
    return state, tables, config, fired, enemy_yaw_known


def _inspect_triton_jaxpr(inner: Any) -> tuple[bool, list[tuple[int, ...]], set[str]]:
    """Walk a Pallas inner jaxpr and return ``(has_f64, non_pow2, seen_prims)``."""
    seen_prims: set[str] = set()
    non_pow2: list[tuple[int, ...]] = []
    has_f64 = False

    def _walk(jaxpr: Any) -> None:
        nonlocal has_f64
        for var in [*jaxpr.invars, *jaxpr.constvars, *(v for e in jaxpr.eqns for v in e.outvars)]:
            aval = var.aval
            if getattr(aval, "dtype", None) == jnp.float64:
                has_f64 = True
            if hasattr(aval, "shape") and not isinstance(aval, AbstractRef):
                size = math.prod(aval.shape) if aval.shape else 1
                if size == 0 or (size & (size - 1)) != 0:
                    non_pow2.append(tuple(aval.shape))
        for eqn in jaxpr.eqns:
            seen_prims.add(eqn.primitive.name)
            for param in eqn.params.values():
                if hasattr(param, "jaxpr"):
                    _walk(param.jaxpr)
                elif hasattr(param, "eqns"):
                    _walk(param)
                elif isinstance(param, tuple):
                    for item in param:
                        if hasattr(item, "jaxpr"):
                            _walk(item.jaxpr)

    _walk(inner)
    return has_f64, non_pow2, seen_prims


@pytest.mark.parametrize("agent_idx", [0, 1, 4, 7, 9])
@pytest.mark.parametrize("l0_only", [False, True])
def test_pallas_obs_single_interpret_matches_build_obs(agent_idx: int, l0_only: bool) -> None:
    """Pallas interpret matches ``build_obs`` and XLA ``build_obs_single`` to ``atol=1e-5`` across all channels."""
    state, tables, config, fired, enemy_yaw_known = _make_rich_state(
        seed=101 + agent_idx,
        batch_size=5,
        num_agents=10,
        num_rays=16,
        aim_obs_noise_scale=1.0,
        enemy_weapon_unknown_prob=0.5,
        with_launchers=True,
    )
    full_obs = build_obs(
        state,
        config,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
    )
    expected = slice_l0_obs(full_obs, config.caps)[:, agent_idx, :] if l0_only else full_obs[:, agent_idx, :]

    ref_xla = build_obs_single(
        state,
        config,
        agent_idx=agent_idx,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        l0_only=l0_only,
        use_pallas=False,
    )
    got_pallas = jax.jit(
        lambda s, t, f, ey: build_obs_single(
            s,
            config,
            agent_idx=agent_idx,
            max_ticks=600,
            tables=t,
            fired=f,
            enemy_yaw_known=ey,
            l0_only=l0_only,
            use_pallas=True,
            pallas_interpret=True,
        )
    )(state, tables, fired, enemy_yaw_known)

    expected_width = l0_obs_dim(config.caps) if l0_only else obs_dim(config.caps)
    assert got_pallas.shape == (5, expected_width)
    assert got_pallas.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(got_pallas), np.asarray(expected), atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(np.asarray(got_pallas), np.asarray(ref_xla), atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("l0_only", [False, True])
def test_pallas_obs_single_weapon_slots_and_knife_readiness(l0_only: bool) -> None:
    """Verify all 3 weapon slots (0/1/2), knife melee_cooldown readiness, and enemy knife hearing parity."""
    state, tables, config, _, enemy_yaw_known = _make_rich_state(
        seed=303,
        batch_size=4,
        num_agents=10,
        aim_obs_noise_scale=0.0,
        enemy_weapon_unknown_prob=0.0,
    )
    agent_idx = 0
    slot = state.agents.weapon.slot.at[:, agent_idx].set(
        jnp.asarray(
            [WEAPON_SLOT_PRIMARY, WEAPON_SLOT_SECONDARY, WEAPON_SLOT_KNIFE, WEAPON_SLOT_KNIFE],
            dtype=jnp.int8,
        )
    )
    slot = slot.at[:, 5].set(jnp.int8(WEAPON_SLOT_KNIFE))
    fire_cd = state.agents.weapon.fire_cooldown.at[:, agent_idx].set(
        jnp.asarray([0.3, 0.6, 0.9, 0.0], dtype=jnp.float32)
    )
    fire_cd = fire_cd.at[:, 5].set(jnp.float32(0.5))
    melee_cd = state.agents.weapon.melee_cooldown.at[:, agent_idx].set(
        jnp.asarray([0.9, 0.9, 0.0, 0.75], dtype=jnp.float32)
    )
    draw_timer = state.agents.weapon.draw_timer.at[:, agent_idx].set(jnp.float32(0.0))
    reload_kind = state.agents.weapon.reload_kind.at[:, agent_idx].set(jnp.int8(0))
    alive = state.agents.alive.at[:, agent_idx].set(True).at[:, 5].set(True)
    active_mask = state.agents.active_mask.at[:, agent_idx].set(True).at[:, 5].set(True)

    state = state._replace(
        agents=state.agents._replace(
            alive=alive,
            active_mask=active_mask,
            weapon=state.agents.weapon._replace(
                slot=slot,
                fire_cooldown=fire_cd,
                melee_cooldown=melee_cd,
                draw_timer=draw_timer,
                reload_kind=reload_kind,
            ),
        )
    )
    fired = jnp.zeros_like(state.agents.alive)

    full_obs = build_obs(
        state,
        config,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
    )
    expected = slice_l0_obs(full_obs, config.caps)[:, agent_idx, :] if l0_only else full_obs[:, agent_idx, :]
    got = build_obs_single(
        state,
        config,
        agent_idx=agent_idx,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        l0_only=l0_only,
        use_pallas=True,
        pallas_interpret=True,
    )
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(
        np.asarray(got[:, OBS_WEAPON_SLOT_IDX]),
        np.asarray([0.0, 0.5, 1.0, 1.0], dtype=np.float32),
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(got[:, 25]),
        np.asarray([0.3 / 3.0, 0.6 / 3.0, 0.0, 0.75 / 3.0], dtype=np.float32),
        atol=1e-6,
        rtol=0.0,
    )


def test_pallas_obs_single_edge_configs_and_tables() -> None:
    """Verify parity without rays/sound/gear/pickups/tables, with batched tables, and small/multi-block batches."""
    # 1. No rays, no sound, no gear, no pickups, tables=None, fired=None, enemy_yaw_known=None, A < ENEMY_SET_K.
    state, _, config, _, _ = _make_rich_state(
        seed=404,
        batch_size=3,
        num_agents=4,
        num_rays=0,
        aim_obs_noise_scale=0.0,
        enemy_weapon_unknown_prob=0.0,
    )
    config_min = replace(config, enable_rays=False, enable_sound_perception=False)
    state_min = state._replace(gear=None, pickups=None)
    for l0_only in (False, True):
        ref = build_obs_single(
            state_min, config_min, agent_idx=1, max_ticks=600, tables=None, l0_only=l0_only, use_pallas=False
        )
        got = build_obs_single(
            state_min,
            config_min,
            agent_idx=1,
            max_ticks=600,
            tables=None,
            l0_only=l0_only,
            use_pallas=True,
            pallas_interpret=True,
        )
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=0.0)

    # 2. Multi-block non-multiple-of-64 batch (B=67), batched tables, objective_area_idx, objective_area_mask.
    batch_b = OBS_SINGLE_BLOCK_B + 3
    state_b, tables_b, config_b, fired_b, eyk_b = _make_rich_state(
        seed=505,
        batch_size=batch_b,
        num_agents=10,
        num_rays=8,
        aim_obs_noise_scale=0.0,
        enemy_weapon_unknown_prob=0.0,
        batched_tables=True,
        with_obj_area_idx=True,
        with_obj_area_mask=True,
        with_launchers=True,
    )
    for l0_only in (False, True):
        ref = build_obs_single(
            state_b,
            config_b,
            agent_idx=0,
            max_ticks=600,
            tables=tables_b,
            fired=fired_b,
            enemy_yaw_known=eyk_b,
            l0_only=l0_only,
            use_pallas=False,
        )
        got = build_obs_single(
            state_b,
            config_b,
            agent_idx=0,
            max_ticks=600,
            tables=tables_b,
            fired=fired_b,
            enemy_yaw_known=eyk_b,
            l0_only=l0_only,
            use_pallas=True,
            pallas_interpret=True,
        )
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("l0_only", [True, False])
def test_pallas_obs_single_triton_lowering_invariants(l0_only: bool) -> None:
    """Verify the Pallas kernel jaxpr satisfies all Triton lowering invariants (no f64, pow2 shapes, supported ops)."""
    state, tables, config, fired, enemy_yaw_known = _make_rich_state(
        seed=606,
        batch_size=128,
        num_agents=10,
        num_rays=32,
        aim_obs_noise_scale=0.0,
        enemy_weapon_unknown_prob=0.0,
        with_obj_area_idx=True,
        with_obj_area_mask=True,
        with_launchers=True,
    )
    supported = {str(key) for key in triton_lowering.triton_lowering_rules}
    outer = jax.make_jaxpr(
        lambda s, f, ey: (
            build_obs_single(
                s,
                config,
                agent_idx=0,
                max_ticks=600,
                tables=tables,
                fired=f,
                enemy_yaw_known=ey,
                l0_only=l0_only,
                use_pallas=True,
                pallas_interpret=False,
            )
            if pallas_triton_available()
            else build_obs_single(
                s,
                config,
                agent_idx=0,
                max_ticks=600,
                tables=tables,
                fired=f,
                enemy_yaw_known=ey,
                l0_only=l0_only,
                use_pallas=True,
                pallas_interpret=True,
            )
        )
    )(state, fired, enemy_yaw_known)
    # Also trace directly with interpret=False via build_obs_single_pallas to verify Triton lowering on CPU.
    w_tbl, e_tbl, r_idx = _build_pallas_weapon_tables(tables)
    width = l0_obs_dim(config.caps) if l0_only else obs_dim(config.caps)
    triton_outer = jax.make_jaxpr(
        lambda s, f, ey: build_obs_single_pallas(
            s,
            config,
            agent_idx=0,
            obs_width=width,
            l0_only=l0_only,
            tables=tables,
            fired=f,
            enemy_yaw_known=ey,
            weapon_obs_table=w_tbl,
            enemy_prop_table_with_knife=e_tbl,
            first_rocket_idx=r_idx,
            aim_noise=None,
            weapon_dropout=None,
            interpret=False,
        )
    )(state, fired, enemy_yaw_known)
    pallas_eqns = [eqn for eqn in triton_outer.jaxpr.eqns if eqn.primitive.name == "pallas_call"]
    assert len(pallas_eqns) == 1
    assert pallas_eqns[0].params["grid_mapping"].grid == (2, 1)
    has_f64, non_pow2, seen_prims = _inspect_triton_jaxpr(pallas_eqns[0].params["jaxpr"])
    assert not has_f64
    assert non_pow2 == []
    assert sorted(seen_prims - supported) == []
    assert len(outer.jaxpr.eqns) > 0

    if pallas_triton_available():
        ref = build_obs_single(
            state,
            config,
            agent_idx=0,
            max_ticks=600,
            tables=tables,
            fired=fired,
            enemy_yaw_known=enemy_yaw_known,
            l0_only=l0_only,
            use_pallas=False,
        )
        got = jax.jit(
            lambda s, f, ey: build_obs_single(
                s,
                config,
                agent_idx=0,
                max_ticks=600,
                tables=tables,
                fired=f,
                enemy_yaw_known=ey,
                l0_only=l0_only,
                use_pallas=True,
                pallas_interpret=False,
            )
        )(state, fired, enemy_yaw_known)
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=0.0)


def test_pallas_obs_single_backend_error_and_fallback() -> None:
    """Explicit use_pallas=True without interpret errors on CPU; default use_pallas=None falls back cleanly."""
    state, tables, config, fired, _ = _make_rich_state(seed=707, batch_size=2, num_agents=6, num_rays=8)
    ref = build_obs_single(state, config, agent_idx=0, max_ticks=600, tables=tables, fired=fired, use_pallas=False)
    auto = build_obs_single(state, config, agent_idx=0, max_ticks=600, tables=tables, fired=fired)
    np.testing.assert_allclose(np.asarray(auto), np.asarray(ref), atol=1e-5, rtol=0.0)

    if not pallas_triton_available():
        with pytest.raises(ValueError, match="without Pallas-Triton GPU support"):
            build_obs_single(
                state,
                config,
                agent_idx=0,
                max_ticks=600,
                tables=tables,
                fired=fired,
                use_pallas=True,
                pallas_interpret=False,
            )
