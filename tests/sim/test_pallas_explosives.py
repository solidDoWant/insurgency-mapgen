"""Parity and early-out tests for Pallas-Triton fused ``step_explosives`` kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.explosives import (
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FLASH,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_GL_40MM_SMOKE,
    ORD_INCENDIARY,
    ORD_ROCKET,
    ORD_SMOKE,
    ExplosivesStepOut,
    ExplosivesTables,
    OrdnanceAction,
    default_explosives_tables,
    step_explosives,
)
from mapgen.sim.core.explosives_pallas import resolve_explosives_use_pallas
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import (
    STANCE_CROUCH,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_SMOKE,
    AgentState,
    BucketCaps,
    PerceptionState,
    SimConfig,
    SimState,
    SimStaticTables,
    WorldDynamicState,
    init_empty_state,
    init_pickup_state,
)


def _assert_step_out_parity(ref: ExplosivesStepOut, pal: ExplosivesStepOut, *, atol: float = 1e-4) -> None:
    """Assert every leaf of ``ExplosivesStepOut`` matches between pure-JAX and Pallas."""
    ref_leaves, ref_treedef = jax.tree.flatten(ref)
    pal_leaves, pal_treedef = jax.tree.flatten(pal)
    assert ref_treedef == pal_treedef
    for idx, (r, p) in enumerate(zip(ref_leaves, pal_leaves, strict=True)):
        r_np = np.asarray(r)
        p_np = np.asarray(p)
        assert r_np.shape == p_np.shape, f"leaf {idx} shape mismatch: {r_np.shape} vs {p_np.shape}"
        assert r_np.dtype == p_np.dtype, f"leaf {idx} dtype mismatch: {r_np.dtype} vs {p_np.dtype}"
        if np.issubdtype(r_np.dtype, np.floating):
            np.testing.assert_allclose(p_np, r_np, atol=atol, rtol=1e-4, err_msg=f"leaf {idx} float mismatch")
        else:
            np.testing.assert_array_equal(p_np, r_np, err_msg=f"leaf {idx} exact mismatch")


def _make_tables(
    *,
    caps: BucketCaps,
    exp_tables: ExplosivesTables | None = None,
    sight_bvh: SightBVH | None = None,
    hull_grid: jax.Array | None = None,
    hull_sdf_stand: jax.Array | None = None,
    objective_zones: jax.Array | None = None,
    spawn_zones: jax.Array | None = None,
    breakable_bounds: jax.Array | None = None,
    breakable_valid: jax.Array | None = None,
) -> SimStaticTables:
    num_brk = 0 if breakable_bounds is None else int(breakable_bounds.shape[-2])
    return SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(4, dtype=jnp.int32),
        num_edges=jnp.asarray(4, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(num_brk, dtype=jnp.int32),
        explosive_tables=exp_tables,
        sight_bvh=sight_bvh,
        hull_grid=hull_grid,
        hull_sdf_stand=hull_sdf_stand,
        objective_zones=objective_zones,
        spawn_zones=spawn_zones,
        breakable_bounds=breakable_bounds,
        breakable_valid=breakable_valid,
    )


def _make_box_bvh() -> SightBVH:
    """Build a small 3D BVH with a floor at z=0 and a cover wall at x=150."""
    verts = np.asarray(
        [
            [-500.0, -500.0, 0.0],
            [1500.0, -500.0, 0.0],
            [1500.0, 1500.0, 0.0],
            [-500.0, 1500.0, 0.0],
            [150.0, -100.0, 0.0],
            [150.0, 100.0, 0.0],
            [150.0, 100.0, 160.0],
            [150.0, -100.0, 160.0],
        ],
        dtype=np.float32,
    )
    faces = np.asarray([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
    return build_sight_bvh(verts, faces)


def _base_state(batch_size: int, num_agents: int = 6) -> tuple[SimState, SimConfig, BucketCaps]:
    caps = BucketCaps(agents=num_agents, ordnance=8, smoke=4, fire=4, breakables=4)
    config = SimConfig(dt=0.1, max_bounce_substeps=4, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(0), batch_size, caps)
    alive = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_).at[:, : num_agents - 1].set(True)
    team = jnp.full((batch_size, num_agents), TEAM_INSURGENT, dtype=jnp.int8)
    team = team.at[:, :2].set(TEAM_SECURITY)
    pos = jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32)
    for a in range(num_agents):
        pos = pos.at[:, a, 0].set(float(a * 60))
    ord_stock = jnp.full((batch_size, num_agents, NUM_ORD_KINDS), 2, dtype=jnp.int16)
    frag_stock = jnp.full((batch_size, num_agents), 2, dtype=jnp.int16)
    agents = state.agents._replace(
        pos=pos,
        alive=alive,
        active_mask=alive,
        team=team,
        frag_stock=frag_stock,
        ordnance_stock=ord_stock,
    )
    return state._replace(agents=agents), config, caps


def _zero_action(batch_size: int, num_agents: int) -> OrdnanceAction:
    return OrdnanceAction(
        throw_kind=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
    )


def test_resolve_explosives_use_pallas_cpu_error() -> None:
    assert resolve_explosives_use_pallas(use_pallas=False) is False
    assert resolve_explosives_use_pallas(use_pallas=True, pallas_interpret=True) is True
    if not pallas_triton_available():
        assert resolve_explosives_use_pallas(use_pallas=None) is False
        with pytest.raises(ValueError, match="pallas_interpret=True"):
            resolve_explosives_use_pallas(use_pallas=True, pallas_interpret=False)


@pytest.mark.parametrize("decay_timers", [False, True])
def test_idle_lanes_multi_block_parity(decay_timers: bool) -> None:
    """Verify multi-block (>64 lanes) completely idle early-out matches pure-JAX bit-for-bit."""
    batch_size = 70  # spans 2 Triton blocks (64 + 6)
    state, config, caps = _base_state(batch_size, num_agents=4)
    # Give some agents throw_busy_timer, blind_ticks, deaf_ticks, and an inactive slot with non-zero health.
    agents = state.agents._replace(
        throw_busy_timer=jnp.linspace(0.0, 1.5, batch_size * 4, dtype=jnp.float32).reshape(batch_size, 4),
        health=state.agents.health.at[:, 3].set(jnp.float32(50.0)),
    )
    perc = state.perception._replace(
        blind_ticks=jnp.full((batch_size, 4), 5, dtype=jnp.int16),
        deaf_ticks=jnp.full((batch_size, 4), 3, dtype=jnp.int16),
    )
    tables = _make_tables(caps=caps, sight_bvh=_make_box_bvh())
    action = _zero_action(batch_size, 4)
    key = jax.random.PRNGKey(42)

    ref = step_explosives(
        key, agents, perc, state.world, action, tables, config, decay_timers=decay_timers, use_pallas=False
    )
    pal = step_explosives(
        key,
        agents,
        perc,
        state.world,
        action,
        tables,
        config,
        decay_timers=decay_timers,
        use_pallas=True,
        pallas_interpret=True,
    )
    _assert_step_out_parity(ref, pal, atol=1e-6)


def test_grenade_cook_throw_bounce_detonate_bvh_parity() -> None:
    """Multi-tick hold-to-cook, underhand/overhand throw, BVH wall bounce, and blast cover parity."""
    batch_size = 4
    state, config, caps = _base_state(batch_size, num_agents=5)
    # Position agent 0 at x=20, agent 2 at x=100 (exposed), agent 3 at x=200 (behind BVH wall at x=150).
    pos = state.agents.pos
    pos = pos.at[:, 0].set(jnp.asarray([20.0, 0.0, 0.0]))
    pos = pos.at[:, 1].set(jnp.asarray([40.0, 0.0, 0.0]))
    pos = pos.at[:, 2].set(jnp.asarray([100.0, 0.0, 0.0]))
    pos = pos.at[:, 3].set(jnp.asarray([200.0, 0.0, 0.0]))
    agents = state.agents._replace(
        pos=pos,
        yaw=jnp.zeros((batch_size, 5), dtype=jnp.float32),
        pitch=jnp.full((batch_size, 5), 10.0, dtype=jnp.float32),
        stance=state.agents.stance.at[1, 0].set(jnp.int8(STANCE_PRONE)).at[2, 0].set(jnp.int8(STANCE_CROUCH)),
        incendiary_impact_detonate=jnp.zeros((batch_size, 5), dtype=jnp.bool_).at[3, 0].set(True),
    )
    bvh = _make_box_bvh()
    et = default_explosives_tables()
    et = et._replace(fuse_ticks=et.fuse_ticks.at[ORD_FRAG].set(jnp.int16(6)))
    spawn_zones = jnp.asarray([[[0.0, 0.0, 0.0, 50.0], [500.0, 0.0, 0.0, 50.0]]], dtype=jnp.float32)
    tables = _make_tables(caps=caps, exp_tables=et, sight_bvh=bvh, spawn_zones=spawn_zones)

    cur_a_ref, cur_p_ref, cur_w_ref = agents, state.perception, state.world
    cur_a_pal, cur_p_pal, cur_w_pal = agents, state.perception, state.world
    pick_ref = init_pickup_state(batch_size, caps)
    pick_ref = pick_ref._replace(grenade_stock=agents.ordnance_stock)
    pick_pal = pick_ref

    for tick in range(32):
        key = jax.random.PRNGKey(100 + tick)
        tk = jnp.zeros((batch_size, 5), dtype=jnp.int8)
        hold = jnp.zeros((batch_size, 5), dtype=jnp.bool_)
        under = jnp.zeros((batch_size, 5), dtype=jnp.bool_)
        imm = jnp.zeros((batch_size, 5), dtype=jnp.bool_)
        if tick == 0:
            tk = tk.at[0, 0].set(ORD_FRAG)  # lane 0: overhand cook
            tk = tk.at[1, 0].set(ORD_FRAG)  # lane 1: immediate prone throw
            tk = tk.at[2, 0].set(ORD_FRAG)  # lane 2: underhand cook
            tk = tk.at[3, 0].set(ORD_INCENDIARY)  # lane 3: Molotov impact-detonate
            hold = hold.at[:, 0].set(True)
            imm = imm.at[1, 0].set(True).at[3, 0].set(True)
            under = under.at[2, 0].set(True)
        elif tick < 20:
            hold = hold.at[0, 0].set(True).at[2, 0].set(True)
        # Release hold at tick 20!

        act = OrdnanceAction(
            throw_kind=tk,
            throw_vel=jnp.zeros((batch_size, 5, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((batch_size, 5), dtype=jnp.bool_),
            hold_cook=hold,
            throw_underhand=under,
            immediate_throw=imm,
        )
        out_r = step_explosives(
            key,
            cur_a_ref,
            cur_p_ref,
            cur_w_ref,
            act,
            tables,
            config,
            pickups=pick_ref,
            enforce_all_stocks=True,
            use_pallas=False,
        )
        out_p = step_explosives(
            key,
            cur_a_pal,
            cur_p_pal,
            cur_w_pal,
            act,
            tables,
            config,
            pickups=pick_pal,
            enforce_all_stocks=True,
            use_pallas=True,
            pallas_interpret=True,
        )
        _assert_step_out_parity(out_r, out_p, atol=1e-3)
        cur_a_ref, cur_p_ref, cur_w_ref, pick_ref = out_r.agents, out_r.perception, out_r.world, out_r.pickups
        cur_a_pal, cur_p_pal, cur_w_pal, pick_pal = out_p.agents, out_p.perception, out_p.world, out_p.pickups


def test_smoke_fire_flash_and_sight_cover_parity() -> None:
    """Verify smoke cloud spawn/TTL, fire DoT, flashbang facing/deaf/suppression, and sight_matrix cover."""
    batch_size = 3
    state, config, caps = _base_state(batch_size, num_agents=5)
    # Place agents around (100, 0, 0) with different yaws (front, side, behind).
    pos = state.agents.pos
    pos = pos.at[:, 0].set(jnp.asarray([0.0, 0.0, 0.0]))
    pos = pos.at[:, 1].set(jnp.asarray([100.0, 0.0, 0.0]))  # right at fire/flash
    pos = pos.at[:, 2].set(jnp.asarray([200.0, 0.0, 0.0]))  # facing flash (yaw=180)
    pos = pos.at[:, 3].set(jnp.asarray([100.0, 100.0, 0.0]))  # side view (yaw=0)
    yaw = jnp.zeros((batch_size, 5), dtype=jnp.float32).at[:, 2].set(180.0).at[:, 1].set(0.0)
    agents = state.agents._replace(pos=pos, yaw=yaw)

    # Sight matrix: owner 0 sees agents 1 and 2, NOT agent 3.
    sight = jnp.ones((batch_size, 5, 5), dtype=jnp.bool_).at[:, 0, 3].set(False)
    perc = state.perception._replace(sight_matrix=sight)

    # Pre-place detonating smoke (slot 0), fire/incendiary (slot 1), and flash (slot 2) at fuse=1.
    w = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, 0].set(True).at[:, 1].set(True).at[:, 2].set(True),
        ordnance_pos=state.world.ordnance_pos.at[:, :3].set(jnp.asarray([100.0, 0.0, 10.0])),
        ordnance_kind=state.world.ordnance_kind.at[:, 0]
        .set(ORD_SMOKE)
        .at[:, 1]
        .set(ORD_INCENDIARY)
        .at[:, 2]
        .set(ORD_FLASH),
        ordnance_fuse=state.world.ordnance_fuse.at[:, :3].set(jnp.int16(1)),
        ordnance_owner=state.world.ordnance_owner.at[:, :3].set(jnp.int16(0)),
        smoke_active=state.world.smoke_active.at[0, 0].set(True),
        smoke_ttl=state.world.smoke_ttl.at[0, 0].set(jnp.int16(2)),
        fire_active=state.world.fire_active.at[1, 0].set(True),
        fire_pos=state.world.fire_pos.at[1, 0].set(jnp.asarray([100.0, 0.0, 0.0])),
        fire_ttl=state.world.fire_ttl.at[1, 0].set(jnp.int16(3)),
    )
    et = default_explosives_tables()._replace(use_sight_cover=True)
    tables = _make_tables(caps=caps, exp_tables=et)
    act = _zero_action(batch_size, 5)
    key = jax.random.PRNGKey(7)

    out_r = step_explosives(key, agents, perc, w, act, tables, config, use_pallas=False)
    out_p = step_explosives(key, agents, perc, w, act, tables, config, use_pallas=True, pallas_interpret=True)
    _assert_step_out_parity(out_r, out_p, atol=1e-4)
    # Verify clouds actually spawned and flash blinded agent 2.
    assert bool(jnp.any(out_p.world.smoke_active))
    assert bool(jnp.any(out_p.world.fire_active))
    assert int(out_p.perception.blind_ticks[0, 2]) > 0
    assert int(out_p.perception.blind_ticks[0, 3]) == 0  # blocked by sight_matrix


def test_rocket_gl_c4_cache_and_breakables_parity() -> None:
    """Verify rockets (wobble + accel + body hit), unarmed/armed 40mm GL, C4 remote det, cache & breakables."""
    batch_size = 3
    state, config, caps = _base_state(batch_size, num_agents=5)
    pos = state.agents.pos
    pos = pos.at[:, 0].set(jnp.asarray([0.0, 0.0, 0.0]))
    pos = pos.at[:, 1].set(jnp.asarray([120.0, 100.0, 0.0]))  # teammate off firing line
    pos = pos.at[:, 2].set(jnp.asarray([160.0, 0.0, 0.0]))  # enemy directly in front of 40mm/rocket
    pos = pos.at[:, 3].set(jnp.asarray([400.0, 0.0, 0.0]))
    weap = state.agents.weapon._replace(
        underbarrel_kind=jnp.zeros((batch_size, 5), dtype=jnp.int8)
        .at[0, 0]
        .set(UNDERBARREL_M203_HE)
        .at[1, 0]
        .set(UNDERBARREL_M203_SMOKE),
        underbarrel_ammo=jnp.full((batch_size, 5), 2, dtype=jnp.int16),
    )
    agents = state.agents._replace(pos=pos, weapon=weap)

    # Active C4 in lane 2 at cache position (100, 0, 10), active rocket in lane 0 mid-flight on wobble tick.
    et = default_explosives_tables()
    rkt_init_fuse = int(et.fuse_ticks[ORD_ROCKET])
    w = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[2, 0].set(True).at[0, 1].set(True),
        ordnance_pos=state.world.ordnance_pos.at[2, 0]
        .set(jnp.asarray([100.0, 0.0, 10.0]))
        .at[0, 1]
        .set(jnp.asarray([50.0, 50.0, 40.0])),
        ordnance_vel=state.world.ordnance_vel.at[0, 1].set(jnp.asarray([1200.0, 0.0, 0.0])),
        ordnance_kind=state.world.ordnance_kind.at[2, 0].set(ORD_C4).at[0, 1].set(ORD_ROCKET),
        ordnance_fuse=state.world.ordnance_fuse.at[2, 0].set(jnp.int16(10)).at[0, 1].set(jnp.int16(rkt_init_fuse - 2)),
        ordnance_owner=state.world.ordnance_owner.at[2, 0].set(jnp.int16(0)).at[0, 1].set(jnp.int16(0)),
        breakable_hp=jnp.full((batch_size, 4), 100.0, dtype=jnp.float32),
    )
    obj_zones = jnp.asarray([[100.0, 0.0, 10.0, 64.0], [500.0, 0.0, 10.0, 64.0]], dtype=jnp.float32)
    brk_bounds = jnp.asarray(
        [
            [80.0, -20.0, 0.0, 120.0, 20.0, 60.0],
            [600.0, 600.0, 0.0, 640.0, 640.0, 60.0],
            [90.0, 10.0, 0.0, 110.0, 30.0, 40.0],
            [900.0, 900.0, 0.0, 920.0, 920.0, 40.0],
        ],
        dtype=jnp.float32,
    )
    brk_valid = jnp.ones((4,), dtype=jnp.bool_)
    et_wb = et._replace(wall_bounds=jnp.asarray([-200.0, 800.0, -200.0, 800.0], dtype=jnp.float32))
    tables = _make_tables(
        caps=caps,
        exp_tables=et_wb,
        objective_zones=obj_zones,
        breakable_bounds=brk_bounds,
        breakable_valid=brk_valid,
    )

    tk = jnp.zeros((batch_size, 5), dtype=jnp.int8)
    tk = tk.at[0, 0].set(ORD_GL_40MM)  # lane 0: fire 40mm HE right into enemy at x=160 (unarmed direct hit!)
    tk = tk.at[1, 0].set(ORD_GL_40MM_SMOKE)  # lane 1: fire 40mm smoke
    tk = tk.at[1, 3].set(ORD_ROCKET)  # lane 1: defender fires RPG
    det_c4 = jnp.zeros((batch_size, 5), dtype=jnp.bool_).at[2, 0].set(True)
    act = OrdnanceAction(
        throw_kind=tk,
        throw_vel=jnp.zeros((batch_size, 5, 3), dtype=jnp.float32),
        detonate_c4=det_c4,
    )
    key = jax.random.PRNGKey(99)
    stage_idx = jnp.asarray([0, 1, 0], dtype=jnp.int32)

    out_r = step_explosives(
        key,
        agents,
        state.perception,
        w,
        act,
        tables,
        config,
        stage_idx=stage_idx,
        enforce_all_stocks=True,
        use_pallas=False,
    )
    out_p = step_explosives(
        key,
        agents,
        state.perception,
        w,
        act,
        tables,
        config,
        stage_idx=stage_idx,
        enforce_all_stocks=True,
        use_pallas=True,
        pallas_interpret=True,
    )
    _assert_step_out_parity(out_r, out_p, atol=1e-3)
    assert float(out_p.cache_damage[2]) > 0.0
    assert out_p.breakable_damage is not None
    assert float(out_p.breakable_damage[2, 0]) > 0.0
    assert float(out_p.blast_damage[0, 2]) > 0.0  # unarmed 40mm direct hit on enemy!
    assert int(out_p.kills[2, 0]) >= 1


def test_fallback_hull_grid_and_jit_scan_parity() -> None:
    """Verify fallback multi-floor ``hull_grid`` collisions and ``jax.jit`` + ``lax.scan`` parity."""
    batch_size = 2
    state, config, caps = _base_state(batch_size, num_agents=4)
    hull_grid = jnp.full((2, 16, 16), jnp.nan, dtype=jnp.float32)
    hull_grid = hull_grid.at[0, 1:10, 1:10].set(0.0)
    hull_grid = hull_grid.at[1, 1:10, 1:10].set(120.0)
    tables = _make_tables(caps=caps, hull_grid=hull_grid)

    w0 = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([64.0, 64.0, 40.0])),
        ordnance_vel=state.world.ordnance_vel.at[0, 0].set(jnp.asarray([500.0, 200.0, 50.0])),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_FRAG),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(jnp.int16(5)),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(jnp.int16(0)),
    )
    act = _zero_action(batch_size, 4)

    def _run_scan(use_pallas: bool) -> ExplosivesStepOut:
        def body(
            carry: tuple[AgentState, PerceptionState, WorldDynamicState], i: jax.Array
        ) -> tuple[tuple[AgentState, PerceptionState, WorldDynamicState], ExplosivesStepOut]:
            ag, pe, wo = carry
            out = step_explosives(
                jax.random.PRNGKey(i),
                ag,
                pe,
                wo,
                act,
                tables,
                config,
                use_pallas=use_pallas,
                pallas_interpret=use_pallas,
            )
            return (out.agents, out.perception, out.world), out

        _, outs = jax.lax.scan(body, (state.agents, state.perception, w0), jnp.arange(6, dtype=jnp.int32))
        return outs

    ref = jax.jit(lambda: _run_scan(False))()
    pal = jax.jit(lambda: _run_scan(True))()
    _assert_step_out_parity(ref, pal, atol=1e-3)
