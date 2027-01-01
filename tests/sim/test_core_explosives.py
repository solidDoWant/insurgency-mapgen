"""Unit tests for pure-JAX fixed-capacity explosives, smoke, fire, and flash updates."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import mapgen.sim.core.explosives as explosives_mod
from mapgen.sim.core.adapters_actions import (
    FLAT_ACTION_DIM,
    _merge_controlled_action,
    decode_flat_action,
)
from mapgen.sim.core.bvh import build_sight_bvh, bvh_raycast_first_hit_with_normal
from mapgen.sim.core.explosives import (
    DEFAULT_AT4_BUSY_SECONDS,
    DEFAULT_GL_ARMING_DISTANCE,
    DEFAULT_GL_ARMING_TICKS,
    DEFAULT_GL_BUSY_SECONDS,
    DEFAULT_GL_DRAG,
    DEFAULT_GL_GRAVITY,
    DEFAULT_GL_LAUNCH_SPEED,
    DEFAULT_GL_RELOAD_BUSY_SECONDS,
    DEFAULT_GL_SMOKE_ARMING_TICKS,
    DEFAULT_ROCKET_DISPERSION_DEG,
    DEFAULT_ROCKET_MAX_SPEED,
    DEFAULT_ROCKET_START_SPEED,
    DEFAULT_RPG_BUSY_SECONDS,
    DEFAULT_RPG_MAX_SPEED,
    DEFAULT_RPG_RELOAD_BUSY_SECONDS,
    DEFAULT_THROW_BUSY_SECONDS,
    FLASH_MAX_SUPPRESSION_HOLD_SECONDS,
    GRENADE_ENEMY_REBOUND_SPEED_SCALE,
    GRENADE_GLASS_SPEED_SCALE,
    GRENADE_TEAMMATE_REBOUND_SPEED_SCALE,
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FLASH,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_GL_40MM_SMOKE,
    ORD_INCENDIARY,
    ORD_NONE,
    ORD_ROCKET,
    ORD_SMOKE,
    ExplosivesTables,
    OrdnanceAction,
    default_explosives_tables,
    squad_incendiary_impact_detonate,
    step_explosives,
    theater_item_impact_detonate,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    BREAKABLE_WINDOW,
    DEFAULT_BREAKABLE_WINDOW_HP,
    PICKUP_GRENADE,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    WorldDynamicState,
    init_empty_state,
    init_pickup_state,
)
from mapgen.sim.core.step import (
    DEFAULT_GRENADE_CARRY_LIMITS,
    GUNSHOT_MAX_DIST,
    _build_hearing_obs,
    idle_sim_action,
    obs_dim,
    sim_reset,
    sim_step,
    step_pickups,
)
from mapgen.sim.deafness import BLAST_SECONDS, MUFFLED, SILENT
from mapgen.sim.flash import FLASH_HOLD
from mapgen.sim.jaxsuppression import DECAY_PER_SECOND, HOLD_SECONDS, MAX_LEVEL

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}


def _make_tables(
    exp_tables: ExplosivesTables | None = None,
    caps: BucketCaps | None = None,
) -> SimStaticTables:
    c = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4) if caps is None else caps
    return SimStaticTables(
        area_centers=jnp.zeros((c.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((c.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((c.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((c.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((c.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((c.edges,), dtype=jnp.int16),
        walk_next=jnp.full((c.areas, c.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((c.areas, c.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(4, dtype=jnp.int32),
        num_edges=jnp.asarray(4, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        explosive_tables=exp_tables,
    )


def _setup_state(batch_size: int = 1) -> tuple[SimState, SimConfig]:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4)
    config = SimConfig(dt=0.1, max_bounce_substeps=4, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(0), batch_size, caps)
    alive = jnp.zeros((batch_size, 4), dtype=jnp.bool_).at[:, :3].set(True)
    team = jnp.full((batch_size, 4), TEAM_INSURGENT, dtype=jnp.int8).at[:, 0].set(TEAM_SECURITY)
    pos = jnp.zeros((batch_size, 4, 3), dtype=jnp.float32)
    pos = pos.at[:, 0].set(jnp.asarray([0.0, 0.0, 0.0]))
    pos = pos.at[:, 1].set(jnp.asarray([100.0, 0.0, 0.0]))  # inside typical blast radius
    pos = pos.at[:, 2].set(jnp.asarray([900.0, 0.0, 0.0]))  # outside typical blast radius
    agents = state.agents._replace(pos=pos, alive=alive, active_mask=alive, team=team)
    return state._replace(agents=agents), config


def _zero_action(batch_size: int) -> OrdnanceAction:
    return OrdnanceAction(
        throw_kind=jnp.full((batch_size, 4), ORD_NONE, dtype=jnp.int8),
        throw_vel=jnp.zeros((batch_size, 4, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((batch_size, 4), dtype=jnp.bool_),
    )


def test_no_import_time_jax_arrays() -> None:
    for name, value in vars(explosives_mod).items():
        assert not isinstance(value, jax.Array), f"unexpected module-level JAX array: {name}"


def test_grenade_ballistic_arc_and_floor_bounce() -> None:
    state, config = _setup_state()
    tables = _make_tables(default_explosives_tables(), config.caps)
    act = _zero_action(1)._replace(
        throw_kind=jnp.full((1, 4), ORD_NONE, dtype=jnp.int8).at[:, 0].set(ORD_FRAG),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[:, 0].set(jnp.asarray([200.0, 0.0, -300.0])),
    )
    key = jax.random.PRNGKey(1)

    out = step_explosives(key, state.agents, state.perception, state.world, act, tables, config)
    assert bool(out.world.ordnance_active[0, 0]) is True
    assert float(out.world.ordnance_pos[0, 0, 0]) > 0.0
    assert float(out.world.ordnance_pos[0, 0, 2]) >= 0.0

    # Step more ticks until bounce definitely occurs; horizontal speed should damp below 200.
    w = out.world
    idle = _zero_action(1)
    for _ in range(5):
        step_out = step_explosives(key, out.agents, out.perception, w, idle, tables, config)
        w = step_out.world
    assert float(w.ordnance_vel[0, 0, 0]) < 200.0
    assert float(w.ordnance_pos[0, 0, 2]) >= 0.0


def test_frag_blast_kills_inside_and_misses_outside() -> None:
    state, config = _setup_state()
    et = default_explosives_tables()._replace(
        fuse_ticks=jnp.asarray([0, 1, 1, 1, 1, 0, 10], dtype=jnp.int16),
    )
    tables = _make_tables(et, config.caps)
    # Place frag directly at [100, 0, 0] right next to agent 1 (far from agent 0 at 0 and agent 2 at 900).
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[:, 0].set(jnp.asarray([100.0, 0.0, 0.0])),
        ordnance_kind=state.world.ordnance_kind.at[:, 0].set(ORD_FRAG),
        ordnance_fuse=state.world.ordnance_fuse.at[:, 0].set(1),
        ordnance_owner=state.world.ordnance_owner.at[:, 0].set(0),
    )
    out = step_explosives(jax.random.PRNGKey(2), state.agents, state.perception, world, _zero_action(1), tables, config)
    assert bool(out.world.ordnance_active[0, 0]) is False
    assert bool(out.agents.alive[0, 1]) is False
    assert float(out.agents.health[0, 1]) == 0.0
    assert bool(out.agents.alive[0, 2]) is True
    assert float(out.blast_damage[0, 2]) == 0.0


def test_smoke_and_fire_pool_spawning_ttl_decay_and_fire_dot() -> None:
    state, config = _setup_state()
    et = default_explosives_tables()._replace(
        smoke_ttl_ticks=jnp.asarray(2, dtype=jnp.int16),
        fire_ttl_ticks=jnp.asarray(3, dtype=jnp.int16),
        fire_dps=jnp.asarray(50.0, dtype=jnp.float32),
    )
    tables = _make_tables(et, config.caps)

    # Detonate one smoke at [500, 0, 0] and one incendiary at [140, 0, 0] (40u from agent 1,
    # inside the 160u fire radius so agent 1 survives the 100u-center initial hit and takes fire DoT on tick 2).
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, :2].set(True),
        ordnance_pos=state.world.ordnance_pos.at[:, 0]
        .set(jnp.asarray([500.0, 0.0, 0.0]))
        .at[:, 1]
        .set(jnp.asarray([140.0, 0.0, 0.0])),
        ordnance_kind=state.world.ordnance_kind.at[:, 0].set(ORD_SMOKE).at[:, 1].set(ORD_INCENDIARY),
        ordnance_fuse=state.world.ordnance_fuse.at[:, :2].set(1),
        ordnance_owner=state.world.ordnance_owner.at[:, :2].set(0),
    )
    key = jax.random.PRNGKey(3)
    out1 = step_explosives(key, state.agents, state.perception, world, _zero_action(1), tables, config)
    assert bool(out1.world.smoke_active[0, 0]) is True
    assert int(out1.world.smoke_ttl[0, 0]) == 2
    assert bool(out1.world.fire_active[0, 0]) is True
    assert int(out1.world.fire_ttl[0, 0]) == 3
    # Fire DoT applied on spawn tick to agent 1 standing inside fire cloud.
    assert float(out1.blast_damage[0, 1]) > 30.0
    assert float(out1.blast_damage[0, 2]) == 0.0

    # Tick 2: smoke TTL -> 1, fire TTL -> 2.
    out2 = step_explosives(key, out1.agents, out1.perception, out1.world, _zero_action(1), tables, config)
    assert int(out2.world.smoke_ttl[0, 0]) == 1
    assert int(out2.world.fire_ttl[0, 0]) == 2
    assert float(out2.blast_damage[0, 1]) > 0.0

    # Tick 3: smoke expires, fire TTL -> 1.
    out3 = step_explosives(key, out2.agents, out2.perception, out2.world, _zero_action(1), tables, config)
    assert bool(out3.world.smoke_active[0, 0]) is False
    assert bool(out3.world.fire_active[0, 0]) is True


def test_c4_manual_trigger_and_cache_damage_and_flash() -> None:
    state, config = _setup_state()
    et = default_explosives_tables()._replace(
        cache_pos=jnp.asarray([120.0, 0.0, 0.0], dtype=jnp.float32),
    )
    tables = _make_tables(et, config.caps)
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[:, 0].set(jnp.asarray([100.0, 0.0, 0.0])),
        ordnance_kind=state.world.ordnance_kind.at[:, 0].set(ORD_C4),
        ordnance_fuse=state.world.ordnance_fuse.at[:, 0].set(0),
        ordnance_owner=state.world.ordnance_owner.at[:, 0].set(0),
    )
    key = jax.random.PRNGKey(4)

    # Without trigger, C4 stays armed and deals no damage.
    out_wait = step_explosives(key, state.agents, state.perception, world, _zero_action(1), tables, config)
    assert bool(out_wait.world.ordnance_active[0, 0]) is True
    assert float(out_wait.cache_damage[0]) == 0.0

    # Manual trigger detonates C4 and damages cache (attacker owner).
    trig = _zero_action(1)._replace(detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    out_det = step_explosives(key, out_wait.agents, out_wait.perception, out_wait.world, trig, tables, config)
    assert bool(out_det.world.ordnance_active[0, 0]) is False
    assert float(out_det.cache_damage[0]) > 200.0
    assert bool(out_det.agents.alive[0, 1]) is False

    # Defender-owned C4 deals zero cache damage.
    def_world = world._replace(ordnance_owner=world.ordnance_owner.at[:, 0].set(1))
    def_trig = _zero_action(1)._replace(detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 1].set(True))
    out_def = step_explosives(key, state.agents, state.perception, def_world, def_trig, tables, config)
    assert float(out_def.cache_damage[0]) == 0.0

    # Flashbang blinds and deafens agent 1 facing toward it.
    flash_world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[:, 0].set(jnp.asarray([150.0, 0.0, 0.0])),
        ordnance_kind=state.world.ordnance_kind.at[:, 0].set(ORD_FLASH),
        ordnance_fuse=state.world.ordnance_fuse.at[:, 0].set(1),
        ordnance_owner=state.world.ordnance_owner.at[:, 0].set(0),
    )
    out_flash = step_explosives(key, state.agents, state.perception, flash_world, _zero_action(1), tables, config)
    assert int(out_flash.perception.blind_ticks[0, 1]) > 0
    assert int(out_flash.perception.deaf_ticks[0, 1]) > 0


def test_rocket_impact_and_zero_while_loop_in_jaxpr() -> None:
    state, config = _setup_state(batch_size=2)
    tables = _make_tables(default_explosives_tables(), config.caps)
    # Two simultaneous throws in lane 0 should fill distinct slots without collision.
    act = _zero_action(2)._replace(
        throw_kind=jnp.full((2, 4), ORD_NONE, dtype=jnp.int8).at[0, 0].set(ORD_ROCKET).at[0, 1].set(ORD_FRAG),
        throw_vel=jnp.zeros((2, 4, 3), dtype=jnp.float32)
        .at[0, 0]
        .set(jnp.asarray([0.0, 0.0, -1000.0]))
        .at[0, 1]
        .set(jnp.asarray([50.0, 0.0, 100.0])),
    )
    key = jax.random.PRNGKey(5)

    jaxpr = jax.make_jaxpr(lambda k, a, p, w, u: step_explosives(k, a, p, w, u, tables, config))(
        key, state.agents, state.perception, state.world, act
    )
    assert "while" not in str(jaxpr)

    out = jax.jit(lambda k, a, p, w, u: step_explosives(k, a, p, w, u, tables, config))(
        key, state.agents, state.perception, state.world, act
    )
    # Rocket plunged into floor and detonated; frag stays active in slot 1.
    assert bool(out.world.ordnance_active[0, 0]) is False
    assert bool(out.world.ordnance_active[0, 1]) is True
    for leaf in jax.tree_util.tree_leaves(out):
        assert np.dtype(leaf.dtype) not in FORBIDDEN_64BIT_DTYPES


def test_cache_damage_tracks_active_stage_objective_zone() -> None:
    state, config = _setup_state(batch_size=2)
    obj_zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 160.0, 0.0],
            [900.0, 0.0, 0.0, 160.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(default_explosives_tables(), config.caps)._replace(objective_zones=obj_zones)
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[:, 0].set(jnp.asarray([900.0, 0.0, 0.0])),
        ordnance_kind=state.world.ordnance_kind.at[:, 0].set(ORD_FRAG),
        ordnance_fuse=state.world.ordnance_fuse.at[:, 0].set(1),
        ordnance_owner=state.world.ordnance_owner.at[:, 0].set(0),
    )
    out = step_explosives(
        jax.random.PRNGKey(6),
        state.agents,
        state.perception,
        world,
        _zero_action(2),
        tables,
        config,
        stage_idx=jnp.asarray([0, 1], dtype=jnp.int16),
    )
    assert float(out.cache_damage[0]) == 0.0
    assert np.isclose(float(out.cache_damage[1]), 160.0, atol=1.0)


def test_c4_lands_on_negative_float_hull_grid_and_destroys_cache() -> None:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4)
    config = SimConfig(dt=0.1, max_bounce_substeps=4, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(10), 1, caps)
    alive = jnp.asarray([[True, True, False, False]], dtype=jnp.bool_)
    team = jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8)
    pos = jnp.asarray(
        [[[64.0, 64.0, -272.0], [900.0, 900.0, -272.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    agents = state.agents._replace(pos=pos, alive=alive, active_mask=alive, team=team)

    cache_xyz = jnp.asarray([160.0, 64.0, -272.0], dtype=jnp.float32)
    et = default_explosives_tables()._replace(cache_pos=cache_xyz, floor_z=jnp.asarray(0.0, dtype=jnp.float32))
    hull_grid = jnp.full((32, 32), -272.0, dtype=jnp.float32)
    tables = _make_tables(et, caps)._replace(hull_grid=hull_grid)

    throw_act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_C4, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.asarray(
            [[[192.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32
        ),
    )
    key = jax.random.PRNGKey(11)
    out = step_explosives(key, agents, state.perception, state.world, throw_act, tables, config)
    idle = _zero_action(1)
    for _ in range(10):
        out = step_explosives(key, out.agents, out.perception, out.world, idle, tables, config)

    # C4 settles cleanly on the local -272.0 floor instead of stopping at fallback 0.0.
    assert np.isclose(float(out.world.ordnance_pos[0, 0, 2]), -272.0, atol=1e-3)
    assert float(jnp.linalg.norm(out.world.ordnance_vel[0, 0])) == 0.0

    det_act = idle._replace(detonate_c4=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    det_out = step_explosives(key, out.agents, out.perception, out.world, det_act, tables, config)
    assert bool(det_out.world.ordnance_active[0, 0]) is False
    assert float(det_out.cache_damage[0]) > 200.0

    # Verify 3D batched hull_grid, non-finite cell fallback, and mask-grid fallback.
    batched_grid = (
        jnp.stack(
            [
                jnp.full((32, 32), -272.0, dtype=jnp.float32),
                jnp.full((32, 32), -100.0, dtype=jnp.float32),
            ],
            axis=0,
        )
        .at[0, 20, 20]
        .set(jnp.nan)
    )
    state2, config2 = _setup_state(batch_size=2)
    world2 = state2.world._replace(
        ordnance_active=state2.world.ordnance_active.at[:, 0].set(True),
        ordnance_pos=jnp.zeros((2, 8, 3), dtype=jnp.float32)
        .at[0, 0]
        .set(jnp.asarray([64.0, 64.0, -270.0]))
        .at[1, 0]
        .set(jnp.asarray([64.0, 64.0, -98.0])),
        ordnance_vel=jnp.zeros((2, 8, 3), dtype=jnp.float32).at[:, 0].set(jnp.asarray([0.0, 0.0, -200.0])),
        ordnance_kind=state2.world.ordnance_kind.at[:, 0].set(ORD_C4),
        ordnance_owner=state2.world.ordnance_owner.at[:, 0].set(0),
    )
    out_3d = step_explosives(
        key,
        state2.agents,
        state2.perception,
        world2,
        _zero_action(2),
        _make_tables(et, config2.caps)._replace(hull_grid=batched_grid),
        config2,
    )
    assert np.isclose(float(out_3d.world.ordnance_pos[0, 0, 2]), -272.0, atol=1e-3)
    assert np.isclose(float(out_3d.world.ordnance_pos[1, 0, 2]), -100.0, atol=1e-3)

    # Boolean mask hull_grid falls back cleanly to et.floor_z (0.0).
    mask_tables = _make_tables(et, config2.caps)._replace(hull_grid=jnp.ones((32, 32), dtype=jnp.bool_))
    world_mask = world2._replace(
        ordnance_pos=jnp.zeros((2, 8, 3), dtype=jnp.float32).at[:, 0].set(jnp.asarray([64.0, 64.0, 1.0])),
    )
    out_mask = step_explosives(key, state2.agents, state2.perception, world_mask, _zero_action(2), mask_tables, config2)
    assert np.isclose(float(out_mask.world.ordnance_pos[0, 0, 2]), 0.0, atol=1e-3)


def test_non_default_attacking_team_damages_cache() -> None:
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()._replace(
        cache_pos=jnp.asarray([120.0, 0.0, 0.0], dtype=jnp.float32),
        attacking_team=jnp.asarray(TEAM_SECURITY, dtype=jnp.int8),
    )
    tables = _make_tables(et, config.caps)
    # Owner 1 belongs to TEAM_INSURGENT; owner 0 belongs to TEAM_SECURITY.
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[:, 0].set(jnp.asarray([100.0, 0.0, 0.0])),
        ordnance_kind=state.world.ordnance_kind.at[:, 0].set(ORD_C4),
        ordnance_owner=state.world.ordnance_owner.at[:, 0].set(1),
    )
    det_ins = _zero_action(1)._replace(detonate_c4=jnp.asarray([[False, True, False, False]], dtype=jnp.bool_))
    out_ins = step_explosives(
        jax.random.PRNGKey(12),
        state.agents,
        state.perception,
        world,
        det_ins,
        tables,
        config,
        attacking_team=TEAM_INSURGENT,
    )
    assert float(out_ins.cache_damage[0]) > 200.0

    # Security-owned C4 deals zero cache damage when attacking_team is TEAM_INSURGENT.
    sec_world = world._replace(ordnance_owner=world.ordnance_owner.at[:, 0].set(0))
    det_sec = _zero_action(1)._replace(detonate_c4=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    out_sec = step_explosives(
        jax.random.PRNGKey(13),
        state.agents,
        state.perception,
        sec_world,
        det_sec,
        tables,
        config,
        attacking_team=TEAM_INSURGENT,
    )
    assert float(out_sec.cache_damage[0]) == 0.0

    # Verify sim_step threads active_rules.attacking_team into step_explosives.
    rules = ObjectiveRules(num_stages=1, stage_is_cache=(True,), attacking_team=TEAM_INSURGENT)
    sim_state, _ = sim_reset(jax.random.PRNGKey(14), tables, config, batch_size=1, rules=rules)
    sim_state = sim_state._replace(
        world=sim_state.world._replace(
            ordnance_active=sim_state.world.ordnance_active.at[:, 0].set(True),
            ordnance_pos=sim_state.world.ordnance_pos.at[:, 0].set(jnp.asarray([120.0, 0.0, 0.0])),
            ordnance_kind=sim_state.world.ordnance_kind.at[:, 0].set(ORD_C4),
            ordnance_owner=sim_state.world.ordnance_owner.at[:, 0].set(0),  # slot 0 is attacker (TEAM_INSURGENT)
        )
    )
    sim_act = idle_sim_action(1, config.caps.agents)
    sim_act = sim_act._replace(
        ordnance=sim_act.ordnance._replace(detonate_c4=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    )
    _, step_out = sim_step(jax.random.PRNGKey(15), sim_state, sim_act, tables, config, rules=rules, max_ticks=60)
    assert float(step_out.info["cache_damage"][0]) > 200.0


def test_flashbang_distance_curve_at_90_degrees_and_partial_deafness() -> None:
    caps = BucketCaps(agents=8, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, max_bounce_substeps=4, caps=caps, enable_rays=False)
    state = init_empty_state(jax.random.PRNGKey(70), 1, caps)
    tables = _make_tables(default_explosives_tables(), caps)

    # Flash detonates at origin; targets stand at 300, 700, 900, 1150, and 1600u along +X facing +Y (90 deg off-axis).
    dists = [300.0, 700.0, 900.0, 1150.0, 1600.0]
    pos = jnp.zeros((1, 8, 3), dtype=jnp.float32)
    for i, d in enumerate(dists):
        pos = pos.at[0, i].set(jnp.asarray([d, 0.0, 0.0], dtype=jnp.float32))
    alive = jnp.asarray([[True, True, True, True, True, False, False, False]], dtype=jnp.bool_)
    team = jnp.full((1, 8), TEAM_INSURGENT, dtype=jnp.int8).at[0, 5].set(TEAM_SECURITY)
    agents = state.agents._replace(
        pos=pos,
        yaw=jnp.full((1, 8), 90.0, dtype=jnp.float32),
        alive=alive,
        active_mask=alive,
        team=team,
    )
    flash_world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_FLASH),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(1),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(5),
    )
    out = step_explosives(
        jax.random.PRNGKey(71),
        agents,
        state.perception,
        flash_world,
        OrdnanceAction(
            throw_kind=jnp.zeros((1, 8), dtype=jnp.int8),
            throw_vel=jnp.zeros((1, 8, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((1, 8), dtype=jnp.bool_),
        ),
        tables,
        config,
    )
    blind_sec = np.asarray(out.perception.blind_ticks[0, :5], dtype=np.float32) * config.dt
    deaf_sec = np.asarray(out.perception.deaf_ticks[0, :5], dtype=np.float32) * config.dt
    supp_norm = np.asarray(out.perception.suppression[0, :5], dtype=np.float32) / float(MAX_LEVEL)
    deaf_scale = np.asarray(out.perception.deaf_hearing_scale[0, :5], dtype=np.float32)
    hold_sec = np.asarray(out.perception.suppression_hold_timer[0, :5], dtype=np.float32)

    # Measured game curve at 90 deg:
    # 300u: blind ~5.8s, deaf 1.6s (silent), supp ~0.48
    # 700u: blind ~4.9s, deaf 1.0s (muffled 0.5), supp ~0.32
    # 900u: blind ~4.0s, deaf 1.5s (muffled 0.5), supp ~0.24
    # 1150u: blind ~3.0s, deaf 0.0s, supp ~0.14
    # 1600u (beyond 1500u range): all 0
    np.testing.assert_allclose(blind_sec, [5.8, 4.9, 4.1, 3.0, 0.0], atol=0.15)
    np.testing.assert_allclose(deaf_sec, [1.6, 1.0, 1.5, 0.0, 0.0], atol=0.05)
    np.testing.assert_allclose(supp_norm, [0.48, 0.32, 0.24, 0.14, 0.0], atol=0.015)
    np.testing.assert_allclose(deaf_scale[:3], [SILENT, MUFFLED, MUFFLED], atol=1e-6)
    np.testing.assert_allclose(hold_sec[:4], [FLASH_HOLD] * 4, atol=1e-5)
    assert float(hold_sec[4]) == 0.0

    # Verify 600u+ muffled deafness halves gunshot hearing range while <600u flash zeroes hearing completely.
    # Place a firing enemy at 40% of GUNSHOT_MAX_DIST (audible when muffled) and 60% (inaudible when muffled).
    fwd_xy = jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=jnp.float32), (1, 8, 2))
    right_xy = jnp.broadcast_to(jnp.asarray([0.0, -1.0], dtype=jnp.float32), (1, 8, 2))
    for shooter_dist, expect_muffled_audible in [(0.4 * GUNSHOT_MAX_DIST, True), (0.6 * GUNSHOT_MAX_DIST, False)]:
        hear_pos = jnp.zeros((1, 8, 3), dtype=jnp.float32)
        hear_pos = hear_pos.at[0, 5].set(jnp.asarray([shooter_dist, 0.0, 0.0], dtype=jnp.float32))
        hear_alive = jnp.asarray([[True, True, False, False, False, True, False, False]], dtype=jnp.bool_)
        hear_agents = out.agents._replace(pos=hear_pos, alive=hear_alive, active_mask=hear_alive)
        fired = jnp.zeros((1, 8), dtype=jnp.bool_).at[0, 5].set(True)
        hear_state = state._replace(agents=hear_agents, perception=out.perception)
        h_obs = np.asarray(
            _build_hearing_obs(hear_state, config, fired=fired, fwd_xy=fwd_xy, right_xy=right_xy),
            dtype=np.float32,
        )
        # Agent 0 (<600u flash, SILENT) hears nothing at either distance.
        assert float(h_obs[0, 0, 2]) == 0.0
        # Agent 1 (700u flash, MUFFLED=0.5) hears at 40% max dist but not at 60% max dist.
        if expect_muffled_audible:
            assert float(h_obs[0, 1, 2]) > 0.0
        else:
            assert float(h_obs[0, 1, 2]) == 0.0


def test_suppression_holds_before_decaying_for_near_miss_and_flash() -> None:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0)
    config = SimConfig(dt=0.1, max_bounce_substeps=4, caps=caps, enable_rays=False)
    tables = _make_tables(default_explosives_tables(), caps)
    state = init_empty_state(jax.random.PRNGKey(80), 1, caps)
    alive = jnp.asarray([[True, True, False, False]], dtype=jnp.bool_)
    agents = state.agents._replace(alive=alive, active_mask=alive)

    # Agent 0 has bullet near-miss hold (1.1093s); agent 1 has flash hold (6.0s).
    perc = state.perception._replace(
        suppression=jnp.asarray([[50.0, 48.0, 0.0, 0.0]], dtype=jnp.float32),
        suppression_hold_timer=jnp.asarray([[HOLD_SECONDS, FLASH_HOLD, 0.0, 0.0]], dtype=jnp.float32),
    )
    # First 11 ticks (1.1s): both hold completely steady.
    for t in range(11):
        perc = step_perception(jax.random.PRNGKey(81 + t), agents, perc, state.world, tables, config)
        np.testing.assert_allclose(float(perc.suppression[0, 0]), 50.0, atol=1e-5)
        np.testing.assert_allclose(float(perc.suppression[0, 1]), 48.0, atol=1e-5)

    # Tick 12..21 (another 1.0s): agent 0 decays at ~DECAY_PER_SECOND, while agent 1 still holds steady.
    for t in range(10):
        perc = step_perception(jax.random.PRNGKey(100 + t), agents, perc, state.world, tables, config)
    expected_a0 = 50.0 - DECAY_PER_SECOND * (2.1 - HOLD_SECONDS)
    np.testing.assert_allclose(float(perc.suppression[0, 0]), expected_a0, atol=1e-3)
    np.testing.assert_allclose(float(perc.suppression[0, 1]), 48.0, atol=1e-5)

    # Advance through the rest of the 6.0s flash hold (39 more ticks -> 6.0s total): agent 1 still holds.
    for t in range(39):
        perc = step_perception(jax.random.PRNGKey(120 + t), agents, perc, state.world, tables, config)
    np.testing.assert_allclose(float(perc.suppression[0, 1]), 48.0, atol=1e-5)

    # One more tick past 6.0s: agent 1 now decays by DECAY_PER_SECOND * dt.
    perc = step_perception(jax.random.PRNGKey(200), agents, perc, state.world, tables, config)
    np.testing.assert_allclose(float(perc.suppression[0, 1]), 48.0 - DECAY_PER_SECOND * config.dt, atol=1e-4)


def test_frag_blast_deafens_nearby_agents_for_three_seconds() -> None:
    state, config = _setup_state(batch_size=1)
    tables = _make_tables(default_explosives_tables(), config.caps)
    # Agent 1 is 500u away (inside 750u frag radius, survives blast); agent 2 is 900u away (outside radius).
    pos = state.agents.pos.at[0, 1].set(jnp.asarray([500.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[0, 2].set(jnp.asarray([900.0, 0.0, 0.0], dtype=jnp.float32))
    agents = state.agents._replace(pos=pos)

    frag_world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_FRAG),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(1),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(0),
    )
    out = step_explosives(jax.random.PRNGKey(90), agents, state.perception, frag_world, _zero_action(1), tables, config)
    assert bool(out.agents.alive[0, 1])
    assert int(out.perception.deaf_ticks[0, 1]) == round(BLAST_SECONDS / config.dt)
    np.testing.assert_allclose(float(out.perception.deaf_hearing_scale[0, 1]), MUFFLED, atol=1e-6)
    assert int(out.perception.deaf_ticks[0, 2]) == 0

    # Incendiary detonation does NOT deafen nearby agents.
    inc_world = frag_world._replace(
        ordnance_kind=frag_world.ordnance_kind.at[0, 0].set(ORD_INCENDIARY),
        ordnance_pos=frag_world.ordnance_pos.at[0, 0].set(jnp.asarray([400.0, 0.0, 0.0], dtype=jnp.float32)),
    )
    out_inc = step_explosives(
        jax.random.PRNGKey(91), agents, state.perception, inc_world, _zero_action(1), tables, config
    )
    assert int(out_inc.perception.deaf_ticks[0, 1]) == 0


def test_spawn_area_frag_friendly_fire_protection() -> None:
    """Frag blasts deal 0 FF damage when thrower or teammate victim is in own spawn, 0.25x outside."""
    state, config = _setup_state(batch_size=1)
    spawns = jnp.asarray([[[0.0, 0.0, 0.0], [2000.0, 0.0, 0.0]]], dtype=jnp.float32)
    tables = _make_tables(default_explosives_tables(), config.caps)._replace(spawn_zones=spawns)
    idle = _zero_action(1)
    key = jax.random.PRNGKey(95)
    step_jit = jax.jit(lambda ag, wd: step_explosives(key, ag, state.perception, wd, idle, tables, config))

    def _run_frag(thrower_x: float, victim_x: float, frag_x: float, victim_team: int = TEAM_SECURITY) -> float:
        pos = state.agents.pos.at[0, 0].set(jnp.asarray([thrower_x, 0.0, 0.0], dtype=jnp.float32))
        pos = pos.at[0, 1].set(jnp.asarray([victim_x, 0.0, 0.0], dtype=jnp.float32))
        pos = pos.at[0, 2].set(jnp.asarray([5000.0, 0.0, 0.0], dtype=jnp.float32))
        team = state.agents.team.at[0, 0].set(TEAM_SECURITY).at[0, 1].set(victim_team)
        agents = state.agents._replace(pos=pos, team=team)
        world = state.world._replace(
            ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
            ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([frag_x, 0.0, 0.0], dtype=jnp.float32)),
            ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_FRAG),
            ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(1),
            ordnance_owner=state.world.ordnance_owner.at[0, 0].set(0),
        )
        out = step_jit(agents, world)
        return float(out.blast_damage[0, 1])

    # 1. Thrower in own spawn (x=0), teammate victim outside spawn (x=500) -> 0 FF damage.
    assert _run_frag(0.0, 500.0, 500.0) == 0.0

    # 2. Thrower outside spawn (x=500), teammate victim inside own spawn (x=0) -> 0 FF damage.
    assert _run_frag(500.0, 0.0, 0.0) == 0.0

    # 3. Both outside spawn (x=400, x=500) -> normal 0.25x FF damage (~40.0 at dist~0).
    np.testing.assert_allclose(_run_frag(400.0, 500.0, 500.0), 40.0, atol=0.1)

    # 4. Enemy victim inside enemy spawn (x=2000) still takes full 1.0x damage (~160.0).
    np.testing.assert_allclose(_run_frag(1700.0, 2000.0, 2000.0, victim_team=TEAM_INSURGENT), 160.0, atol=0.2)


def test_gl_40mm_gravity_arc_drops_unlike_rocket() -> None:
    """Launched 40mm grenades arc downward under gravity while rockets fly flat."""
    state, config = _setup_state(batch_size=1)
    # Elevate both shooters so neither projectile hits the floor during the 3-tick flight check.
    pos = state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 200.0])).at[0, 1].set(jnp.asarray([0.0, 100.0, 200.0]))
    agents = state.agents._replace(pos=pos)
    et = default_explosives_tables()._replace(rocket_dispersion_deg=jnp.asarray(0.0, dtype=jnp.float32))
    tables = _make_tables(et, config.caps)
    act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_GL_40MM, ORD_ROCKET, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32)
        .at[0, 0]
        .set(jnp.asarray([600.0, 0.0, 0.0]))
        .at[0, 1]
        .set(jnp.asarray([600.0, 0.0, 0.0])),
    )
    key = jax.random.PRNGKey(101)
    out = step_explosives(key, agents, state.perception, state.world, act, tables, config)
    idle = _zero_action(1)
    for _ in range(2):
        out = step_explosives(key, out.agents, out.perception, out.world, idle, tables, config)

    assert bool(out.world.ordnance_active[0, 0]) is True
    assert bool(out.world.ordnance_active[0, 1]) is True
    # Rocket maintains zero vertical velocity; 40mm round accelerates downward under gravity.
    np.testing.assert_allclose(float(out.world.ordnance_vel[0, 1, 2]), 0.0, atol=1e-4)
    assert float(out.world.ordnance_vel[0, 0, 2]) < -150.0
    assert float(out.world.ordnance_pos[0, 0, 2]) < float(out.world.ordnance_pos[0, 1, 2]) - 20.0


def test_gl_40mm_minimum_arming_distance_duds_early_and_detonates_when_armed() -> None:
    """40mm HE grenades dud on impact before arming and detonate with blast/cache damage once armed."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()._replace(
        gl_arming_ticks=jnp.asarray(3, dtype=jnp.int16),
        cache_pos=jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32),
    )
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(102)

    # 1. Impact on tick 1 (elapsed=1 < 3): duds without exploding or dealing blast/cache damage.
    short_act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_GL_40MM, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([0.0, 0.0, -1000.0])),
    )
    out_dud = step_explosives(key, state.agents, state.perception, state.world, short_act, tables, config)
    assert bool(out_dud.world.ordnance_active[0, 0]) is False
    assert float(out_dud.blast_damage[0, 1]) == 0.0
    assert float(out_dud.cache_damage[0]) == 0.0
    assert bool(out_dud.agents.alive[0, 1]) is True

    # 2. Launch upward so flight lasts >= 3 ticks before hitting the floor near agent 1 and cache.
    target_x = 120.0
    et_armed = et._replace(cache_pos=jnp.asarray([target_x, 0.0, 0.0], dtype=jnp.float32))
    tables_armed = _make_tables(et_armed, config.caps)
    pos_armed = state.agents.pos.at[0, 1].set(jnp.asarray([target_x, 0.0, 0.0]))
    agents_armed = state.agents._replace(pos=pos_armed)
    arc_act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_GL_40MM, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([240.0, 0.0, 140.0])),
    )
    out = step_explosives(key, agents_armed, state.perception, state.world, arc_act, tables_armed, config)
    idle = _zero_action(1)
    detonated_tick = -1
    max_blast = float(out.blast_damage[0, 1])
    max_cache = float(out.cache_damage[0])
    for tick in range(2, 12):
        out = step_explosives(key, out.agents, out.perception, out.world, idle, tables_armed, config)
        max_blast = max(max_blast, float(out.blast_damage[0, 1]))
        max_cache = max(max_cache, float(out.cache_damage[0]))
        if not bool(out.world.ordnance_active[0, 0]):
            detonated_tick = tick
            break
    assert detonated_tick >= 3
    assert max_blast > 100.0
    assert max_cache > 100.0
    assert bool(out.agents.alive[0, 1]) is False

    # 3. 40mm smoke round requires no arming distance and deploys smoke even on immediate short-range impact.
    smoke_short_act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_GL_40MM_SMOKE, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([0.0, 0.0, -1000.0])),
    )
    out_smoke_short = step_explosives(key, state.agents, state.perception, state.world, smoke_short_act, tables, config)
    assert bool(out_smoke_short.world.ordnance_active[0, 0]) is False
    assert bool(out_smoke_short.world.smoke_active[0, 0]) is True
    assert float(out_smoke_short.blast_damage[0, 1]) == 0.0

    # Explicit gl_smoke_arming_ticks override still duds early when configured.
    tables_smoke_arm = _make_tables(et._replace(gl_smoke_arming_ticks=jnp.asarray(1, dtype=jnp.int16)), config.caps)
    out_smoke_dud = step_explosives(
        key, state.agents, state.perception, state.world, smoke_short_act, tables_smoke_arm, config
    )
    assert bool(out_smoke_dud.world.ordnance_active[0, 0]) is False
    assert bool(out_smoke_dud.world.smoke_active[0, 0]) is False


def test_incendiary_impact_detonation_and_fuse_fallback() -> None:
    """Impact detonation is a per-item/per-projectile property from the theater (Molotov vs AN-M14), NOT team-based."""
    state, config = _setup_state(batch_size=1)
    # Agent 0 = Security, Agent 1 = Insurgent. Place agent 1 off the throw line near floor impact [20, 0, 0].
    pos = state.agents.pos.at[0, 1].set(jnp.asarray([20.0, 40.0, 0.0]))
    # Cross-team item assignment to prove behavior is per-item, NOT team-based:
    # - Security agent 0 carrying a Molotov (incendiary_impact_detonate=True)
    # - Insurgent agent 0 carrying an AN-M14 (incendiary_impact_detonate=False)
    agents_sec_molotov = state.agents._replace(
        pos=pos,
        incendiary_impact_detonate=state.agents.incendiary_impact_detonate.at[0, 0].set(True),
    )
    agents_ins_anm14 = state.agents._replace(
        pos=pos,
        team=state.agents.team.at[0, 0].set(jnp.int8(TEAM_INSURGENT)).at[0, 1].set(jnp.int8(TEAM_SECURITY)),
        incendiary_impact_detonate=state.agents.incendiary_impact_detonate.at[0, 0].set(False),
    )
    act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_INCENDIARY, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([200.0, 0.0, -1000.0])),
    )
    key = jax.random.PRNGKey(103)

    # 1. Security agent carrying a Molotov shatters immediately on floor impact and damages nearby enemy.
    tables_impact = _make_tables(default_explosives_tables(), config.caps)
    out_impact = step_explosives(key, agents_sec_molotov, state.perception, state.world, act, tables_impact, config)
    assert bool(out_impact.world.ordnance_active[0, 0]) is False
    assert bool(out_impact.world.fire_active[0, 0]) is True
    np.testing.assert_allclose(float(out_impact.world.fire_pos[0, 0, 2]), 0.0, atol=1e-4)
    assert float(out_impact.blast_damage[0, 1]) > 0.0

    # 2. Molotov thrown high into open air has NO air fuse and keeps ordnance_impact_detonate=True
    # even if the thrower's carried incendiary_impact_detonate later flips to False.
    high_act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_INCENDIARY, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([100.0, 0.0, 2000.0])),
    )
    out_air = step_explosives(key, agents_sec_molotov, state.perception, state.world, high_act, tables_impact, config)
    assert bool(out_air.world.ordnance_impact_detonate[0, 0]) is True
    agents_switched = out_air.agents._replace(
        incendiary_impact_detonate=jnp.zeros_like(out_air.agents.incendiary_impact_detonate)
    )
    idle = _zero_action(1)
    for _ in range(25):
        out_air = step_explosives(key, agents_switched, out_air.perception, out_air.world, idle, tables_impact, config)
        agents_switched = out_air.agents
    assert bool(out_air.world.ordnance_active[0, 0]) is True
    assert bool(out_air.world.fire_active[0, 0]) is False

    # 3. Insurgent agent carrying an AN-M14 bounces on impact and ignites on fuse expiry!
    out_anm14 = step_explosives(key, agents_ins_anm14, state.perception, state.world, act, tables_impact, config)
    assert bool(out_anm14.world.ordnance_active[0, 0]) is True
    assert bool(out_anm14.world.ordnance_impact_detonate[0, 0]) is False
    assert bool(out_anm14.world.fire_active[0, 0]) is False
    assert int(out_anm14.world.ordnance_fuse[0, 0]) == 13
    ag_a, perc_a, w_a = out_anm14.agents, out_anm14.perception, out_anm14.world
    for _ in range(12):
        out_a = step_explosives(key, ag_a, perc_a, w_a, idle, tables_impact, config)
        ag_a, perc_a, w_a = out_a.agents, out_a.perception, out_a.world
        assert bool(w_a.ordnance_active[0, 0]) is True
        assert bool(w_a.fire_active[0, 0]) is False
    out_det = step_explosives(key, ag_a, perc_a, w_a, idle, tables_impact, config)
    assert bool(out_det.world.ordnance_active[0, 0]) is False
    assert bool(out_det.world.fire_active[0, 0]) is True

    # 4. With et.incendiary_impact_detonate=False: even a Molotov falls back to its timed fuse.
    et_fuse = default_explosives_tables()._replace(incendiary_impact_detonate=False)
    tables_fuse = _make_tables(et_fuse, config.caps)
    out_fuse = step_explosives(key, agents_sec_molotov, state.perception, state.world, act, tables_fuse, config)
    assert bool(out_fuse.world.ordnance_active[0, 0]) is True
    assert bool(out_fuse.world.fire_active[0, 0]) is False
    assert int(out_fuse.world.ordnance_fuse[0, 0]) == 17


def test_incendiary_pickup_and_theater_item_impact_detonate() -> None:
    """Theater ImpactDetonation classifies stock/modded items, and ground Molotov pickup updates the picker."""
    assert theater_item_impact_detonate("weapon_molotov") is True
    assert theater_item_impact_detonate("weapon_anm14") is False
    modded_items = {
        "weapons": {
            "weapon_mod_napalm": {"entity": "grenade_mod_napalm"},
            "weapon_mod_thermite": {"entity": "grenade_mod_thermite"},
        },
        "explosives": {
            "grenade_mod_napalm": {"ImpactDetonation": {"value": 1.0}, "FuseTime": {"value": 0.0}},
            "grenade_mod_thermite": {"FuseTime": {"value": 2.0}},
        },
    }
    assert theater_item_impact_detonate("weapon_mod_napalm", items=modded_items) is True
    assert theater_item_impact_detonate("weapon_mod_thermite", items=modded_items) is False

    # Squad kit helper assigns False to Security AN-M14 slots and True to Insurgent Molotov slots.
    squad_teams = jnp.asarray([[TEAM_SECURITY] * 8 + [TEAM_INSURGENT] * 8], dtype=jnp.int8)
    squad_flags = squad_incendiary_impact_detonate(squad_teams, attacking_team=TEAM_SECURITY, half=8)
    assert bool(jnp.all(~squad_flags[0, :8]))
    assert bool(squad_flags[0, 9]) is True  # Defender slot 1 Fighter carries weapon_molotov
    assert bool(squad_flags[0, 12]) is True  # Defender slot 4 Sapper carries weapon_molotov
    assert bool(squad_flags[0, 15]) is True  # Defender slot 7 Sharpshooter carries weapon_molotov

    # Security player picking up a ground Molotov gains incendiary_impact_detonate=True and throws a Molotov.
    state, config = _setup_state(batch_size=1)
    pos = state.agents.pos.at[0, 1].set(jnp.asarray([20.0, 0.0, 0.0]))
    pickups = init_pickup_state(1, config.caps, num_ord_kinds=NUM_ORD_KINDS)
    pickups = pickups._replace(
        item_pos=pickups.item_pos.at[0, 0].set(jnp.asarray([10.0, 0.0, 0.0], dtype=jnp.float32)),
        item_kind=pickups.item_kind.at[0, 0].set(jnp.int8(PICKUP_GRENADE)),
        item_ordnance_kind=pickups.item_ordnance_kind.at[0, 0].set(jnp.int8(ORD_INCENDIARY)),
        item_active=pickups.item_active.at[0, 0].set(True),
        item_impact_detonate=pickups.item_impact_detonate.at[0, 0].set(True),
    )
    agents_sec_plain = state.agents._replace(pos=pos)
    assert bool(agents_sec_plain.incendiary_impact_detonate[0, 0]) is False
    pick_out = step_pickups(agents_sec_plain, pickups, jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    assert pick_out.agents is not None
    assert bool(pick_out.agents.incendiary_impact_detonate[0, 0]) is True

    act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_INCENDIARY, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([200.0, 0.0, -1000.0])),
    )
    tables_impact = _make_tables(default_explosives_tables(), config.caps)
    out_picked = step_explosives(
        jax.random.PRNGKey(104), pick_out.agents, state.perception, state.world, act, tables_impact, config
    )
    assert bool(out_picked.world.ordnance_active[0, 0]) is False
    assert bool(out_picked.world.fire_active[0, 0]) is True


def test_rocket_angular_dispersion_and_deterministic_zero_spread() -> None:
    """Rocket wobble adds ±deg yaw/pitch spread at launch and in flight, while 0 deg flies straight and accelerates."""
    batch_size = 16
    state, config = _setup_state(batch_size=batch_size)
    pos = state.agents.pos.at[:, 0].set(jnp.asarray([0.0, 0.0, 200.0]))
    agents = state.agents._replace(pos=pos)
    nominal_vel = jnp.asarray([1000.0, 0.0, 0.0], dtype=jnp.float32)
    act = _zero_action(batch_size)._replace(
        throw_kind=jnp.full((batch_size, 4), ORD_NONE, dtype=jnp.int8).at[:, 0].set(ORD_ROCKET),
        throw_vel=jnp.zeros((batch_size, 4, 3), dtype=jnp.float32).at[:, 0].set(nominal_vel),
    )
    key = jax.random.PRNGKey(104)

    # 1. Zero dispersion: exact straight flight across all lanes, accelerating to DEFAULT_ROCKET_MAX_SPEED (3500 u/s).
    et_det = default_explosives_tables()._replace(rocket_dispersion_deg=jnp.asarray(0.0, dtype=jnp.float32))
    tables_det = _make_tables(et_det, config.caps)
    out_det = step_explosives(key, agents, state.perception, state.world, act, tables_det, config)
    vel_det = np.asarray(out_det.world.ordnance_vel[:, 0, :], dtype=np.float32)
    np.testing.assert_allclose(
        vel_det,
        np.broadcast_to(np.asarray([DEFAULT_ROCKET_MAX_SPEED, 0.0, 0.0]), vel_det.shape),
        atol=1e-2,
    )

    # 2. Nonzero dispersion: bounded ±deg yaw/pitch wobble preserving speed, zero while_loop, strictly <=32-bit.
    max_deg = 3.0
    et_disp = default_explosives_tables()._replace(rocket_dispersion_deg=jnp.asarray(max_deg, dtype=jnp.float32))
    tables_disp = _make_tables(et_disp, config.caps)
    jaxpr = jax.make_jaxpr(lambda k, a, p, w, u: step_explosives(k, a, p, w, u, tables_disp, config))(
        key, agents, state.perception, state.world, act
    )
    assert "while" not in str(jaxpr)

    out_disp = jax.jit(lambda k, a, p, w, u: step_explosives(k, a, p, w, u, tables_disp, config))(
        key, agents, state.perception, state.world, act
    )
    vel_disp = np.asarray(out_disp.world.ordnance_vel[:, 0, :], dtype=np.float32)
    speeds = np.linalg.norm(vel_disp, axis=-1)
    np.testing.assert_allclose(speeds, DEFAULT_ROCKET_MAX_SPEED, atol=1e-1)
    yaw_deg = np.rad2deg(np.arctan2(vel_disp[:, 1], vel_disp[:, 0]))
    pitch_deg = np.rad2deg(np.arctan2(vel_disp[:, 2], np.linalg.norm(vel_disp[:, :2], axis=-1)))
    assert float(np.max(np.abs(yaw_deg))) <= max_deg + 1e-3
    assert float(np.max(np.abs(pitch_deg))) <= max_deg + 1e-3
    assert float(np.std(vel_disp[:, 1])) > 1.0
    assert float(np.std(vel_disp[:, 2])) > 1.0
    for leaf in jax.tree_util.tree_leaves(out_disp):
        assert np.dtype(leaf.dtype) not in FORBIDDEN_64BIT_DTYPES

    # 3. Periodic in-flight wobble accumulates turns on later ticks.
    idle = _zero_action(batch_size)
    out_t2 = step_explosives(
        jax.random.PRNGKey(204), out_disp.agents, out_disp.perception, out_disp.world, idle, tables_disp, config
    )
    out_t3 = step_explosives(
        jax.random.PRNGKey(304), out_t2.agents, out_t2.perception, out_t2.world, idle, tables_disp, config
    )
    vel_t3 = np.asarray(out_t3.world.ordnance_vel[:, 0, :], dtype=np.float32)
    assert float(np.max(np.abs(vel_t3 - vel_disp))) > 1.0


def test_ordnance_extensions_preserve_obs_action_dims_and_legacy_tables() -> None:
    """New ordnance kinds keep obs_dim, FLAT_ACTION_DIM, WorldDynamicState fields, and 7-kind tables compatible."""
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=32)
    assert FLAT_ACTION_DIM == 19
    assert obs_dim(caps) == obs_dim(BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=32))
    assert NUM_ORD_KINDS == 9
    assert WorldDynamicState._fields == (
        "ordnance_active",
        "ordnance_pos",
        "ordnance_vel",
        "ordnance_kind",
        "ordnance_fuse",
        "ordnance_owner",
        "ordnance_impact_detonate",
        "smoke_active",
        "smoke_pos",
        "smoke_ttl",
        "fire_active",
        "fire_pos",
        "fire_ttl",
        "door_open",
        "breakable_hp",
    )

    # Legacy 7-element fuse_ticks/blast_radius/blast_damage tables remain fully functional under jit.
    state, config = _setup_state(batch_size=1)
    legacy_et = default_explosives_tables()._replace(
        fuse_ticks=jnp.asarray([0, 1, 30, 15, 25, 0, 100], dtype=jnp.int16),
        blast_radius=jnp.asarray([0.0, 350.0, 0.0, 1500.0, 180.0, 420.0, 300.0], dtype=jnp.float32),
        blast_damage=jnp.asarray([0.0, 180.0, 0.0, 0.0, 30.0, 260.0, 220.0], dtype=jnp.float32),
        gl_arming_ticks=None,
        rocket_dispersion_deg=None,
    )
    tables = _make_tables(legacy_et, config.caps)
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([100.0, 0.0, 0.0])),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_FRAG),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(1),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(0),
    )
    out = jax.jit(lambda k, a, p, w, u: step_explosives(k, a, p, w, u, tables, config))(
        jax.random.PRNGKey(105), state.agents, state.perception, world, _zero_action(1)
    )
    assert bool(out.agents.alive[0, 1]) is False


def test_body_collision_rocket_and_40mm_armed_vs_unarmed() -> None:
    """Rockets and armed 40mm explode on body contact; unarmed 40mm deals speed-scaled impact damage to enemies."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()._replace(rocket_dispersion_deg=jnp.asarray(0.0, dtype=jnp.float32))
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(106)

    # 1. Rocket fired horizontally at enemy 1 (200u away) detonates on body contact (and ignores thrower on launch).
    pos_r = state.agents.pos.at[0, 1].set(jnp.asarray([200.0, 0.0, 0.0])).at[0, 2].set(jnp.asarray([2500.0, 0.0, 0.0]))
    agents_r = state.agents._replace(pos=pos_r, yaw=jnp.zeros((1, 4), dtype=jnp.float32))
    rocket_act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_ROCKET, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([1000.0, 0.0, 0.0])),
    )
    out_r = step_explosives(key, agents_r, state.perception, state.world, rocket_act, tables, config)
    assert bool(out_r.world.ordnance_active[0, 0]) is False
    assert bool(out_r.agents.alive[0, 1]) is False
    assert float(out_r.blast_damage[0, 1]) > 150.0
    assert int(out_r.kills[0, 0]) == 1

    # 2. Unarmed 40mm HE hitting an enemy body at 1000 u/s (150u away, < 0.2s) duds and deals ~20 impact dmg.
    pos_u = state.agents.pos.at[0, 1].set(jnp.asarray([80.0, 0.0, 0.0])).at[0, 2].set(jnp.asarray([2500.0, 0.0, 0.0]))
    agents_u = state.agents._replace(pos=pos_u)
    unarmed_act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_GL_40MM, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([1000.0, 0.0, 0.0])),
    )
    out_u = step_explosives(key, agents_u, state.perception, state.world, unarmed_act, tables, config)
    assert bool(out_u.world.ordnance_active[0, 0]) is False
    assert bool(out_u.agents.alive[0, 1]) is True
    np.testing.assert_allclose(float(out_u.blast_damage[0, 1]), 20.0, atol=2.0)
    assert float(out_u.damage_dealt[0, 0]) > 15.0

    # 3. Unarmed 40mm HE hitting a teammate body deals 0 damage and duds.
    agents_tm = agents_u._replace(team=agents_u.team.at[0, 1].set(TEAM_SECURITY))
    out_tm = step_explosives(key, agents_tm, state.perception, state.world, unarmed_act, tables, config)
    assert bool(out_tm.world.ordnance_active[0, 0]) is False
    assert float(out_tm.blast_damage[0, 1]) == 0.0
    assert float(out_tm.team_damage[0, 0]) == 0.0

    # 4. Armed 40mm HE (after >= 2 ticks flight) hitting an enemy body explodes and kills them.
    pos_a = state.agents.pos.at[0, 1].set(jnp.asarray([700.0, 0.0, 0.0])).at[0, 2].set(jnp.asarray([2500.0, 0.0, 0.0]))
    agents_a = state.agents._replace(pos=pos_a, yaw=jnp.zeros((1, 4), dtype=jnp.float32))
    armed_act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_GL_40MM, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([3000.0, 0.0, 40.0])),
    )
    out_a = step_explosives(key, agents_a, state.perception, state.world, armed_act, tables, config)
    idle = _zero_action(1)
    for _ in range(4):
        if not bool(out_a.world.ordnance_active[0, 0]):
            break
        out_a = step_explosives(key, out_a.agents, out_a.perception, out_a.world, idle, tables, config)
    assert bool(out_a.world.ordnance_active[0, 0]) is False
    assert bool(out_a.agents.alive[0, 1]) is False
    assert float(out_a.blast_damage[0, 1]) > 100.0


def test_stock_theater_values_launch_speeds_drag_and_carry_caps() -> None:
    """Default tables, carry caps, 40mm launch/drag, and rocket start/accel match stock-theater measurements."""
    et = default_explosives_tables()
    np.testing.assert_allclose(float(et.blast_damage[ORD_GL_40MM]), 170.0)
    np.testing.assert_allclose(float(et.blast_radius[ORD_GL_40MM]), 600.0)
    np.testing.assert_allclose(float(et.blast_damage[ORD_ROCKET]), 230.0)
    np.testing.assert_allclose(float(et.blast_radius[ORD_ROCKET]), 1000.0)
    np.testing.assert_allclose(float(et.blast_damage[ORD_FRAG]), 160.0)
    np.testing.assert_allclose(float(et.blast_radius[ORD_FRAG]), 750.0)
    np.testing.assert_allclose(float(et.blast_damage[ORD_INCENDIARY]), 100.0)
    np.testing.assert_allclose(float(et.blast_radius[ORD_INCENDIARY]), 240.0)
    assert int(et.fuse_ticks[ORD_INCENDIARY]) == 18
    assert DEFAULT_GL_ARMING_DISTANCE == 480.0
    assert DEFAULT_GL_ARMING_TICKS == 2
    assert DEFAULT_GL_SMOKE_ARMING_TICKS == 0
    assert DEFAULT_ROCKET_DISPERSION_DEG == 1.0
    assert DEFAULT_RPG_MAX_SPEED == 2600.0
    assert DEFAULT_GRENADE_CARRY_LIMITS[ORD_INCENDIARY] == 3
    assert DEFAULT_GRENADE_CARRY_LIMITS[ORD_GL_40MM] == 3
    assert DEFAULT_GRENADE_CARRY_LIMITS[ORD_GL_40MM_SMOKE] == 3

    # Verify zero throw_vel launches 40mm at 3000 u/s (with 675 gravity + 92 drag),
    # AT4 (Security) at 200 -> 3500 u/s, and RPG-7 (Insurgent) at 200 -> 2600 u/s.
    state, config = _setup_state(batch_size=1)
    pos = (
        state.agents.pos.at[0, 0]
        .set(jnp.asarray([0.0, 0.0, 200.0]))
        .at[0, 1]
        .set(jnp.asarray([0.0, 200.0, 200.0]))
        .at[0, 2]
        .set(jnp.asarray([0.0, 400.0, 200.0]))
    )
    team = state.agents.team.at[0, 0].set(TEAM_SECURITY).at[0, 1].set(TEAM_SECURITY).at[0, 2].set(TEAM_INSURGENT)
    agents = state.agents._replace(pos=pos, team=team, yaw=jnp.zeros((1, 4), dtype=jnp.float32))
    et_no_wobble = et._replace(rocket_dispersion_deg=jnp.asarray(0.0, dtype=jnp.float32))
    tables = _make_tables(et_no_wobble, config.caps)
    act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_GL_40MM, ORD_ROCKET, ORD_ROCKET, ORD_NONE]], dtype=jnp.int8),
    )
    out1 = step_explosives(jax.random.PRNGKey(107), agents, state.perception, state.world, act, tables, config)
    gl_vel = np.asarray(out1.world.ordnance_vel[0, 0], dtype=np.float32)
    at4_vel1 = np.asarray(out1.world.ordnance_vel[0, 1], dtype=np.float32)
    rpg_vel1 = np.asarray(out1.world.ordnance_vel[0, 2], dtype=np.float32)
    # 40mm: started at 3000 u/s along +X; after 0.1s drag (92 * 0.1 = 9.2 u/s) and gravity (-675 * 0.1 = -67.5 u/s).
    np.testing.assert_allclose(float(np.linalg.norm(gl_vel)), DEFAULT_GL_LAUNCH_SPEED - DEFAULT_GL_DRAG * 0.1, atol=3.0)
    np.testing.assert_allclose(float(gl_vel[2]), -DEFAULT_GL_GRAVITY * 0.1, atol=1.0)
    # AT4: started at 200 u/s and accelerated +2560 u/s in 0.1s -> 2760 u/s, then caps at 3500 u/s on tick 2.
    np.testing.assert_allclose(float(at4_vel1[0]), DEFAULT_ROCKET_START_SPEED + 2560.0, atol=1.0)
    # RPG-7: started at 200 u/s and accelerated up to 2600 u/s cap within 0.1s.
    np.testing.assert_allclose(float(rpg_vel1[0]), DEFAULT_RPG_MAX_SPEED, atol=1.0)
    out2 = step_explosives(
        jax.random.PRNGKey(108), out1.agents, out1.perception, out1.world, _zero_action(1), tables, config
    )
    np.testing.assert_allclose(float(out2.world.ordnance_vel[0, 1, 0]), DEFAULT_ROCKET_MAX_SPEED, atol=1.0)
    np.testing.assert_allclose(float(out2.world.ordnance_vel[0, 2, 0]), DEFAULT_RPG_MAX_SPEED, atol=1.0)


def test_gl_40mm_he_arming_distance_dud_below_430_and_explodes_above_537() -> None:
    """Default 40mm HE arming distance (480 u) duds at < 430 u and explodes with splash damage at >= 537 u."""
    state, config = _setup_state(batch_size=1)
    # Place shooter at x=0, z=200 (eye ~264) firing straight along +X at 3000 u/s toward a wall_bounds x_max.
    base_pos = (
        state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 200.0])).at[0, 2].set(jnp.asarray([5000.0, 0.0, 0.0]))
    )
    idle = _zero_action(1)
    gl_act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_GL_40MM, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
    )

    # 1. Wall at x=420 u (< 430 u): impacts wall unarmed on tick 2 -> dud with zero blast and cache damage.
    # Place agent 1 off-axis (y=80, well inside 600 u blast radius) so the round hits the wall, not agent 1's body.
    pos_dud = base_pos.at[0, 1].set(jnp.asarray([420.0, 80.0, 200.0]))
    agents_dud = state.agents._replace(pos=pos_dud, yaw=jnp.zeros((1, 4), dtype=jnp.float32))
    et_dud = default_explosives_tables()._replace(
        wall_bounds=jnp.asarray([-1000.0, 420.0, -1000.0, 1000.0], dtype=jnp.float32),
        cache_pos=jnp.asarray([420.0, 0.0, 200.0], dtype=jnp.float32),
    )
    tables_dud = _make_tables(et_dud, config.caps)
    out = step_explosives(
        jax.random.PRNGKey(201), agents_dud, state.perception, state.world, gl_act, tables_dud, config
    )
    max_blast_dud = float(out.blast_damage[0, 1])
    max_cache_dud = float(out.cache_damage[0])
    for i in range(4):
        if not bool(out.world.ordnance_active[0, 0]):
            break
        out = step_explosives(
            jax.random.PRNGKey(202 + i), out.agents, out.perception, out.world, idle, tables_dud, config
        )
        max_blast_dud = max(max_blast_dud, float(out.blast_damage[0, 1]))
        max_cache_dud = max(max_cache_dud, float(out.cache_damage[0]))
    assert bool(out.world.ordnance_active[0, 0]) is False
    assert max_blast_dud == 0.0
    assert max_cache_dud == 0.0
    assert bool(out.agents.alive[0, 1]) is True

    # 2. Wall at x=540 u (>= 537 u): impacts wall armed on tick 2 -> full explosion with blast and cache damage.
    pos_arm = base_pos.at[0, 1].set(jnp.asarray([540.0, 80.0, 200.0]))
    agents_arm = state.agents._replace(pos=pos_arm, yaw=jnp.zeros((1, 4), dtype=jnp.float32))
    et_arm = default_explosives_tables()._replace(
        wall_bounds=jnp.asarray([-1000.0, 540.0, -1000.0, 1000.0], dtype=jnp.float32),
        cache_pos=jnp.asarray([540.0, 0.0, 200.0], dtype=jnp.float32),
    )
    tables_arm = _make_tables(et_arm, config.caps)
    out_a = step_explosives(
        jax.random.PRNGKey(211), agents_arm, state.perception, state.world, gl_act, tables_arm, config
    )
    max_blast_arm = float(out_a.blast_damage[0, 1])
    max_cache_arm = float(out_a.cache_damage[0])
    for i in range(4):
        if not bool(out_a.world.ordnance_active[0, 0]):
            break
        out_a = step_explosives(
            jax.random.PRNGKey(212 + i), out_a.agents, out_a.perception, out_a.world, idle, tables_arm, config
        )
        max_blast_arm = max(max_blast_arm, float(out_a.blast_damage[0, 1]))
        max_cache_arm = max(max_cache_arm, float(out_a.cache_damage[0]))
    assert bool(out_a.world.ordnance_active[0, 0]) is False
    assert max_blast_arm > 100.0
    assert max_cache_arm > 100.0
    assert bool(out_a.agents.alive[0, 1]) is False


def test_per_kind_throw_busy_timers_match_measured_durations() -> None:
    """Hands-busy timers distinguish frag (2.9s), AT4 (4.4s), RPG-7 (4.2s/7.0s), and M203 (2.3s/5.2s)."""
    state, config = _setup_state(batch_size=1)
    # Keep other agents far away so rockets fired downrange do not detonate point-blank on the shooter.
    far_pos = (
        state.agents.pos.at[0, 0]
        .set(jnp.asarray([0.0, 0.0, 200.0]))
        .at[0, 1]
        .set(jnp.asarray([5000.0, 5000.0, 0.0]))
        .at[0, 2]
        .set(jnp.asarray([6000.0, 5000.0, 0.0]))
    )
    tables = _make_tables(default_explosives_tables(), config.caps)
    key = jax.random.PRNGKey(301)

    def _deploy_and_get_busy(kind: int, *, team: int, stock: int) -> float:
        ord_stock = jnp.zeros_like(state.agents.ordnance_stock).at[0, 0, kind].set(jnp.int16(stock))
        frag_s = jnp.asarray([[stock if kind == ORD_FRAG else 0, 0, 0, 0]], dtype=jnp.int16)
        agents = state.agents._replace(
            pos=far_pos,
            team=state.agents.team.at[0, 0].set(jnp.int8(team)),
            frag_stock=frag_s,
            ordnance_stock=ord_stock,
        )
        act = _zero_action(1)._replace(
            throw_kind=jnp.asarray([[kind, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        )
        out = step_explosives(key, agents, state.perception, state.world, act, tables, config, enforce_all_stocks=True)
        return float(out.agents.throw_busy_timer[0, 0])

    # Frag (hand grenade): 2.90 s
    np.testing.assert_allclose(_deploy_and_get_busy(ORD_FRAG, team=TEAM_SECURITY, stock=1), DEFAULT_THROW_BUSY_SECONDS)
    # AT4 (attacker rocket): 4.40 s
    np.testing.assert_allclose(_deploy_and_get_busy(ORD_ROCKET, team=TEAM_SECURITY, stock=1), DEFAULT_AT4_BUSY_SECONDS)
    # RPG-7 (defender rocket): 4.20 s last rocket, 7.00 s with reload
    np.testing.assert_allclose(_deploy_and_get_busy(ORD_ROCKET, team=TEAM_INSURGENT, stock=1), DEFAULT_RPG_BUSY_SECONDS)
    np.testing.assert_allclose(
        _deploy_and_get_busy(ORD_ROCKET, team=TEAM_INSURGENT, stock=2), DEFAULT_RPG_RELOAD_BUSY_SECONDS
    )
    # M203 40mm HE & Smoke: 2.30 s last round, 5.20 s with reload
    np.testing.assert_allclose(_deploy_and_get_busy(ORD_GL_40MM, team=TEAM_SECURITY, stock=1), DEFAULT_GL_BUSY_SECONDS)
    np.testing.assert_allclose(
        _deploy_and_get_busy(ORD_GL_40MM, team=TEAM_SECURITY, stock=2), DEFAULT_GL_RELOAD_BUSY_SECONDS
    )
    np.testing.assert_allclose(
        _deploy_and_get_busy(ORD_GL_40MM_SMOKE, team=TEAM_SECURITY, stock=1), DEFAULT_GL_BUSY_SECONDS
    )
    np.testing.assert_allclose(
        _deploy_and_get_busy(ORD_GL_40MM_SMOKE, team=TEAM_SECURITY, stock=2), DEFAULT_GL_RELOAD_BUSY_SECONDS
    )


def test_hold_to_cook_m67_and_m84_exact_timings_in_hand_detonation_and_death_drop() -> None:
    """Overhand hold-to-cook matches measured 1.4s fuse start, 1.8s min release, 5.4s/3.2s in-hand, and death drop."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(501)

    # Place enemy 1 far away so we test clean airburst/timing first.
    pos = state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0])).at[0, 1].set(jnp.asarray([4000.0, 0.0, 0.0]))
    agents0 = state.agents._replace(
        pos=pos,
        yaw=jnp.zeros((1, 4), dtype=jnp.float32),
        pitch=jnp.zeros((1, 4), dtype=jnp.float32),
        frag_stock=jnp.full((1, 4), 2, dtype=jnp.int16),
        ordnance_stock=state.agents.ordnance_stock.at[:, :, ORD_FRAG].set(2).at[:, :, ORD_FLASH].set(2),
    )
    hold_frag = OrdnanceAction(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_),
        hold_cook=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        throw_underhand=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    release_act = OrdnanceAction(
        throw_kind=jnp.zeros((1, 4), dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_),
        hold_cook=jnp.zeros((1, 4), dtype=jnp.bool_),
        throw_underhand=jnp.zeros((1, 4), dtype=jnp.bool_),
    )

    # 1. Early release before 30 ticks (12 equip + 18 overhand): press for 5 ticks, then release -> holds until tick 30!
    ag, perc, w = agents0, state.perception, state.world
    for t in range(29):
        act = hold_frag if t < 5 else release_act
        out = step_explosives(key, ag, perc, w, act, tables, config)
        ag, perc, w = out.agents, out.perception, out.world
        assert int(ag.cooking_kind[0, 0]) == ORD_FRAG
        assert int(ag.cooking_hold_ticks[0, 0]) == t + 1 - 12
        assert not bool(w.ordnance_active[0, 0])
    # Turn agent +90 deg before tick 30 release -> view direction at RELEASE sets throw direction (+Y)!
    ag = ag._replace(yaw=ag.yaw.at[0, 0].set(90.0))
    out_rel = step_explosives(key, ag, perc, w, release_act, tables, config)
    assert int(out_rel.agents.cooking_kind[0, 0]) == ORD_NONE
    assert bool(out_rel.world.ordnance_active[0, 0]) is True
    # Released at tick 30 (12 equip + 18 overhand = 4 ticks cooked after tick 26 -> 36 spawn fuse, 35 after spawn tick).
    assert int(out_rel.world.ordnance_fuse[0, 0]) == 35
    # Velocity along +Y (yaw=90 at release), not +X (yaw=0 at press).
    assert float(out_rel.world.ordnance_vel[0, 0, 1]) > 800.0
    assert abs(float(out_rel.world.ordnance_vel[0, 0, 0])) < 10.0

    # 2. Holding M67 for 40 ticks (12 equip + 28) cooks 1.4s (14 ticks) -> released with 26 ticks (25 after spawn tick).
    ag2, perc2, w2 = agents0, state.perception, state.world
    for _ in range(39):
        out = step_explosives(key, ag2, perc2, w2, hold_frag, tables, config)
        ag2, perc2, w2 = out.agents, out.perception, out.world
    out_cook = step_explosives(key, ag2, perc2, w2, release_act, tables, config)
    assert bool(out_cook.world.ordnance_active[0, 0]) is True
    assert int(out_cook.world.ordnance_fuse[0, 0]) == 25

    # 3. Overcooking M67 to 66 ticks (12 equip + 54) detonates in hand and kills thrower!
    ag3, perc3, w3 = agents0, state.perception, state.world
    for _ in range(65):
        out = step_explosives(key, ag3, perc3, w3, hold_frag, tables, config)
        ag3, perc3, w3 = out.agents, out.perception, out.world
        assert bool(ag3.alive[0, 0]) is True
    out_boom = step_explosives(key, ag3, perc3, w3, hold_frag, tables, config)
    assert bool(out_boom.agents.alive[0, 0]) is False
    assert float(out_boom.blast_damage[0, 0]) > 100.0
    assert int(out_boom.agents.cooking_kind[0, 0]) == ORD_NONE


def test_hold_to_cook_m84_in_hand_detonation_and_death_drop() -> None:
    """M84/M18 overcook at 44/61 ticks (12 equip + 32/49) in hand and dying after pin pull drops a live grenade."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(503)
    pos = state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0])).at[0, 1].set(jnp.asarray([4000.0, 0.0, 0.0]))
    agents0 = state.agents._replace(
        pos=pos,
        yaw=jnp.zeros((1, 4), dtype=jnp.float32),
        pitch=jnp.zeros((1, 4), dtype=jnp.float32),
        frag_stock=jnp.full((1, 4), 2, dtype=jnp.int16),
        ordnance_stock=state.agents.ordnance_stock.at[:, :, ORD_FRAG]
        .set(2)
        .at[:, :, ORD_FLASH]
        .set(2)
        .at[:, :, ORD_SMOKE]
        .set(2),
    )
    hold_frag = OrdnanceAction(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_),
        hold_cook=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        throw_underhand=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    # 1. Overcooking M84 flash to 44 ticks (12 equip + 32) detonates in hand and blinds thrower!
    hold_flash = hold_frag._replace(throw_kind=jnp.asarray([[ORD_FLASH, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8))
    ag4, perc4, w4 = agents0, state.perception, state.world
    for _ in range(43):
        out = step_explosives(key, ag4, perc4, w4, hold_flash, tables, config)
        ag4, perc4, w4 = out.agents, out.perception, out.world
        assert int(perc4.blind_ticks[0, 0]) == 0
    out_flash = step_explosives(key, ag4, perc4, w4, hold_flash, tables, config)
    assert int(out_flash.perception.blind_ticks[0, 0]) > 0
    assert int(out_flash.agents.cooking_kind[0, 0]) == ORD_NONE

    # 1b. Overcooking M18 smoke to 61 ticks (12 equip + 49) detonates in hand and spawns a smoke cloud!
    hold_smoke = hold_frag._replace(throw_kind=jnp.asarray([[ORD_SMOKE, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8))
    ag_sm, perc_sm, w_sm = agents0, state.perception, state.world
    for _ in range(60):
        out = step_explosives(key, ag_sm, perc_sm, w_sm, hold_smoke, tables, config)
        ag_sm, perc_sm, w_sm = out.agents, out.perception, out.world
        assert not bool(jnp.any(w_sm.smoke_active[0]))
    out_smoke = step_explosives(key, ag_sm, perc_sm, w_sm, hold_smoke, tables, config)
    assert bool(jnp.any(out_smoke.world.smoke_active[0])) is True
    assert int(out_smoke.agents.cooking_kind[0, 0]) == ORD_NONE

    # 2. Dying after pin pull (tick 32 = 12 equip + 20) drops a live grenade at agent's position with remaining fuse!
    ag5, perc5, w5 = agents0, state.perception, state.world
    for _ in range(32):
        out = step_explosives(key, ag5, perc5, w5, hold_frag, tables, config)
        ag5, perc5, w5 = out.agents, out.perception, out.world
    ag5_dead = ag5._replace(alive=ag5.alive.at[0, 0].set(False), health=ag5.health.at[0, 0].set(0.0))
    out_drop = step_explosives(key, ag5_dead, perc5, w5, hold_frag, tables, config)
    assert int(out_drop.agents.cooking_kind[0, 0]) == ORD_NONE
    assert bool(out_drop.world.ordnance_active[0, 0]) is True
    assert int(out_drop.world.ordnance_kind[0, 0]) == ORD_FRAG
    assert int(out_drop.world.ordnance_fuse[0, 0]) == 33
    assert float(jnp.linalg.norm(out_drop.world.ordnance_pos[0, 0, :2] - agents0.pos[0, 0, :2])) < 5.0


def test_underhand_throw_locks_on_first_tick_no_cooking_and_shorter_range() -> None:
    """Underhand locks on press, never cooks in hand, releases at 1.56s, and lands shorter than overhand (frag+C4)."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(502)

    agents0 = state.agents._replace(
        pos=state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0])).at[0, 1].set(jnp.asarray([5000.0, 0.0, 0.0])),
        yaw=jnp.zeros((1, 4), dtype=jnp.float32),
        pitch=jnp.zeros((1, 4), dtype=jnp.float32),
        frag_stock=jnp.full((1, 4), 2, dtype=jnp.int16),
        ordnance_stock=state.agents.ordnance_stock.at[:, :, ORD_FRAG].set(2).at[:, :, ORD_C4].set(2),
    )
    hold_under = OrdnanceAction(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_),
        hold_cook=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        throw_underhand=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
    )
    # Try flipping throw_underhand to False on ticks 1..59 -> must stay locked True and NEVER detonate in hand!
    hold_flip = hold_under._replace(throw_underhand=jnp.zeros((1, 4), dtype=jnp.bool_))
    ag, perc, w = agents0, state.perception, state.world
    for t in range(60):
        out = step_explosives(key, ag, perc, w, hold_under if t == 0 else hold_flip, tables, config)
        ag, perc, w = out.agents, out.perception, out.world
        assert bool(ag.alive[0, 0]) is True
        assert bool(ag.cooking_underhand[0, 0]) is True
        assert not bool(w.ordnance_active[0, 0])

    # Release on tick 60 -> spawns with FULL 40-tick fuse (39 after spawn tick) and underhand velocity (425, 0, 250)!
    release_act = hold_flip._replace(hold_cook=jnp.zeros((1, 4), dtype=jnp.bool_))
    out_u = step_explosives(key, ag, perc, w, release_act, tables, config)
    assert bool(out_u.world.ordnance_active[0, 0]) is True
    assert int(out_u.world.ordnance_fuse[0, 0]) == 39
    np.testing.assert_allclose(float(out_u.world.ordnance_vel[0, 0, 0]), 425.0, atol=2.0)
    np.testing.assert_allclose(float(out_u.world.ordnance_vel[0, 0, 2]), 250.0 - float(et.gravity) * 0.1, atol=2.0)

    # Compare underhand vs overhand frag landing distance after 20 ticks of flight/bounce.
    idle = _zero_action(1)
    w_u = out_u.world
    for _ in range(20):
        w_u = step_explosives(key, out_u.agents, out_u.perception, w_u, idle, tables, config).world
    # Immediate overhand frag (1000 u/s along +X).
    over_frag = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_underhand=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    out_o = step_explosives(key, agents0, state.perception, state.world, over_frag, tables, config)
    w_o = out_o.world
    for _ in range(20):
        w_o = step_explosives(key, out_o.agents, out_o.perception, w_o, idle, tables, config).world
    assert float(w_u.ordnance_pos[0, 0, 0]) < float(w_o.ordnance_pos[0, 0, 0])

    # Compare underhand vs overhand C4 launch speed (250 u/s + 100 up vs 400 u/s).
    c4_over = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_C4, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_underhand=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    c4_under = c4_over._replace(throw_underhand=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    out_c4_o = step_explosives(key, agents0, state.perception, state.world, c4_over, tables, config)
    out_c4_u = step_explosives(key, agents0, state.perception, state.world, c4_under, tables, config)
    np.testing.assert_allclose(float(out_c4_o.world.ordnance_vel[0, 0, 0]), 400.0, atol=2.0)
    np.testing.assert_allclose(float(out_c4_u.world.ordnance_vel[0, 0, 0]), 250.0, atol=2.0)
    assert float(out_c4_u.world.ordnance_vel[0, 0, 2]) > float(out_c4_o.world.ordnance_vel[0, 0, 2])


def test_merge_controlled_action_preserves_scripted_flash_c4_frag_throws() -> None:
    """When controlled agents have L1 hold_cook orders, scripted NPC flash/C4/frag throws still spawn immediately."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(601)

    agents = state.agents._replace(
        alive=jnp.ones((1, 4), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
        frag_stock=jnp.full((1, 4), 2, dtype=jnp.int16),
        ordnance_stock=state.agents.ordnance_stock.at[:, :, ORD_FRAG]
        .set(2)
        .at[:, :, ORD_FLASH]
        .set(2)
        .at[:, :, ORD_C4]
        .set(2),
    )
    # Controlled agent 0 has an active L1 utility order (so ctrl_action.ordnance.hold_cook is not None).
    flat_ctrl = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32)
    ctrl_action = decode_flat_action(
        flat_ctrl,
        batch_size=1,
        num_agents=4,
        controlled_agent=0,
        ordered_utility_kind=jnp.asarray([ORD_FRAG], dtype=jnp.int8),
    )
    assert ctrl_action.ordnance.hold_cook is not None

    # Scripted/NPC side (agents 1, 2, 3) omits hold_cook (None) and throws flash, C4, and frag.
    npc_idle = idle_sim_action(1, 4)
    npc_throw_kind = jnp.asarray([[ORD_NONE, ORD_FLASH, ORD_C4, ORD_FRAG]], dtype=jnp.int8)
    npc_throw_vel = jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 1:, 0].set(500.0)
    npc_action = npc_idle._replace(
        ordnance=OrdnanceAction(
            throw_kind=npc_throw_kind,
            throw_vel=npc_throw_vel,
            detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_),
            hold_cook=None,
        )
    )
    merged = _merge_controlled_action(ctrl_action, npc_action, num_agents=4, controlled_agent=0)
    out = step_explosives(key, agents, state.perception, state.world, merged.ordnance, tables, config)
    active = np.asarray(out.world.ordnance_active[0])
    kinds = np.asarray(out.world.ordnance_kind[0])[active]
    owners = np.asarray(out.world.ordnance_owner[0])[active]
    spawned = dict(zip(owners.tolist(), kinds.tolist(), strict=True))
    assert spawned == {1: ORD_FLASH, 2: ORD_C4, 3: ORD_FRAG}


def test_killed_during_equip_before_pin_pull_does_not_drop_live_grenade() -> None:
    """Dying during the 1.2s equip phase (tick 3) or before 1.4s pin pull (tick 13) does NOT drop a live grenade."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(602)

    agents0 = state.agents._replace(
        pos=state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0])).at[0, 1].set(jnp.asarray([4000.0, 0.0, 0.0])),
        frag_stock=jnp.full((1, 4), 2, dtype=jnp.int16),
        ordnance_stock=state.agents.ordnance_stock.at[:, :, ORD_FRAG].set(2),
    )
    hold_frag = OrdnanceAction(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_),
        hold_cook=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        throw_underhand=jnp.zeros((1, 4), dtype=jnp.bool_),
    )

    for kill_tick in (3, 12, 25):
        ag, perc, w = agents0, state.perception, state.world
        for _ in range(kill_tick):
            out = step_explosives(key, ag, perc, w, hold_frag, tables, config)
            ag, perc, w = out.agents, out.perception, out.world
        assert int(ag.cooking_kind[0, 0]) == ORD_FRAG
        ag_dead = ag._replace(alive=ag.alive.at[0, 0].set(False), health=ag.health.at[0, 0].set(0.0))
        out_dead = step_explosives(key, ag_dead, perc, w, hold_frag, tables, config)
        assert int(out_dead.agents.cooking_kind[0, 0]) == ORD_NONE
        assert not bool(jnp.any(out_dead.world.ordnance_active[0]))
        assert int(out_dead.agents.frag_stock[0, 0]) == 2

    # Killed at tick 32 (after tick 26 pin pull) DOES drop a live grenade with remaining fuse.
    ag2, perc2, w2 = agents0, state.perception, state.world
    for _ in range(32):
        out = step_explosives(key, ag2, perc2, w2, hold_frag, tables, config)
        ag2, perc2, w2 = out.agents, out.perception, out.world
    ag2_dead = ag2._replace(alive=ag2.alive.at[0, 0].set(False), health=ag2.health.at[0, 0].set(0.0))
    out_drop = step_explosives(key, ag2_dead, perc2, w2, hold_frag, tables, config)
    assert bool(out_drop.world.ordnance_active[0, 0]) is True
    assert int(out_drop.world.ordnance_kind[0, 0]) == ORD_FRAG
    assert int(out_drop.world.ordnance_fuse[0, 0]) == 33


def test_underhand_and_molotov_earliest_release_ticks_and_fire_blocked_during_equip() -> None:
    """Verify underhand (28) & Molotov (34) earliest release ticks and shooting blocked during the 12 equip ticks."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(603)

    # 1. Underhand frag earliest release = 28 ticks (12 equip + 16).
    agents0 = state.agents._replace(
        frag_stock=jnp.full((1, 4), 2, dtype=jnp.int16),
        ordnance_stock=state.agents.ordnance_stock.at[:, :, ORD_FRAG].set(2).at[:, :, ORD_INCENDIARY].set(2),
    )
    hold_u_frag = OrdnanceAction(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((1, 4), dtype=jnp.bool_),
        hold_cook=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        throw_underhand=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
    )
    rel_u = hold_u_frag._replace(hold_cook=jnp.zeros((1, 4), dtype=jnp.bool_))
    ag, perc, w = agents0, state.perception, state.world
    for t in range(27):
        out = step_explosives(key, ag, perc, w, hold_u_frag if t == 0 else rel_u, tables, config)
        ag, perc, w = out.agents, out.perception, out.world
        assert not bool(w.ordnance_active[0, 0])
    out_28 = step_explosives(key, ag, perc, w, rel_u, tables, config)
    assert bool(out_28.world.ordnance_active[0, 0]) is True

    # 2. Underhand Molotov earliest release = 34 ticks (12 equip + 22), controlled by per-item flag.
    agents_mol = agents0._replace(
        incendiary_impact_detonate=agents0.incendiary_impact_detonate.at[0, 0].set(True),
    )
    hold_u_mol = hold_u_frag._replace(
        throw_kind=jnp.asarray([[ORD_INCENDIARY, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8)
    )
    ag_m, perc_m, w_m = agents_mol, state.perception, state.world
    for t in range(33):
        out = step_explosives(key, ag_m, perc_m, w_m, hold_u_mol if t == 0 else rel_u, tables, config)
        ag_m, perc_m, w_m = out.agents, out.perception, out.world
        assert not bool(w_m.ordnance_active[0, 0])
    out_34 = step_explosives(key, ag_m, perc_m, w_m, rel_u, tables, config)
    assert bool(out_34.world.ordnance_active[0, 0]) is True

    # 3. Shooting is blocked throughout all 12 equip ticks when agent starts equipping a grenade.
    sim_s, _ = sim_reset(key, tables, config, batch_size=1)
    sim_s = sim_s._replace(
        agents=sim_s.agents._replace(
            alive=jnp.ones((1, 4), dtype=jnp.bool_),
            active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
            frag_stock=jnp.full((1, 4), 2, dtype=jnp.int16),
            ordnance_stock=sim_s.agents.ordnance_stock.at[:, :, ORD_FRAG].set(2),
            weapon=sim_s.agents.weapon._replace(
                ammo_in_clip=jnp.full((1, 4), 30, dtype=jnp.int16),
                fire_cooldown=jnp.zeros((1, 4), dtype=jnp.float32),
            ),
        )
    )
    fire_while_equip = idle_sim_action(1, 4)
    fire_while_equip = fire_while_equip._replace(
        combat=fire_while_equip.combat._replace(fire=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_)),
        ordnance=hold_u_frag._replace(throw_underhand=jnp.zeros((1, 4), dtype=jnp.bool_)),
    )
    for t in range(12):
        sim_s, _ = sim_step(key, sim_s, fire_while_equip, tables, config)
        assert int(sim_s.agents.cooking_kind[0, 0]) == ORD_FRAG
        assert int(sim_s.agents.cooking_hold_ticks[0, 0]) == t + 1 - 12
        assert int(sim_s.agents.weapon.ammo_in_clip[0, 0]) == 30


def test_immediate_overhand_fuse_matches_earliest_release_while_underhand_and_molotov_keep_full() -> None:
    """Immediate overhand frag/smoke/flash/AN-M14 spawn with -4 ticks (36/31/14/14); underhand & Molotov stay full."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()._replace(incendiary_impact_detonate=False)
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(604)

    agents = state.agents._replace(
        alive=jnp.ones((1, 4), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
        team=jnp.full((1, 4), TEAM_SECURITY, dtype=jnp.int8),
        frag_stock=jnp.full((1, 4), 2, dtype=jnp.int16),
        ordnance_stock=jnp.full((1, 4, NUM_ORD_KINDS), 2, dtype=jnp.int16),
    )
    # 1. Immediate overhand Security throws: spawn fuse 36/31/14/14 -> after spawn tick decrement: 35/30/13/13.
    imm_over = idle_sim_action(1, 4).ordnance._replace(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_SMOKE, ORD_FLASH, ORD_INCENDIARY]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, :, 0].set(500.0),
    )
    out_over = step_explosives(key, agents, state.perception, state.world, imm_over, tables, config)
    active_o = np.asarray(out_over.world.ordnance_active[0])
    fuses_o = dict(
        zip(
            np.asarray(out_over.world.ordnance_kind[0])[active_o].tolist(),
            np.asarray(out_over.world.ordnance_fuse[0])[active_o].tolist(),
            strict=True,
        )
    )
    assert fuses_o == {ORD_FRAG: 35, ORD_SMOKE: 30, ORD_FLASH: 13, ORD_INCENDIARY: 13}

    # 2. Immediate underhand throws keep full fuse (40/35/18 -> 39/34/17 after spawn tick).
    imm_under = imm_over._replace(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_SMOKE, ORD_FLASH, ORD_NONE]], dtype=jnp.int8),
        throw_underhand=jnp.ones((1, 4), dtype=jnp.bool_),
    )
    out_under = step_explosives(key, agents, state.perception, state.world, imm_under, tables, config)
    active_u = np.asarray(out_under.world.ordnance_active[0])
    fuses_u = dict(
        zip(
            np.asarray(out_under.world.ordnance_kind[0])[active_u].tolist(),
            np.asarray(out_under.world.ordnance_fuse[0])[active_u].tolist(),
            strict=True,
        )
    )
    assert fuses_u == {ORD_FRAG: 39, ORD_SMOKE: 34, ORD_FLASH: 17}

    # 3. Immediate overhand Molotov keeps full fuse (18 -> 17 after spawn tick), controlled by per-item flag.
    agents_mol = agents._replace(incendiary_impact_detonate=jnp.ones((1, 4), dtype=jnp.bool_))
    imm_mol = imm_over._replace(
        throw_kind=jnp.asarray([[ORD_INCENDIARY, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8)
    )
    out_mol = step_explosives(key, agents_mol, state.perception, state.world, imm_mol, tables, config)
    assert int(out_mol.world.ordnance_fuse[0, 0]) == 17


def _quad_mesh(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(vertices[4, 3], faces[2, 3])`` for a flat quad split into two triangles."""
    verts = np.asarray([p0, p1, p2, p3], dtype=np.float64)
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return verts, faces


def test_bvh_raycast_first_hit_with_normal_pallas_fallback_and_inactive_slots() -> None:
    """Closest-hit BVH raycast returns nearest triangle distance/normal, skips inactive rays, and matches Pallas."""
    # Two parallel walls at x=100 and x=200, plus a horizontal floor at z=-60.
    v1, f1 = _quad_mesh((200.0, -200.0, -200.0), (200.0, 200.0, -200.0), (200.0, 200.0, 200.0), (200.0, -200.0, 200.0))
    v2, f2 = _quad_mesh((100.0, -200.0, -200.0), (100.0, 200.0, -200.0), (100.0, 200.0, 200.0), (100.0, -200.0, 200.0))
    v3, f3 = _quad_mesh((-200.0, -200.0, -60.0), (300.0, -200.0, -60.0), (300.0, 200.0, -60.0), (-200.0, 200.0, -60.0))
    verts = np.concatenate([v1, v2, v3], axis=0)
    faces = np.concatenate([f1, f2 + 4, f3 + 8], axis=0)
    bvh = build_sight_bvh(verts, faces)

    origins = jnp.asarray(
        [
            [0.0, 0.0, 0.0],  # 0: hits nearer wall at x=100 (not x=200)
            [0.0, 0.0, 0.0],  # 1: hits floor at z=-60 (dist=60)
            [0.0, 0.0, 0.0],  # 2: misses within max_dist=50
            [0.0, 0.0, 0.0],  # 3: inactive ray (must return False, no NaNs)
            [0.0, 0.0, 0.0],  # 4: zero max_dist
            [0.0, 0.0, 0.0],  # 5: zero direction vector
        ],
        dtype=jnp.float32,
    )
    dirs = jnp.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    max_dists = jnp.asarray([300.0, 100.0, 50.0, 300.0, 0.0, 100.0], dtype=jnp.float32)
    active = jnp.asarray([True, True, True, False, True, True], dtype=jnp.bool_)

    use_interpret = not pallas_triton_available()
    hit_fb, dist_fb, norm_fb = jax.jit(
        lambda o, d, m, a: bvh_raycast_first_hit_with_normal(bvh, o, d, m, active_mask=a, use_pallas=False)
    )(origins, dirs, max_dists, active)
    hit_pl, dist_pl, norm_pl = jax.jit(
        lambda o, d, m, a: bvh_raycast_first_hit_with_normal(
            bvh, o, d, m, active_mask=a, use_pallas=True, interpret=use_interpret
        )
    )(origins, dirs, max_dists, active)

    for leaf in (hit_fb, dist_fb, norm_fb, hit_pl, dist_pl, norm_pl):
        assert np.dtype(leaf.dtype) not in FORBIDDEN_64BIT_DTYPES
        assert bool(jnp.all(jnp.isfinite(leaf)))

    np.testing.assert_array_equal(np.asarray(hit_pl), np.asarray(hit_fb))
    np.testing.assert_allclose(np.asarray(dist_pl), np.asarray(dist_fb), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(norm_pl), np.asarray(norm_fb), rtol=1e-5, atol=1e-4)

    assert np.asarray(hit_fb).tolist() == [True, True, False, False, False, False]
    assert np.isclose(float(dist_fb[0]), 100.0, atol=1e-3)
    assert np.isclose(abs(float(norm_fb[0, 0])), 1.0, atol=1e-4)
    assert np.isclose(float(dist_fb[1]), 60.0, atol=1e-3)
    assert np.isclose(abs(float(norm_fb[1, 2])), 1.0, atol=1e-4)


def test_frag_grenade_bvh_floor_over_nan_hull_grid_settles_stably() -> None:
    """Frag thrown over a 3D BVH floor at z=-60 with all-NaN hull_grid and floor_z=-224 never clips through."""
    state, config = _setup_state(batch_size=1)
    v_floor, f_floor = _quad_mesh(
        (-500.0, -500.0, -60.0), (1500.0, -500.0, -60.0), (1500.0, 500.0, -60.0), (-500.0, 500.0, -60.0)
    )
    floor_bvh = build_sight_bvh(v_floor, f_floor)
    et = default_explosives_tables()._replace(
        floor_z=jnp.asarray(-224.0, dtype=jnp.float32),
        fuse_ticks=jnp.asarray([0, 60, 35, 18, 18, 0, 100, 100, 100], dtype=jnp.int16),
    )
    nan_hull = jnp.full((32, 32), jnp.nan, dtype=jnp.float32)
    tables = _make_tables(et, config.caps)._replace(hull_grid=nan_hull, sight_bvh=floor_bvh)

    agents = state.agents._replace(
        pos=state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, -50.0], dtype=jnp.float32)),
    )
    act = _zero_action(1)._replace(
        throw_kind=jnp.full((1, 4), ORD_NONE, dtype=jnp.int8).at[0, 0].set(ORD_FRAG),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([180.0, 0.0, -80.0])),
    )
    key = jax.random.PRNGKey(701)
    out = step_explosives(key, agents, state.perception, state.world, act, tables, config)
    ag, perc, w = out.agents, out.perception, out.world
    idle = _zero_action(1)

    z_history: list[float] = [float(w.ordnance_pos[0, 0, 2])]
    vz_history: list[float] = [float(w.ordnance_vel[0, 0, 2])]
    for _ in range(44):
        out = step_explosives(key, ag, perc, w, idle, tables, config)
        ag, perc, w = out.agents, out.perception, out.world
        assert bool(w.ordnance_active[0, 0]) is True
        z_val = float(w.ordnance_pos[0, 0, 2])
        assert z_val > -60.0, f"grenade clipped below BVH floor z=-60.0: z={z_val}"
        z_history.append(z_val)
        vz_history.append(float(w.ordnance_vel[0, 0, 2]))

    # Over the final 20 ticks the grenade must rest stably just above z=-60.0 with zero vertical vibration.
    tail_z = np.asarray(z_history[-20:], dtype=np.float32)
    tail_vz = np.asarray(vz_history[-20:], dtype=np.float32)
    assert np.all((tail_z > -60.0) & (tail_z < -59.0)), f"unexpected settled z range: {tail_z}"
    assert float(np.max(tail_z) - np.min(tail_z)) < 1e-3, f"grenade vibrated on BVH floor: {tail_z}"
    assert float(np.max(np.abs(tail_vz))) < 1e-3, f"non-zero vertical speed while resting: {tail_vz}"


def test_frag_grenade_bvh_wall_and_ceiling_reflection() -> None:
    """Frag reflects horizontally off a 3D BVH vertical wall and downward off a 3D BVH ceiling."""
    state, config = _setup_state(batch_size=1)
    # Vertical wall at x=120 and horizontal ceiling at z=100.
    vw, fw = _quad_mesh((120.0, -300.0, -200.0), (120.0, 300.0, -200.0), (120.0, 300.0, 300.0), (120.0, -300.0, 300.0))
    vc, fc = _quad_mesh((-300.0, -300.0, 100.0), (300.0, -300.0, 100.0), (300.0, 300.0, 100.0), (-300.0, 300.0, 100.0))
    bvh = build_sight_bvh(np.concatenate([vw, vc], axis=0), np.concatenate([fw, fc + 4], axis=0))
    et = default_explosives_tables()._replace(floor_z=jnp.asarray(-500.0, dtype=jnp.float32))
    tables = _make_tables(et, config.caps)._replace(sight_bvh=bvh)

    # Spawn two active frags: slot 0 heading +X into x=120 wall; slot 1 heading +Z into z=100 ceiling.
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, :2].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0]
        .set(jnp.asarray([100.0, 100.0, 20.0], dtype=jnp.float32))
        .at[0, 1]
        .set(jnp.asarray([0.0, 100.0, 80.0], dtype=jnp.float32)),
        ordnance_vel=state.world.ordnance_vel.at[0, 0]
        .set(jnp.asarray([500.0, 0.0, 0.0], dtype=jnp.float32))
        .at[0, 1]
        .set(jnp.asarray([0.0, 0.0, 500.0], dtype=jnp.float32)),
        ordnance_kind=state.world.ordnance_kind.at[0, :2].set(ORD_FRAG),
        ordnance_fuse=state.world.ordnance_fuse.at[0, :2].set(20),
        ordnance_owner=state.world.ordnance_owner.at[0, :2].set(0),
    )
    out = step_explosives(
        jax.random.PRNGKey(702), state.agents, state.perception, world, _zero_action(1), tables, config
    )
    # Slot 0 bounced off x=120 wall: x < 120 and vx < 0.
    assert float(out.world.ordnance_pos[0, 0, 0]) < 120.0
    assert float(out.world.ordnance_vel[0, 0, 0]) < 0.0
    # Slot 1 bounced off z=100 ceiling: z < 100 and vz < 0.
    assert float(out.world.ordnance_pos[0, 1, 2]) < 100.0
    assert float(out.world.ordnance_vel[0, 1, 2]) < 0.0


def test_rocket_gl_and_c4_stop_or_detonate_at_bvh_triangle() -> None:
    """Rocket, armed 40mm HE, and C4 stop/detonate cleanly at 3D BVH triangles."""
    state, config = _setup_state(batch_size=1)
    # Vertical wall at x=200 and floor at z=-60.
    vw, fw = _quad_mesh((200.0, -300.0, -100.0), (200.0, 300.0, -100.0), (200.0, 300.0, 300.0), (200.0, -300.0, 300.0))
    vf, ff = _quad_mesh((-300.0, -300.0, -60.0), (300.0, -300.0, -60.0), (300.0, 300.0, -60.0), (-300.0, 300.0, -60.0))
    bvh = build_sight_bvh(np.concatenate([vw, vf], axis=0), np.concatenate([fw, ff + 4], axis=0))
    et = default_explosives_tables()._replace(
        floor_z=jnp.asarray(-224.0, dtype=jnp.float32),
        gl_arming_ticks=jnp.asarray(0, dtype=jnp.int16),
    )
    nan_hull = jnp.full((32, 32), jnp.nan, dtype=jnp.float32)
    tables = _make_tables(et, config.caps)._replace(hull_grid=nan_hull, sight_bvh=bvh)

    # Enemy agent 1 standing at (160, 0, -60) in front of the x=200 wall.
    agents = state.agents._replace(
        pos=state.agents.pos.at[0, 1].set(jnp.asarray([160.0, 0.0, -60.0], dtype=jnp.float32)),
    )
    key = jax.random.PRNGKey(703)

    # 1. Rocket flying +X into x=200 wall detonates at the wall and kills agent 1.
    w_rocket = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([150.0, 0.0, 40.0], dtype=jnp.float32)),
        ordnance_vel=state.world.ordnance_vel.at[0, 0].set(jnp.asarray([1500.0, 0.0, 0.0], dtype=jnp.float32)),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_ROCKET),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(50),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(0),
    )
    out_r = step_explosives(key, agents, state.perception, w_rocket, _zero_action(1), tables, config)
    assert bool(out_r.world.ordnance_active[0, 0]) is False
    assert float(out_r.world.ordnance_pos[0, 0, 0]) < 200.0
    assert float(out_r.world.ordnance_pos[0, 0, 0]) > 195.0
    assert bool(out_r.agents.alive[0, 1]) is False

    # 2. Armed 40mm HE flying +X into x=200 wall detonates at the wall and kills agent 1.
    w_gl = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([150.0, 0.0, 40.0], dtype=jnp.float32)),
        ordnance_vel=state.world.ordnance_vel.at[0, 0].set(jnp.asarray([2000.0, 0.0, 0.0], dtype=jnp.float32)),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_GL_40MM),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(50),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(0),
    )
    out_gl = step_explosives(key, agents, state.perception, w_gl, _zero_action(1), tables, config)
    assert bool(out_gl.world.ordnance_active[0, 0]) is False
    assert float(out_gl.world.ordnance_pos[0, 0, 0]) < 200.0
    assert float(out_gl.world.ordnance_pos[0, 0, 0]) > 195.0
    assert bool(out_gl.agents.alive[0, 1]) is False

    # 3. C4 dropped onto the z=-60 BVH floor stops cleanly at z > -60 with zero velocity across 10 ticks.
    w_c4 = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([0.0, 0.0, -40.0], dtype=jnp.float32)),
        ordnance_vel=state.world.ordnance_vel.at[0, 0].set(jnp.asarray([50.0, 0.0, -300.0], dtype=jnp.float32)),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_C4),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(0),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(0),
    )
    ag, perc, w = agents, state.perception, w_c4
    for _ in range(10):
        out_c4 = step_explosives(key, ag, perc, w, _zero_action(1), tables, config)
        ag, perc, w = out_c4.agents, out_c4.perception, out_c4.world
        assert bool(w.ordnance_active[0, 0]) is True
        assert float(w.ordnance_pos[0, 0, 2]) > -60.0
    assert float(w.ordnance_pos[0, 0, 2]) < -59.0
    assert float(jnp.linalg.norm(w.ordnance_vel[0, 0])) < 1e-3


def test_zero_active_projectiles_short_circuit_parity_jit_and_vmap() -> None:
    """Zero-active-projectiles lax.cond short-circuit matches full ballistics bit-for-bit under jit and vmap."""
    state, config = _setup_state(batch_size=2)
    vw, fw = _quad_mesh((200.0, -300.0, -100.0), (200.0, 300.0, -100.0), (200.0, 300.0, 300.0), (200.0, -300.0, 300.0))
    vf, ff = _quad_mesh((-300.0, -300.0, -60.0), (300.0, -300.0, -60.0), (300.0, 300.0, -60.0), (-300.0, 300.0, -60.0))
    bvh = build_sight_bvh(np.concatenate([vw, vf], axis=0), np.concatenate([fw, ff + 4], axis=0))
    et = default_explosives_tables()._replace(floor_z=jnp.asarray(-224.0, dtype=jnp.float32))
    tables = _make_tables(et, config.caps)._replace(sight_bvh=bvh)
    idle = _zero_action(2)
    key = jax.random.PRNGKey(709)

    # 1. Empty ordnance pool: step_explosives matches direct _advance_ballistics bit-for-bit.
    jitted_step = jax.jit(lambda k, a, p, w, act: step_explosives(k, a, p, w, act, tables, config))
    out_empty = jitted_step(key, state.agents, state.perception, state.world, idle)
    _, prior_ticks, stick_on_impact = explosives_mod._compute_fuse_and_arming(state.world, et)
    w_direct, _, _, _, _, _, _, _ = explosives_mod._advance_ballistics(
        state.world,
        et,
        config.dt,
        config.max_bounce_substeps,
        agents=state.agents,
        just_spawned=jnp.zeros_like(state.world.ordnance_active),
        prior_ticks=prior_ticks,
        stick_on_impact=stick_on_impact,
        hull_grid=tables.hull_grid,
        hull_sdf_stand=tables.hull_sdf_stand,
        sight_bvh=tables.sight_bvh,
        attacking_team=et.attacking_team,
    )
    np.testing.assert_array_equal(np.asarray(out_empty.world.ordnance_pos), np.asarray(w_direct.ordnance_pos))
    np.testing.assert_array_equal(np.asarray(out_empty.world.ordnance_vel), np.asarray(w_direct.ordnance_vel))
    np.testing.assert_array_equal(np.asarray(out_empty.world.ordnance_active), np.asarray(w_direct.ordnance_active))
    np.testing.assert_array_equal(np.asarray(out_empty.blast_damage), 0.0)

    # 2. Active ordnance pool: projectile advances and bounces off BVH wall identically under jit.
    w_active = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([180.0, 0.0, 20.0], dtype=jnp.float32)),
        ordnance_vel=state.world.ordnance_vel.at[0, 0].set(jnp.asarray([500.0, 0.0, 0.0], dtype=jnp.float32)),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_FRAG),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(20),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(0),
    )
    out_active = jitted_step(key, state.agents, state.perception, w_active, idle)
    assert bool(out_active.world.ordnance_active[0, 0]) is True
    assert float(out_active.world.ordnance_pos[0, 0, 0]) < 200.0
    assert float(out_active.world.ordnance_vel[0, 0, 0]) < 0.0

    # 3. Verify jax.vmap compatibility across a mixed pair (one empty world, one active world).
    keys_v = jnp.stack([key, key], axis=0)
    agents_v = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), state.agents)
    perc_v = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), state.perception)
    worlds_v = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), state.world, w_active)
    idle_v = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), idle)

    vmapped_step = jax.jit(jax.vmap(lambda k, a, p, w, act: step_explosives(k, a, p, w, act, tables, config)))
    out_v = vmapped_step(keys_v, agents_v, perc_v, worlds_v, idle_v)
    np.testing.assert_array_equal(np.asarray(out_v.world.ordnance_pos[0]), np.asarray(out_empty.world.ordnance_pos))
    np.testing.assert_array_equal(np.asarray(out_v.world.ordnance_pos[1]), np.asarray(out_active.world.ordnance_pos))
    np.testing.assert_array_equal(np.asarray(out_v.world.ordnance_vel[1]), np.asarray(out_active.world.ordnance_vel))


def test_impact_frag_detonates_on_enemy_and_teammate_body_hits() -> None:
    """Impact-detonating frag explodes immediately on hitting either an enemy or a teammate body."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()._replace(frag_impact_detonate=True)
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(801)

    pos = state.agents.pos.at[0, 1].set(jnp.asarray([60.0, 0.0, 0.0])).at[0, 2].set(jnp.asarray([2500.0, 0.0, 0.0]))
    agents_en = state.agents._replace(pos=pos, yaw=jnp.zeros((1, 4), dtype=jnp.float32))
    act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([1000.0, 0.0, 0.0])),
    )
    out_en = step_explosives(key, agents_en, state.perception, state.world, act, tables, config)
    assert bool(out_en.world.ordnance_active[0, 0]) is False
    assert bool(out_en.agents.alive[0, 1]) is False
    # Direct-hit (~20) + blast (~150+) on enemy body impact.
    assert float(out_en.blast_damage[0, 1]) > 150.0
    assert int(out_en.kills[0, 0]) == 1

    # Teammate body hit also triggers impact detonation (with friendly-fire blast scaling, zero direct-hit dmg).
    agents_tm = agents_en._replace(team=agents_en.team.at[0, 1].set(TEAM_SECURITY))
    out_tm = step_explosives(key, agents_tm, state.perception, state.world, act, tables, config)
    assert bool(out_tm.world.ordnance_active[0, 0]) is False
    assert float(out_tm.blast_damage[0, 1]) > 30.0
    assert float(out_tm.team_damage[0, 0]) > 30.0


def test_timed_hand_grenade_rebounds_off_teammate_and_enemy_bodies() -> None:
    """Timed grenades rebound off teammates at 0.4x speed and off enemies at 0.06x speed with direct-hit damage."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()._replace(gravity=jnp.asarray(0.0, dtype=jnp.float32))
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(802)

    pos = state.agents.pos.at[0, 1].set(jnp.asarray([60.0, 0.0, 0.0])).at[0, 2].set(jnp.asarray([2500.0, 0.0, 0.0]))
    agents_en = state.agents._replace(pos=pos, yaw=jnp.zeros((1, 4), dtype=jnp.float32))
    act_1200 = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([1200.0, 0.0, 0.0])),
    )
    out_en = step_explosives(key, agents_en, state.perception, state.world, act_1200, tables, config)
    assert bool(out_en.world.ordnance_active[0, 0]) is True
    np.testing.assert_allclose(
        float(out_en.world.ordnance_vel[0, 0, 0]),
        -1200.0 * GRENADE_ENEMY_REBOUND_SPEED_SCALE,
        atol=1e-2,
    )
    # Direct hit at 1200 u/s deals 32 damage to an enemy (0.02 up to 1000 -> 20, then 0.06 above -> +12).
    np.testing.assert_allclose(float(out_en.blast_damage[0, 1]), 32.0, atol=0.5)

    # Off a teammate, smoke/frag keeps 0.4x reflected speed and deals 0 direct-hit damage.
    agents_tm = agents_en._replace(team=agents_en.team.at[0, 1].set(TEAM_SECURITY))
    act_smoke = act_1200._replace(
        throw_kind=jnp.asarray([[ORD_SMOKE, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
    )
    out_tm = step_explosives(key, agents_tm, state.perception, state.world, act_smoke, tables, config)
    assert bool(out_tm.world.ordnance_active[0, 0]) is True
    np.testing.assert_allclose(
        float(out_tm.world.ordnance_vel[0, 0, 0]),
        -1200.0 * GRENADE_TEAMMATE_REBOUND_SPEED_SCALE,
        atol=1e-2,
    )
    assert float(out_tm.blast_damage[0, 1]) == 0.0


def test_glass_penetration_for_grenades_impact_rounds_and_rockets() -> None:
    """Rockets pass glass at full speed; grenades/impact rounds keep 0.5x without detonating; Molotovs detonate."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()._replace(
        gravity=jnp.asarray(0.0, dtype=jnp.float32),
        rocket_dispersion_deg=jnp.asarray(0.0, dtype=jnp.float32),
    )
    # Thin breakable glass pane at x in [50, 54], y in [-100, 100], z in [0, 128].
    win_bounds = (
        jnp.zeros((config.caps.breakables, 6), dtype=jnp.float32)
        .at[0]
        .set(jnp.asarray([50.0, -100.0, 0.0, 54.0, 100.0, 128.0], dtype=jnp.float32))
    )
    win_kind = jnp.zeros((config.caps.breakables,), dtype=jnp.int8).at[0].set(BREAKABLE_WINDOW)
    win_valid = jnp.zeros((config.caps.breakables,), dtype=jnp.bool_).at[0].set(True)
    tables = _make_tables(et, config.caps)._replace(
        num_breakables=jnp.asarray(1, dtype=jnp.int32),
        breakable_bounds=win_bounds,
        breakable_kind=win_kind,
        breakable_valid=win_valid,
    )
    world = state.world._replace(
        breakable_hp=state.world.breakable_hp.at[0, 0].set(jnp.float32(DEFAULT_BREAKABLE_WINDOW_HP)),
    )
    pos = state.agents.pos.at[0, 1].set(jnp.asarray([2500.0, 0.0, 0.0])).at[0, 2].set(jnp.asarray([2600.0, 0.0, 0.0]))
    agents = state.agents._replace(pos=pos, yaw=jnp.zeros((1, 4), dtype=jnp.float32))
    key = jax.random.PRNGKey(803)

    # 1. Rocket breaks glass, stays active/live, and keeps full speed (accelerates without slowing).
    act_rkt = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_ROCKET, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([1000.0, 0.0, 0.0])),
    )
    out_rkt = step_explosives(key, agents, state.perception, world, act_rkt, tables, config)
    assert bool(out_rkt.world.ordnance_active[0, 0]) is True
    assert float(out_rkt.world.ordnance_pos[0, 0, 0]) > 54.0
    assert float(out_rkt.world.ordnance_vel[0, 0, 0]) > 1000.0
    assert out_rkt.breakable_damage is not None
    assert float(out_rkt.breakable_damage[0, 0]) >= DEFAULT_BREAKABLE_WINDOW_HP

    # 2. Timed frag breaks glass, stays active, and retains 0.5x speed.
    act_frag = act_rkt._replace(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
    )
    out_frag = step_explosives(key, agents, state.perception, world, act_frag, tables, config)
    assert bool(out_frag.world.ordnance_active[0, 0]) is True
    assert float(out_frag.world.ordnance_pos[0, 0, 0]) > 54.0
    np.testing.assert_allclose(
        float(out_frag.world.ordnance_vel[0, 0, 0]), 1000.0 * GRENADE_GLASS_SPEED_SCALE, atol=1e-2
    )
    assert out_frag.breakable_damage is not None
    assert float(out_frag.breakable_damage[0, 0]) >= DEFAULT_BREAKABLE_WINDOW_HP

    # 3. Impact frag (M26A2) and armed 40mm GL break glass without detonating and retain 0.5x speed.
    tables_imp_frag = tables._replace(explosive_tables=et._replace(frag_impact_detonate=True))
    out_imp_frag = step_explosives(key, agents, state.perception, world, act_frag, tables_imp_frag, config)
    assert bool(out_imp_frag.world.ordnance_active[0, 0]) is True
    np.testing.assert_allclose(
        float(out_imp_frag.world.ordnance_vel[0, 0, 0]), 1000.0 * GRENADE_GLASS_SPEED_SCALE, atol=1e-2
    )

    tables_gl_armed = tables._replace(explosive_tables=et._replace(gl_arming_ticks=jnp.asarray(0, dtype=jnp.int16)))
    act_gl = act_rkt._replace(
        throw_kind=jnp.asarray([[ORD_GL_40MM, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
    )
    out_gl = step_explosives(key, agents, state.perception, world, act_gl, tables_gl_armed, config)
    assert bool(out_gl.world.ordnance_active[0, 0]) is True
    assert float(out_gl.world.ordnance_vel[0, 0, 0]) < 550.0
    assert out_gl.breakable_damage is not None
    assert float(out_gl.breakable_damage[0, 0]) >= DEFAULT_BREAKABLE_WINDOW_HP

    # 4. Molotov breaks AND detonates at the intact glass pane.
    agents_mol = agents._replace(incendiary_impact_detonate=agents.incendiary_impact_detonate.at[0, 0].set(True))
    act_mol = act_rkt._replace(
        throw_kind=jnp.asarray([[ORD_INCENDIARY, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
    )
    out_mol = step_explosives(key, agents_mol, state.perception, world, act_mol, tables, config)
    assert bool(out_mol.world.ordnance_active[0, 0]) is False
    assert bool(out_mol.world.fire_active[0, 0]) is True
    np.testing.assert_allclose(float(out_mol.world.fire_pos[0, 0, 0]), 50.0, atol=1.0)


def test_blast_and_flash_suppression_resistance_and_hold_timers() -> None:
    """Blasts apply 0.15 resistance (85 rise) + 1.1s hold; direct flashes hold for full flash duration up to 12s."""
    state, config = _setup_state(batch_size=1)
    tables = _make_tables(default_explosives_tables(), config.caps)
    key = jax.random.PRNGKey(804)

    # 1. Frag blast at origin reaches agent 1 at 500u: 85 suppression and HOLD_SECONDS hold timer.
    pos_b = state.agents.pos.at[0, 1].set(jnp.asarray([500.0, 0.0, 0.0])).at[0, 2].set(jnp.asarray([2500.0, 0.0, 0.0]))
    agents_b = state.agents._replace(pos=pos_b)
    w_frag = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(ORD_FRAG),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(1),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(0),
    )
    out_b = step_explosives(key, agents_b, state.perception, w_frag, _zero_action(1), tables, config)
    np.testing.assert_allclose(float(out_b.perception.suppression[0, 1]), 85.0, atol=1e-4)
    np.testing.assert_allclose(float(out_b.perception.suppression_hold_timer[0, 1]), HOLD_SECONDS, atol=1e-4)

    # 2. Direct close-range flashbang (0 deg, ~0u) holds suppression for full flash duration (> 6s, capped at 12s).
    pos_f = state.agents.pos.at[0, 1].set(jnp.asarray([10.0, 0.0, 0.0])).at[0, 2].set(jnp.asarray([2500.0, 0.0, 0.0]))
    agents_f = state.agents._replace(pos=pos_f, yaw=jnp.full((1, 4), 180.0, dtype=jnp.float32))
    w_flash = w_frag._replace(ordnance_kind=w_frag.ordnance_kind.at[0, 0].set(ORD_FLASH))
    out_f = step_explosives(key, agents_f, state.perception, w_flash, _zero_action(1), tables, config)
    blind_sec = float(out_f.perception.blind_ticks[0, 1]) * config.dt
    hold_sec = float(out_f.perception.suppression_hold_timer[0, 1])
    assert blind_sec > FLASH_HOLD
    np.testing.assert_allclose(hold_sec, blind_sec, atol=1e-4)

    # Two simultaneous direct flashes cap suppression hold at FLASH_MAX_SUPPRESSION_HOLD_SECONDS (12s).
    w_two_flash = w_flash._replace(
        ordnance_active=w_flash.ordnance_active.at[0, 1].set(True),
        ordnance_pos=w_flash.ordnance_pos.at[0, 1].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
        ordnance_kind=w_flash.ordnance_kind.at[0, 1].set(ORD_FLASH),
        ordnance_fuse=w_flash.ordnance_fuse.at[0, 1].set(1),
        ordnance_owner=w_flash.ordnance_owner.at[0, 1].set(0),
    )
    out_2f = step_explosives(key, agents_f, state.perception, w_two_flash, _zero_action(1), tables, config)
    np.testing.assert_allclose(
        float(out_2f.perception.suppression_hold_timer[0, 1]),
        FLASH_MAX_SUPPRESSION_HOLD_SECONDS,
        atol=1e-4,
    )


def test_lean_throw_origin_offset_shifts_spawn_laterally_and_vertically() -> None:
    """Leaning shifts grenade throw origin up to 27u right or 14u left (and down) matching GetGrenadeOrigin."""
    state, config = _setup_state(batch_size=1)
    et = default_explosives_tables()._replace(gravity=jnp.asarray(0.0, dtype=jnp.float32))
    tables = _make_tables(et, config.caps)
    key = jax.random.PRNGKey(805)

    # Keep enemy far away; throw along +X at 100 u/s (10u travel in 0.1s) from yaw=0.
    pos = state.agents.pos.at[0, 1].set(jnp.asarray([2500.0, 0.0, 0.0])).at[0, 2].set(jnp.asarray([2600.0, 0.0, 0.0]))
    base_agents = state.agents._replace(pos=pos, yaw=jnp.zeros((1, 4), dtype=jnp.float32))
    act = _zero_action(1)._replace(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE, ORD_NONE, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 4, 3), dtype=jnp.float32).at[0, 0].set(jnp.asarray([100.0, 0.0, 0.0])),
    )
    out_center = step_explosives(key, base_agents, state.perception, state.world, act, tables, config)

    # Full right lean (standing): shot_y = -27.0 (27u right = -Y at yaw=0), shot_z = -11.0.
    right_offsets = base_agents.motor.lean_offsets.at[0, 0].set(jnp.asarray([-27.0, -11.0, -29.66], dtype=jnp.float32))
    agents_right = base_agents._replace(
        motor=base_agents.motor._replace(lean=base_agents.motor.lean.at[0, 0].set(1.0), lean_offsets=right_offsets)
    )
    out_right = step_explosives(key, agents_right, state.perception, state.world, act, tables, config)
    delta_right = np.asarray(out_right.world.ordnance_pos[0, 0] - out_center.world.ordnance_pos[0, 0], dtype=np.float32)
    np.testing.assert_allclose(delta_right, [0.0, -27.0, -11.0], atol=1e-4)

    # Full left lean (standing): shot_y = +14.0 (14u left = +Y at yaw=0), shot_z = -11.0.
    left_offsets = base_agents.motor.lean_offsets.at[0, 0].set(jnp.asarray([14.0, -11.0, 16.73], dtype=jnp.float32))
    agents_left = base_agents._replace(
        motor=base_agents.motor._replace(lean=base_agents.motor.lean.at[0, 0].set(-1.0), lean_offsets=left_offsets)
    )
    out_left = step_explosives(key, agents_left, state.perception, state.world, act, tables, config)
    delta_left = np.asarray(out_left.world.ordnance_pos[0, 0] - out_center.world.ordnance_pos[0, 0], dtype=np.float32)
    np.testing.assert_allclose(delta_left, [0.0, 14.0, -11.0], atol=1e-4)
