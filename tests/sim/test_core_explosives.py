"""Unit tests for pure-JAX fixed-capacity explosives, smoke, fire, and flash updates."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import mapgen.sim.core.explosives as explosives_mod
from mapgen.sim.core.explosives import (
    ORD_C4,
    ORD_FLASH,
    ORD_FRAG,
    ORD_INCENDIARY,
    ORD_NONE,
    ORD_ROCKET,
    ORD_SMOKE,
    ExplosivesTables,
    OrdnanceAction,
    default_explosives_tables,
    step_explosives,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step import idle_sim_action, sim_reset, sim_step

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

    # Detonate one smoke at [500, 0, 0] and one incendiary at [100, 0, 0] (on agent 1).
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, :2].set(True),
        ordnance_pos=state.world.ordnance_pos.at[:, 0]
        .set(jnp.asarray([500.0, 0.0, 0.0]))
        .at[:, 1]
        .set(jnp.asarray([100.0, 0.0, 0.0])),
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
            [500.0, 0.0, 0.0, 160.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(default_explosives_tables(), config.caps)._replace(objective_zones=obj_zones)
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[:, 0].set(jnp.asarray([500.0, 0.0, 0.0])),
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
    assert np.isclose(float(out.cache_damage[1]), 180.0, atol=1.0)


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
