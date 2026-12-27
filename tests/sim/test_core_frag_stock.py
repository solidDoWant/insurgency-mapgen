"""Focused unit tests for finite frag stock, throw hand-busy timer, view-aligned throws, and frag obs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.adapters import FLAT_ACTION_DIM, decode_flat_action
from mapgen.sim.core.explosives import (
    DEFAULT_THROW_BUSY_SECONDS,
    DEFAULT_THROW_SPEED,
    NUM_ORD_KINDS,
    ORD_FRAG,
    ORD_NONE,
    OrdnanceAction,
    default_explosives_tables,
    step_explosives,
    view_throw_velocity,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    DEFAULT_FRAG_STOCK,
    PICKUP_GRENADE,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_pickup_state,
)
from mapgen.sim.core.step import (
    DEFAULT_GRENADE_CARRY_LIMITS,
    OBS_FRAG_STOCK_IDX,
    OBS_LAYOUT_VERSION,
    OBS_THROW_BUSY_IDX,
    idle_sim_action,
    sim_reset,
    sim_step,
)


def _make_tables(
    caps: BucketCaps,
    *,
    resupply_zones: jax.Array | None = None,
) -> SimStaticTables:
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([400.0, 0.0, 0.0], dtype=jnp.float32))
    return SimStaticTables(
        area_centers=centers,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        explosive_tables=default_explosives_tables(),
        resupply_zones=resupply_zones,
    )


def test_frag_stock_depletes_blocks_empty_throws_and_restores_on_resupply_and_pickup() -> None:
    caps = BucketCaps(agents=2, ordnance=8, smoke=4, fire=4, rays=0, pickups=4)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    resupply = jnp.asarray(
        [
            [500.0, 0.0, 0.0, 80.0],
            [-500.0, 0.0, 0.0, 80.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(caps, resupply_zones=resupply)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=200, resupply_frag_stock=DEFAULT_FRAG_STOCK)
    state, obs0 = sim_reset(jax.random.PRNGKey(0), tables, config, batch_size=1, rules=rules)

    assert DEFAULT_FRAG_STOCK > 0
    assert int(state.agents.frag_stock[0, 0]) == DEFAULT_FRAG_STOCK
    assert float(state.agents.throw_busy_timer[0, 0]) == 0.0
    max_frag = float(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG])
    np.testing.assert_allclose(float(obs0[0, 0, OBS_FRAG_STOCK_IDX]), DEFAULT_FRAG_STOCK / max_frag, atol=1e-6)
    assert float(obs0[0, 0, OBS_THROW_BUSY_IDX]) == 0.0

    # Throw the starting frag; stock drops to 0 and throw_busy_timer starts.
    throw_act = idle_sim_action(1, 2)
    throw_act = throw_act._replace(
        ordnance=throw_act.ordnance._replace(
            throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8),
        )
    )
    s1, out1 = sim_step(jax.random.PRNGKey(1), state, throw_act, tables, config, rules=rules)
    assert int(jnp.sum(s1.world.ordnance_active[0])) == 1
    assert int(s1.agents.frag_stock[0, 0]) == DEFAULT_FRAG_STOCK - 1
    assert float(s1.agents.throw_busy_timer[0, 0]) > 0.0
    np.testing.assert_allclose(float(out1.obs[0, 0, OBS_FRAG_STOCK_IDX]), 0.0, atol=1e-6)
    assert float(out1.obs[0, 0, OBS_THROW_BUSY_IDX]) > 0.5

    # Clear busy timer and attempt another throw with 0 stock: no grenade spawned, no busy timer started.
    s_ready = s1._replace(
        agents=s1.agents._replace(throw_busy_timer=jnp.zeros_like(s1.agents.throw_busy_timer)),
        world=s1.world._replace(ordnance_active=jnp.zeros_like(s1.world.ordnance_active)),
    )
    s_empty, _ = sim_step(jax.random.PRNGKey(2), s_ready, throw_act, tables, config, rules=rules)
    assert int(jnp.sum(s_empty.world.ordnance_active[0])) == 0
    assert int(s_empty.agents.frag_stock[0, 0]) == 0
    assert float(s_empty.agents.throw_busy_timer[0, 0]) == 0.0

    # Move agent 0 into its resupply zone: frag stock is restored.
    s_at_resupply = s_empty._replace(
        agents=s_empty.agents._replace(
            pos=s_empty.agents.pos.at[0, 0].set(jnp.asarray([500.0, 0.0, 0.0], dtype=jnp.float32)),
        )
    )
    s_resupplied, out_res = sim_step(
        jax.random.PRNGKey(3), s_at_resupply, idle_sim_action(1, 2), tables, config, rules=rules
    )
    assert int(s_resupplied.agents.frag_stock[0, 0]) == DEFAULT_FRAG_STOCK
    np.testing.assert_allclose(float(out_res.obs[0, 0, OBS_FRAG_STOCK_IDX]), DEFAULT_FRAG_STOCK / max_frag, atol=1e-6)

    # Picking up a ground frag grenade increments frag stock up to the carry limit.
    pickups = init_pickup_state(1, caps, num_ord_kinds=NUM_ORD_KINDS)
    pickups = pickups._replace(
        item_pos=pickups.item_pos.at[0, 0].set(s_resupplied.agents.pos[0, 0]),
        item_kind=pickups.item_kind.at[0, 0].set(jnp.int8(PICKUP_GRENADE)),
        item_ordnance_kind=pickups.item_ordnance_kind.at[0, 0].set(jnp.int8(ORD_FRAG)),
        item_active=pickups.item_active.at[0, 0].set(True),
    )
    s_with_pick = s_resupplied._replace(pickups=pickups)
    pickup_act = idle_sim_action(1, 2)._replace(pickup=jnp.asarray([[True, False]], dtype=jnp.bool_))
    s_picked, out_picked = sim_step(jax.random.PRNGKey(4), s_with_pick, pickup_act, tables, config, rules=rules)
    assert int(s_picked.agents.frag_stock[0, 0]) == DEFAULT_FRAG_STOCK + 1
    np.testing.assert_allclose(
        float(out_picked.obs[0, 0, OBS_FRAG_STOCK_IDX]),
        (DEFAULT_FRAG_STOCK + 1) / max_frag,
        atol=1e-6,
    )


def test_throw_busy_timer_blocks_firing_and_second_throw_until_expiry() -> None:
    caps = BucketCaps(agents=2, ordnance=8, smoke=4, fire=4, rays=0, pickups=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=200)
    state, _ = sim_reset(jax.random.PRNGKey(10), tables, config, batch_size=1, rules=rules)

    # Give agent 0 two frags so stock alone would allow a second throw.
    state = state._replace(
        agents=state.agents._replace(
            frag_stock=jnp.full((1, 2), 2, dtype=jnp.int16),
            team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        )
    )
    clip_before = int(state.agents.weapon.ammo_in_clip[0, 0])

    # Request both fire and throw on tick 0: throw succeeds, fire is blocked.
    both_act = idle_sim_action(1, 2)
    both_act = both_act._replace(
        combat=both_act.combat._replace(fire=jnp.asarray([[True, False]], dtype=jnp.bool_)),
        ordnance=both_act.ordnance._replace(throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8)),
    )
    s, _ = sim_step(jax.random.PRNGKey(11), state, both_act, tables, config, rules=rules)
    assert int(jnp.sum(s.world.ordnance_active[0])) == 1
    assert int(s.agents.frag_stock[0, 0]) == 1
    assert int(s.agents.weapon.ammo_in_clip[0, 0]) == clip_before
    np.testing.assert_allclose(float(s.agents.throw_busy_timer[0, 0]), DEFAULT_THROW_BUSY_SECONDS, atol=1e-5)

    # While throw_busy_timer > 0, neither firing nor a second throw can occur.
    busy_ticks = round(DEFAULT_THROW_BUSY_SECONDS / config.dt)
    for i in range(busy_ticks):
        s, _ = sim_step(jax.random.PRNGKey(20 + i), s, both_act, tables, config, rules=rules)
        assert int(s.agents.frag_stock[0, 0]) == 1, f"second throw leaked at busy tick {i}"
        assert int(s.agents.weapon.ammo_in_clip[0, 0]) == clip_before, f"fire leaked at busy tick {i}"
    assert float(s.agents.throw_busy_timer[0, 0]) == 0.0

    # Once timer reaches 0, firing works again when not throwing.
    fire_only = idle_sim_action(1, 2)
    fire_only = fire_only._replace(combat=fire_only.combat._replace(fire=jnp.asarray([[True, False]], dtype=jnp.bool_)))
    s_fire, _ = sim_step(jax.random.PRNGKey(99), s, fire_only, tables, config, rules=rules)
    assert int(s_fire.agents.weapon.ammo_in_clip[0, 0]) == clip_before - 1

    # And throwing works again with the remaining frag.
    throw_only = idle_sim_action(1, 2)
    throw_only = throw_only._replace(
        ordnance=throw_only.ordnance._replace(throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8))
    )
    s_second, _ = sim_step(jax.random.PRNGKey(100), s_fire, throw_only, tables, config, rules=rules)
    assert int(s_second.agents.frag_stock[0, 0]) == 0
    assert float(s_second.agents.throw_busy_timer[0, 0]) > 0.0


def test_throw_follows_view_yaw_and_pitch_regardless_of_walk_input() -> None:
    caps = BucketCaps(agents=2, ordnance=8, smoke=4, fire=4, rays=0, pickups=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=200)
    base_state, _ = sim_reset(jax.random.PRNGKey(30), tables, config, batch_size=1, rules=rules)

    # Agent faces +Y (yaw=90 deg) and looks up 30 deg while walking backward (-Y) and sideways (-X).
    yaw_deg = 90.0
    pitch_up_deg = 30.0
    pitch_down_deg = -30.0
    state_up = base_state._replace(
        agents=base_state.agents._replace(
            yaw=jnp.full((1, 2), yaw_deg, dtype=jnp.float32),
            pitch=jnp.full((1, 2), pitch_up_deg, dtype=jnp.float32),
        )
    )
    # Flat action: walk sideways/backward (-1, -1) and throw_frag=1.0, zero yaw/pitch deltas.
    flat_walk_back = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32)
    flat_walk_back = flat_walk_back.at[0, 0].set(-1.0)
    flat_walk_back = flat_walk_back.at[0, 1].set(-1.0)
    flat_walk_back = flat_walk_back.at[0, 12].set(1.0)
    act_walk = decode_flat_action(flat_walk_back, 1, 2, controlled_agent=0)

    # Also test standing still (move_xy = 0, 0) with the same view.
    flat_still = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, 12].set(1.0)
    act_still = decode_flat_action(flat_still, 1, 2, controlled_agent=0)

    s_walk, _ = sim_step(jax.random.PRNGKey(31), state_up, act_walk, tables, config, rules=rules)
    s_still, _ = sim_step(jax.random.PRNGKey(31), state_up, act_still, tables, config, rules=rules)

    # Both throws go along +Y (view yaw=90 deg) with positive upward velocity, not along move_xy=(-1, -1).
    for s_res in (s_walk, s_still):
        vel = np.asarray(s_res.world.ordnance_vel[0, 0], dtype=np.float32)
        assert abs(vel[0]) < 1e-2, f"expected ~0 vx when facing +Y, got {vel}"
        assert vel[1] > 700.0, f"expected strong +vy along view yaw=90, got {vel}"
        # After 1 tick of gravity (800 * 0.1 = 80), vz = 1000*sin(30) - 80 = 420 > 0.
        assert vel[2] > 350.0, f"expected positive vz when looking up 30 deg, got {vel}"

    # Looking down throws shorter/lower than looking up.
    state_down = base_state._replace(
        agents=base_state.agents._replace(
            yaw=jnp.full((1, 2), yaw_deg, dtype=jnp.float32),
            pitch=jnp.full((1, 2), pitch_down_deg, dtype=jnp.float32),
        )
    )
    out_up = step_explosives(
        jax.random.PRNGKey(32),
        state_up.agents,
        state_up.perception,
        state_up.world,
        OrdnanceAction(
            throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8),
            throw_vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((1, 2), dtype=jnp.bool_),
        ),
        tables,
        config,
    )
    out_down = step_explosives(
        jax.random.PRNGKey(32),
        state_down.agents,
        state_down.perception,
        state_down.world,
        OrdnanceAction(
            throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8),
            throw_vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((1, 2), dtype=jnp.bool_),
        ),
        tables,
        config,
    )
    assert float(out_up.world.ordnance_pos[0, 0, 2]) > float(out_down.world.ordnance_pos[0, 0, 2])

    # Explicit yaw/pitch passed to decode_flat_action matches view_throw_velocity directly.
    decoded_with_view = decode_flat_action(
        flat_walk_back,
        1,
        2,
        controlled_agent=0,
        yaw_deg=jnp.asarray([[yaw_deg, 0.0]], dtype=jnp.float32),
        pitch_deg=jnp.asarray([[pitch_up_deg, 0.0]], dtype=jnp.float32),
    )
    expected = view_throw_velocity(
        jnp.asarray(yaw_deg, dtype=jnp.float32),
        jnp.asarray(pitch_up_deg, dtype=jnp.float32),
        speed=DEFAULT_THROW_SPEED,
    )
    np.testing.assert_allclose(np.asarray(decoded_with_view.ordnance.throw_vel[0, 0]), np.asarray(expected), atol=1e-4)
    assert OBS_LAYOUT_VERSION == 3
