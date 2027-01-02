"""Focused unit tests for finite frag stock, throw hand-busy timer, view-aligned throws, and frag obs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.adapters import FLAT_ACTION_DIM, FLAT_DEPLOY_UTILITY_IDX, decode_flat_action
from mapgen.sim.core.explosives import (
    DEFAULT_GRAVITY,
    DEFAULT_THROW_BUSY_SECONDS,
    DEFAULT_THROW_SPEED,
    DEFAULT_UNDERBARREL_AMMO,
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
    KitFragTable,
    OrdnanceAction,
    agent_ordnance_stock,
    default_explosives_tables,
    kit_frag_table_for_classes,
    step_explosives,
    view_throw_velocity,
)
from mapgen.sim.core.ext_respawn import make_respawn_extension
from mapgen.sim.core.objectives import ObjectiveRules, step_objectives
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
    kit_table: KitFragTable | None = None,
    objective_zones: jax.Array | None = None,
    spawn_zones: jax.Array | None = None,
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
        kit_table=kit_table,
        objective_zones=objective_zones,
        spawn_zones=spawn_zones,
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
    # Give both agents guaranteed starting frag stock via a deterministic kit table.
    guaranteed_kit = kit_frag_table_for_classes(["template_coop_fighter", "template_coop_fighter"])
    tables = _make_tables(caps, resupply_zones=resupply, kit_table=guaranteed_kit)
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
            frag_stock=jnp.full((1, 2), 1, dtype=jnp.int16),
        )
    )
    # Flat action: walk sideways/backward (-1, -1) and throw_frag=1.0, zero yaw/pitch deltas.
    flat_walk_back = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32)
    flat_walk_back = flat_walk_back.at[0, 0].set(-1.0)
    flat_walk_back = flat_walk_back.at[0, 1].set(-1.0)
    flat_walk_back = flat_walk_back.at[0, FLAT_DEPLOY_UTILITY_IDX].set(1.0)
    act_walk = decode_flat_action(flat_walk_back, 1, 2, controlled_agent=0)

    # Also test standing still (move_xy = 0, 0) with the same view.
    flat_still = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, FLAT_DEPLOY_UTILITY_IDX].set(1.0)
    act_still = decode_flat_action(flat_still, 1, 2, controlled_agent=0)

    s_walk, _ = sim_step(jax.random.PRNGKey(31), state_up, act_walk, tables, config, rules=rules)
    s_still, _ = sim_step(jax.random.PRNGKey(31), state_up, act_still, tables, config, rules=rules)

    # Standing still throws purely along +Y (view yaw=90 deg) with positive upward velocity.
    vel_still = np.asarray(s_still.world.ordnance_vel[0, 0], dtype=np.float32)
    assert abs(vel_still[0]) < 1e-2, f"expected ~0 vx when standing still facing +Y, got {vel_still}"
    assert vel_still[1] > 700.0, f"expected strong +vy along view yaw=90, got {vel_still}"
    # After 1 tick of gravity (800 * 0.1 = 80), vz = 1000*sin(30) - 80 = 420 > 0.
    assert vel_still[2] > 350.0, f"expected positive vz when looking up 30 deg, got {vel_still}"

    # Walking thrower adds its full velocity vector on top of the view-aligned launch velocity.
    vel_walk = np.asarray(s_walk.world.ordnance_vel[0, 0], dtype=np.float32)
    thrower_vel = np.asarray(s_walk.agents.vel[0, 0], dtype=np.float32)
    assert np.linalg.norm(thrower_vel[:2]) > 10.0, f"expected nonzero thrower vel while walking, got {thrower_vel}"
    np.testing.assert_allclose(vel_walk, vel_still + thrower_vel, atol=1e-3)
    assert vel_walk[1] > 700.0, f"expected strong +vy along view yaw=90 even while walking back, got {vel_walk}"

    # Looking down throws shorter/lower than looking up.
    state_down = base_state._replace(
        agents=base_state.agents._replace(
            yaw=jnp.full((1, 2), yaw_deg, dtype=jnp.float32),
            pitch=jnp.full((1, 2), pitch_down_deg, dtype=jnp.float32),
            frag_stock=jnp.full((1, 2), 1, dtype=jnp.int16),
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
    assert OBS_LAYOUT_VERSION == 8


def test_kit_frag_stock_matches_kit_shares_on_reset() -> None:
    batch_size = 1024
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0, pickups=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=200)

    # Default kit_table draws overall attacker M67 share (~16.6%) and stock-bot F1 share (~23.9%).
    default_tables = _make_tables(caps)
    state_def, _ = sim_reset(jax.random.PRNGKey(42), default_tables, config, batch_size=batch_size, rules=rules)
    att_rate = float(jnp.mean(state_def.agents.frag_stock[:, :2]))
    def_rate = float(jnp.mean(state_def.agents.frag_stock[:, 2:]))
    assert 0.13 < att_rate < 0.21, f"expected attacker M67 share ~0.166, got {att_rate:.4f}"
    assert 0.20 < def_rate < 0.28, f"expected defender stock-bot F1 share ~0.239, got {def_rate:.4f}"

    # Per-class kit table: medic (~7.5%), breacher (~38.5%), fighter (1), machinegunner (0).
    class_kit = kit_frag_table_for_classes(
        [
            "template_combat_medic",
            "template_breacher_security_coop",
            "template_coop_fighter",
            "template_coop_machinegunner",
        ]
    )
    class_tables = _make_tables(caps, kit_table=class_kit)
    state_cls, _ = sim_reset(jax.random.PRNGKey(43), class_tables, config, batch_size=batch_size, rules=rules)
    medic_rate = float(jnp.mean(state_cls.agents.frag_stock[:, 0]))
    breacher_rate = float(jnp.mean(state_cls.agents.frag_stock[:, 1]))
    assert 0.04 < medic_rate < 0.12, f"expected medic M67 share ~0.075, got {medic_rate:.4f}"
    assert 0.33 < breacher_rate < 0.44, f"expected breacher M67 share ~0.385, got {breacher_rate:.4f}"
    assert breacher_rate > medic_rate + 0.20
    assert bool(jnp.all(state_cls.agents.frag_stock[:, 2] == 1))
    assert bool(jnp.all(state_cls.agents.frag_stock[:, 3] == 0))

    # Heavy gunner starts with 1 F1; sapper starts with 0.
    bot_kit = kit_frag_table_for_classes(
        [
            "template_coop_heavygunner",
            "template_coop_sapper",
            "template_coop_fighter",
            "template_coop_machinegunner",
        ]
    )
    bot_tables = _make_tables(caps, kit_table=bot_kit)
    state_bots, _ = sim_reset(jax.random.PRNGKey(44), bot_tables, config, batch_size=16, rules=rules)
    assert bool(jnp.all(state_bots.agents.frag_stock[:, 0] == 1))
    assert bool(jnp.all(state_bots.agents.frag_stock[:, 1] == 0))
    assert bool(jnp.all(state_bots.agents.frag_stock[:, 2] == 1))
    assert bool(jnp.all(state_bots.agents.frag_stock[:, 3] == 0))


def test_kit_frag_stock_applied_on_capture_respawn_and_bot_respawn() -> None:
    caps = BucketCaps(agents=4, ordnance=8, smoke=4, fire=4, rays=0, pickups=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    obj_zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 200.0, 0.0],
            [600.0, 0.0, 0.0, 200.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    spawn_zones = jnp.asarray(
        [
            [[0.0, 0.0, 0.0], [400.0, 0.0, 0.0]],
            [[300.0, 0.0, 0.0], [800.0, 0.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    class_kit = kit_frag_table_for_classes(
        [
            "template_coop_fighter",
            "template_coop_machinegunner",
            "template_coop_heavygunner",
            "template_coop_sapper",
        ]
    )
    tables = _make_tables(caps, kit_table=class_kit, objective_zones=obj_zones, spawn_zones=spawn_zones)
    rules = ObjectiveRules(num_stages=2, capture_time=0.1, counterattack_disable=True, round_time_ticks=200)
    state, _ = sim_reset(jax.random.PRNGKey(50), tables, config, batch_size=1, rules=rules)

    # Capture respawn: kill agents 1 (machinegunner -> 0) and 2 (heavygunner -> 1) and clear their stocks.
    agents_cap = state.agents._replace(
        pos=state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
        alive=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        health=jnp.asarray([[100.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
        frag_stock=jnp.asarray([[1, 2, 0, 2]], dtype=jnp.int16),
    )
    obj_near = state.objectives._replace(capture_progress=jnp.asarray([0.95], dtype=jnp.float32))
    out_obj = step_objectives(
        agents_cap,
        obj_near,
        jnp.zeros((1,), dtype=jnp.float32),
        tables,
        config,
        rules,
        key=jax.random.PRNGKey(51),
    )
    assert bool(out_obj.stage_captured[0])
    assert bool(jnp.all(out_obj.agents.alive[0]))
    assert int(out_obj.agents.frag_stock[0, 1]) == 0
    assert int(out_obj.agents.frag_stock[0, 2]) == 1
    assert int(out_obj.agents.frag_stock[0, 3]) == 0

    # Defender bot respawn via bm2_respawn extension restores kit-based frag stock.
    respawn_ext = make_respawn_extension()
    rules_ext = ObjectiveRules(num_stages=2, capture_time=10.0, counterattack_disable=True, round_time_ticks=200)
    s_ext, _ = sim_reset(
        jax.random.PRNGKey(52),
        tables,
        config,
        batch_size=1,
        rules=rules_ext,
        extensions=(respawn_ext,),
    )
    # Mark defender agent 2 (heavygunner -> 1) dead with 0 frag stock and pending immediate respawn.
    rs = s_ext.ext_state.states[0]
    rs = rs._replace(
        remaining=jnp.asarray([4], dtype=jnp.int32),
        pending_respawn_timer=rs.pending_respawn_timer.at[0, 2].set(jnp.float32(0.0)),
        last_bot_respawn_sec=jnp.asarray([-1], dtype=jnp.int32),
    )
    s_ext = s_ext._replace(
        tick=jnp.asarray([20], dtype=jnp.int32),
        agents=s_ext.agents._replace(
            alive=jnp.asarray([[True, True, False, True]], dtype=jnp.bool_),
            health=jnp.asarray([[100.0, 100.0, 0.0, 100.0]], dtype=jnp.float32),
            frag_stock=jnp.asarray([[1, 0, 0, 1]], dtype=jnp.int16),
        ),
        ext_state=s_ext.ext_state._replace(states=(rs,)),
    )
    s_after, _ = sim_step(
        jax.random.PRNGKey(53),
        s_ext,
        idle_sim_action(1, 4),
        tables,
        config,
        rules=rules_ext,
        extensions=(respawn_ext,),
    )
    assert bool(s_after.agents.alive[0, 2])
    assert int(s_after.agents.frag_stock[0, 2]) == 1


def test_thrower_velocity_added_to_grenade_launch() -> None:
    yaw = jnp.asarray([0.0], dtype=jnp.float32)
    pitch = jnp.asarray([15.0], dtype=jnp.float32)
    thrower_vel = jnp.asarray([[180.0, -90.0, 40.0]], dtype=jnp.float32)
    base_vel = view_throw_velocity(yaw, pitch, speed=DEFAULT_THROW_SPEED)
    combined_vel = view_throw_velocity(yaw, pitch, speed=DEFAULT_THROW_SPEED, thrower_vel=thrower_vel)
    np.testing.assert_allclose(np.asarray(combined_vel), np.asarray(base_vel + thrower_vel), atol=1e-4)

    caps = BucketCaps(agents=2, ordnance=8, smoke=4, fire=4, rays=0, pickups=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(60), tables, config, batch_size=1)
    agents = state.agents._replace(
        yaw=jnp.zeros((1, 2), dtype=jnp.float32),
        pitch=jnp.full((1, 2), 15.0, dtype=jnp.float32),
        vel=jnp.asarray([[[180.0, -90.0, 40.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
        frag_stock=jnp.full((1, 2), 1, dtype=jnp.int16),
    )
    act = OrdnanceAction(
        throw_kind=jnp.asarray([[ORD_FRAG, ORD_NONE]], dtype=jnp.int8),
        throw_vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((1, 2), dtype=jnp.bool_),
    )
    out = step_explosives(jax.random.PRNGKey(61), agents, state.perception, state.world, act, tables, config)
    expected_after_gravity = np.asarray(combined_vel[0]) - np.array([0.0, 0.0, DEFAULT_GRAVITY * config.dt])
    np.testing.assert_allclose(np.asarray(out.world.ordnance_vel[0, 0]), expected_after_gravity, atol=1e-3)


def test_squad_ordnance_kits_match_class_limits_and_refill_on_respawn() -> None:
    """8-bot squad ordnance kits strictly respect class_limits.json and refill on capture respawn."""
    caps = BucketCaps(agents=16, ordnance=8, smoke=4, fire=4, rays=0, pickups=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 200.0, 0.0], [600.0, 0.0, 0.0, 200.0, 0.0]], dtype=jnp.float32)
    spawn_zones = jnp.asarray(
        [[[0.0, 0.0, 0.0], [400.0, 0.0, 0.0]], [[300.0, 0.0, 0.0], [800.0, 0.0, 0.0]]], dtype=jnp.float32
    )
    tables = _make_tables(caps, objective_zones=obj_zones, spawn_zones=spawn_zones)
    rules = ObjectiveRules(
        num_stages=2, capture_time=0.1, counterattack_disable=True, round_time_ticks=200, attacker_frag_stock_max=2
    )
    state, _ = sim_reset(jax.random.PRNGKey(77), tables, config, batch_size=32, rules=rules)
    stock = agent_ordnance_stock(state.agents, None)  # int16[32, 16, 9]

    # All 8 ordnance kinds represented across the attacker squad across lanes.
    for kind in (ORD_FRAG, ORD_SMOKE, ORD_FLASH, ORD_INCENDIARY, ORD_C4, ORD_ROCKET, ORD_GL_40MM, ORD_GL_40MM_SMOKE):
        assert int(jnp.sum(stock[:, :8, kind])) > 0, f"ORD kind {kind} missing from attacker squad"

    # Strict class_limits.json checks on fireteam_alpha slots 0..7:
    # Specialist (1) & Rifleman (2): NO C4; Rifleman (2): NO AT4/M203; Demolitions (4): NO M18 smoke;
    # Marksman (5), Support (6), Sniper (7): NO M84 flash, NO M203, NO AT4.
    assert int(jnp.sum(stock[:, 1, ORD_C4])) == 0
    assert int(jnp.sum(stock[:, 2, ORD_C4])) == 0
    assert int(jnp.sum(stock[:, 2, ORD_ROCKET])) == 0
    assert int(jnp.sum(stock[:, 4, ORD_SMOKE])) == 0
    for slot in (5, 6, 7):
        assert int(jnp.sum(stock[:, slot, ORD_FLASH])) == 0
        assert int(jnp.sum(stock[:, slot, ORD_ROCKET])) == 0
        assert int(jnp.sum(state.agents.weapon.underbarrel_kind[:, slot])) == 0

    # Capture respawn restores slot kit ordnance_stock AND refills Demolitions underbarrel_ammo.
    depleted_agents = state.agents._replace(
        pos=state.agents.pos.at[:, 0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
        alive=state.agents.alive.at[:, 3].set(False).at[:, 4].set(False),
        health=state.agents.health.at[:, 3].set(0.0).at[:, 4].set(0.0),
        ordnance_stock=jnp.zeros_like(state.agents.ordnance_stock),
        weapon=state.agents.weapon._replace(underbarrel_ammo=jnp.zeros_like(state.agents.weapon.underbarrel_ammo)),
    )
    obj_near = state.objectives._replace(capture_progress=jnp.full((32,), 0.95, dtype=jnp.float32))
    out_obj = step_objectives(
        depleted_agents,
        obj_near,
        jnp.zeros((32,), dtype=jnp.float32),
        tables,
        config,
        rules=rules,
        key=jax.random.PRNGKey(78),
    )
    assert bool(jnp.all(out_obj.agents.alive[:, 3]))
    assert bool(jnp.all(out_obj.agents.alive[:, 4]))
    # Breacher (slot 3) gets C4 + flash + smoke back on respawn.
    assert bool(jnp.all(out_obj.agents.ordnance_stock[:, 3, ORD_C4] == 1))
    assert bool(jnp.all(out_obj.agents.ordnance_stock[:, 3, ORD_FLASH] == 1))
    # Demolitions (slot 4) with M203 gets underbarrel_ammo refilled to DEFAULT_UNDERBARREL_AMMO.
    has_ub = out_obj.agents.weapon.underbarrel_kind[:, 4] > 0
    assert bool(jnp.any(has_ub))
    assert bool(
        jnp.all(jnp.where(has_ub, out_obj.agents.weapon.underbarrel_ammo[:, 4] == DEFAULT_UNDERBARREL_AMMO, True))
    )
