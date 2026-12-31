"""Parity tests for controlled-agent ``build_obs_single`` and ``step_explosives`` ``lax.cond`` short-circuit."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import (
    FLAT_ACTION_DIM,
    BucketCaps,
    ObjectiveRules,
    SimConfig,
    SimState,
    SimStaticTables,
    build_obs,
    build_obs_single,
    default_training_map_spec,
    idle_sim_action,
    l0_obs_dim,
    make_level0_env,
    obs_dim,
    sim_reset,
    sim_step,
    slice_l0_obs,
)
from mapgen.sim.core.exams import make_l0_combat_env_from_map_spec
from mapgen.sim.core.explosives import (
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FLASH,
    ORD_FRAG,
    ORD_INCENDIARY,
    ORD_SMOKE,
    make_ordnance_action,
    step_explosives,
)
from mapgen.sim.core.state import (
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    init_gear_state,
    init_pickup_state,
)
from mapgen.sim.core.step import _step_optional_explosives


def _collect_primitives(closed_jaxpr: Any) -> set[str]:
    """Recursively collect primitive names from a ClosedJaxpr and nested subjaxprs."""
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param_val in eqn.params.values():
            if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
                names.update(_collect_primitives(param_val))
            elif isinstance(param_val, (tuple, list)):
                for item in param_val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names.update(_collect_primitives(item))
    return names


def _make_rich_obs_state(
    seed: int = 123,
    *,
    batch_size: int = 4,
    num_agents: int = 10,
    num_rays: int = 16,
    aim_obs_noise_scale: float = 1.0,
    enemy_weapon_unknown_prob: float = 0.5,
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
    centers = jnp.asarray(rng.uniform(-600.0, 600.0, size=(caps.areas, 3)), dtype=jnp.float32)
    walk_next = jnp.asarray(rng.integers(0, caps.areas, size=(caps.areas, caps.areas)), dtype=jnp.int32)
    obj_zones = jnp.asarray(
        [
            [200.0, 100.0, 0.0, 180.0, 0.0],
            [-200.0, -100.0, 0.0, 180.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    tables = SimStaticTables(
        area_centers=centers,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=walk_next,
        walk_dist=jnp.full((caps.areas, caps.areas), 100.0, dtype=jnp.float32),
        num_areas=jnp.asarray(caps.areas, dtype=jnp.int32),
        num_edges=jnp.asarray(caps.edges, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        objective_zones=obj_zones,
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

    # Populate diverse kinematic, combat, visibility, sound, cooking, C4, gear, and pickup states.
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
        slot=jnp.asarray(rng.integers(0, 2, size=(batch_size, num_agents)), dtype=jnp.int8),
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
        jnp.asarray(rng.integers(0, 30, size=(batch_size, num_agents)), dtype=jnp.int16),
        jnp.int16(0),
    )
    cooking_underhand = jnp.asarray(rng.random((batch_size, num_agents)) > 0.5, dtype=jnp.bool_) & (cooking_kind > 0)
    ord_stock = jnp.asarray(rng.integers(0, 3, size=(batch_size, num_agents, NUM_ORD_KINDS)), dtype=jnp.int16)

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

    # Plant active C4 owned by agents 0 and 3 plus active smoke and fire clouds.
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[:, 0].set(True).at[:, 1].set(True),
        ordnance_kind=state.world.ordnance_kind.at[:, 0].set(jnp.int8(ORD_C4)).at[:, 1].set(jnp.int8(ORD_C4)),
        ordnance_owner=state.world.ordnance_owner.at[:, 0].set(jnp.int16(0)).at[:, 1].set(jnp.int16(3)),
        ordnance_pos=state.world.ordnance_pos.at[:, 0, :]
        .set(pos[:, 0, :] + 100.0)
        .at[:, 1, :]
        .set(pos[:, 3, :] + 3000.0),
        smoke_active=state.world.smoke_active.at[:, 0].set(True),
        smoke_ttl=state.world.smoke_ttl.at[:, 0].set(jnp.int16(120)),
        fire_active=state.world.fire_active.at[:, 0].set(True),
        fire_ttl=state.world.fire_ttl.at[:, 0].set(jnp.int16(90)),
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
    objectives = state.objectives._replace(
        stage=jnp.asarray([0, 1, 0, 1][:batch_size], dtype=jnp.int32),
        counterattack=jnp.asarray([False, True, False, True][:batch_size], dtype=jnp.bool_),
        counter_ticks=jnp.asarray([450, 60, 800, 100][:batch_size], dtype=jnp.int32),
    )
    state = state._replace(
        tick=jnp.asarray([17, 42, 99, 5][:batch_size], dtype=jnp.int32),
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


@pytest.mark.parametrize("agent_idx", [0, 1, 4, 7, 9])
@pytest.mark.parametrize("l0_only", [False, True])
def test_build_obs_single_matches_full_build_obs(agent_idx: int, l0_only: bool) -> None:
    """``build_obs_single`` matches ``build_obs(...)[:, agent_idx, :]`` to < 1e-6 across all channels & RNG."""
    state, tables, config, fired, enemy_yaw_known = _make_rich_obs_state(
        seed=101 + agent_idx,
        aim_obs_noise_scale=1.0,
        enemy_weapon_unknown_prob=0.5,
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

    got_eager = build_obs_single(
        state,
        config,
        agent_idx=agent_idx,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        l0_only=l0_only,
    )
    got_jit = jax.jit(
        lambda s, f, ey: build_obs_single(
            s,
            config,
            agent_idx=agent_idx,
            max_ticks=600,
            tables=tables,
            fired=f,
            enemy_yaw_known=ey,
            l0_only=l0_only,
        )
    )(state, fired, enemy_yaw_known)

    expected_width = l0_obs_dim(config.caps) if l0_only else obs_dim(config.caps)
    assert got_eager.shape == (4, expected_width)
    assert got_jit.shape == (4, expected_width)
    np.testing.assert_allclose(np.asarray(got_eager), np.asarray(expected), atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(np.asarray(got_jit), np.asarray(expected), atol=1e-6, rtol=0.0)


def test_build_obs_single_no_noise_no_rays_and_no_sound() -> None:
    """``build_obs_single`` matches ``build_obs`` when rays, sound, noise, and gear are disabled."""
    state, tables, config, fired, _ = _make_rich_obs_state(
        seed=202,
        num_rays=0,
        aim_obs_noise_scale=0.0,
        enemy_weapon_unknown_prob=0.0,
    )
    config = replace(config, enable_rays=False, enable_sound_perception=False)
    state = state._replace(gear=None, pickups=None)

    full_obs = build_obs(state, config, max_ticks=600, tables=tables, fired=fired)
    for agent_idx in (0, 3, 6):
        got = build_obs_single(state, config, agent_idx=agent_idx, max_ticks=600, tables=tables, fired=fired)
        np.testing.assert_allclose(np.asarray(got), np.asarray(full_obs[:, agent_idx, :]), atol=1e-6, rtol=0.0)


def test_sim_step_obs_agent_idx_matches_full_sim_step() -> None:
    """``sim_step(..., obs_agent_idx=i)`` matches ``sim_step(...)`` state bit-for-bit and obs to < 1e-6."""
    spec = default_training_map_spec()
    config = replace(spec.config, aim_obs_noise_scale=1.0)
    batch_size = 4
    state, _ = sim_reset(jax.random.key(7), spec.tables, config, batch_size=batch_size, rules=spec.rules)
    action = idle_sim_action(batch_size, config.caps.agents)

    ref_state, ref_out = jax.jit(
        lambda k, s, a: sim_step(k, s, a, spec.tables, config, rules=spec.rules, max_ticks=300)
    )(jax.random.key(8), state, action)

    for agent_idx in (0, 2):
        for l0_only in (False, True):
            got_state, got_out = jax.jit(
                lambda k, s, a, idx=agent_idx, lo=l0_only: sim_step(
                    k, s, a, spec.tables, config, rules=spec.rules, max_ticks=300, obs_agent_idx=idx, obs_l0_only=lo
                )
            )(jax.random.key(8), state, action)
            for ref_leaf, got_leaf in zip(jax.tree.leaves(ref_state), jax.tree.leaves(got_state), strict=True):
                if jnp.issubdtype(ref_leaf.dtype, jax.dtypes.prng_key):
                    np.testing.assert_array_equal(
                        np.asarray(jax.random.key_data(got_leaf)),
                        np.asarray(jax.random.key_data(ref_leaf)),
                    )
                else:
                    np.testing.assert_array_equal(np.asarray(got_leaf), np.asarray(ref_leaf))
            expected_obs = (
                slice_l0_obs(ref_out.obs, config.caps)[:, agent_idx, :] if l0_only else ref_out.obs[:, agent_idx, :]
            )
            np.testing.assert_allclose(np.asarray(got_out.obs), np.asarray(expected_obs), atol=1e-6, rtol=0.0)


def test_l0_env_factories_with_single_agent_obs_fast_path() -> None:
    """``make_level0_env`` and ``make_l0_combat_env_from_map_spec`` reset & step cleanly with ``build_obs_single``."""
    map_spec = default_training_map_spec()
    batch_size = 2

    # 1. make_level0_env (with and without L1 directives, non-zero controlled_agent)
    for include_dir, ctrl_idx in ((False, 0), (True, 1)):
        env_spec, reset_fn, step_fn = make_level0_env(
            map_spec.tables,
            map_spec.config,
            batch_size=batch_size,
            rules=map_spec.rules,
            max_ticks=60,
            controlled_agent=ctrl_idx,
            include_l1_directive=include_dir,
        )
        state, obs = jax.jit(reset_fn)(jax.random.key(11), map_spec.tables)
        assert obs.shape == (batch_size, *env_spec.obs_spec.shape)
        assert np.all(np.isfinite(np.asarray(obs)))
        act = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
        _, out = jax.jit(step_fn)(jax.random.key(12), state, act, map_spec.tables)
        assert out.obs.shape == (batch_size, *env_spec.obs_spec.shape)
        assert np.all(np.isfinite(np.asarray(out.obs)))

    # 2. make_l0_combat_env_from_map_spec
    combat_spec, c_reset, c_step = make_l0_combat_env_from_map_spec(
        map_spec,
        batch_size=batch_size,
        max_ticks=60,
        controlled_agent=0,
    )
    c_state, c_obs = jax.jit(c_reset)(jax.random.key(13), map_spec.tables)
    assert c_obs.shape == (batch_size, *combat_spec.obs_spec.shape)
    assert np.all(np.isfinite(np.asarray(c_obs)))
    act = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    _, c_out = jax.jit(c_step)(jax.random.key(14), c_state, act, map_spec.tables)
    assert c_out.obs.shape == (batch_size, *combat_spec.obs_spec.shape)
    assert np.all(np.isfinite(np.asarray(c_out.obs)))


def _assert_explosives_out_bit_exact(got: Any, ref: Any) -> None:
    """Assert every leaf of two ``ExplosivesStepOut`` PyTrees is bit-exact."""
    got_leaves, got_def = jax.tree.flatten(got)
    ref_leaves, ref_def = jax.tree.flatten(ref)
    assert got_def == ref_def
    for g, r in zip(got_leaves, ref_leaves, strict=True):
        assert g.dtype == r.dtype
        assert g.shape == r.shape
        np.testing.assert_array_equal(np.asarray(g), np.asarray(r))


def _call_unconditional_explosives(
    k_expl: jax.Array,
    state: SimState,
    ordnance_action: Any,
    *,
    tables: SimStaticTables,
    config: SimConfig,
    attacking_team: int,
) -> Any:
    return step_explosives(
        k_expl,
        state.agents,
        state.perception,
        state.world,
        ordnance_action,
        tables,
        config,
        decay_timers=False,
        stage_idx=state.objectives.stage,
        attacking_team=attacking_team,
        pickups=state.pickups,
        enforce_all_stocks=True,
    )


def _call_cond_explosives(
    k_expl: jax.Array,
    state: SimState,
    ordnance_action: Any,
    *,
    tables: SimStaticTables,
    config: SimConfig,
    attacking_team: int,
) -> Any:
    return _step_optional_explosives(
        k_expl=k_expl,
        agents=state.agents,
        perception=state.perception,
        world=state.world,
        ordnance_action=ordnance_action,
        tables=tables,
        config=config,
        stage_idx=state.objectives.stage,
        attacking_team=attacking_team,
        pickups=state.pickups,
    )


def test_step_explosives_cond_present_in_sim_step_jaxpr() -> None:
    """``sim_step`` traces a ``cond`` primitive for the ``step_explosives`` short-circuit."""
    spec = default_training_map_spec()
    state, _ = sim_reset(jax.random.key(0), spec.tables, spec.config, batch_size=2, rules=spec.rules)
    action = idle_sim_action(2, spec.config.caps.agents)
    closed = jax.make_jaxpr(
        lambda k, s, a: sim_step(k, s, a, spec.tables, spec.config, rules=spec.rules, max_ticks=60)
    )(jax.random.key(1), state, action)
    prims = _collect_primitives(closed)
    assert "cond" in prims
    assert "while" not in prims
    assert "while_loop" not in prims


@pytest.mark.parametrize("with_breakables", [False, True])
def test_step_explosives_cond_bit_exact_idle_and_active(with_breakables: bool) -> None:
    """``_step_optional_explosives`` ``lax.cond`` is bit-exact with unconditional ``step_explosives``."""
    spec = default_training_map_spec()
    tables = spec.tables
    if with_breakables:
        brk_bounds = (
            jnp.zeros((spec.config.caps.breakables, 6), dtype=jnp.float32)
            .at[0]
            .set(jnp.asarray([0.0, 0.0, 0.0, 50.0, 50.0, 80.0], dtype=jnp.float32))
        )
        tables = tables._replace(
            breakable_bounds=brk_bounds,
            num_breakables=jnp.asarray(1, dtype=jnp.int32),
        )
    else:
        tables = tables._replace(breakable_bounds=None, num_breakables=jnp.asarray(0, dtype=jnp.int32))

    config = replace(spec.config, enable_explosives=True)
    batch_size = 4
    num_agents = config.caps.agents
    base_state, _ = sim_reset(jax.random.key(31), tables, config, batch_size=batch_size, rules=spec.rules)
    idle_ord = idle_sim_action(batch_size, num_agents).ordnance
    k_expl = jax.random.key(32)
    att_team = spec.rules.attacking_team

    # Case 1: completely idle (takes _skip_explosives branch)
    got_idle = jax.jit(
        lambda k, s, o: _call_cond_explosives(k, s, o, tables=tables, config=config, attacking_team=att_team)
    )(k_expl, base_state, idle_ord)
    ref_idle = jax.jit(
        lambda k, s, o: _call_unconditional_explosives(k, s, o, tables=tables, config=config, attacking_team=att_team)
    )(k_expl, base_state, idle_ord)
    _assert_explosives_out_bit_exact(got_idle, ref_idle)

    # Case 2: active flash/deaf ticks while otherwise idle (decay_timers=False in step.py)
    flashed_state = base_state._replace(
        perception=base_state.perception._replace(
            blind_ticks=base_state.perception.blind_ticks.at[0, 0].set(jnp.int16(12)),
            deaf_ticks=base_state.perception.deaf_ticks.at[1, 1].set(jnp.int16(8)),
        )
    )
    got_flashed = jax.jit(
        lambda k, s, o: _call_cond_explosives(k, s, o, tables=tables, config=config, attacking_team=att_team)
    )(k_expl, flashed_state, idle_ord)
    ref_flashed = jax.jit(
        lambda k, s, o: _call_unconditional_explosives(k, s, o, tables=tables, config=config, attacking_team=att_team)
    )(k_expl, flashed_state, idle_ord)
    _assert_explosives_out_bit_exact(got_flashed, ref_flashed)

    # Case 3: active throw_busy_timer > 0 (must enter _run_explosives to decay timer!)
    busy_state = base_state._replace(
        agents=base_state.agents._replace(
            throw_busy_timer=base_state.agents.throw_busy_timer.at[0, 0].set(jnp.float32(1.5))
        )
    )
    got_busy = jax.jit(
        lambda k, s, o: _call_cond_explosives(k, s, o, tables=tables, config=config, attacking_team=att_team)
    )(k_expl, busy_state, idle_ord)
    ref_busy = jax.jit(
        lambda k, s, o: _call_unconditional_explosives(k, s, o, tables=tables, config=config, attacking_team=att_team)
    )(k_expl, busy_state, idle_ord)
    _assert_explosives_out_bit_exact(got_busy, ref_busy)
    assert float(got_busy.agents.throw_busy_timer[0, 0]) < 1.5

    # Case 4: throwing a frag (immediate and hold-to-cook)
    throw_kind = jnp.zeros((batch_size, num_agents), dtype=jnp.int8).at[0, 0].set(jnp.int8(ORD_FRAG))
    throw_vel = (
        jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32)
        .at[0, 0]
        .set(jnp.asarray([400.0, 0.0, 150.0], dtype=jnp.float32))
    )
    det_c4 = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    throw_ord = make_ordnance_action(
        throw_kind, throw_vel, det_c4, hold_cook=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    )
    cook_ord = make_ordnance_action(
        throw_kind,
        throw_vel,
        det_c4,
        hold_cook=throw_kind > 0,
        immediate_throw=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
    )
    state_with_frag = base_state._replace(
        agents=base_state.agents._replace(
            frag_stock=base_state.agents.frag_stock.at[0, 0].set(jnp.int16(2)),
            ordnance_stock=base_state.agents.ordnance_stock.at[0, 0, ORD_FRAG].set(jnp.int16(2)),
            stance=base_state.agents.stance.at[0, 0].set(jnp.int8(STANCE_PRONE)),
        )
    )
    for ord_act in (throw_ord, cook_ord):
        got_t = jax.jit(
            lambda k, s, o: _call_cond_explosives(k, s, o, tables=tables, config=config, attacking_team=att_team)
        )(k_expl, state_with_frag, ord_act)
        ref_t = jax.jit(
            lambda k, s, o: _call_unconditional_explosives(
                k, s, o, tables=tables, config=config, attacking_team=att_team
            )
        )(k_expl, state_with_frag, ord_act)
        _assert_explosives_out_bit_exact(got_t, ref_t)

    # Case 5: mid-cook -> flying grenade -> detonation -> smoke & fire clouds
    active_world_state = base_state._replace(
        world=base_state.world._replace(
            ordnance_active=base_state.world.ordnance_active.at[0, 0].set(True).at[1, 0].set(True),
            ordnance_kind=base_state.world.ordnance_kind.at[0, 0]
            .set(jnp.int8(ORD_FRAG))
            .at[1, 0]
            .set(jnp.int8(ORD_INCENDIARY)),
            ordnance_fuse=base_state.world.ordnance_fuse.at[0, 0].set(jnp.int16(1)).at[1, 0].set(jnp.int16(1)),
            ordnance_owner=base_state.world.ordnance_owner.at[0, 0].set(jnp.int16(0)).at[1, 0].set(jnp.int16(0)),
            ordnance_pos=base_state.world.ordnance_pos.at[0, 0]
            .set(base_state.agents.pos[0, 1])
            .at[1, 0]
            .set(base_state.agents.pos[1, 1]),
            smoke_active=base_state.world.smoke_active.at[2, 0].set(True),
            smoke_ttl=base_state.world.smoke_ttl.at[2, 0].set(jnp.int16(5)),
            fire_active=base_state.world.fire_active.at[3, 0].set(True),
            fire_ttl=base_state.world.fire_ttl.at[3, 0].set(jnp.int16(5)),
            fire_pos=base_state.world.fire_pos.at[3, 0].set(base_state.agents.pos[3, 0]),
        )
    )
    got_active = jax.jit(
        lambda k, s, o: _call_cond_explosives(k, s, o, tables=tables, config=config, attacking_team=att_team)
    )(k_expl, active_world_state, idle_ord)
    ref_active = jax.jit(
        lambda k, s, o: _call_unconditional_explosives(k, s, o, tables=tables, config=config, attacking_team=att_team)
    )(k_expl, active_world_state, idle_ord)
    _assert_explosives_out_bit_exact(got_active, ref_active)
    assert float(jnp.sum(got_active.blast_damage)) > 0.0
    assert int(got_active.world.smoke_ttl[2, 0]) == 4
    assert int(got_active.world.fire_ttl[3, 0]) == 4
