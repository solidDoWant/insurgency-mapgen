"""Unit tests for reachable-objective routing and multi-stage cache clearing in ``scripted_policy``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core import (
    ScriptedPolicyParams,
    default_scripted_params,
    map_spec_from_simmap,
    scripted_sim_action,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.explosives import ORD_C4
from mapgen.sim.core.state import OUTCOME_ATTACK_WIN, TEAM_INSURGENT, TEAM_SECURITY
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix


def _tile(aid: int, cx: float, cy: float, cz: float, *, half: float = 80.0, place: str = "") -> SimArea:
    return SimArea(
        id=aid,
        center=(cx, cy, cz),
        attributes=0,
        corners=(
            (cx - half, cy - half, cz),
            (cx + half, cy - half, cz),
            (cx + half, cy + half, cz),
            (cx - half, cy + half, cz),
        ),
        place=place or f"area_{aid}",
    )


def _roof_island_simmap() -> SimMap:
    # Connected floor corridor: spawn (0) -> detour hall (1) -> objective floor (2) -> extra room (3).
    # Small 2-area disconnected roof island directly above spawn/objective: roof_a (4) <-> roof_b (5).
    areas = (
        _tile(10, 0.0, 0.0, 0.0, place="spawn"),
        _tile(11, 160.0, 180.0, 0.0, place="detour"),
        _tile(12, 320.0, 0.0, 0.0, place="obj_floor"),
        _tile(13, 480.0, 0.0, 0.0, place="back_room"),
        _tile(14, 5.0, 0.0, 120.0, place="roof_spawn_island"),
        _tile(15, 325.0, 0.0, 120.0, place="roof_obj_island"),
    )
    edges = (
        SimEdge(source=10, target=11, distance=241.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=10, distance=241.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=12, distance=241.0, seconds=1.0, kind="walk"),
        SimEdge(source=12, target=11, distance=241.0, seconds=1.0, kind="walk"),
        SimEdge(source=12, target=13, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=13, target=12, distance=160.0, seconds=1.0, kind="walk"),
        # Disconnected 2-area roof island with reciprocal edge.
        SimEdge(source=14, target=15, distance=320.0, seconds=1.0, kind="walk"),
        SimEdge(source=15, target=14, distance=320.0, seconds=1.0, kind="walk"),
    )
    ids = [a.id for a in areas]
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=(325.0, 0.0, 90.0), nav_areas=(12,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(10,)),
            defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=((480.0, 0.0, 0.0),), nav_areas=(13,)),
        ),
    )
    return SimMap(
        map_name="test_scripted_roof_island",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, {i: [] for i in ids}),
        stages=stages,
    )


def _two_cache_simmap() -> SimMap:
    # Linear corridor with two consecutive weapon caches separated along +x.
    areas = tuple(_tile(20 + i, i * 150.0 + 75.0, 75.0, 0.0, half=75.0, place=f"cache_hall_{i}") for i in range(10))
    edges = tuple(
        edge
        for i in range(9)
        for edge in (
            SimEdge(source=20 + i, target=21 + i, distance=150.0, seconds=1.0, kind="walk"),
            SimEdge(source=21 + i, target=20 + i, distance=150.0, seconds=1.0, kind="walk"),
        )
    )
    ids = [a.id for a in areas]
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="cache", position=areas[2].center, nav_areas=(22,)),
            attacker_spawn=SimZone(name="att0", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(20,)),
            defender_spawn=SimZone(name="def0", team=TEAM_INSURGENT, spawn_points=(areas[9].center,), nav_areas=(29,)),
        ),
        SimStage(
            index=1,
            objective=SimObjective(kind="cache", position=areas[4].center, nav_areas=(24,)),
            attacker_spawn=SimZone(name="att1", team=TEAM_SECURITY, spawn_points=(areas[2].center,), nav_areas=(22,)),
            defender_spawn=SimZone(name="def1", team=TEAM_INSURGENT, spawn_points=(areas[9].center,), nav_areas=(29,)),
        ),
    )
    return SimMap(
        map_name="test_two_consecutive_caches",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, {i: [i] for i in ids}),
        stages=stages,
    )


def test_disconnected_roof_routing_with_precomputed_fallback_and_jit() -> None:
    sim_map = _roof_island_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)

    # default_scripted_params works under jax.jit and ignores the 2-area disconnected roof island.
    params_jit = jax.jit(lambda t: default_scripted_params(t, spec.rules))(spec.tables)
    assert params_jit.objective_areas is not None
    assert params_jit.objective_areas.dtype == jnp.int32
    assert int(params_jit.objective_areas[0]) == 2

    # Batched tables also produce [B, S] int32 objective_areas pointing to reachable floor area 2.
    batched_tables = spec.tables._replace(
        area_centers=jnp.broadcast_to(spec.tables.area_centers[None], (2, *spec.tables.area_centers.shape)),
        walk_dist=jnp.broadcast_to(spec.tables.walk_dist[None], (2, *spec.tables.walk_dist.shape)),
        objective_zones=jnp.broadcast_to(spec.tables.objective_zones[None], (2, *spec.tables.objective_zones.shape))
        if spec.tables.objective_zones is not None
        else None,
        spawn_zones=jnp.broadcast_to(spec.tables.spawn_zones[None], (2, *spec.tables.spawn_zones.shape))
        if spec.tables.spawn_zones is not None
        else None,
        num_areas=jnp.asarray([spec.valid_area_count, spec.valid_area_count], dtype=jnp.int32),
    )
    batched_params = default_scripted_params(batched_tables, spec.rules)
    assert batched_params.objective_areas is not None
    assert batched_params.objective_areas.shape == (2, 1)
    assert np.array_equal(np.asarray(batched_params.objective_areas), np.asarray([[2], [2]], dtype=np.int32))

    # Both precomputed objective_areas and None fallback route through detour hall (+y) rather than roof island.
    state, _ = sim_reset(jax.random.key(1), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    st = state._replace(
        agents=state.agents._replace(
            pos=jnp.asarray([[[0.0, 0.0, 0.0], [480.0, 0.0, 0.0]]], dtype=jnp.float32),
            vel=jnp.asarray([[[50.0, 50.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
            area_idx=jnp.asarray([[0, 3]], dtype=jnp.int32),
        ),
        perception=state.perception._replace(sight_matrix=jnp.zeros((1, 2, 2), dtype=jnp.bool_)),
    )
    fallback_params = ScriptedPolicyParams(
        objective_zones=spec.tables.objective_zones,
        spawn_zones=spec.tables.spawn_zones,
        attacking_team_code=jnp.float32(1.0),
        objective_areas=None,
    )
    for pol_params in (params_jit, fallback_params):
        act = scripted_sim_action(jax.random.key(2), st, spec.tables, spec.config, rules=spec.rules, params=pol_params)
        assert float(act.move.move_xy[0, 0, 1]) > 0.5


def test_two_consecutive_cache_stages_destroy_both_caches() -> None:
    sim_map = _two_cache_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, shift_to_origin=False)
    # Place the two attackers near stage 0 cache with distinct distances so they alternate throws cleanly.
    state, _ = sim_reset(jax.random.key(10), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    state = state._replace(
        agents=state.agents._replace(
            pos=jnp.asarray(
                [[[75.0, 75.0, 0.0], [105.0, 75.0, 0.0], [1425.0, 75.0, 0.0], [1425.0, 95.0, 0.0]]],
                dtype=jnp.float32,
            ),
            area_idx=jnp.asarray([[0, 0, 9, 9]], dtype=jnp.int32),
        )
    )
    params = default_scripted_params(spec.tables, spec.rules)
    key = jax.random.key(11)
    saw_stage_1 = False
    for _ in range(120):
        key, k_act, k_step = jax.random.split(key, 3)
        act = scripted_sim_action(k_act, state, spec.tables, spec.config, rules=spec.rules, params=params)
        state, _ = sim_step(k_step, state, act, spec.tables, spec.config, rules=spec.rules, max_ticks=200)
        if int(state.objectives.stage[0]) == 1:
            saw_stage_1 = True
        if int(state.objectives.outcome[0]) != 0:
            break

    assert saw_stage_1
    assert int(state.objectives.outcome[0]) == OUTCOME_ATTACK_WIN
    assert float(state.objectives.cache_health[0]) == 0.0


def test_stale_settled_c4_from_previous_stage_is_cleared_and_re_thrown() -> None:
    sim_map = _two_cache_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, shift_to_origin=False)
    state, _ = sim_reset(jax.random.key(20), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    # Advance manually to stage 1 (cache at x=675) with a stale settled C4 stuck back at stage 0 (x=375, dist=300).
    world_stale = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(jnp.int8(ORD_C4)),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(jnp.int16(0)),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([375.0, 75.0, 0.0], dtype=jnp.float32)),
        ordnance_vel=state.world.ordnance_vel.at[0, 0].set(jnp.zeros((3,), dtype=jnp.float32)),
    )
    state = state._replace(
        objectives=state.objectives._replace(stage=jnp.asarray([1], dtype=jnp.int16)),
        agents=state.agents._replace(
            pos=jnp.asarray(
                [[[370.0, 75.0, 0.0], [385.0, 75.0, 0.0], [1425.0, 75.0, 0.0], [1425.0, 95.0, 0.0]]],
                dtype=jnp.float32,
            ),
            area_idx=jnp.asarray([[2, 2, 9, 9]], dtype=jnp.int32),
        ),
        world=world_stale,
    )
    params = default_scripted_params(spec.tables, spec.rules)

    # Tick 0: owner triggers remote detonate to clear the stale settled C4 without deadlocking.
    act0 = scripted_sim_action(jax.random.key(21), state, spec.tables, spec.config, rules=spec.rules, params=params)
    assert bool(act0.ordnance.detonate_c4[0, 0]) is True
    assert int(act0.ordnance.throw_kind[0, 0]) == 0
    state1, _ = sim_step(jax.random.key(22), state, act0, spec.tables, spec.config, rules=spec.rules, max_ticks=120)
    assert bool(state1.world.ordnance_active[0, 0]) is False

    # Tick 1: lane is clear, so an attacker immediately throws a fresh C4 at stage 1's cache.
    act1 = scripted_sim_action(jax.random.key(23), state1, spec.tables, spec.config, rules=spec.rules, params=params)
    assert bool(jnp.any(act1.ordnance.throw_kind[0] == ORD_C4))
