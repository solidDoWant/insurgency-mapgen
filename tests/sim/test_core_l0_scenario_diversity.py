"""Unit tests for L0 combat scenario diversity controls in ``mapgen.sim.core.exams``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.ballistics import CombatAction, default_ballistics_tables
from mapgen.sim.core.exams import make_l0_combat_env_from_map_spec
from mapgen.sim.core.explosives import ORD_NONE, OrdnanceAction
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.movement import MoveAction, wrap_yaw
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_STAND,
    TEAM_NONE,
    TEAM_SECURITY,
    SimConfig,
    SimState,
    SimStaticTables,
    bucket_caps_for,
)
from mapgen.sim.core.step import SimAction
from mapgen.sim.env_contract import PRNGKey


def _make_ring_combat_map_spec(*, num_agents: int = 8, num_areas: int = 8, num_rays: int = 8) -> MapSpec:
    """Build a compact synthetic MapSpec with varied directions, elevations, and visible/occluded pairs."""
    caps = bucket_caps_for(areas=num_areas, edges=num_areas * 2, agents=num_agents, rays=num_rays)

    centers_np = np.zeros((caps.areas, 3), dtype=np.float32)
    rects_np = np.zeros((caps.areas, 4), dtype=np.float32)
    heights_np = np.zeros((caps.areas, 2), dtype=np.float32)
    radius = 400.0
    for i in range(num_areas):
        angle = 2.0 * np.pi * float(i) / float(num_areas)
        x = radius * float(np.cos(angle))
        y = radius * float(np.sin(angle))
        z = float((i % 3) * 48.0)
        centers_np[i] = (x, y, z)
        rects_np[i] = (x - 80.0, y - 80.0, x + 80.0, y + 80.0)
        heights_np[i] = (z, z + 128.0)

    walk_dist_np = np.full((caps.areas, caps.areas), np.inf, dtype=np.float32)
    walk_next_np = np.full((caps.areas, caps.areas), -1, dtype=np.int32)
    sight_np = np.zeros((caps.areas, caps.areas), dtype=np.bool_)
    for i in range(num_areas):
        for j in range(num_areas):
            walk_dist_np[i, j] = 0.0 if i == j else 450.0
            walk_next_np[i, j] = j
            # Same-parity areas see each other; opposite-parity areas are occluded.
            sight_np[i, j] = (i % 2) == (j % 2)

    spawn_zones_np = np.zeros((1, 2, 3), dtype=np.float32)
    spawn_zones_np[0, 0] = centers_np[0]
    spawn_zones_np[0, 1] = centers_np[1]
    obj_zones_np = np.zeros((1, 5), dtype=np.float32)
    obj_zones_np[0] = (centers_np[1, 0], centers_np[1, 1], centers_np[1, 2], 128.0, 0.0)

    tables = SimStaticTables(
        area_centers=jnp.asarray(centers_np),
        area_rects=jnp.asarray(rects_np),
        area_heights=jnp.asarray(heights_np),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.asarray(walk_next_np),
        walk_dist=jnp.asarray(walk_dist_np),
        num_areas=jnp.int32(num_areas),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=jnp.asarray(sight_np),
        weapon_tables=default_ballistics_tables(),
        objective_zones=jnp.asarray(obj_zones_np),
        spawn_zones=jnp.asarray(spawn_zones_np),
    )
    config = SimConfig(caps=caps, enable_rays=True)
    rules = ObjectiveRules(
        num_stages=1,
        stage_is_cache=(False,),
        attacking_team=TEAM_SECURITY,
        counterattack_duration_ticks=650,
        round_time_ticks=9000,
        initial_cache_health=100.0,
    )
    return MapSpec(
        map_name="synthetic_ring_combat",
        tables=tables,
        config=config,
        rules=rules,
        origin_xy=jnp.asarray([-600.0, -600.0], dtype=jnp.float32),
        cell_size=64.0,
        wall_flags=jnp.zeros((24, 24), dtype=jnp.bool_),
        cover_flags=jnp.zeros((24, 24), dtype=jnp.bool_),
        valid_area_count=num_areas,
        valid_edge_count=0,
        valid_door_count=0,
        valid_breakable_count=0,
    )


def _aggressive_npc_policy(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules | None = None,
) -> SimAction:
    """Deterministic NPC policy that always moves forward and fires."""
    del key, tables, config, rules
    batch_size, num_agents = state.agents.alive.shape
    move_xy = jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=jnp.float32), (batch_size, num_agents, 2))
    return SimAction(
        move=MoveAction(
            move_xy=move_xy,
            yaw_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            pitch_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            want_stance=jnp.full((batch_size, num_agents), STANCE_STAND, dtype=jnp.int8),
            want_sprint=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
            want_jump=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_slide=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_lean=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        ),
        combat=CombatAction(
            fire=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
            reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
            sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        ),
        ordnance=OrdnanceAction(
            throw_kind=jnp.full((batch_size, num_agents), ORD_NONE, dtype=jnp.int8),
            throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        ),
    )


def test_defaults_off_are_bit_identical_on_reset_and_step() -> None:
    """Explicitly passing all three diversity flags off/0 is bit-identical to default behavior."""
    spec = _make_ring_combat_map_spec()
    _, reset_def, step_def = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=4,
        controlled_agent=0,
        num_allies=2,
        num_enemies=3,
        auto_reset=False,
        npc_policy=_aggressive_npc_policy,
    )
    _, reset_explicit, step_explicit = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=4,
        controlled_agent=0,
        num_allies=2,
        num_enemies=3,
        auto_reset=False,
        npc_policy=_aggressive_npc_policy,
        randomize_team_sizes=False,
        scatter_enemies=False,
        max_contact_delay_ticks=0,
    )

    key_r = jax.random.PRNGKey(11)
    key_s = jax.random.PRNGKey(22)
    zero_act = jnp.zeros((4, 16), dtype=jnp.float32)

    s0_def, o0_def = jax.jit(reset_def)(key_r, spec.tables)
    s0_exp, o0_exp = jax.jit(reset_explicit)(key_r, spec.tables)
    assert np.array_equal(np.asarray(o0_def), np.asarray(o0_exp))
    for leaf_a, leaf_b in zip(jax.tree_util.tree_leaves(s0_def), jax.tree_util.tree_leaves(s0_exp), strict=True):
        assert np.array_equal(np.asarray(leaf_a), np.asarray(leaf_b), equal_nan=True)

    s1_def, out_def = jax.jit(step_def)(key_s, s0_def, zero_act, spec.tables)
    s1_exp, out_exp = jax.jit(step_explicit)(key_s, s0_exp, zero_act, spec.tables)
    assert np.array_equal(np.asarray(out_def.obs), np.asarray(out_exp.obs))
    assert np.array_equal(np.asarray(out_def.reward), np.asarray(out_exp.reward))
    for leaf_a, leaf_b in zip(jax.tree_util.tree_leaves(s1_def), jax.tree_util.tree_leaves(s1_exp), strict=True):
        assert np.array_equal(np.asarray(leaf_a), np.asarray(leaf_b), equal_nan=True)


def test_randomize_team_sizes_varies_ally_and_enemy_counts_within_bounds() -> None:
    """Randomized team sizes vary across lanes, keep controlled agent alive, and spawn >= 1 enemy."""
    spec = _make_ring_combat_map_spec(num_agents=8)
    _, reset_fn, _ = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=16,
        controlled_agent=0,
        num_allies=3,
        num_enemies=4,
        randomize_team_sizes=True,
    )
    jitted_reset = jax.jit(reset_fn)

    all_ally_counts: list[np.ndarray] = []
    all_enemy_counts: list[np.ndarray] = []
    for seed in range(6):
        state, obs = jitted_reset(jax.random.PRNGKey(seed), spec.tables)
        assert bool(jnp.all(jnp.isfinite(obs)))

        alive = np.asarray(state.agents.alive, dtype=np.bool_)
        active = np.asarray(state.agents.active_mask, dtype=np.bool_)
        team = np.asarray(state.agents.team, dtype=np.int8)
        ctrl_team = team[:, 0:1]

        assert np.all(alive[:, 0])
        assert np.all(active[:, 0])

        is_ally = active & alive & (team == ctrl_team) & (team != TEAM_NONE)
        is_ally[:, 0] = False
        is_enemy = active & alive & (team != ctrl_team) & (team != TEAM_NONE)

        ally_counts = np.sum(is_ally, axis=1)
        enemy_counts = np.sum(is_enemy, axis=1)
        assert np.all((ally_counts >= 0) & (ally_counts <= 3))
        assert np.all((enemy_counts >= 1) & (enemy_counts <= 4))
        all_ally_counts.append(ally_counts)
        all_enemy_counts.append(enemy_counts)

    ally_set = set(np.concatenate(all_ally_counts).tolist())
    enemy_set = set(np.concatenate(all_enemy_counts).tolist())
    assert ally_set == {0, 1, 2, 3}
    assert enemy_set == {1, 2, 3, 4}


def test_scatter_enemies_places_enemies_in_distinct_valid_areas_with_consistent_geometry() -> None:
    """Scattered enemies occupy distinct valid walkable areas with consistent pos, area_idx, and view angles."""
    spec = _make_ring_combat_map_spec(num_agents=8, num_areas=8)
    _, reset_fn, _ = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=12,
        controlled_agent=0,
        num_allies=0,
        num_enemies=4,
        aim_jitter_deg=0.0,
        off_axis_prob=0.0,
        occluded_prob=0.5,
        scatter_enemies=True,
    )
    state, obs = jax.jit(reset_fn)(jax.random.PRNGKey(123), spec.tables)
    assert bool(jnp.all(jnp.isfinite(obs)))

    centers = np.asarray(spec.tables.area_centers, dtype=np.float32)
    rects = np.asarray(spec.tables.area_rects, dtype=np.float32)
    pos = np.asarray(state.agents.pos, dtype=np.float32)
    area_idx = np.asarray(state.agents.area_idx, dtype=np.int32)
    yaw = np.asarray(state.agents.yaw, dtype=np.float32)
    pitch = np.asarray(state.agents.pitch, dtype=np.float32)
    alive = np.asarray(state.agents.alive, dtype=np.bool_)
    team = np.asarray(state.agents.team, dtype=np.int8)

    distinct_lane_count = 0
    for b in range(12):
        ctrl_area = int(area_idx[b, 0])
        assert 0 <= ctrl_area < 8
        ctrl_center = centers[ctrl_area]
        enemy_slots = [a for a in range(8) if alive[b, a] and team[b, a] != team[b, 0] and team[b, a] != TEAM_NONE]
        assert len(enemy_slots) == 4

        enemy_areas_b = [int(area_idx[b, a]) for a in enemy_slots]
        if len(set(enemy_areas_b)) >= 2:
            distinct_lane_count += 1

        for a in enemy_slots:
            ea = int(area_idx[b, a])
            assert 0 <= ea < 8
            assert ea != ctrl_area
            # Position lies inside sampled area's rect and matches its floor Z.
            x0, y0, x1, y1 = rects[ea]
            assert x0 <= pos[b, a, 0] <= x1
            assert y0 <= pos[b, a, 1] <= y1
            assert np.isclose(pos[b, a, 2], centers[ea, 2], atol=1e-4)

            # View yaw/pitch point from enemy's own pos toward ctrl_center (aim_jitter_deg=0).
            diff = ctrl_center - pos[b, a]
            dist_xy = max(float(np.hypot(diff[0], diff[1])), 1e-3)
            expected_yaw = float(wrap_yaw(jnp.float32(np.rad2deg(np.arctan2(diff[1], diff[0])))))
            expected_pitch = float(np.clip(np.rad2deg(np.arctan2(diff[2], dist_xy)), -89.0, 89.0))
            yaw_err = abs(float(wrap_yaw(jnp.float32(yaw[b, a] - expected_yaw))))
            assert yaw_err < 1e-3
            assert abs(float(pitch[b, a]) - expected_pitch) < 1e-3

    # With 4 enemies and >=3 candidate areas per lane, almost every lane has >=2 distinct enemy areas.
    assert distinct_lane_count >= 10


def test_contact_delay_holds_unseen_enemies_releases_on_timer_and_engages_early_on_los() -> None:
    """Contact delay forces occluded spawns, holds unseen enemies idle until delay expires, and engages early on LOS."""
    spec = _make_ring_combat_map_spec(num_agents=8, num_areas=8)
    max_delay = 3
    batch_size = 4
    _, reset_fn, step_fn = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=batch_size,
        controlled_agent=0,
        num_allies=0,
        num_enemies=1,
        occluded_prob=0.0,
        auto_reset=False,
        npc_policy=_aggressive_npc_policy,
        max_contact_delay_ticks=max_delay,
    )
    jitted_reset = jax.jit(reset_fn)
    jitted_step = jax.jit(step_fn)

    state0, obs0 = jitted_reset(jax.random.PRNGKey(7), spec.tables)
    assert bool(jnp.all(jnp.isfinite(obs0)))

    # Stratified lane delays for B=4, max_delay=3 are [0, 1, 2, 3].
    # Delayed lanes (1, 2, 3) must spawn enemies in occluded areas (sight_table == False) with no tick-0 LOS.
    sight_tbl = np.asarray(spec.tables.sight_table, dtype=np.bool_)
    area0 = np.asarray(state0.agents.area_idx, dtype=np.int32)
    team0 = np.asarray(state0.agents.team, dtype=np.int8)
    alive0 = np.asarray(state0.agents.alive, dtype=np.bool_)
    sight0 = np.asarray(state0.perception.sight_matrix, dtype=np.bool_)

    enemy_slots_by_lane: list[list[int]] = []
    for b in range(batch_size):
        e_slots = [a for a in range(8) if alive0[b, a] and team0[b, a] != team0[b, 0] and team0[b, a] != TEAM_NONE]
        assert len(e_slots) == 1
        enemy_slots_by_lane.append(e_slots)
        if b > 0:
            for a in e_slots:
                assert not sight_tbl[area0[b, 0], area0[b, a]]
                assert not sight0[b, a, 0]

    # Step 1 (state.tick == 0): lane 0 (delay=0) engages immediately; lanes 1..3 (delay=1..3) stay idle in cover.
    zero_act = jnp.zeros((batch_size, 16), dtype=jnp.float32)
    state1, _ = jitted_step(jax.random.PRNGKey(100), state0, zero_act, spec.tables)
    pos0 = np.asarray(state0.agents.pos, dtype=np.float32)
    pos1 = np.asarray(state1.agents.pos, dtype=np.float32)
    clip0 = np.asarray(state0.agents.weapon.ammo_in_clip, dtype=np.int16)
    clip1 = np.asarray(state1.agents.weapon.ammo_in_clip, dtype=np.int16)

    # Lane 0 (delay=0) enemies moved and/or fired on tick 0.
    e0 = enemy_slots_by_lane[0][0]
    assert float(np.linalg.norm(pos1[0, e0, :2] - pos0[0, e0, :2])) > 0.0 or int(clip1[0, e0]) < int(clip0[0, e0])

    # Lanes 1, 2, 3 (delay > 0, unseen) stayed completely idle on tick 0.
    for b in (1, 2, 3):
        for a in enemy_slots_by_lane[b]:
            assert np.allclose(pos1[b, a], pos0[b, a], atol=1e-5)
            assert int(clip1[b, a]) == int(clip0[b, a])

    # Early LOS test on lane 3 (delay=3, currently at tick=1 < 3):
    # When an enemy on lane 3 sees the controlled agent early, it engages immediately!
    e3 = enemy_slots_by_lane[3][0]
    early_sight = state1.perception.sight_matrix.at[3, e3, 0].set(True)
    state1_early_los = state1._replace(perception=state1.perception._replace(sight_matrix=early_sight))
    state2, _ = jitted_step(jax.random.PRNGKey(101), state1_early_los, zero_act, spec.tables)
    pos2 = np.asarray(state2.agents.pos, dtype=np.float32)
    clip2 = np.asarray(state2.agents.weapon.ammo_in_clip, dtype=np.int16)

    # Lane 1 (delay=1, now tick=1 >= 1) is released by the timer.
    e1 = enemy_slots_by_lane[1][0]
    assert float(np.linalg.norm(pos2[1, e1, :2] - pos1[1, e1, :2])) > 0.0 or int(clip2[1, e1]) < int(clip1[1, e1])

    # Lane 2 (delay=2, tick=1 < 2, still unseen) stays idle.
    for a in enemy_slots_by_lane[2]:
        assert np.allclose(pos2[2, a], pos1[2, a], atol=1e-5)
        assert int(clip2[2, a]) == int(clip1[2, a])

    # Lane 3 (delay=3, tick=1 < 3, but enemy sees controlled agent) engages immediately!
    assert float(np.linalg.norm(pos2[3, e3, :2] - pos1[3, e3, :2])) > 0.0 or int(clip2[3, e3]) < int(clip1[3, e3])

    # Step 3 (tick=2): lane 2 (delay=2) is now released by timer.
    state3, _ = jitted_step(jax.random.PRNGKey(102), state2, zero_act, spec.tables)
    pos3 = np.asarray(state3.agents.pos, dtype=np.float32)
    clip3 = np.asarray(state3.agents.weapon.ammo_in_clip, dtype=np.int16)
    e2 = enemy_slots_by_lane[2][0]
    assert float(np.linalg.norm(pos3[2, e2, :2] - pos2[2, e2, :2])) > 0.0 or int(clip3[2, e2]) < int(clip2[2, e2])


def test_negative_max_contact_delay_ticks_raises() -> None:
    """Negative max_contact_delay_ticks is rejected with ValueError."""
    spec = _make_ring_combat_map_spec()
    with pytest.raises(ValueError, match="max_contact_delay_ticks"):
        make_l0_combat_env_from_map_spec(spec, max_contact_delay_ticks=-1)
