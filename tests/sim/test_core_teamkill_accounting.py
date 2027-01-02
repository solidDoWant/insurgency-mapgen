"""Unit tests verifying friendly-fire and teamkill accounting across ballistics, explosives, rewards, and exams."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import (
    DEFAULT_DENSE_SHAPING,
    FLAT_ACTION_DIM,
    FLAT_FIRE_IDX,
    DenseRewardShaping,
    compute_dense_step_shaping,
    compute_dense_step_shaping_per_agent,
)
from mapgen.sim.core.ballistics import (
    BallisticsTables,
    CombatAction,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.exams import (
    CoreExamConfig,
    CoreExamMetrics,
    _aggregate_exam_metrics,
    evaluate_policy_on_map,
)
from mapgen.sim.core.explosives import (
    ORD_FRAG,
    ORD_NONE,
    OrdnanceAction,
    default_explosives_tables,
    step_explosives,
)
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.movement import idle_move_action
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    bucket_caps_for,
    init_empty_state,
)
from mapgen.sim.core.step import SimAction, idle_sim_action, obs_dim, sim_step
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_rnn import GRUCellBlock
from mapgen.sim.rl_trainer_core import ActorCriticParams

_FORBIDDEN_64BIT_DTYPES = (np.dtype("float64"), np.dtype("int64"), np.dtype("uint64"))


def _assert_no_64bit(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if isinstance(leaf, jax.Array):
            assert np.dtype(leaf.dtype) not in _FORBIDDEN_64BIT_DTYPES


def _pitch_to_z(eye_z: float, target_z: float, dist_xy: float) -> float:
    return math.degrees(math.atan2(target_z - eye_z, dist_xy))


def _zero_combat_action(batch_size: int, num_agents: int) -> CombatAction:
    return CombatAction(
        fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        switch_slot=jnp.full((batch_size, num_agents), -1, dtype=jnp.int8),
        sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )


def _zero_ordnance_action(batch_size: int, num_agents: int) -> OrdnanceAction:
    return OrdnanceAction(
        throw_kind=jnp.full((batch_size, num_agents), ORD_NONE, dtype=jnp.int8),
        throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
    )


def _make_tables(
    caps: BucketCaps,
    *,
    wt: BallisticsTables | None = None,
    sight_all: bool = True,
    area1_x: float = 200.0,
) -> SimStaticTables:
    n_areas = caps.areas
    n_edges = caps.edges
    centers = jnp.zeros((n_areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([area1_x, 0.0, 0.0], dtype=jnp.float32))
    rects = jnp.zeros((n_areas, 4), dtype=jnp.float32)
    rects = rects.at[0].set(jnp.asarray([-500.0, -500.0, 500.0, 500.0], dtype=jnp.float32))
    rects = rects.at[1].set(jnp.asarray([area1_x - 500.0, -500.0, area1_x + 500.0, 500.0], dtype=jnp.float32))
    if sight_all:
        sight = jnp.ones((n_areas, n_areas), dtype=jnp.bool_)
    else:
        sight = jnp.zeros((n_areas, n_areas), dtype=jnp.bool_).at[0, 0].set(True).at[1, 1].set(True)
    walk_dist = jnp.full((n_areas, n_areas), jnp.inf, dtype=jnp.float32)
    walk_dist = walk_dist.at[0, 0].set(0.0).at[1, 1].set(0.0).at[0, 1].set(area1_x).at[1, 0].set(area1_x)
    walk_next = jnp.full((n_areas, n_areas), -1, dtype=jnp.int32)
    walk_next = walk_next.at[0, 0].set(0).at[1, 1].set(1).at[0, 1].set(1).at[1, 0].set(0)
    return SimStaticTables(
        area_centers=centers,
        area_rects=rects,
        area_heights=jnp.zeros((n_areas,), dtype=jnp.float32),
        edge_src=jnp.zeros((n_edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((n_edges,), dtype=jnp.int32),
        edge_flags=jnp.ones((n_edges,), dtype=jnp.int16),
        walk_dist=walk_dist,
        walk_next=walk_next,
        sight_table=sight,
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        objective_zones=jnp.asarray([[5000.0, 5000.0, 0.0, 100.0, 0.0]], dtype=jnp.float32),
        weapon_tables=default_ballistics_tables() if wt is None else wt,
        explosive_tables=default_explosives_tables(),
    )


def _setup_two_agent_state(
    *,
    target_team: int,
    target_hp: float = 20.0,
) -> tuple[SimState, SimConfig, SimStaticTables]:
    caps = bucket_caps_for(areas=2, edges=2, agents=4, rays=0)
    config = SimConfig(caps=caps, enable_rays=False, enable_explosives=True)
    state = init_empty_state(jax.random.PRNGKey(0), batch_size=1, caps=caps)

    pos = jnp.zeros((1, 4, 3), dtype=jnp.float32)
    pos = pos.at[:, 0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[:, 1].set(jnp.asarray([200.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[:, 2].set(jnp.asarray([1000.0, 1000.0, 0.0], dtype=jnp.float32))
    pos = pos.at[:, 3].set(jnp.asarray([-1000.0, -1000.0, 0.0], dtype=jnp.float32))

    # Aim agent 0 straight at agent 1's head/chest (exact zero spread).
    aim_pitch = _pitch_to_z(64.0, 45.0, 200.0)
    pitch = jnp.zeros((1, 4), dtype=jnp.float32).at[:, 0].set(aim_pitch)
    yaw = jnp.zeros((1, 4), dtype=jnp.float32)

    health = jnp.asarray([[100.0, target_hp, 100.0, 100.0]], dtype=jnp.float32)
    alive = jnp.asarray([[True, True, False, False]], dtype=jnp.bool_)
    active = jnp.asarray([[True, True, False, False]], dtype=jnp.bool_)
    team = jnp.asarray([[TEAM_SECURITY, target_team, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8)

    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([100.0], dtype=jnp.float32),
        min_damage=jnp.asarray([100.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(0.25, dtype=jnp.float32),
    )
    weapon = state.agents.weapon._replace(
        weapon_id=jnp.zeros((1, 4), dtype=jnp.int32),
        ammo_in_clip=jnp.full((1, 4), 30, dtype=jnp.int16),
        ammo_reserve=jnp.full((1, 4), 120, dtype=jnp.int16),
        spread=jnp.zeros((1, 4), dtype=jnp.float32),
    )
    agents = state.agents._replace(
        pos=pos,
        area_idx=jnp.zeros((1, 4), dtype=jnp.int32),
        yaw=yaw,
        pitch=pitch,
        health=health,
        alive=alive,
        active_mask=active,
        team=team,
        weapon=weapon,
    )
    sight = jnp.zeros((1, 4, 4), dtype=jnp.bool_).at[:, 0, 1].set(True).at[:, 1, 0].set(True)
    perc = state.perception._replace(sight_matrix=sight)
    tables = _make_tables(caps, wt=wt)
    return state._replace(agents=agents, perception=perc), config, tables


def test_shooting_teammate_counts_teamkill_not_enemy_kill_and_penalizes_reward() -> None:
    state, config, tables = _setup_two_agent_state(target_team=TEAM_SECURITY, target_hp=20.0)
    fire_act = _zero_combat_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))

    combat_out = step_ballistics(jax.random.PRNGKey(1), state.agents, state.perception, fire_act, tables, config)
    _assert_no_64bit(combat_out)
    assert int(combat_out.kills[0, 0]) == 0
    assert float(combat_out.damage_dealt[0, 0]) == 0.0
    assert int(combat_out.team_kills[0, 0]) == 1
    assert float(combat_out.team_damage[0, 0]) == 25.0
    assert int(combat_out.deaths[0, 1]) == 1
    assert bool(combat_out.agents.alive[0, 1]) is False

    sim_act = SimAction(
        move=idle_move_action(1, 4),
        combat=fire_act,
        ordnance=_zero_ordnance_action(1, 4),
    )
    next_state, step_out = sim_step(jax.random.PRNGKey(2), state, sim_act, tables, config)
    _assert_no_64bit(step_out)
    assert int(step_out.info["kills"][0, 0]) == 0
    assert float(step_out.info["damage_dealt"][0, 0]) == 0.0
    assert int(step_out.info["team_kills"][0, 0]) == 1
    assert float(step_out.info["team_damage"][0, 0]) == 25.0

    dense_single = compute_dense_step_shaping(
        state,
        next_state,
        step_out.info,
        controlled_agent=0,
        attacking_team=TEAM_SECURITY,
        shaping=DEFAULT_DENSE_SHAPING,
    )
    dense_per_agent = compute_dense_step_shaping_per_agent(
        state,
        next_state,
        step_out.info,
        attacking_team=TEAM_SECURITY,
        shaping=DEFAULT_DENSE_SHAPING,
    )
    expected_penalty = (
        DEFAULT_DENSE_SHAPING.team_damage_penalty * 25.0
        + DEFAULT_DENSE_SHAPING.team_kill_penalty * 1.0
        - DEFAULT_DENSE_SHAPING.ammo_round_cost * 1.0
    )
    assert float(dense_single[0]) < 0.0
    assert float(dense_single[0]) == pytest.approx(expected_penalty, abs=1e-5)
    assert float(dense_per_agent[0, 0]) < 0.0
    assert float(dense_per_agent[0, 0]) == pytest.approx(expected_penalty, abs=1e-5)


def test_shooting_enemy_counts_enemy_kill_and_rewards_positively() -> None:
    state, config, tables = _setup_two_agent_state(target_team=TEAM_INSURGENT, target_hp=50.0)
    fire_act = _zero_combat_action(1, 4)._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))

    combat_out = step_ballistics(jax.random.PRNGKey(3), state.agents, state.perception, fire_act, tables, config)
    _assert_no_64bit(combat_out)
    assert int(combat_out.kills[0, 0]) == 1
    assert float(combat_out.damage_dealt[0, 0]) == 100.0
    assert int(combat_out.team_kills[0, 0]) == 0
    assert float(combat_out.team_damage[0, 0]) == 0.0

    sim_act = SimAction(
        move=idle_move_action(1, 4),
        combat=fire_act,
        ordnance=_zero_ordnance_action(1, 4),
    )
    next_state, step_out = sim_step(jax.random.PRNGKey(4), state, sim_act, tables, config)
    assert int(step_out.info["kills"][0, 0]) == 1
    assert float(step_out.info["damage_dealt"][0, 0]) == 100.0
    assert int(step_out.info["team_kills"][0, 0]) == 0
    assert float(step_out.info["team_damage"][0, 0]) == 0.0

    dense_single = compute_dense_step_shaping(
        state,
        next_state,
        step_out.info,
        controlled_agent=0,
        attacking_team=TEAM_SECURITY,
        shaping=DEFAULT_DENSE_SHAPING,
    )
    dense_per_agent = compute_dense_step_shaping_per_agent(
        state,
        next_state,
        step_out.info,
        attacking_team=TEAM_SECURITY,
        shaping=DEFAULT_DENSE_SHAPING,
    )
    expected_reward = (
        DEFAULT_DENSE_SHAPING.damage_scale * 100.0
        + DEFAULT_DENSE_SHAPING.kill_reward * 1.0
        - DEFAULT_DENSE_SHAPING.ammo_round_cost * 1.0
    )
    assert float(dense_single[0]) > 0.0
    assert float(dense_single[0]) == pytest.approx(expected_reward, abs=1e-5)
    assert float(dense_per_agent[0, 0]) > 0.0
    assert float(dense_per_agent[0, 0]) == pytest.approx(expected_reward, abs=1e-5)


def test_mixed_enemy_and_teammate_damage_kill_attribution() -> None:
    """Highest damager receives either enemy kill or team kill without double-counting."""
    caps = bucket_caps_for(areas=2, edges=2, agents=4, rays=0)
    config = SimConfig(caps=caps, enable_rays=False, enable_explosives=False)
    state = init_empty_state(jax.random.PRNGKey(5), batch_size=1, caps=caps)

    # Agent 0 (Security) and Agent 2 (Insurgent) both shoot Agent 1 (Security) at (200, 0, 0).
    pos = jnp.asarray(
        [[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0], [400.0, 0.0, 0.0], [1000.0, 1000.0, 0.0]]],
        dtype=jnp.float32,
    )
    chest_pitch = _pitch_to_z(64.0, 45.0, 200.0)
    yaw = jnp.asarray([[0.0, 0.0, 180.0, 0.0]], dtype=jnp.float32)
    pitch = jnp.asarray([[chest_pitch, 0.0, chest_pitch, 0.0]], dtype=jnp.float32)

    # Weapon 0 deals 80 base dmg; friendly fire scale 0.25 -> teammate deals 20, enemy deals 80.
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([80.0], dtype=jnp.float32),
        min_damage=jnp.asarray([80.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(0.25, dtype=jnp.float32),
    )
    weapon = state.agents.weapon._replace(
        weapon_id=jnp.zeros((1, 4), dtype=jnp.int32),
        ammo_in_clip=jnp.full((1, 4), 30, dtype=jnp.int16),
        ammo_reserve=jnp.full((1, 4), 120, dtype=jnp.int16),
        spread=jnp.zeros((1, 4), dtype=jnp.float32),
    )
    agents = state.agents._replace(
        pos=pos,
        area_idx=jnp.zeros((1, 4), dtype=jnp.int32),
        yaw=yaw,
        pitch=pitch,
        health=jnp.asarray([[100.0, 90.0, 100.0, 100.0]], dtype=jnp.float32),
        alive=jnp.asarray([[True, True, True, False]], dtype=jnp.bool_),
        active_mask=jnp.asarray([[True, True, True, False]], dtype=jnp.bool_),
        team=jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8),
        weapon=weapon,
    )
    sight = jnp.zeros((1, 4, 4), dtype=jnp.bool_).at[:, 0, 1].set(True).at[:, 2, 1].set(True)
    perc = state.perception._replace(sight_matrix=sight)
    act = _zero_combat_action(1, 4)._replace(fire=jnp.asarray([[True, False, True, False]], dtype=jnp.bool_))

    out = step_ballistics(jax.random.PRNGKey(6), agents, perc, act, _make_tables(caps, wt=wt), config)
    assert int(out.deaths[0, 1]) == 1
    # Enemy dealt 80 vs teammate 20 -> enemy gets the kill, teammate gets team_damage only.
    assert int(out.kills[0, 2]) == 1
    assert int(out.kills[0, 0]) == 0
    assert int(out.team_kills[0, 0]) == 0
    assert float(out.team_damage[0, 0]) == 20.0
    assert float(out.damage_dealt[0, 0]) == 0.0
    assert float(out.damage_dealt[0, 2]) == 80.0

    # Now teammate headshots (4x -> 80 FF dmg) while enemy hits chest with 40 dmg weapon -> teammate is highest damager.
    head_pitch = _pitch_to_z(64.0, 68.0, 200.0)
    wt_two = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([30, 30], dtype=jnp.int16),
        fire_interval=jnp.asarray([0.1, 0.1], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([2.0, 2.0], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([2.5, 2.5], dtype=jnp.float32),
        draw_time=jnp.asarray([0.5, 0.5], dtype=jnp.float32),
        sights_time=jnp.asarray([0.2, 0.2], dtype=jnp.float32),
        base_damage=jnp.asarray([80.0, 40.0], dtype=jnp.float32),
        min_damage=jnp.asarray([80.0, 40.0], dtype=jnp.float32),
        falloff_start=jnp.asarray([500.0, 500.0], dtype=jnp.float32),
        falloff_end=jnp.asarray([2500.0, 2500.0], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 4.0, 0.7], [1.0, 4.0, 0.7]], dtype=jnp.float32),
        penetration_power=jnp.asarray([100.0, 100.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([6.0, 6.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        spread_recover_rate=jnp.asarray([0.1, 0.1], dtype=jnp.float32),
        suppression_increment=jnp.asarray([35.0, 35.0], dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(0.25, dtype=jnp.float32),
        closed_bolt=jnp.asarray([True, True], dtype=jnp.bool_),
        single_round=jnp.asarray([False, False], dtype=jnp.bool_),
        is_shotgun=jnp.asarray([False, False], dtype=jnp.bool_),
        can_reload_crawl=jnp.asarray([False, False], dtype=jnp.bool_),
        can_reload_sprint=jnp.asarray([False, False], dtype=jnp.bool_),
        can_reload_jump=jnp.asarray([False, False], dtype=jnp.bool_),
        recoil_aim_punch=jnp.asarray([0.5, 0.5], dtype=jnp.float32),
        recoil_base_scale=jnp.asarray([1.0, 1.0], dtype=jnp.float32),
        recoil_move_scale=jnp.asarray([1.0, 1.0], dtype=jnp.float32),
        recoil_stand_scale=jnp.asarray([1.0, 1.0], dtype=jnp.float32),
        recoil_crouch_scale=jnp.asarray([0.75, 0.75], dtype=jnp.float32),
        recoil_prone_scale=jnp.asarray([0.4, 0.4], dtype=jnp.float32),
        recoil_max_scale=jnp.asarray([2.0, 2.0], dtype=jnp.float32),
        recoil_bipod_scale=jnp.asarray([0.35, 0.35], dtype=jnp.float32),
    )
    agents_ff_lead = agents._replace(
        pitch=jnp.asarray([[head_pitch, 0.0, chest_pitch, 0.0]], dtype=jnp.float32),
        weapon=weapon._replace(weapon_id=jnp.asarray([[0, 0, 1, 0]], dtype=jnp.int32)),
    )
    out_ff = step_ballistics(jax.random.PRNGKey(7), agents_ff_lead, perc, act, _make_tables(caps, wt=wt_two), config)
    assert int(out_ff.deaths[0, 1]) == 1
    assert int(out_ff.team_kills[0, 0]) == 1
    assert int(out_ff.kills[0, 0]) == 0
    assert int(out_ff.kills[0, 2]) == 0
    assert float(out_ff.team_damage[0, 0]) == 80.0
    assert float(out_ff.damage_dealt[0, 2]) == 40.0


def test_explosives_blast_separates_teamkills_enemy_kills_and_self_kills() -> None:
    caps = bucket_caps_for(areas=2, edges=2, agents=4, rays=0)
    config = SimConfig(caps=caps, enable_rays=False, enable_explosives=True)
    tables = _make_tables(caps)
    state = init_empty_state(jax.random.PRNGKey(10), batch_size=1, caps=caps)

    # Agent 0 (owner, Security) detonates a frag right next to Agent 1 (teammate, 30 HP) and Agent 2 (enemy, 50 HP),
    # while Agent 0 itself is far away.
    pos = jnp.asarray(
        [[[1000.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [2000.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    agents = state.agents._replace(
        pos=pos,
        health=jnp.asarray([[100.0, 30.0, 50.0, 100.0]], dtype=jnp.float32),
        alive=jnp.asarray([[True, True, True, False]], dtype=jnp.bool_),
        active_mask=jnp.asarray([[True, True, True, False]], dtype=jnp.bool_),
        team=jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8),
    )
    world = state.world._replace(
        ordnance_active=state.world.ordnance_active.at[0, 0].set(True),
        ordnance_pos=state.world.ordnance_pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
        ordnance_vel=state.world.ordnance_vel.at[0, 0].set(jnp.zeros((3,), dtype=jnp.float32)),
        ordnance_kind=state.world.ordnance_kind.at[0, 0].set(jnp.int8(ORD_FRAG)),
        ordnance_fuse=state.world.ordnance_fuse.at[0, 0].set(jnp.int16(1)),
        ordnance_owner=state.world.ordnance_owner.at[0, 0].set(jnp.int16(0)),
    )

    expl_out = step_explosives(
        jax.random.PRNGKey(11),
        agents,
        state.perception,
        world,
        _zero_ordnance_action(1, 4),
        tables,
        config,
    )
    _assert_no_64bit(expl_out)
    assert bool(expl_out.agents.alive[0, 1]) is False
    assert bool(expl_out.agents.alive[0, 2]) is False
    assert int(expl_out.kills[0, 0]) == 1
    assert int(expl_out.team_kills[0, 0]) == 1
    assert float(expl_out.damage_dealt[0, 0]) > 100.0
    assert float(expl_out.team_damage[0, 0]) > 30.0

    # Verify sim_step exposes explosive teamkill/enemy kill counts cleanly.
    full_state = state._replace(agents=agents, world=world)
    _, step_out = sim_step(jax.random.PRNGKey(12), full_state, idle_sim_action(1, 4), tables, config)
    assert int(step_out.info["kills"][0, 0]) == 1
    assert int(step_out.info["team_kills"][0, 0]) == 1
    assert float(step_out.info["damage_dealt"][0, 0]) > 100.0
    assert float(step_out.info["team_damage"][0, 0]) > 30.0

    # Self-blast kills the owner without counting as an enemy kill or a team kill.
    self_agents = agents._replace(
        pos=pos.at[0, 0]
        .set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
        .at[0, 1]
        .set(jnp.asarray([1000.0, 0.0, 0.0], dtype=jnp.float32))
        .at[0, 2]
        .set(jnp.asarray([1000.0, 0.0, 0.0], dtype=jnp.float32)),
        health=jnp.asarray([[50.0, 100.0, 100.0, 100.0]], dtype=jnp.float32),
    )
    self_out = step_explosives(
        jax.random.PRNGKey(13),
        self_agents,
        state.perception,
        world,
        _zero_ordnance_action(1, 4),
        tables,
        config,
    )
    assert bool(self_out.agents.alive[0, 0]) is False
    assert int(self_out.kills[0, 0]) == 0
    assert int(self_out.team_kills[0, 0]) == 0
    assert float(self_out.damage_dealt[0, 0]) == 0.0
    assert float(self_out.team_damage[0, 0]) == 0.0


def test_dense_reward_shaping_validates_team_penalties() -> None:
    zero_pen = DenseRewardShaping(team_damage_penalty=0.0, team_kill_penalty=0.0)
    assert zero_pen.team_damage_penalty == 0.0
    assert zero_pen.team_kill_penalty == 0.0

    with pytest.raises(ValueError, match="team_damage_penalty"):
        DenseRewardShaping(team_damage_penalty=0.001)
    with pytest.raises(ValueError, match="team_kill_penalty"):
        DenseRewardShaping(team_kill_penalty=0.1)


def _make_always_fire_policy(obs_width: int, *, hidden_dim: int = 8) -> LoadedCorePolicy:
    """Build a minimal deterministic policy whose output fires straight ahead with zero view turn."""
    gru = GRUCellBlock(hidden_size=hidden_dim)
    gru_params = gru.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, hidden_dim), dtype=jnp.float32),
        jnp.zeros((1, hidden_dim), dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.bool_),
    )
    # Tanh-Gaussian mode applies tanh(pi_raw); FLAT_FIRE_IDX is fire (> 0.0 fires).
    pi_b = jnp.zeros((FLAT_ACTION_DIM,), dtype=jnp.float32).at[FLAT_FIRE_IDX].set(5.0)
    params = ActorCriticParams(
        enc_w1=jnp.zeros((obs_width, hidden_dim), dtype=jnp.float32),
        enc_b1=jnp.zeros((hidden_dim,), dtype=jnp.float32),
        enc_w2=jnp.zeros((hidden_dim, hidden_dim), dtype=jnp.float32),
        enc_b2=jnp.zeros((hidden_dim,), dtype=jnp.float32),
        gru=gru_params,
        pi_w=jnp.zeros((hidden_dim, FLAT_ACTION_DIM), dtype=jnp.float32),
        pi_b=pi_b,
        pi_log_std=jnp.zeros((FLAT_ACTION_DIM,), dtype=jnp.float32),
        v_w=jnp.zeros((hidden_dim, 1), dtype=jnp.float32),
        v_b=jnp.zeros((1,), dtype=jnp.float32),
    )
    return LoadedCorePolicy(
        params=params,
        obs_norm=init_running_stats((obs_width,)),
        popart_state=init_popart(),
        meta={
            "obs_dim": obs_width,
            "action_dim": FLAT_ACTION_DIM,
            "level": "level0",
            "config": {"use_obs_norm": False, "action_dist": "tanh_gaussian", "decision_stride": 1},
        },
        act_fn=lambda obs, h, d: (
            jnp.zeros((obs.shape[0], FLAT_ACTION_DIM), dtype=jnp.float32),
            h,
            jnp.zeros((obs.shape[0],), dtype=jnp.float32),
        ),
    )


def test_exam_rollout_reports_team_kills_separately_from_enemy_kills() -> None:
    """Exam rollout tracks team_kills_per_episode separately and keeps kills_per_episode enemy-only."""
    caps = bucket_caps_for(areas=2, edges=2, agents=4, rays=0)
    # Place attacker spawn at (0, 0, 0) and defender spawn far away at (3000, 0, 0) with sight disabled between
    # area 0 and area 1, so attackers can only see and shoot their own spawn teammates!
    wt = default_ballistics_tables()._replace(
        base_damage=jnp.asarray([400.0], dtype=jnp.float32),
        min_damage=jnp.asarray([400.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(1.0, dtype=jnp.float32),
        friendly_fire_spawn_scale=jnp.asarray(1.0, dtype=jnp.float32),
    )
    spawn_points = jnp.asarray(
        [[[[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]], [[3000.0, 0.0, 0.0], [3060.0, 0.0, 0.0]]]],
        dtype=jnp.float32,
    )
    tables = _make_tables(caps, wt=wt, sight_all=False, area1_x=3000.0)._replace(spawn_points=spawn_points)
    config = SimConfig(caps=caps, enable_rays=False, enable_explosives=False)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=20, attacking_team=TEAM_SECURITY)
    map_spec = MapSpec(
        map_name="tk_exam_test",
        tables=tables,
        config=config,
        rules=rules,
        origin_xy=jnp.zeros((2,), dtype=jnp.float32),
        cell_size=16.0,
        wall_flags=jnp.zeros((2, 2), dtype=jnp.bool_),
        cover_flags=jnp.zeros((2, 2), dtype=jnp.bool_),
        valid_area_count=2,
        valid_edge_count=0,
        valid_door_count=0,
        valid_breakable_count=0,
    )

    policy = _make_always_fire_policy(obs_dim(caps))
    metrics = evaluate_policy_on_map(
        map_spec,
        policy,
        cfg=CoreExamConfig(episodes_per_map=8, max_ticks=6, seed=7),
        mode="policy",
        control_full_team=True,
    )
    assert metrics.kills_per_episode == 0.0
    assert metrics.damage_dealt_per_episode == 0.0
    assert metrics.team_kills_per_episode > 0.0

    agg = _aggregate_exam_metrics(
        [
            CoreExamMetrics(
                win_rate=0.0,
                mean_reward=-1.0,
                kills_per_episode=1.0,
                deaths_per_episode=1.0,
                lives_ratio=1.0,
                objectives_per_round=0.0,
                damage_dealt_per_episode=100.0,
                episodes=2,
                team_kills_per_episode=0.5,
            ),
            CoreExamMetrics(
                win_rate=0.0,
                mean_reward=-1.0,
                kills_per_episode=3.0,
                deaths_per_episode=1.0,
                lives_ratio=3.0,
                objectives_per_round=0.0,
                damage_dealt_per_episode=300.0,
                episodes=2,
                team_kills_per_episode=1.5,
            ),
        ]
    )
    assert agg.team_kills_per_episode == pytest.approx(1.0)
