"""Tests for real-map core bridge, pure-JAX scripted tactical policy, and in-process runners."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_stats
from mapgen.sim.core import (
    FLAT_ACTION_DIM,
    MapSpec,
    SimStaticTables,
    default_scripted_params,
    make_level0_env_from_map_spec,
    make_level1_env_from_map_spec,
    make_level2_env_from_map_spec,
    make_scripted_flat_policy,
    make_scripted_sim_policy,
    make_sim_env,
    map_spec_from_simmap,
    map_spec_from_world,
    scripted_sim_action,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    TEAM_INSURGENT,
    TEAM_SECURITY,
)
from mapgen.sim.env_contract import RolloutCarry, rollout_scan
from mapgen.sim.hullfield import CELL, LAYERS, HullField
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.sightfield import SightField


def _corridor_simmap(*, shift_xy: tuple[float, float] = (-512.0, -256.0)) -> SimMap:
    ox, oy = shift_xy
    areas = []
    for i in range(4):
        x0 = ox + i * 160.0
        x1 = x0 + 160.0
        y0 = oy
        y1 = oy + 160.0
        corners = (
            (x0, y0, 0.0),
            (x1, y0, 0.0),
            (x1, y1, 0.0),
            (x0, y1, 0.0),
        )
        areas.append(
            SimArea(
                id=100 + i,
                center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0),
                attributes=0,
                corners=corners,
                place=f"hall_{i}",
            )
        )
    edges = []
    for i in range(3):
        edges.append(SimEdge(source=100 + i, target=101 + i, distance=160.0, seconds=1.0, kind="walk"))
        edges.append(SimEdge(source=101 + i, target=100 + i, distance=160.0, seconds=1.0, kind="walk"))
    sees = {a.id: [b.id for b in areas] for a in areas}
    vis = visibility_matrix([a.id for a in areas], sees)
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[2].center, nav_areas=(102,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(100,)),
            defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=(areas[3].center,), nav_areas=(103,)),
        ),
        SimStage(
            index=1,
            objective=SimObjective(kind="cache", position=areas[3].center, nav_areas=(103,)),
            attacker_spawn=SimZone(name="att2", team=TEAM_SECURITY, spawn_points=(areas[1].center,), nav_areas=(101,)),
            defender_spawn=SimZone(name="def2", team=TEAM_INSURGENT, spawn_points=(areas[3].center,), nav_areas=(103,)),
        ),
    )
    doors = (
        SimDoor(
            entity=42,
            kind="door",
            mins=(ox + 150.0, oy + 40.0, 0.0),
            maxs=(ox + 170.0, oy + 120.0, 96.0),
            opening_mode="touch",
            locked=False,
            closed=True,
            crossings=((100, 101),),
        ),
        SimDoor(
            entity=43,
            kind="breakable",
            mins=(ox + 310.0, oy + 40.0, 0.0),
            maxs=(ox + 330.0, oy + 120.0, 96.0),
            opening_mode="none",
            locked=False,
            closed=True,
            crossings=((101, 102),),
        ),
    )
    return SimMap(
        map_name="test_corridor",
        attacking_team=TEAM_SECURITY,
        areas=tuple(areas),
        edges=tuple(edges),
        visibility=vis,
        stages=stages,
        doors=doors,
    )


def _synthetic_hull_and_sight(
    nx: int = 84, ny: int = 24, origin_xy: tuple[float, float] = (-544.0, -288.0)
) -> tuple[HullField, SightField]:
    floors = np.full((nx, ny, LAYERS), -np.inf, dtype=np.float32)
    free = np.zeros((nx, ny, LAYERS), dtype=np.float32)
    # Border walls (2 cells thick); walkable interior with a small pillar in the middle.
    floors[2 : nx - 2, 2 : ny - 2, 0] = 0.0
    free[2 : nx - 2, 2 : ny - 2, 0] = 128.0
    # Pillar wall: non-walkable.
    floors[40:44, 10:14, 0] = -np.inf
    free[40:44, 10:14, 0] = 0.0
    # Low-cover cell row: solid in word 0 (low z) and open in upper words.
    solid = np.zeros((nx, ny, 2), dtype=np.uint32)
    solid[30:34, 8:16, 0] = np.uint32(0x00000FFF)  # low cover up to ~48 units
    sight = SightField(
        solid=solid,
        origin=np.asarray([origin_xy[0], origin_xy[1], 0.0, CELL], dtype=np.float32),
    )
    hull = HullField(
        origin=np.asarray([origin_xy[0], origin_xy[1]], dtype=np.float32),
        floors=floors,
        free=free,
        sight=sight,
    )
    return hull, sight


def _assert_no_64bit_leaves(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if isinstance(leaf, jax.Array):
            assert leaf.dtype not in (jnp.float64, jnp.int64, jnp.uint64), f"unexpected 64-bit leaf dtype {leaf.dtype}"


def test_map_spec_from_simmap_buckets_shifts_and_paths() -> None:
    sim_map = _corridor_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=16)

    assert isinstance(spec, MapSpec)
    assert spec.map_name == "test_corridor"
    assert spec.valid_area_count == 4
    assert spec.valid_edge_count == 6
    assert spec.valid_door_count == 1
    assert spec.valid_breakable_count == 1
    assert spec.config.caps.areas == 64
    assert spec.config.caps.edges == 256
    assert spec.config.caps.agents == 4
    assert spec.config.caps.rays == 16
    assert spec.tables.hull_sdf_stand is not None
    assert spec.tables.hull_sdf_crouch is not None
    assert spec.tables.hull_sdf_stand.dtype == jnp.float32
    assert spec.tables.hull_sdf_crouch.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(spec.tables.hull_sdf_stand)))
    assert spec.wall_flags.dtype == jnp.bool_
    assert spec.cover_flags.dtype == jnp.bool_
    assert bool(jnp.any(spec.wall_flags))
    assert bool(jnp.any(~spec.wall_flags))
    # Origin shifted so all valid area centers lie in positive local XY.
    centers = np.asarray(spec.tables.area_centers[:4, :2])
    assert np.all(centers > 0.0)
    # Shortest-path next hop from area 0 to area 3 goes through area 1.
    assert int(spec.tables.walk_next[0, 3]) == 1
    assert np.isclose(float(spec.tables.walk_dist[0, 3]), 480.0, atol=1e-2)
    assert int(spec.tables.walk_next[0, 4]) == NO_INDEX
    assert spec.rules.num_stages == 2
    assert spec.rules.stage_is_cache == (False, True)
    _assert_no_64bit_leaves(spec.tables)


def test_map_spec_from_world_uses_hull_sight_and_weapon_stats() -> None:
    sim_map = _corridor_simmap()
    hull, sight = _synthetic_hull_and_sight()
    wdoc = weapon_stats.load()

    spec = map_spec_from_world(
        sim_map,
        hull_field=hull,
        sight_field=sight,
        weapon_stats_doc=wdoc,
        num_agents=4,
        num_rays=16,
    )
    assert isinstance(spec.tables, SimStaticTables)
    assert spec.tables.hull_sdf_stand is not None
    assert spec.tables.sight_grid is not None
    sdf = np.asarray(spec.tables.hull_sdf_stand)
    # Solid border and pillar have negative SDF; open room interior has positive SDF.
    assert sdf[0, 0] < 0.0
    assert sdf[42, 12] < 0.0
    assert sdf[15, 12] > 0.0
    # Low-cover cells from SightField are flagged True.
    assert bool(np.asarray(spec.cover_flags)[31, 10])
    assert not bool(np.asarray(spec.cover_flags)[15, 12])
    # Weapon tables populated with multiple real weapons.
    wt = spec.tables.weapon_tables
    assert int(wt.clip_size.shape[0]) > 1
    _assert_no_64bit_leaves(spec.tables)


def test_scripted_sim_policy_runs_end_to_end_via_rollout_scan() -> None:
    sim_map = _corridor_simmap()
    hull, sight = _synthetic_hull_and_sight()
    spec = map_spec_from_world(sim_map, hull_field=hull, sight_field=sight, num_agents=4, num_rays=16)

    env_spec, reset_fn, step_fn = make_sim_env(spec.tables, spec.config, batch_size=2, rules=spec.rules, max_ticks=60)
    assert env_spec.batch_size == 2
    assert env_spec.num_agents == 4
    policy_fn = make_scripted_sim_policy(spec.config, tables=spec.tables, rules=spec.rules)
    policy_params = default_scripted_params(spec.tables, spec.rules)

    state0, obs0 = reset_fn(jax.random.key(0), spec.tables)
    carry0 = RolloutCarry(env_state=state0, obs=obs0, policy_state=None)
    final_carry, traj = rollout_scan(
        jax.random.key(1),
        carry0,
        policy_params,
        spec.tables,
        step_fn=step_fn,
        policy_fn=policy_fn,
        horizon=12,
    )
    assert traj.obs.shape[:3] == (12, 2, 4)
    assert bool(jnp.all(jnp.isfinite(traj.obs)))
    assert bool(jnp.all(jnp.isfinite(traj.reward)))
    assert int(final_carry.env_state.tick[0]) == 12


def test_scripted_flat_policy_runs_on_l0_l1_l2_map_adapters() -> None:
    sim_map = _corridor_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=16)
    policy_fn = make_scripted_flat_policy(spec.config, tables=spec.tables, rules=spec.rules)
    policy_params = default_scripted_params(spec.tables, spec.rules)

    for maker, stride in (
        (make_level0_env_from_map_spec, 1),
        (make_level1_env_from_map_spec, 2),
        (make_level2_env_from_map_spec, 3),
    ):
        kwargs: dict[str, Any] = {"batch_size": 2, "max_ticks": 30}
        if stride > 1:
            kwargs["decision_stride"] = stride
        env_spec, reset_fn, step_fn = maker(spec, **kwargs)
        assert env_spec.action_spec.shape == (FLAT_ACTION_DIM,)
        state0, obs0 = reset_fn(jax.random.key(2), spec.tables)
        carry0 = RolloutCarry(env_state=state0, obs=obs0, policy_state=None)
        _final_carry, traj = rollout_scan(
            jax.random.key(3),
            carry0,
            policy_params,
            spec.tables,
            step_fn=step_fn,
            policy_fn=policy_fn,
            horizon=4,
        )
        assert traj.obs.shape[:2] == (4, 2)
        assert bool(jnp.all(jnp.isfinite(traj.obs)))


def test_scripted_sim_action_reacts_to_los_empty_clip_and_suppression() -> None:
    sim_map = _corridor_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=16)
    state, _ = sim_reset(jax.random.key(7), spec.tables, spec.config, batch_size=1, rules=spec.rules)

    # Agent 0 sees enemy agent 1 directly ahead with ammo -> fires & aims sights up.
    sight_mat = jnp.array([[[False, True], [False, False]]], dtype=jnp.bool_)
    pos = jnp.array([[[100.0, 100.0, 0.0], [260.0, 100.0, 0.0]]], dtype=jnp.float32)
    agents = state.agents._replace(
        pos=pos,
        yaw=jnp.array([[0.0, 180.0]], dtype=jnp.float32),
        weapon=state.agents.weapon._replace(
            ammo_in_clip=jnp.array([[10, 0]], dtype=jnp.int16),
            ammo_reserve=jnp.array([[60, 60]], dtype=jnp.int16),
        ),
    )
    perc = state.perception._replace(
        sight_matrix=sight_mat,
        suppression=jnp.array([[0.0, 80.0]], dtype=jnp.float32),
    )
    custom_state = state._replace(agents=agents, perception=perc)
    action = scripted_sim_action(
        jax.random.key(8),
        custom_state,
        spec.tables,
        spec.config,
        rules=spec.rules,
    )
    assert bool(action.combat.fire[0, 0])
    assert bool(action.combat.sights_up[0, 0])
    # Agent 1 has empty clip & high suppression -> reloads and crouches for cover.
    assert bool(action.combat.reload[0, 1])
    assert int(action.move.want_stance[0, 1]) == STANCE_CROUCH

    next_state, out = sim_step(
        jax.random.key(9),
        custom_state,
        action,
        spec.tables,
        spec.config,
        rules=spec.rules,
        max_ticks=60,
    )
    assert bool(jnp.all(jnp.isfinite(out.obs)))
    assert int(next_state.tick[0]) == 1


def test_new_core_modules_have_no_control_flow_primitives_or_host_callbacks() -> None:
    root = Path(__file__).resolve().parents[2]
    forbidden_attrs = {"while_loop", "cond", "io_callback", "pure_callback", "debug"}
    for rel in ("src/mapgen/sim/core/map_bridge.py", "src/mapgen/sim/core/scripted_policy.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"), filename=rel)
        found = [
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs
        ]
        assert found == [], f"Unexpected forbidden JAX primitives in {rel}: {found}"
