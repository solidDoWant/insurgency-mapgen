"""Tests for real-map core bridge, pure-JAX scripted tactical policy, and in-process runners."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
from mapgen.sim.core.calibrator import load_map_specs_from_cache
from mapgen.sim.core.map_bridge import (
    _collect_nav_target_indices,
    _compute_walk_matrices,
    _extract_hull_grids,
    _rasterize_areas_grid,
    _zone_center,
    load_blocked_links_sidecar,
)
from mapgen.sim.core.movement import idle_move_action, step_movement
from mapgen.sim.core.state import (
    NO_INDEX,
    OUTCOME_ATTACK_WIN,
    STANCE_CROUCH,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    lookup_walk_dist,
    lookup_walk_next,
)
from mapgen.sim.env_contract import RolloutCarry, rollout_scan
from mapgen.sim.hullfield import CELL, LAYERS, STEP_HEIGHT, HullField
from mapgen.sim.map import (
    SimArea,
    SimDoor,
    SimEdge,
    SimMap,
    SimObjective,
    SimStage,
    SimZone,
    visibility_matrix,
    write_sim_map,
)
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
    # Border walls and walkable interior with a 6x6 pillar.
    floors[3 : nx - 3, 3 : ny - 3, 0] = 0.0
    free[3 : nx - 3, 3 : ny - 3, 0] = 128.0
    # Pillar wall: non-walkable.
    floors[39:45, 9:15, 0] = -np.inf
    free[39:45, 9:15, 0] = 0.0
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


def test_directed_asymmetric_walk_matrices_and_duplicate_edges() -> None:
    # Directed chain 0 -> 1 -> 2 with no reverse edges, plus a slower parallel edge 0 -> 1.
    edge_src = np.asarray([0, 0, 1], dtype=np.int32)
    edge_dst = np.asarray([1, 1, 2], dtype=np.int32)
    edge_dist = np.asarray([50.0, 10.0, 20.0], dtype=np.float32)

    walk_next, walk_dist = _compute_walk_matrices(
        num_areas=3,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_dist=edge_dist,
        area_cap=4,
        max_all_pairs_areas=16,
    )
    assert int(walk_next[0, 2]) == 1
    assert int(walk_next[1, 2]) == 2
    assert int(walk_next[2, 2]) == 2
    assert np.isclose(float(walk_dist[0, 2]), 30.0, atol=1e-3)
    assert np.isclose(float(walk_dist[0, 1]), 10.0, atol=1e-3)
    # Reverse direction does not exist.
    assert int(walk_next[2, 0]) == NO_INDEX
    assert int(walk_next[1, 0]) == NO_INDEX
    assert np.isinf(float(walk_dist[2, 0]))


def test_large_map_multihop_walk_routing_targets_objectives_and_spawns() -> None:
    num_areas = 300
    areas = []
    for i in range(num_areas):
        x0 = i * 100.0
        x1 = x0 + 100.0
        corners = ((x0, 0.0, 0.0), (x1, 0.0, 0.0), (x1, 100.0, 0.0), (x0, 100.0, 0.0))
        areas.append(
            SimArea(
                id=i,
                center=(x0 + 50.0, 50.0, 0.0),
                attributes=0,
                corners=corners,
                place=f"cell_{i}",
            )
        )
    # One-way forward edges 0 -> 1 -> ... -> 299 plus a reverse branch 200 -> 199 -> ... -> 100.
    edges = [SimEdge(source=i, target=i + 1, distance=100.0, seconds=1.0, kind="walk") for i in range(num_areas - 1)]
    edges.extend(SimEdge(source=i, target=i - 1, distance=100.0, seconds=1.0, kind="walk") for i in range(200, 100, -1))
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[150].center, nav_areas=(150,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(0,)),
            defender_spawn=SimZone(
                name="def", team=TEAM_INSURGENT, spawn_points=(areas[290].center,), nav_areas=(290,)
            ),
        ),
        SimStage(
            index=1,
            objective=SimObjective(kind="cache", position=areas[280].center, nav_areas=(280,)),
            attacker_spawn=SimZone(
                name="att2", team=TEAM_SECURITY, spawn_points=(areas[100].center,), nav_areas=(100,)
            ),
            defender_spawn=SimZone(
                name="def2", team=TEAM_INSURGENT, spawn_points=(areas[295].center,), nav_areas=(295,)
            ),
        ),
    )
    sim_map = SimMap(
        map_name="test_large_chain",
        attacking_team=TEAM_SECURITY,
        areas=tuple(areas),
        edges=tuple(edges),
        visibility=np.zeros((num_areas, (num_areas + 7) // 8), dtype=np.uint8),
        stages=stages,
    )

    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, max_all_pairs_areas=256)
    assert spec.tables.walk_target_col is not None
    walk_cols = int(spec.tables.walk_next.shape[-1])
    assert spec.tables.walk_next.shape == (512, walk_cols)
    assert spec.tables.walk_dist.shape == (512, walk_cols)
    assert walk_cols <= 512

    def _wn(src: int, dst: int) -> int:
        return int(lookup_walk_next(spec.tables, jnp.int32(src), jnp.int32(dst)))

    def _wd(src: int, dst: int) -> float:
        return float(lookup_walk_dist(spec.tables, jnp.int32(src), jnp.int32(dst)))

    # Multi-hop route from spawn 0 to stage-0 objective 150 and stage-1 cache 280.
    assert _wn(0, 150) == 1
    assert np.isclose(_wd(0, 150), 15000.0, atol=1e-1)
    assert _wn(0, 280) == 1
    assert np.isclose(_wd(0, 280), 28000.0, atol=1e-1)
    # Asymmetric reverse route exists from 200 back to spawn 100, but not from 250 back to 0.
    assert _wn(200, 100) == 199
    assert np.isclose(_wd(200, 100), 10000.0, atol=1e-1)
    assert _wn(250, 0) == NO_INDEX
    assert np.isinf(_wd(250, 0))
    # Diagonal entries remain self-routed with zero distance.
    assert _wn(150, 150) == 150
    assert _wd(150, 150) == 0.0
    _assert_no_64bit_leaves(spec.tables)


def test_zone_center_snaps_to_walkable_spawn_and_fallbacks() -> None:
    # 30x10 grid with a solid wall band at x in [10, 20) separating two rooms.
    cell_size = 10.0
    floor_grid = np.full((30, 10), np.float32(np.nan), dtype=np.float32)
    floor_grid[0:10, :] = np.float32(0.0)
    floor_grid[20:30, :] = np.float32(0.0)
    origin_xy = np.asarray([100.0, 200.0], dtype=np.float32)
    origin_shift = origin_xy.copy()
    centers_shifted = np.asarray([[50.0, 50.0, 0.0], [250.0, 50.0, 0.0]], dtype=np.float32)
    area_map = {1: 0, 2: 1}
    fallback = np.asarray([50.0, 50.0, 0.0], dtype=np.float32)

    # Mean of (150, 250) and (350, 250) is (250, 250), inside the solid wall band.
    pts = [(150.0, 250.0, 0.0), (350.0, 250.0, 0.0)]
    snapped = _zone_center(
        pts,
        (1, 2),
        area_map,
        centers_shifted,
        origin_shift=origin_shift,
        fallback=fallback,
        floor_grid=floor_grid,
        origin_xy=origin_xy,
        cell_size=cell_size,
    )
    # Must pick one of the actual walkable shifted spawn points rather than the wall midpoint (150, 50).
    assert np.allclose(snapped, [50.0, 50.0, 0.0]) or np.allclose(snapped, [250.0, 50.0, 0.0])

    # If all raw spawn points are inside the wall, fall back to nearest walkable nav area center.
    wall_pts = [(240.0, 250.0, 0.0), (260.0, 250.0, 0.0)]
    snapped_nav = _zone_center(
        wall_pts,
        (1, 2),
        area_map,
        centers_shifted,
        origin_shift=origin_shift,
        fallback=fallback,
        floor_grid=floor_grid,
        origin_xy=origin_xy,
        cell_size=cell_size,
    )
    assert np.allclose(snapped_nav, [50.0, 50.0, 0.0]) or np.allclose(snapped_nav, [250.0, 50.0, 0.0])

    # Without a floor grid, pure-point mean fallback is preserved.
    no_grid = _zone_center(
        pts,
        (1, 2),
        area_map,
        centers_shifted,
        origin_shift=origin_shift,
        fallback=fallback,
        floor_grid=None,
    )
    assert np.allclose(no_grid, [150.0, 50.0, 0.0])


def test_scripted_sim_action_destroys_cache_and_wins_two_stage_map() -> None:
    # Build a 2-stage map: stage 0 capture zone -> stage 1 weapon cache 300 units further.
    areas = []
    for i in range(8):
        x0 = i * 150.0
        x1 = x0 + 150.0
        corners = ((x0, 0.0, 0.0), (x1, 0.0, 0.0), (x1, 150.0, 0.0), (x0, 150.0, 0.0))
        areas.append(
            SimArea(
                id=10 + i,
                center=(x0 + 75.0, 75.0, 0.0),
                attributes=0,
                corners=corners,
                place=f"stage_hall_{i}",
            )
        )
    edges = []
    for i in range(7):
        edges.append(SimEdge(source=10 + i, target=11 + i, distance=150.0, seconds=1.0, kind="walk"))
        edges.append(SimEdge(source=11 + i, target=10 + i, distance=150.0, seconds=1.0, kind="walk"))
    # Keep defender in a blocked back room so only the objective/cache mechanics decide the round.
    sees = {a.id: [a.id] for a in areas}
    vis = visibility_matrix([a.id for a in areas], sees)
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[1].center, nav_areas=(11,)),
            attacker_spawn=SimZone(name="att0", team=TEAM_SECURITY, spawn_points=(areas[1].center,), nav_areas=(11,)),
            defender_spawn=SimZone(name="def0", team=TEAM_INSURGENT, spawn_points=(areas[7].center,), nav_areas=(17,)),
        ),
        SimStage(
            index=1,
            objective=SimObjective(kind="cache", position=areas[3].center, nav_areas=(13,)),
            attacker_spawn=SimZone(name="att1", team=TEAM_SECURITY, spawn_points=(areas[1].center,), nav_areas=(11,)),
            defender_spawn=SimZone(name="def1", team=TEAM_INSURGENT, spawn_points=(areas[7].center,), nav_areas=(17,)),
        ),
    )
    sim_map = SimMap(
        map_name="test_two_stage_cache",
        attacking_team=TEAM_SECURITY,
        areas=tuple(areas),
        edges=tuple(edges),
        visibility=vis,
        stages=stages,
    )
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0)
    # Use a fast capture time so the test completes both stages quickly.
    fast_rules = replace(spec.rules, capture_time=0.3)
    state, _ = sim_reset(jax.random.key(11), spec.tables, spec.config, batch_size=1, rules=fast_rules)

    key = jax.random.key(12)
    saw_stage_1 = False
    for _ in range(40):
        key, k_act, k_step = jax.random.split(key, 3)
        action = scripted_sim_action(k_act, state, spec.tables, spec.config, rules=fast_rules)
        state, _ = sim_step(k_step, state, action, spec.tables, spec.config, rules=fast_rules, max_ticks=60)
        if int(state.objectives.stage[0]) == 1:
            saw_stage_1 = True
        if int(state.objectives.outcome[0]) != 0:
            break

    assert saw_stage_1
    assert int(state.objectives.outcome[0]) == OUTCOME_ATTACK_WIN
    assert float(state.objectives.cache_health[0]) == 0.0
    assert bool(state.agents.alive[0, 0])


def test_scripted_sim_action_handles_batched_and_missing_cache_flag_zones() -> None:
    sim_map = _corridor_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0)
    state, _ = sim_reset(jax.random.key(20), spec.tables, spec.config, batch_size=2, rules=spec.rules)
    # Batched [B, S, 5] objective zones where only lane 1 is on a cache stage.
    base_zones = spec.tables.objective_zones
    assert base_zones is not None
    batched_zones = jnp.broadcast_to(base_zones[None, :, :], (2, *base_zones.shape))
    tables_batched = spec.tables._replace(objective_zones=batched_zones)
    state_mixed = state._replace(
        objectives=state.objectives._replace(stage=jnp.asarray([0, 1], dtype=jnp.int16)),
        agents=state.agents._replace(
            pos=jnp.asarray(
                [
                    [[400.0, 80.0, 0.0], [100.0, 80.0, 0.0]],
                    [[320.0, 80.0, 0.0], [100.0, 80.0, 0.0]],
                ],
                dtype=jnp.float32,
            )
        ),
    )
    act_mixed = scripted_sim_action(jax.random.key(21), state_mixed, tables_batched, spec.config, rules=spec.rules)
    assert int(act_mixed.ordnance.throw_kind[0, 0]) == 0
    assert int(act_mixed.ordnance.throw_kind[1, 0]) > 0

    # Zones with < 5 columns default is_cache to False safely.
    tables_short = spec.tables._replace(objective_zones=base_zones[:, :4])
    act_short = scripted_sim_action(jax.random.key(22), state_mixed, tables_short, spec.config, rules=spec.rules)
    assert bool(jnp.all(act_short.ordnance.throw_kind == 0))

    # objective_zones=None defaults safely to no ordnance throws.
    tables_none = spec.tables._replace(objective_zones=None)
    act_none = scripted_sim_action(jax.random.key(23), state_mixed, tables_none, spec.config, rules=spec.rules)
    assert bool(jnp.all(act_none.ordnance.throw_kind == 0))


def test_sloped_nav_area_ramp_is_smooth_and_walkable() -> None:
    ramp_area = SimArea(
        id=1,
        center=(80.0, 80.0, 12.5),
        attributes=0,
        corners=(
            (0.0, 0.0, 0.0),
            (160.0, 0.0, 25.0),
            (160.0, 160.0, 25.0),
            (0.0, 160.0, 0.0),
        ),
        place="ramp",
    )
    upper_area = SimArea(
        id=2,
        center=(240.0, 80.0, 25.0),
        attributes=0,
        corners=(
            (160.0, 0.0, 25.0),
            (320.0, 0.0, 25.0),
            (320.0, 160.0, 25.0),
            (160.0, 160.0, 25.0),
        ),
        place="upper",
    )
    sim_map = SimMap(
        map_name="test_slope_ramp",
        attacking_team=TEAM_SECURITY,
        areas=(ramp_area, upper_area),
        edges=(
            SimEdge(source=1, target=2, distance=162.0, seconds=1.0, kind="walk"),
            SimEdge(source=2, target=1, distance=162.0, seconds=1.0, kind="walk"),
        ),
        visibility=visibility_matrix([1, 2], {1: [1, 2], 2: [1, 2]}),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=upper_area.center, nav_areas=(2,)),
                attacker_spawn=SimZone(
                    name="att", team=TEAM_SECURITY, spawn_points=((24.0, 80.0, 3.75),), nav_areas=(1,)
                ),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=(upper_area.center,), nav_areas=(2,)
                ),
            ),
        ),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0)
    assert spec.tables.hull_grid is not None
    grid = np.asarray(spec.tables.hull_grid)
    assert grid.ndim == 3
    # Adjacent finite cells along the ramp axis on layer 0 must never jump by STEP_HEIGHT or more.
    diffs = np.abs(np.diff(grid[0], axis=0))
    both_finite = np.isfinite(grid[0, :-1, :]) & np.isfinite(grid[0, 1:, :])
    assert bool(np.any(both_finite))
    assert float(np.max(diffs[both_finite])) < float(STEP_HEIGHT)
    # area_heights continues to record (min_z, max_z).
    heights = np.asarray(spec.tables.area_heights)
    assert np.allclose(heights[0], [0.0, 25.0])
    assert np.allclose(heights[1], [25.0, 25.0])

    # Degenerate collinear corners fall back smoothly to constant mean elevation.
    collinear = SimArea(
        id=3,
        center=(40.0, 40.0, 10.0),
        attributes=0,
        corners=((0.0, 0.0, 0.0), (40.0, 40.0, 10.0), (80.0, 80.0, 20.0), (40.0, 40.0, 10.0)),
        place="sliver",
    )
    walk_deg, _, grid_deg, _ = _rasterize_areas_grid((collinear,), CELL)
    assert np.allclose(grid_deg[0][walk_deg], 10.0)
    assert bool(np.all(np.isnan(grid_deg[1:])))

    # An agent walking straight along +x climbs the full 25u ramp without stalling.
    state, _ = sim_reset(jax.random.key(30), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    origin_local = np.asarray(spec.origin_xy)
    start_x = 40.0 - float(origin_local[0])
    start_y = 80.0 - float(origin_local[1])
    start_z = 40.0 * (25.0 / 160.0)
    agents = state.agents._replace(
        pos=jnp.asarray([[[start_x, start_y, start_z], [start_x + 200.0, start_y, 25.0]]], dtype=jnp.float32),
        vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 180.0]], dtype=jnp.float32),
        on_ground=jnp.asarray([[True, True]], dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
    )
    walk_east = idle_move_action(1, 2)._replace(
        move_xy=jnp.asarray([[[1.0, 0.0], [0.0, 0.0]]], dtype=jnp.float32),
        want_sprint=jnp.asarray([[True, False]], dtype=jnp.bool_),
    )
    cur_agents = agents
    for _ in range(45):
        cur_agents = step_movement(cur_agents, walk_east, spec.tables, spec.config)

    assert float(cur_agents.pos[0, 0, 0]) > 200.0 - float(origin_local[0])
    assert float(cur_agents.pos[0, 0, 2]) > 20.0


def test_portal_midpoint_steering_narrow_doorway_and_ray_edge_cases() -> None:
    # Two offset rooms sharing a narrow 48u doorway at x=160, y in [152, 200].
    room_a = SimArea(
        id=1,
        center=(80.0, 100.0, 0.0),
        attributes=0,
        corners=((0.0, 0.0, 0.0), (160.0, 0.0, 0.0), (160.0, 200.0, 0.0), (0.0, 200.0, 0.0)),
        place="room_a",
    )
    room_b = SimArea(
        id=2,
        center=(240.0, 252.0, 0.0),
        attributes=0,
        corners=((160.0, 152.0, 0.0), (320.0, 152.0, 0.0), (320.0, 352.0, 0.0), (160.0, 352.0, 0.0)),
        place="room_b",
    )
    sim_map = SimMap(
        map_name="test_narrow_door",
        attacking_team=TEAM_SECURITY,
        areas=(room_a, room_b),
        edges=(
            SimEdge(source=1, target=2, distance=220.0, seconds=1.0, kind="walk"),
            SimEdge(source=2, target=1, distance=220.0, seconds=1.0, kind="walk"),
        ),
        visibility=visibility_matrix([1, 2], {1: [1, 2], 2: [1, 2]}),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=room_b.center, nav_areas=(2,)),
                attacker_spawn=SimZone(
                    name="att", team=TEAM_SECURITY, spawn_points=((64.0, 80.0, 0.0),), nav_areas=(1,)
                ),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=((280.0, 300.0, 0.0),), nav_areas=(2,)
                ),
            ),
        ),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    state, _ = sim_reset(jax.random.key(40), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    # Give agent 0 nonzero velocity so stall nudge does not mask pure portal-midpoint direction.
    agents = state.agents._replace(
        pos=jnp.asarray([[[80.0, 80.0, 0.0], [280.0, 300.0, 0.0]]], dtype=jnp.float32),
        vel=jnp.asarray([[[50.0, 50.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
        on_ground=jnp.asarray([[True, True]], dtype=jnp.bool_),
    )
    # Hide enemy so agent 0 navigates purely via nav hop / portal midpoint.
    perc_zero = state.perception._replace(sight_matrix=jnp.zeros((1, 2, 2), dtype=jnp.bool_))
    st = state._replace(agents=agents, perception=perc_zero)

    # Verify R=0 ray_ring edge case works cleanly and steers toward portal midpoint (160, 176),
    # which is steeper in +y than the direct center-to-center vector to (240, 252).
    act_r0 = scripted_sim_action(jax.random.key(41), st, spec.tables, spec.config, rules=spec.rules)
    assert bool(jnp.all(jnp.isfinite(act_r0.move.move_xy)))
    portal_dir = np.asarray([160.0 - 80.0, 176.0 - 80.0], dtype=np.float32)
    portal_dir /= np.linalg.norm(portal_dir)
    got_dir = np.asarray(act_r0.move.move_xy[0, 0])
    assert float(np.dot(got_dir, portal_dir)) > 0.999
    assert bool(act_r0.move.want_jump[0, 0]) is False

    # Walk the agent through the narrow doorway and confirm it reaches room_b cleanly.
    cur_state = st
    for _ in range(80):
        act = scripted_sim_action(jax.random.key(42), cur_state, spec.tables, spec.config, rules=spec.rules)
        next_agents = step_movement(cur_state.agents, act.move, spec.tables, spec.config)
        in_b = (next_agents.pos[..., 0] >= 160.0) & (next_agents.pos[..., 1] >= 152.0)
        next_area = jnp.where(in_b, jnp.int32(1), jnp.int32(0))
        cur_state = cur_state._replace(
            tick=cur_state.tick + jnp.int32(1),
            agents=next_agents._replace(area_idx=next_area),
        )
    assert float(cur_state.agents.pos[0, 0, 0]) > 160.0
    assert float(cur_state.agents.pos[0, 0, 1]) > 152.0

    # Verify ledge jump, ray wall-avoidance, stall nudge, and batched area_rects.
    spec_r16 = map_spec_from_simmap(sim_map, num_agents=2, num_rays=16, shift_to_origin=False)
    st_r16, _ = sim_reset(jax.random.key(43), spec_r16.tables, spec_r16.config, batch_size=1, rules=spec_r16.rules)
    elevated_centers = spec_r16.tables.area_centers.at[1, 2].set(20.0)
    batched_tables = spec_r16.tables._replace(
        area_centers=elevated_centers[None, :, :],
        area_rects=spec_r16.tables.area_rects[None, :, :],
        walk_next=spec_r16.tables.walk_next[None, :, :],
    )
    # Place ray 0 (along yaw=0, +x) very close to a wall (< 0.15) to trigger repulsion in -x.
    ray_ring = jnp.ones((1, 2, 16, 3), dtype=jnp.float32).at[0, 0, 0, 0].set(0.02)
    st_jump = st_r16._replace(
        agents=st_r16.agents._replace(
            pos=jnp.asarray([[[80.0, 80.0, 0.0], [280.0, 300.0, 20.0]]], dtype=jnp.float32),
            vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
            yaw=jnp.zeros((1, 2), dtype=jnp.float32),
            area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
            on_ground=jnp.asarray([[True, True]], dtype=jnp.bool_),
        ),
        perception=st_r16.perception._replace(
            sight_matrix=jnp.zeros((1, 2, 2), dtype=jnp.bool_),
            ray_ring=ray_ring,
        ),
    )
    act_jump = scripted_sim_action(jax.random.key(44), st_jump, batched_tables, spec_r16.config, rules=spec_r16.rules)
    assert bool(act_jump.move.want_jump[0, 0]) is True
    # Repulsion from +x ray reduces x component relative to pure portal direction.
    act_t15 = scripted_sim_action(
        jax.random.key(45),
        st_jump._replace(tick=jnp.asarray([15], dtype=jnp.int32)),
        batched_tables,
        spec_r16.config,
        rules=spec_r16.rules,
    )
    # Tangential stall nudge flips sign after 15 ticks.
    assert not np.allclose(np.asarray(act_jump.move.move_xy[0, 0]), np.asarray(act_t15.move.move_xy[0, 0]))
    # Compare with no-wall ray ring: wall repulsion strictly reduces x steering.
    st_clear = st_jump._replace(
        agents=st_jump.agents._replace(vel=jnp.asarray([[[50.0, 50.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32)),
        perception=st_jump.perception._replace(ray_ring=jnp.ones((1, 2, 16, 3), dtype=jnp.float32)),
    )
    st_wall = st_clear._replace(perception=st_jump.perception)
    act_clear = scripted_sim_action(jax.random.key(46), st_clear, batched_tables, spec_r16.config, rules=spec_r16.rules)
    act_wall = scripted_sim_action(jax.random.key(47), st_wall, batched_tables, spec_r16.config, rules=spec_r16.rules)
    assert float(act_wall.move.move_xy[0, 0, 0]) < float(act_clear.move.move_xy[0, 0, 0])


def test_narrow_nav_corridor_traversed_and_hull_grids_raw() -> None:
    # A 25u-wide nav corridor (typical Source nav tile width) must be traversable under +/-HULL_HALF_WIDTH checks.
    corridor = SimArea(
        id=1,
        center=(150.0, 12.5, 0.0),
        attributes=0,
        corners=((0.0, 0.0, 0.0), (300.0, 0.0, 0.0), (300.0, 25.0, 0.0), (0.0, 25.0, 0.0)),
        place="narrow_hall",
    )
    sim_map = SimMap(
        map_name="test_narrow_25u_corridor",
        attacking_team=TEAM_SECURITY,
        areas=(corridor,),
        edges=(),
        visibility=visibility_matrix([1], {1: [1]}),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(260.0, 12.5, 0.0), nav_areas=(1,)),
                attacker_spawn=SimZone(
                    name="att", team=TEAM_SECURITY, spawn_points=((30.0, 12.5, 0.0),), nav_areas=(1,)
                ),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=((260.0, 12.5, 0.0),), nav_areas=(1,)
                ),
            ),
        ),
    )
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0)
    ox, oy = float(spec.origin_xy[0]), float(spec.origin_xy[1])
    state, _ = sim_reset(jax.random.key(50), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    agents = state.agents._replace(
        pos=jnp.asarray([[[30.0 - ox, 12.5 - oy, 0.0], [270.0 - ox, 12.5 - oy, 0.0]]], dtype=jnp.float32),
        vel=jnp.zeros((1, 2, 3), dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 180.0]], dtype=jnp.float32),
        on_ground=jnp.asarray([[True, True]], dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 0]], dtype=jnp.int32),
    )
    walk_east = idle_move_action(1, 2)._replace(
        move_xy=jnp.asarray([[[1.0, 0.0], [0.0, 0.0]]], dtype=jnp.float32),
        want_sprint=jnp.asarray([[True, False]], dtype=jnp.bool_),
    )
    cur = agents
    for _ in range(45):
        cur = step_movement(cur, walk_east, spec.tables, spec.config)
    assert float(cur.pos[0, 0, 0]) + ox > 200.0
    assert np.isfinite(float(cur.pos[0, 0, 2]))

    # _extract_hull_grids preserves raw obstacle-space cells without dilation.
    floors = np.full((7, 5, LAYERS), -np.inf, dtype=np.float32)
    free = np.zeros((7, 5, LAYERS), dtype=np.float32)
    floors[:, 2, 0] = np.float32(12.0)
    free[:, 2, 0] = np.float32(128.0)
    hull_narrow = HullField(
        origin=np.asarray([0.0, 0.0], dtype=np.float32),
        floors=floors,
        free=free,
        sight=None,
    )
    walk_stand, walk_crouch, floor_grid, _ = _extract_hull_grids(hull_narrow, cell_size=24.0)
    assert floor_grid.ndim == 3
    assert bool(np.all(walk_stand[:, 2]))
    assert bool(np.all(walk_crouch[:, 2]))
    assert not bool(np.any(walk_stand[:, :2]))
    assert not bool(np.any(walk_stand[:, 3:]))
    assert not bool(np.any(walk_crouch[:, :2]))
    assert not bool(np.any(walk_crouch[:, 3:]))
    assert bool(np.all(np.isfinite(floor_grid[0][walk_stand])))
    assert np.allclose(floor_grid[0][walk_stand], 12.0)
    assert bool(np.all(np.isnan(floor_grid[1:, walk_stand])))
    assert bool(np.all(np.isnan(floor_grid[:, ~walk_stand])))

    # Empty (all-False) and full (all-True) HullFields preserve raw masks cleanly.
    empty_hull = HullField(
        origin=np.asarray([0.0, 0.0], dtype=np.float32),
        floors=np.full((4, 4, LAYERS), -np.inf, dtype=np.float32),
        free=np.zeros((4, 4, LAYERS), dtype=np.float32),
        sight=None,
    )
    e_stand, e_crouch, e_floor, _ = _extract_hull_grids(empty_hull, cell_size=24.0)
    assert not bool(np.any(e_stand))
    assert not bool(np.any(e_crouch))
    assert bool(np.all(np.isnan(e_floor)))

    full_hull = HullField(
        origin=np.asarray([0.0, 0.0], dtype=np.float32),
        floors=np.full((4, 4, LAYERS), 5.0, dtype=np.float32),
        free=np.full((4, 4, LAYERS), 128.0, dtype=np.float32),
        sight=None,
    )
    f_stand, f_crouch, f_floor, _ = _extract_hull_grids(full_hull, cell_size=24.0)
    assert bool(np.all(f_stand))
    assert bool(np.all(f_crouch))
    assert np.allclose(f_floor[0], 5.0)
    assert bool(np.all(np.isnan(f_floor[1:])))


def test_disconnected_roof_above_objective_routes_to_reachable_floor_area() -> None:
    # Corridor along y=0: spawn area 0 -> hallway area 1 -> objective floor area 2.
    # Area 3 is a disconnected roof island directly above the objective (2D-closer AND 3D-closer).
    # Area 4 is a roof ledge with a one-way drop edge TO area 2 (same weak component, unreachable from spawn).
    def _tile(aid: int, cx: float, cy: float, cz: float, place: str) -> SimArea:
        return SimArea(
            id=aid,
            center=(cx, cy, cz),
            attributes=0,
            corners=(
                (cx - 80.0, cy - 80.0, cz),
                (cx + 80.0, cy - 80.0, cz),
                (cx + 80.0, cy + 80.0, cz),
                (cx - 80.0, cy + 80.0, cz),
            ),
            place=place,
        )

    spawn = _tile(1, 0.0, 0.0, 0.0, "spawn")
    hall = _tile(2, 160.0, 160.0, 0.0, "hall_detour")
    floor_obj = _tile(3, 320.0, 0.0, 0.0, "obj_floor")
    roof_island = _tile(4, 340.0, 0.0, 140.0, "roof_island")
    roof_drop = _tile(5, 330.0, 0.0, 120.0, "roof_drop")
    # Put objective position slightly elevated so BOTH roof areas are strictly closer in 2D and 3D than floor_obj.
    obj_pos = (335.0, 0.0, 80.0)

    areas = (spawn, hall, floor_obj, roof_island, roof_drop)
    edges = (
        SimEdge(source=1, target=2, distance=226.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=1, distance=226.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=3, distance=226.0, seconds=1.0, kind="walk"),
        SimEdge(source=3, target=2, distance=226.0, seconds=1.0, kind="walk"),
        SimEdge(source=5, target=3, distance=120.0, seconds=0.5, kind="drop"),
    )
    ids = [a.id for a in areas]
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=obj_pos, nav_areas=(3,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(1,)),
            defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=((320.0, 0.0, 0.0),), nav_areas=(3,)),
        ),
    )
    sim_map = SimMap(
        map_name="test_roof_island",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, {i: [] for i in ids}),
        stages=stages,
    )

    # Exercise both sparse target-column mode (max_all_pairs_areas=2) and full all-pairs mode.
    for max_all_pairs in (2, 256):
        spec = map_spec_from_simmap(
            sim_map,
            num_agents=2,
            num_rays=0,
            shift_to_origin=False,
            max_all_pairs_areas=max_all_pairs,
        )
        assert int(lookup_walk_next(spec.tables, jnp.int32(0), jnp.int32(2))) == 1
        assert np.isfinite(float(lookup_walk_dist(spec.tables, jnp.int32(0), jnp.int32(2))))
        assert int(lookup_walk_next(spec.tables, jnp.int32(0), jnp.int32(3))) == NO_INDEX
        assert int(lookup_walk_next(spec.tables, jnp.int32(0), jnp.int32(4))) == NO_INDEX

        params = default_scripted_params(spec.tables, spec.rules)
        assert params.objective_areas is not None
        assert int(params.objective_areas[0]) == 2

        state, _ = sim_reset(jax.random.key(60), spec.tables, spec.config, batch_size=1, rules=spec.rules)
        st = state._replace(
            agents=state.agents._replace(
                pos=jnp.asarray([[[0.0, 0.0, 0.0], [320.0, 0.0, 0.0]]], dtype=jnp.float32),
                vel=jnp.asarray([[[50.0, 50.0, 0.0], [0.0, 0.0, 0.0]]], dtype=jnp.float32),
                area_idx=jnp.asarray([[0, 2]], dtype=jnp.int32),
            ),
            perception=state.perception._replace(sight_matrix=jnp.zeros((1, 2, 2), dtype=jnp.bool_)),
        )
        act = scripted_sim_action(jax.random.key(61), st, spec.tables, spec.config, rules=spec.rules, params=params)
        # Attacker must steer toward detour hall (positive +y) rather than straight east (+x) into a wall.
        assert float(act.move.move_xy[0, 0, 1]) > 0.5

    # Verify _collect_nav_target_indices directly picks floor_obj (index 2), never roof_island (3) or roof_drop (4).
    centers_np = np.asarray([a.center for a in areas], dtype=np.float32)
    obj_np = np.asarray([[obj_pos[0], obj_pos[1], obj_pos[2], 160.0, 0.0]], dtype=np.float32)
    spawns_np = np.asarray([[[0.0, 0.0, 0.0], [320.0, 0.0, 0.0]]], dtype=np.float32)
    edge_src_np = np.asarray([0, 1, 1, 2, 4], dtype=np.int32)
    edge_dst_np = np.asarray([1, 0, 2, 1, 2], dtype=np.int32)
    targets = _collect_nav_target_indices(
        centers_np,
        obj_np,
        spawns_np,
        edge_src=edge_src_np,
        edge_dst=edge_dst_np,
    )
    assert targets == [0, 2]


def _detour_simmap(name: str = "test_detour", *, nav_sha256: str | None = "abc123") -> SimMap:
    """Build a 4-area loop with shortcut 10 -> 13, reverse 13 -> 10, and detour 10 -> 11 -> 12 -> 13."""
    coords = {
        10: (0.0, 0.0),
        11: (0.0, 160.0),
        12: (160.0, 160.0),
        13: (160.0, 0.0),
    }
    areas = tuple(
        SimArea(
            id=aid,
            center=(x + 80.0, y + 80.0, 0.0),
            attributes=0,
            corners=((x, y, 0.0), (x + 160.0, y, 0.0), (x + 160.0, y + 160.0, 0.0), (x, y + 160.0, 0.0)),
            place=f"area_{aid}",
        )
        for aid, (x, y) in coords.items()
    )
    edges = (
        SimEdge(source=10, target=13, distance=100.0, seconds=0.5, kind="walk"),
        SimEdge(source=13, target=10, distance=100.0, seconds=0.5, kind="walk"),
        SimEdge(source=10, target=11, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=12, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=12, target=13, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=10, distance=160.0, seconds=1.0, kind="walk"),
    )
    ids = [a.id for a in areas]
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[3].center, nav_areas=(13,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(10,)),
            defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=(areas[3].center,), nav_areas=(13,)),
        ),
    )
    return SimMap(
        map_name=name,
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)),
        stages=stages,
        nav_sha256=nav_sha256,
    )


def test_explicit_blocked_links_route_around_and_preserve_reverse() -> None:
    sim_map = _detour_simmap()

    baseline = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    assert int(np.asarray(baseline.tables.walk_next)[0, 3]) == 3
    assert np.isclose(float(np.asarray(baseline.tables.walk_dist)[0, 3]), 100.0)

    blocked_spec = map_spec_from_simmap(
        sim_map,
        num_agents=2,
        num_rays=0,
        shift_to_origin=False,
        blocked_links={(10, 13)},
    )
    wn = np.asarray(blocked_spec.tables.walk_next)
    wd = np.asarray(blocked_spec.tables.walk_dist)
    # Forward shortcut (10 -> 13) is blocked, so routing detours through 10 -> 11 -> 12 -> 13.
    assert int(wn[0, 3]) == 1
    assert int(wn[1, 3]) == 2
    assert int(wn[2, 3]) == 3
    assert np.isclose(float(wd[0, 3]), 480.0)
    # Unblocked reverse link (13 -> 10) remains directly walkable.
    assert int(wn[3, 0]) == 0
    assert np.isclose(float(wd[3, 0]), 100.0)
    assert blocked_spec.valid_edge_count == baseline.valid_edge_count - 1


def test_blocked_links_sidecar_excludes_edges_and_keeps_ladder_and_reverse(tmp_path: Path) -> None:
    sim_map = replace(
        _detour_simmap("sidecar_map"),
        edges=(
            *_detour_simmap("sidecar_map").edges,
            SimEdge(source=10, target=12, distance=220.0, seconds=1.2, kind="ladder"),
        ),
    )
    # Hull-links sidecar blocks (10 -> 13) and lists ladder (10 -> 12), which remains exempt.
    (tmp_path / "sidecar_map.simhull.json").write_text(
        json.dumps(
            {
                "schema": "mapgen.sim.hull-links",
                "version": 13,
                "map": "sidecar_map",
                "nav_sha256": "abc123",
                "blocked": [[10, 13]],
            }
        ),
        encoding="utf-8",
    )
    # Border-ledges sidecar blocks (10 -> 11) too, forcing route via ladder 10 -> 12 -> 13.
    (tmp_path / "sidecar_map.borderledges.json").write_text(
        json.dumps(
            {
                "schema": "mapgen-border-ledges",
                "version": 1,
                "map": "sidecar_map",
                "nav_sha256": "abc123",
                "blocked": [[10, 11], [10, 12]],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_blocked_links_sidecar(tmp_path, "sidecar_map", nav_sha256="abc123")
    assert loaded == frozenset({(10, 13), (10, 11), (10, 12)})

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False, sim_cache=tmp_path)
    wn = np.asarray(spec.tables.walk_next)
    wd = np.asarray(spec.tables.walk_dist)
    # Both walk edges (10 -> 13) and (10 -> 11) are excluded; ladder (10 -> 12) stays usable.
    assert int(wn[0, 3]) == 2
    assert np.isclose(float(wd[0, 3]), 380.0)
    # Reverse link (13 -> 10) is untouched.
    assert int(wn[3, 0]) == 0
    assert np.isclose(float(wd[3, 0]), 100.0)


def test_midair_objective_position_uses_precomputed_reachable_objective_area_idx() -> None:
    """Mid-air trigger centroid Z must not pull waypoint obs or nav progress onto an isolated roof ledge."""
    from mapgen.sim.core.adapters_shaping import _objective_nav_progress_per_agent  # noqa: PLC0415
    from mapgen.sim.core.step import _build_objective_waypoint_obs  # noqa: PLC0415

    # Floor chain 1 -> 2 -> 3 at z=0, plus an isolated roof ledge 4 at z=200 directly below mid-air obj z=220.
    areas = (
        SimArea(
            id=1,
            center=(0.0, 0.0, 0.0),
            attributes=0,
            corners=((-60.0, -60.0, 0.0), (60.0, -60.0, 0.0), (60.0, 60.0, 0.0), (-60.0, 60.0, 0.0)),
            place="spawn",
        ),
        SimArea(
            id=2,
            center=(160.0, 0.0, 0.0),
            attributes=0,
            corners=((100.0, -60.0, 0.0), (220.0, -60.0, 0.0), (220.0, 60.0, 0.0), (100.0, 60.0, 0.0)),
            place="hall",
        ),
        SimArea(
            id=3,
            center=(320.0, 0.0, 0.0),
            attributes=0,
            corners=((260.0, -60.0, 0.0), (380.0, -60.0, 0.0), (380.0, 60.0, 0.0), (260.0, 60.0, 0.0)),
            place="obj_floor",
        ),
        SimArea(
            id=4,
            center=(320.0, 0.0, 200.0),
            attributes=0,
            corners=((280.0, -40.0, 200.0), (360.0, -40.0, 200.0), (360.0, 40.0, 200.0), (280.0, 40.0, 200.0)),
            place="isolated_roof",
        ),
    )
    edges = (
        SimEdge(source=1, target=2, distance=160.0, seconds=0.8, kind="walk"),
        SimEdge(source=2, target=1, distance=160.0, seconds=0.8, kind="walk"),
        SimEdge(source=2, target=3, distance=160.0, seconds=0.8, kind="walk"),
        SimEdge(source=3, target=2, distance=160.0, seconds=0.8, kind="walk"),
    )
    ids = [a.id for a in areas]
    midair_obj_pos = (320.0, 0.0, 220.0)
    sim_map = SimMap(
        map_name="test_midair_obj_centroid",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=midair_obj_pos, nav_areas=(3,)),
                attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(1,)),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=((320.0, 0.0, 0.0),), nav_areas=(3,)
                ),
            ),
        ),
    )

    for max_all_pairs in (2, 256):
        spec = map_spec_from_simmap(
            sim_map,
            num_agents=2,
            num_rays=0,
            shift_to_origin=False,
            max_all_pairs_areas=max_all_pairs,
        )
        assert spec.tables.objective_area_idx is not None
        assert int(spec.tables.objective_area_idx[0]) == 2
        assert np.isfinite(float(lookup_walk_dist(spec.tables, jnp.int32(0), jnp.int32(2))))
        assert int(lookup_walk_next(spec.tables, jnp.int32(0), jnp.int32(2))) == 1

        state, _ = sim_reset(jax.random.key(77), spec.tables, spec.config, batch_size=1, rules=spec.rules)
        st_prev = state._replace(
            agents=state.agents._replace(
                pos=jnp.asarray([[[0.0, 0.0, 0.0], [320.0, 0.0, 0.0]]], dtype=jnp.float32),
                area_idx=jnp.asarray([[0, 2]], dtype=jnp.int32),
            ),
        )
        st_next = st_prev._replace(
            agents=st_prev.agents._replace(
                pos=jnp.asarray([[[160.0, 0.0, 0.0], [320.0, 0.0, 0.0]]], dtype=jnp.float32),
                area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
            ),
        )

        fwd_xy = jnp.asarray([[[1.0, 0.0], [1.0, 0.0]]], dtype=jnp.float32)
        right_xy = jnp.asarray([[[0.0, -1.0], [0.0, -1.0]]], dtype=jnp.float32)
        obs_wp = _build_objective_waypoint_obs(st_prev, spec.tables, fwd_xy=fwd_xy, right_xy=right_xy)
        # Waypoint obs (cols 4..8) must point +X toward area 1 (hall), not be zeroed by isolated roof area 3.
        assert float(obs_wp[0, 0, 4]) > 0.9
        assert float(obs_wp[0, 0, 7]) > 0.0

        # Potential-based nav progress must be positive (+160u) when stepping from area 0 -> area 1.
        progress = _objective_nav_progress_per_agent(st_prev, st_next, spec.tables)
        assert float(progress[0, 0]) > 100.0

        # Backward compatibility: tables without objective_area_idx still execute cleanly.
        legacy_tables = spec.tables._replace(objective_area_idx=None)
        obs_legacy = _build_objective_waypoint_obs(st_prev, legacy_tables, fwd_xy=fwd_xy, right_xy=right_xy)
        prog_legacy = _objective_nav_progress_per_agent(st_prev, st_next, legacy_tables)
        assert obs_legacy.shape == obs_wp.shape
        assert prog_legacy.shape == progress.shape


def test_blocked_links_sidecar_allows_missing_and_rejects_invalid(tmp_path: Path) -> None:
    assert load_blocked_links_sidecar(tmp_path, "missing_map") == frozenset()

    # Invalid JSON
    corrupt = tmp_path / "corrupt_map.simhull.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match=r"corrupt_map\.simhull\.json"):
        load_blocked_links_sidecar(tmp_path, "corrupt_map")

    # Non-object JSON
    non_object = tmp_path / "list_map.borderledges.json"
    non_object.write_text(json.dumps([[10, 13]]), encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON object"):
        load_blocked_links_sidecar(tmp_path, "list_map")

    # Missing 'blocked' list
    missing_key = tmp_path / "schema_map.simhull.json"
    missing_key.write_text(json.dumps({"map": "schema_map"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing a 'blocked' list"):
        load_blocked_links_sidecar(tmp_path, "schema_map")

    # Mismatched map name
    wrong_map = tmp_path / "bad_map.simhull.json"
    wrong_map.write_text(
        json.dumps({"map": "other_map", "blocked": [[10, 13]]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected 'bad_map'"):
        load_blocked_links_sidecar(tmp_path, "bad_map")

    # Mismatched nav_sha256
    stale = tmp_path / "stale_map.simhull.json"
    stale.write_text(
        json.dumps({"map": "stale_map", "nav_sha256": "old", "blocked": [[10, 13]]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mismatched nav_sha256"):
        load_blocked_links_sidecar(tmp_path, "stale_map", nav_sha256="new")

    # Malformed entry (bool is not an area id)
    malformed = tmp_path / "malformed_map.simhull.json"
    malformed.write_text(
        json.dumps({"map": "malformed_map", "blocked": [[True, 13]]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="malformed pair"):
        load_blocked_links_sidecar(tmp_path, "malformed_map")


def test_load_map_specs_from_cache_applies_blocked_links_sidecar(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    sim_map = _detour_simmap("cached_detour", nav_sha256="0" * 64)
    write_sim_map(sim_map, cache_dir)
    (cache_dir / "cached_detour.simhull.json").write_text(
        json.dumps(
            {
                "schema": "mapgen.sim.hull-links",
                "version": 13,
                "map": "cached_detour",
                "nav_sha256": "0" * 64,
                "blocked": [[10, 13]],
            }
        ),
        encoding="utf-8",
    )

    specs = load_map_specs_from_cache(cache_dir, ["cached_detour"], num_agents=2, num_rays=0)
    spec = specs["cached_detour"]
    wn = np.asarray(spec.tables.walk_next)
    wd = np.asarray(spec.tables.walk_dist)
    assert int(wn[0, 3]) == 1
    assert np.isclose(float(wd[0, 3]), 480.0)
    assert int(wn[3, 0]) == 0
    assert np.isclose(float(wd[3, 0]), 100.0)


def test_blocked_sole_link_disconnects_area_in_both_routing_modes() -> None:
    sim_map = _detour_simmap("island_block")
    # Remove the detour path so (10 -> 13) is the only forward link to area 13.
    sparse_edges = (
        SimEdge(source=10, target=13, distance=100.0, seconds=0.5, kind="walk"),
        SimEdge(source=10, target=11, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=10, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=12, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=12, target=11, distance=160.0, seconds=1.0, kind="walk"),
    )
    sim_map = replace(sim_map, edges=sparse_edges)

    for max_all_pairs in (2, 256):
        spec = map_spec_from_simmap(
            sim_map,
            num_agents=2,
            num_rays=0,
            shift_to_origin=False,
            max_all_pairs_areas=max_all_pairs,
            blocked_links={(10, 13)},
        )
        wn = np.asarray(spec.tables.walk_next)
        wd = np.asarray(spec.tables.walk_dist)
        assert int(wn[0, 3]) == NO_INDEX
        assert np.isinf(float(wd[0, 3]))


def test_pick_stage_objective_area_uses_3d_distance_across_stacked_floors() -> None:
    """Stacked reachable objective areas must be disambiguated by 3D distance including Z."""
    areas = (
        SimArea(
            id=1,
            center=(0.0, 0.0, 0.0),
            attributes=0,
            corners=((-60.0, -60.0, 0.0), (60.0, -60.0, 0.0), (60.0, 60.0, 0.0), (-60.0, 60.0, 0.0)),
            place="spawn",
        ),
        SimArea(
            id=2,
            center=(200.0, 0.0, 16.0),
            attributes=0,
            corners=((140.0, -60.0, 16.0), (260.0, -60.0, 16.0), (260.0, 60.0, 16.0), (140.0, 60.0, 16.0)),
            place="lower_floor",
        ),
        SimArea(
            id=3,
            center=(210.0, 0.0, 256.0),
            attributes=0,
            corners=((150.0, -60.0, 256.0), (270.0, -60.0, 256.0), (270.0, 60.0, 256.0), (150.0, 60.0, 256.0)),
            place="upper_floor",
        ),
    )
    edges = (
        SimEdge(source=1, target=2, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=1, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=3, distance=240.0, seconds=1.5, kind="ladder"),
        SimEdge(source=3, target=2, distance=240.0, seconds=1.5, kind="ladder"),
    )
    ids = [a.id for a in areas]
    sim_map = SimMap(
        map_name="test_stacked_objective_z",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)),
        stages=(
            SimStage(
                index=0,
                # Slightly closer in XY to lower_floor (200 vs 210), but at upper_floor Z=256.
                objective=SimObjective(kind="capture_zone", position=(202.0, 0.0, 256.0), nav_areas=(2, 3)),
                attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(1,)),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=((210.0, 0.0, 256.0),), nav_areas=(3,)
                ),
            ),
        ),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    assert spec.tables.objective_area_idx is not None
    assert int(spec.tables.objective_area_idx[0]) == 2  # area id 3 (upper_floor, z=256)
    assert float(np.asarray(spec.tables.area_centers)[2, 2]) == pytest.approx(256.0)


def test_objective_area_mask_handles_high_centroid_and_rejects_wrong_floor() -> None:
    """High-centroid capture zones count floor objective areas in_zone and reject other floors."""
    from mapgen.sim.core.objectives import step_objectives  # noqa: PLC0415
    from mapgen.sim.core.step import _objective_zone_obs_flags  # noqa: PLC0415

    areas = (
        SimArea(
            id=1,
            center=(0.0, 0.0, 8.0),
            attributes=0,
            corners=((-60.0, -60.0, 8.0), (60.0, -60.0, 8.0), (60.0, 60.0, 8.0), (-60.0, 60.0, 8.0)),
            place="spawn",
        ),
        SimArea(
            id=2,
            center=(240.0, 0.0, 8.0),
            attributes=0,
            corners=((180.0, -60.0, 8.0), (300.0, -60.0, 8.0), (300.0, 60.0, 8.0), (180.0, 60.0, 8.0)),
            place="capture_floor",
        ),
        SimArea(
            id=3,
            center=(240.0, 0.0, 220.0),
            attributes=0,
            corners=((180.0, -60.0, 220.0), (300.0, -60.0, 220.0), (300.0, 60.0, 220.0), (180.0, 60.0, 220.0)),
            place="upper_roof_outside_trigger",
        ),
    )
    edges = (
        SimEdge(source=1, target=2, distance=240.0, seconds=1.2, kind="walk"),
        SimEdge(source=2, target=1, distance=240.0, seconds=1.2, kind="walk"),
        SimEdge(source=2, target=3, distance=212.0, seconds=1.5, kind="ladder"),
        SimEdge(source=3, target=2, distance=212.0, seconds=1.5, kind="ladder"),
    )
    ids = [a.id for a in areas]
    # Trigger centroid hangs 231u above the floor (> 160u sphere radius), only 19u from roof area 3.
    sim_map = SimMap(
        map_name="test_high_centroid_zone",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(240.0, 0.0, 239.0), nav_areas=(2,)),
                attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 8.0),), nav_areas=(1,)),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=((240.0, 0.0, 8.0),), nav_areas=(2,)
                ),
            ),
        ),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    assert spec.tables.objective_area_mask is not None
    state, _ = sim_reset(jax.random.key(11), spec.tables, spec.config, batch_size=1, rules=spec.rules)

    # Attacker on capture_floor (area idx 1), defender dead so attacker can capture.
    st_floor = state._replace(
        agents=state.agents._replace(
            pos=jnp.asarray([[[240.0, 0.0, 8.0], [0.0, 0.0, 8.0]]], dtype=jnp.float32),
            area_idx=jnp.asarray([[1, 0]], dtype=jnp.int32),
            alive=jnp.asarray([[True, False]], dtype=jnp.bool_),
        )
    )
    in_z_floor, _, _ = _objective_zone_obs_flags(st_floor, spec.tables)
    assert bool(in_z_floor[0, 0]) is True
    out_floor = step_objectives(
        st_floor.agents,
        st_floor.objectives,
        jnp.zeros((1,), dtype=jnp.float32),
        spec.tables,
        spec.config,
        spec.rules,
    )
    assert float(out_floor.objectives.capture_progress[0]) > 0.0

    # Attacker on upper_roof_outside_trigger (area idx 2): within 19u of centroid, NOT in objective_areas.
    st_roof = st_floor._replace(
        agents=st_floor.agents._replace(
            pos=jnp.asarray([[[240.0, 0.0, 220.0], [0.0, 0.0, 8.0]]], dtype=jnp.float32),
            area_idx=jnp.asarray([[2, 0]], dtype=jnp.int32),
        )
    )
    in_z_roof, _, _ = _objective_zone_obs_flags(st_roof, spec.tables)
    assert bool(in_z_roof[0, 0]) is False
    out_roof = step_objectives(
        st_roof.agents,
        st_roof.objectives,
        jnp.zeros((1,), dtype=jnp.float32),
        spec.tables,
        spec.config,
        spec.rules,
    )
    assert float(out_roof.objectives.capture_progress[0]) == 0.0


def test_waypoint_hysteresis_prevents_boundary_oscillation_and_matches_live_inference() -> None:
    """Held waypoint resists Voronoi boundary flips and matches live-inference waypoint updates."""
    from mapgen.build.core_policy import advance_live_waypoints  # noqa: PLC0415
    from mapgen.sim.core.step import advance_waypoint_area_idx  # noqa: PLC0415
    from mapgen.sim.policy import ObjectiveState as LiveObjective  # noqa: PLC0415
    from mapgen.sim.policy import Observation  # noqa: PLC0415

    # Switchback chain 1 -> 2 -> 3 where walking from 2 toward 3 passes back into 1's Voronoi cell.
    areas = (
        SimArea(
            id=1,
            center=(0.0, 0.0, 0.0),
            attributes=0,
            corners=((-50.0, -50.0, 0.0), (50.0, -50.0, 0.0), (50.0, 50.0, 0.0), (-50.0, 50.0, 0.0)),
            place="a",
        ),
        SimArea(
            id=2,
            center=(120.0, 0.0, 0.0),
            attributes=0,
            corners=((70.0, -50.0, 0.0), (170.0, -50.0, 0.0), (170.0, 50.0, 0.0), (70.0, 50.0, 0.0)),
            place="b",
        ),
        SimArea(
            id=3,
            center=(20.0, 140.0, 0.0),
            attributes=0,
            corners=((-30.0, 90.0, 0.0), (70.0, 90.0, 0.0), (70.0, 190.0, 0.0), (-30.0, 190.0, 0.0)),
            place="goal",
        ),
    )
    edges = (
        SimEdge(source=1, target=2, distance=120.0, seconds=0.6, kind="walk"),
        SimEdge(source=2, target=1, distance=120.0, seconds=0.6, kind="walk"),
        SimEdge(source=2, target=3, distance=172.0, seconds=0.9, kind="walk"),
        SimEdge(source=3, target=2, distance=172.0, seconds=0.9, kind="walk"),
    )
    ids = [a.id for a in areas]
    sim_map = SimMap(
        map_name="test_waypoint_hysteresis",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(20.0, 140.0, 0.0), nav_areas=(3,)),
                attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(1,)),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=((20.0, 140.0, 0.0),), nav_areas=(3,)
                ),
            ),
        ),
    )

    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    spec_live = spec._replace(origin_xy=jnp.zeros((2,), dtype=jnp.float32))
    state, _ = sim_reset(jax.random.key(5), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    # Sequence of agent positions: start at A (0,0), reach B (110,0), then step back into A's cell (40,30).
    positions = [(0.0, 0.0, 0.0), (110.0, 0.0, 0.0), (40.0, 30.0, 0.0)]
    cur_areas = [0, 1, 0]

    core_wp = jnp.full((1, 2), NO_INDEX, dtype=jnp.int32)
    live_wp = np.asarray([NO_INDEX], dtype=np.int32)
    live_stage = np.asarray([NO_INDEX], dtype=np.int32)
    live_alive = np.asarray([False], dtype=np.bool_)
    live_pos: np.ndarray | None = None
    live_anchor: np.ndarray | None = None
    live_stuck: np.ndarray | None = None
    core_prev_pos: jax.Array | None = None

    core_seq: list[int] = []
    live_seq: list[int] = []
    for pos, area in zip(positions, cur_areas, strict=True):
        pos_arr = jnp.asarray([[pos, (20.0, 140.0, 0.0)]], dtype=jnp.float32)
        ag = state.agents._replace(
            pos=pos_arr,
            area_idx=jnp.asarray([[area, 2]], dtype=jnp.int32),
            waypoint_area_idx=core_wp,
        )
        core_wp = advance_waypoint_area_idx(ag, spec.tables, jnp.asarray([0], dtype=jnp.int32), prev_pos=core_prev_pos)
        core_prev_pos = pos_arr
        core_seq.append(int(core_wp[0, 0]))

        obs = Observation(
            time=0.1,
            player=1,
            position=pos,
            nav_area=area + 1,
            view=(0.0, 0.0),
            health=100,
            objective=LiveObjective(0, (20.0, 140.0, 0.0), 0.0, False),
        )
        live_wp, live_stage, live_alive, live_pos, live_anchor, live_stuck = advance_live_waypoints(
            [obs],
            live_wp,
            live_stage,
            live_alive,
            spec_live,
            prev_pos=live_pos,
            prev_anchor_pos=live_anchor,
            prev_stuck_ticks=live_stuck,
        )
        live_seq.append(int(live_wp[0]))

    # At A -> wp=B (1); within 24u of B -> advances to C (2); stepping back into A's Voronoi cell holds C (2)!
    assert core_seq == [1, 2, 2]
    assert live_seq == core_seq


def test_waypoint_segment_reach_catches_sprint_overshoot_and_guards_teleport() -> None:
    """2D segment check advances waypoints swept by a sprint tick and ignores teleport/respawn jumps."""
    from mapgen.build.core_policy import advance_live_waypoints  # noqa: PLC0415
    from mapgen.sim.core.step import advance_waypoint_area_idx  # noqa: PLC0415
    from mapgen.sim.policy import ObjectiveState as LiveObjective  # noqa: PLC0415
    from mapgen.sim.policy import Observation  # noqa: PLC0415

    # Chain A (-200, 0) -> B (0, 0) -> C (200, 0).
    areas = (
        SimArea(
            id=1,
            center=(-200.0, 0.0, 0.0),
            attributes=0,
            corners=((-260.0, -50.0, 0.0), (-140.0, -50.0, 0.0), (-140.0, 50.0, 0.0), (-260.0, 50.0, 0.0)),
            place="start",
        ),
        SimArea(
            id=2,
            center=(0.0, 0.0, 0.0),
            attributes=0,
            corners=((-60.0, -50.0, 0.0), (60.0, -50.0, 0.0), (60.0, 50.0, 0.0), (-60.0, 50.0, 0.0)),
            place="mid",
        ),
        SimArea(
            id=3,
            center=(200.0, 0.0, 0.0),
            attributes=0,
            corners=((140.0, -50.0, 0.0), (260.0, -50.0, 0.0), (260.0, 50.0, 0.0), (140.0, 50.0, 0.0)),
            place="goal",
        ),
    )
    edges = (
        SimEdge(source=1, target=2, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=1, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=3, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=3, target=2, distance=200.0, seconds=1.0, kind="walk"),
    )
    ids = [a.id for a in areas]
    sim_map = SimMap(
        map_name="test_waypoint_segment_reach",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(200.0, 0.0, 0.0), nav_areas=(3,)),
                attacker_spawn=SimZone(
                    name="att", team=TEAM_SECURITY, spawn_points=((-200.0, 0.0, 0.0),), nav_areas=(1,)
                ),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=((200.0, 0.0, 0.0),), nav_areas=(3,)
                ),
            ),
        ),
    )
    spec = map_spec_from_simmap(sim_map, num_agents=2, num_rays=0, shift_to_origin=False)
    spec_live = spec._replace(origin_xy=jnp.zeros((2,), dtype=jnp.float32))
    state, _ = sim_reset(jax.random.key(7), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    stage0 = jnp.asarray([0], dtype=jnp.int32)

    # 1) Sprint tick from (-25, 0) to (+25, 0) across waypoint B (0, 0): both endpoints > 24u away.
    ag_after_sprint = state.agents._replace(
        pos=jnp.asarray([[(25.0, 0.0, 0.0), (200.0, 0.0, 0.0)]], dtype=jnp.float32),
        area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
        waypoint_area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
    )
    prev_sprint = jnp.asarray([[(-25.0, 0.0, 0.0), (200.0, 0.0, 0.0)]], dtype=jnp.float32)
    # Point-only holds B (1); segment-to-point advances to C (2).
    wp_point_only = advance_waypoint_area_idx(ag_after_sprint, spec.tables, stage0, prev_pos=None)
    wp_segment = advance_waypoint_area_idx(ag_after_sprint, spec.tables, stage0, prev_pos=prev_sprint)
    assert int(wp_point_only[0, 0]) == 1
    assert int(wp_segment[0, 0]) == 2

    # Live inference matches core on the exact same sprint-overshoot transition.
    obs_after_sprint = Observation(
        time=0.2,
        player=1,
        position=(25.0, 0.0, 0.0),
        nav_area=2,
        view=(0.0, 0.0),
        health=100,
        objective=LiveObjective(0, (200.0, 0.0, 0.0), 0.0, False),
    )
    live_wp, _, _, live_pos, _, _ = advance_live_waypoints(
        [obs_after_sprint],
        np.asarray([1], dtype=np.int32),
        np.asarray([0], dtype=np.int32),
        np.asarray([True], dtype=np.bool_),
        spec_live,
        prev_pos=np.asarray([[-25.0, 0.0, 0.0]], dtype=np.float32),
    )
    assert int(live_wp[0]) == 2
    assert np.allclose(live_pos[0], [25.0, 0.0, 0.0])

    # 2) Teleport jump from (-200, 0) to (+120, 0) across B (0, 0): > 128u XY step must NOT trigger segment reach.
    ag_after_tp = state.agents._replace(
        pos=jnp.asarray([[(120.0, 0.0, 0.0), (200.0, 0.0, 0.0)]], dtype=jnp.float32),
        area_idx=jnp.asarray([[2, 2]], dtype=jnp.int32),
        waypoint_area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
    )
    prev_tp = jnp.asarray([[(-200.0, 0.0, 0.0), (200.0, 0.0, 0.0)]], dtype=jnp.float32)
    wp_tp = advance_waypoint_area_idx(ag_after_tp, spec.tables, stage0, prev_pos=prev_tp)
    assert int(wp_tp[0, 0]) == 1

    obs_after_tp = Observation(
        time=0.3,
        player=1,
        position=(120.0, 0.0, 0.0),
        nav_area=3,
        view=(0.0, 0.0),
        health=100,
        objective=LiveObjective(0, (200.0, 0.0, 0.0), 0.0, False),
    )
    live_tp_wp, _, _, _, _, _ = advance_live_waypoints(
        [obs_after_tp],
        np.asarray([1], dtype=np.int32),
        np.asarray([0], dtype=np.int32),
        np.asarray([True], dtype=np.bool_),
        spec_live,
        prev_pos=np.asarray([[-200.0, 0.0, 0.0]], dtype=np.float32),
    )
    assert int(live_tp_wp[0]) == 1

    # 3) Respawn transition (prev_alive=False) resets cleanly to fresh waypoint at respawn area without segment reach.
    obs_respawn = Observation(
        time=0.4,
        player=1,
        position=(-200.0, 0.0, 0.0),
        nav_area=1,
        view=(0.0, 0.0),
        health=100,
        objective=LiveObjective(0, (200.0, 0.0, 0.0), 0.0, False),
    )
    live_respawn_wp, _, _, _, _, _ = advance_live_waypoints(
        [obs_respawn],
        np.asarray([2], dtype=np.int32),
        np.asarray([0], dtype=np.int32),
        np.asarray([False], dtype=np.bool_),
        spec_live,
        prev_pos=np.asarray([[200.0, 0.0, 0.0]], dtype=np.float32),
    )
    assert int(live_respawn_wp[0]) == 1


def _stuck_recovery_simmap() -> SimMap:
    """Two-stage corridor map A (0,0) -> B (200,0) -> C (400,0) for stuck-waypoint recovery tests."""
    areas = (
        SimArea(
            id=1,
            center=(0.0, 0.0, 0.0),
            attributes=0,
            corners=((-60.0, -60.0, 0.0), (60.0, -60.0, 0.0), (60.0, 60.0, 0.0), (-60.0, 60.0, 0.0)),
            place="start",
        ),
        SimArea(
            id=2,
            center=(200.0, 0.0, 0.0),
            attributes=0,
            corners=((140.0, -60.0, 0.0), (260.0, -60.0, 0.0), (260.0, 60.0, 0.0), (140.0, 60.0, 0.0)),
            place="mid",
        ),
        SimArea(
            id=3,
            center=(400.0, 0.0, 0.0),
            attributes=0,
            corners=((340.0, -60.0, 0.0), (460.0, -60.0, 0.0), (460.0, 60.0, 0.0), (340.0, 60.0, 0.0)),
            place="goal",
        ),
    )
    edges = (
        SimEdge(source=1, target=2, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=1, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=2, target=3, distance=200.0, seconds=1.0, kind="walk"),
        SimEdge(source=3, target=2, distance=200.0, seconds=1.0, kind="walk"),
    )
    ids = [a.id for a in areas]
    return SimMap(
        map_name="test_waypoint_stuck_recovery",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)),
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(400.0, 0.0, 0.0), nav_areas=(3,)),
                attacker_spawn=SimZone(
                    name="att0", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(1,)
                ),
                defender_spawn=SimZone(
                    name="def0", team=TEAM_INSURGENT, spawn_points=((400.0, 0.0, 0.0),), nav_areas=(3,)
                ),
            ),
            SimStage(
                index=1,
                objective=SimObjective(kind="capture_zone", position=(0.0, 0.0, 0.0), nav_areas=(1,)),
                attacker_spawn=SimZone(
                    name="att1", team=TEAM_SECURITY, spawn_points=((400.0, 0.0, 0.0),), nav_areas=(3,)
                ),
                defender_spawn=SimZone(
                    name="def1", team=TEAM_INSURGENT, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(1,)
                ),
            ),
        ),
    )


def test_stuck_waypoint_recovery_reacquires_area_center_and_resumes_chaining() -> None:
    """An agent stuck with <48u 3D progress for 40 ticks re-acquires its own area center once and resumes chaining."""
    from mapgen.sim.core.step import (  # noqa: PLC0415
        WAYPOINT_STUCK_RECOVERED,
        WAYPOINT_STUCK_TICKS,
        advance_waypoint_state,
    )

    spec = map_spec_from_simmap(_stuck_recovery_simmap(), num_agents=2, num_rays=0, shift_to_origin=False)
    state, _ = sim_reset(jax.random.key(11), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    stage0 = jnp.asarray([0], dtype=jnp.int32)

    # Start swung out at (50, 50) in area 0 while holding downstream waypoint area 1 (200, 0).
    stuck_pos = jnp.asarray([[(50.0, 50.0, 0.0), (400.0, 0.0, 0.0)]], dtype=jnp.float32)
    ag = state.agents._replace(
        pos=stuck_pos,
        area_idx=jnp.asarray([[0, 2]], dtype=jnp.int32),
        waypoint_area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
        waypoint_anchor_pos=stuck_pos,
        waypoint_stuck_ticks=jnp.zeros((1, 2), dtype=jnp.int32),
    )

    # For ticks 1..39, small jitter (<48u from anchor) increments stuck_ticks without triggering recovery.
    prev_pos = stuck_pos
    for tick in range(1, WAYPOINT_STUCK_TICKS):
        jitter_pos = jnp.asarray([[(50.0 + float(tick % 2) * 5.0, 50.0, 0.0), (400.0, 0.0, 0.0)]], dtype=jnp.float32)
        ag = ag._replace(pos=jitter_pos)
        wp_out = advance_waypoint_state(ag, spec.tables, stage0, prev_pos=prev_pos)
        assert int(wp_out.waypoint_area_idx[0, 0]) == 1
        assert int(wp_out.waypoint_stuck_ticks[0, 0]) == tick
        ag = ag._replace(
            waypoint_area_idx=wp_out.waypoint_area_idx,
            waypoint_anchor_pos=wp_out.waypoint_anchor_pos,
            waypoint_stuck_ticks=wp_out.waypoint_stuck_ticks,
        )
        prev_pos = jitter_pos

    # On tick 40, recovery triggers: re-acquires current area_idx (0), anchors at stuck_pos, and sets sentinel (-1).
    ag = ag._replace(pos=stuck_pos)
    wp_recover = advance_waypoint_state(ag, spec.tables, stage0, prev_pos=prev_pos)
    assert int(wp_recover.waypoint_area_idx[0, 0]) == 0
    assert int(wp_recover.waypoint_stuck_ticks[0, 0]) == WAYPOINT_STUCK_RECOVERED
    assert np.allclose(np.asarray(wp_recover.waypoint_anchor_pos[0, 0]), [50.0, 50.0, 0.0])

    # Reaching area 0's center (10, 0) moves 64u (>48u) from (50, 50), clearing the sentinel and resuming to area 1.
    ag_at_center = ag._replace(
        pos=jnp.asarray([[(10.0, 0.0, 0.0), (400.0, 0.0, 0.0)]], dtype=jnp.float32),
        waypoint_area_idx=wp_recover.waypoint_area_idx,
        waypoint_anchor_pos=wp_recover.waypoint_anchor_pos,
        waypoint_stuck_ticks=wp_recover.waypoint_stuck_ticks,
    )
    wp_resumed = advance_waypoint_state(ag_at_center, spec.tables, stage0, prev_pos=stuck_pos)
    assert int(wp_resumed.waypoint_area_idx[0, 0]) == 1
    assert int(wp_resumed.waypoint_stuck_ticks[0, 0]) == 0


def test_waypoint_progress_above_threshold_never_triggers_stuck_recovery() -> None:
    """An agent making >=48u 3D progress (horizontal or vertical ladder climb) never triggers stuck recovery."""
    from mapgen.sim.core.step import (  # noqa: PLC0415
        WAYPOINT_STUCK_MIN_PROGRESS,
        WAYPOINT_STUCK_TICKS,
        advance_waypoint_state,
    )

    spec = map_spec_from_simmap(_stuck_recovery_simmap(), num_agents=2, num_rays=0, shift_to_origin=False)
    state, _ = sim_reset(jax.random.key(12), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    stage0 = jnp.asarray([0], dtype=jnp.int32)

    # 1) Horizontal XY progress >=48u every (WAYPOINT_STUCK_TICKS - 5) ticks never triggers recovery.
    start_pos = jnp.asarray([[(0.0, -30.0, 0.0), (400.0, 0.0, 0.0)]], dtype=jnp.float32)
    ag = state.agents._replace(
        pos=start_pos,
        area_idx=jnp.asarray([[0, 2]], dtype=jnp.int32),
        waypoint_area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
        waypoint_anchor_pos=start_pos,
        waypoint_stuck_ticks=jnp.zeros((1, 2), dtype=jnp.int32),
    )
    prev_pos = start_pos
    y_val = -30.0
    direction = 1.0
    progress_period = max(1, WAYPOINT_STUCK_TICKS - 5)
    for tick in range(WAYPOINT_STUCK_TICKS * 2 + 5):
        if tick > 0 and tick % progress_period == 0:
            y_val += direction * (WAYPOINT_STUCK_MIN_PROGRESS + 2.0)
            direction *= -1.0
        cur_pos = jnp.asarray([[(0.0, y_val, 0.0), (400.0, 0.0, 0.0)]], dtype=jnp.float32)
        ag = ag._replace(pos=cur_pos)
        wp_out = advance_waypoint_state(ag, spec.tables, stage0, prev_pos=prev_pos)
        assert int(wp_out.waypoint_area_idx[0, 0]) == 1
        assert int(wp_out.waypoint_stuck_ticks[0, 0]) < WAYPOINT_STUCK_TICKS
        ag = ag._replace(
            waypoint_area_idx=wp_out.waypoint_area_idx,
            waypoint_anchor_pos=wp_out.waypoint_anchor_pos,
            waypoint_stuck_ticks=wp_out.waypoint_stuck_ticks,
        )
        prev_pos = cur_pos

    # 2) Pure vertical Z progress (e.g. climbing a ladder >=72u with zero XY delta) resets stuck ticks,
    # whereas jumping in place (~50u < 72u) does NOT count as progress and still triggers recovery.
    ladder_start = jnp.asarray([[(50.0, 50.0, 0.0), (400.0, 0.0, 0.0)]], dtype=jnp.float32)
    ag_z = state.agents._replace(
        pos=ladder_start,
        area_idx=jnp.asarray([[0, 2]], dtype=jnp.int32),
        waypoint_area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
        waypoint_anchor_pos=ladder_start,
        waypoint_stuck_ticks=jnp.zeros((1, 2), dtype=jnp.int32),
    )
    prev_z = ladder_start
    for tick in range(1, WAYPOINT_STUCK_TICKS + 15):
        # Climb 8u/tick up to 80u (>= 72u ladder threshold within 10 ticks < WAYPOINT_STUCK_TICKS).
        z_val = float(min(tick % 20, 20 - (tick % 20)) * 8.0)
        cur_z = jnp.asarray([[(50.0, 50.0, z_val), (400.0, 0.0, 0.0)]], dtype=jnp.float32)
        ag_z = ag_z._replace(pos=cur_z)
        wp_out = advance_waypoint_state(ag_z, spec.tables, stage0, prev_pos=prev_z)
        assert int(wp_out.waypoint_area_idx[0, 0]) == 1
        assert 0 <= int(wp_out.waypoint_stuck_ticks[0, 0]) < WAYPOINT_STUCK_TICKS
        ag_z = ag_z._replace(
            waypoint_area_idx=wp_out.waypoint_area_idx,
            waypoint_anchor_pos=wp_out.waypoint_anchor_pos,
            waypoint_stuck_ticks=wp_out.waypoint_stuck_ticks,
        )
        prev_z = cur_z

    ag_jump = state.agents._replace(
        pos=ladder_start,
        area_idx=jnp.asarray([[0, 2]], dtype=jnp.int32),
        waypoint_area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
        waypoint_anchor_pos=ladder_start,
        waypoint_stuck_ticks=jnp.zeros((1, 2), dtype=jnp.int32),
    )
    prev_jump = ladder_start
    recovered_while_jumping = False
    for tick in range(1, WAYPOINT_STUCK_TICKS + 2):
        # Oscillate Z between 0 and 50u (a jump against an obstacle, below 72u).
        z_jump = 50.0 if (tick % 4) in (1, 2) else 0.0
        cur_jump = jnp.asarray([[(50.0, 50.0, z_jump), (400.0, 0.0, 0.0)]], dtype=jnp.float32)
        ag_jump = ag_jump._replace(pos=cur_jump)
        wp_out = advance_waypoint_state(ag_jump, spec.tables, stage0, prev_pos=prev_jump)
        if int(wp_out.waypoint_area_idx[0, 0]) == 0:
            recovered_while_jumping = True
            break
        ag_jump = ag_jump._replace(
            waypoint_area_idx=wp_out.waypoint_area_idx,
            waypoint_anchor_pos=wp_out.waypoint_anchor_pos,
            waypoint_stuck_ticks=wp_out.waypoint_stuck_ticks,
        )
        prev_jump = cur_jump
    assert recovered_while_jumping


def test_stuck_waypoint_recovery_skips_objective_zone_idle_and_repeat_loops() -> None:
    """Stuck recovery does not fire inside the objective zone, while idle, or a second time at the same spot."""
    from mapgen.build.core_policy import advance_live_waypoints  # noqa: PLC0415
    from mapgen.sim.core.step import (  # noqa: PLC0415
        WAYPOINT_STUCK_RECOVERED,
        WAYPOINT_STUCK_TICKS,
        advance_waypoint_state,
    )
    from mapgen.sim.policy import ObjectiveState as LiveObjective  # noqa: PLC0415
    from mapgen.sim.policy import Observation  # noqa: PLC0415

    spec = map_spec_from_simmap(_stuck_recovery_simmap(), num_agents=2, num_rays=0, shift_to_origin=False)
    spec_live = spec._replace(origin_xy=jnp.zeros((2,), dtype=jnp.float32))
    state, _ = sim_reset(jax.random.key(14), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    stage0 = jnp.asarray([0], dtype=jnp.int32)

    # 1) Inside the objective zone (area 2 at (400, 0)): never increments stuck_ticks or fires recovery.
    in_zone_pos = jnp.asarray([[(380.0, 0.0, 0.0), (0.0, 0.0, 0.0)]], dtype=jnp.float32)
    ag_zone = state.agents._replace(
        pos=in_zone_pos,
        area_idx=jnp.asarray([[2, 0]], dtype=jnp.int32),
        waypoint_area_idx=jnp.asarray([[1, 1]], dtype=jnp.int32),
        waypoint_anchor_pos=in_zone_pos,
        waypoint_stuck_ticks=jnp.zeros((1, 2), dtype=jnp.int32),
    )
    for _ in range(WAYPOINT_STUCK_TICKS + 5):
        wp_out = advance_waypoint_state(ag_zone, spec.tables, stage0, prev_pos=in_zone_pos)
        assert int(wp_out.waypoint_area_idx[0, 0]) == 1
        assert int(wp_out.waypoint_stuck_ticks[0, 0]) == 0
        ag_zone = ag_zone._replace(
            waypoint_area_idx=wp_out.waypoint_area_idx,
            waypoint_anchor_pos=wp_out.waypoint_anchor_pos,
            waypoint_stuck_ticks=wp_out.waypoint_stuck_ticks,
        )

    # 2) Standing still on purpose (moving_mask=False): neither core nor live inference fires recovery.
    idle_pos = jnp.asarray([[(50.0, 50.0, 0.0), (400.0, 0.0, 0.0)]], dtype=jnp.float32)
    ag_idle = state.agents._replace(
        pos=idle_pos,
        area_idx=jnp.asarray([[0, 2]], dtype=jnp.int32),
        waypoint_area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
        waypoint_anchor_pos=idle_pos,
        waypoint_stuck_ticks=jnp.zeros((1, 2), dtype=jnp.int32),
    )
    live_wp = np.asarray([1], dtype=np.int32)
    live_stage = np.asarray([0], dtype=np.int32)
    live_alive = np.asarray([True], dtype=np.bool_)
    live_pos = np.asarray([[50.0, 50.0, 0.0]], dtype=np.float32)
    live_anchor = np.asarray([[50.0, 50.0, 0.0]], dtype=np.float32)
    live_stuck = np.asarray([0], dtype=np.int32)
    obs_idle = Observation(
        time=0.1,
        player=1,
        position=(50.0, 50.0, 0.0),
        nav_area=1,
        view=(0.0, 0.0),
        health=100,
        objective=LiveObjective(0, (400.0, 0.0, 0.0), 0.0, False),
    )
    for _ in range(WAYPOINT_STUCK_TICKS + 5):
        wp_out = advance_waypoint_state(
            ag_idle, spec.tables, stage0, prev_pos=idle_pos, moving_mask=jnp.zeros((1, 2), dtype=jnp.bool_)
        )
        live_wp, live_stage, live_alive, live_pos, live_anchor, live_stuck = advance_live_waypoints(
            [obs_idle],
            live_wp,
            live_stage,
            live_alive,
            spec_live,
            prev_pos=live_pos,
            prev_anchor_pos=live_anchor,
            prev_stuck_ticks=live_stuck,
            moving_mask=np.asarray([False], dtype=np.bool_),
        )
        assert int(wp_out.waypoint_area_idx[0, 0]) == 1
        assert int(wp_out.waypoint_stuck_ticks[0, 0]) == 0
        assert int(live_wp[0]) == 1
        assert int(live_stuck[0]) == 0

    # 3) No endless recovery loop at the same spot (even when spot is <24u from area_idx center):
    # Stuck at (15, 0) in area 0 holding wp=1 -> tick 40 recovers to wp=0 with sentinel -1 ->
    # tick 41 immediately reaches area 0 (<24u) -> advances back to wp=1 while KEEPING sentinel -1 ->
    # ticks 42..100 NEVER fire recovery again while staying at (15, 0).
    loop_pos = jnp.asarray([[(15.0, 0.0, 0.0), (400.0, 0.0, 0.0)]], dtype=jnp.float32)
    ag_loop = state.agents._replace(
        pos=loop_pos,
        area_idx=jnp.asarray([[0, 2]], dtype=jnp.int32),
        waypoint_area_idx=jnp.asarray([[1, 2]], dtype=jnp.int32),
        waypoint_anchor_pos=loop_pos,
        waypoint_stuck_ticks=jnp.zeros((1, 2), dtype=jnp.int32),
    )
    recoveries = 0
    for _ in range(WAYPOINT_STUCK_TICKS * 2 + 10):
        wp_out = advance_waypoint_state(ag_loop, spec.tables, stage0, prev_pos=loop_pos)
        if int(wp_out.waypoint_area_idx[0, 0]) == 0:
            recoveries += 1
        ag_loop = ag_loop._replace(
            waypoint_area_idx=wp_out.waypoint_area_idx,
            waypoint_anchor_pos=wp_out.waypoint_anchor_pos,
            waypoint_stuck_ticks=wp_out.waypoint_stuck_ticks,
        )
    assert recoveries == 1
    assert int(ag_loop.waypoint_area_idx[0, 0]) == 1
    assert int(ag_loop.waypoint_stuck_ticks[0, 0]) == WAYPOINT_STUCK_RECOVERED


def test_live_waypoints_match_core_across_stuck_recovery_respawn_and_stage_change() -> None:
    """advance_live_waypoints matches advance_waypoint_state identically on stuck, respawn, and stage change."""
    from mapgen.build.core_policy import advance_live_waypoints  # noqa: PLC0415
    from mapgen.sim.core.step import WAYPOINT_STUCK_TICKS, advance_waypoint_state  # noqa: PLC0415
    from mapgen.sim.policy import ObjectiveState as LiveObjective  # noqa: PLC0415
    from mapgen.sim.policy import Observation  # noqa: PLC0415

    spec = map_spec_from_simmap(_stuck_recovery_simmap(), num_agents=2, num_rays=0, shift_to_origin=False)
    spec_live = spec._replace(origin_xy=jnp.zeros((2,), dtype=jnp.float32))
    state, _ = sim_reset(jax.random.key(13), spec.tables, spec.config, batch_size=1, rules=spec.rules)

    # Sequence: (pos, stage, alive)
    # 0: initial spawn at (50, 50) stage 0 -> acquires wp=1
    # 1..20: stuck at (50, 50) -> tick 20 triggers recovery to wp=0
    # 21..25: stay stuck 5 ticks -> stuck_ticks builds up to 5
    # 26: die -> wp=-1, stuck_ticks=0
    # 27: respawn at (0, 0) -> resets to wp=1, stuck_ticks=0
    # 28..35: hold at (50, 50) for 8 ticks -> stuck_ticks=8
    # 36: stage changes 0 -> 1 at (350, 50) -> resets to wp=1 (toward stage 1 goal area 0), stuck_ticks=0
    # 37..56: stuck at (350, 50) for 20 ticks -> tick 56 triggers recovery to wp=2 (area_idx=2)
    steps: list[tuple[tuple[float, float, float], int, bool]] = [
        ((50.0, 50.0, 0.0), 0, True),
        *[((50.0, 50.0, 0.0), 0, True)] * (WAYPOINT_STUCK_TICKS + 5),
        ((50.0, 50.0, 0.0), 0, False),
        ((0.0, 0.0, 0.0), 0, True),
        *[((50.0, 50.0, 0.0), 0, True)] * 8,
        ((350.0, 50.0, 0.0), 1, True),
        *[((350.0, 50.0, 0.0), 1, True)] * WAYPOINT_STUCK_TICKS,
    ]

    core_wp = jnp.full((1, 2), NO_INDEX, dtype=jnp.int32)
    core_anchor = jnp.full((1, 2, 3), jnp.nan, dtype=jnp.float32)
    core_stuck = jnp.zeros((1, 2), dtype=jnp.int32)
    core_prev_stage, core_prev_alive = NO_INDEX, False
    core_prev_pos = jnp.full((1, 2, 3), jnp.nan, dtype=jnp.float32)

    live_wp = np.asarray([NO_INDEX], dtype=np.int32)
    live_stage = np.asarray([NO_INDEX], dtype=np.int32)
    live_alive = np.asarray([False], dtype=np.bool_)
    live_pos: np.ndarray | None = None
    live_anchor: np.ndarray | None = None
    live_stuck: np.ndarray | None = None

    centers = np.asarray(spec.tables.area_centers[: int(spec.tables.num_areas)])
    obj_positions = [(400.0, 0.0, 0.0), (0.0, 0.0, 0.0)]

    core_wps: list[int] = []
    for idx, (pos, stage, alive) in enumerate(steps):
        nearest_area = int(np.argmin(np.sum((centers - np.asarray(pos, dtype=np.float32)) ** 2, axis=-1)))
        pos_arr = jnp.asarray([[pos, (400.0, 0.0, 0.0)]], dtype=jnp.float32)
        reset_0 = (stage != core_prev_stage) or (not alive) or (alive and not core_prev_alive)
        ag = state.agents._replace(
            pos=pos_arr,
            alive=jnp.asarray([[alive, True]], dtype=jnp.bool_),
            area_idx=jnp.asarray([[nearest_area, 2]], dtype=jnp.int32),
            waypoint_area_idx=core_wp,
            waypoint_anchor_pos=core_anchor,
            waypoint_stuck_ticks=core_stuck,
        )
        wp_out = advance_waypoint_state(
            ag,
            spec.tables,
            jnp.asarray([stage], dtype=jnp.int32),
            reset_mask=jnp.asarray([[reset_0, False]], dtype=jnp.bool_),
            prev_pos=core_prev_pos,
        )
        core_wp, core_anchor, core_stuck = wp_out
        core_prev_stage, core_prev_alive, core_prev_pos = stage, alive, pos_arr

        obs = Observation(
            time=0.1 * (idx + 1),
            player=1,
            position=pos,
            nav_area=nearest_area + 1,
            view=(0.0, 0.0),
            health=100 if alive else 0,
            objective=LiveObjective(stage, obj_positions[stage], 0.0, False),
        )
        live_wp, live_stage, live_alive, live_pos, live_anchor, live_stuck = advance_live_waypoints(
            [obs],
            live_wp,
            live_stage,
            live_alive,
            spec_live,
            prev_pos=live_pos,
            prev_anchor_pos=live_anchor,
            prev_stuck_ticks=live_stuck,
        )

        assert int(live_wp[0]) == int(core_wp[0, 0]), f"waypoint mismatch at step {idx}"
        assert int(live_stuck[0]) == int(core_stuck[0, 0]), f"stuck_ticks mismatch at step {idx}"
        assert np.allclose(live_anchor[0], np.asarray(core_anchor[0, 0])), f"anchor_pos mismatch at step {idx}"
        core_wps.append(int(core_wp[0, 0]))

    assert core_wps[0] == 1
    assert core_wps[WAYPOINT_STUCK_TICKS] == 0
    assert core_wps[WAYPOINT_STUCK_TICKS + 6] == NO_INDEX
    assert core_wps[WAYPOINT_STUCK_TICKS + 7] == 1
    assert core_wps[WAYPOINT_STUCK_TICKS + 16] == 1
    assert core_wps[-1] == 2
