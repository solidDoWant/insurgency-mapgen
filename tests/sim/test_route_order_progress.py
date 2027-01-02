"""Unit tests for smooth nav-route order progress reward for L0 directives and L1 orders."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.exams_l0_spawn import _broadcast_area_tables
from mapgen.sim.core.hierarchy_directives import (
    _DIRECTIVE_MOVE_DELTA_CLIP,
    _DIRECTIVE_MOVE_PROGRESS_SCALE,
    _L2_ORDER_DELTA_CLIP,
    _L2_ORDER_HOLD_BONUS,
    _L2_ORDER_PROGRESS_SCALE,
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_TAKE,
    MAX_COMPACT_ROUTED_TARGETS,
    MIN_ORDER_ROUTE_COVERAGE,
    BotOrder,
    L1Directive,
    _compact_routed_targets_ba,
    _directive_obedience_shaping,
    _l2_order_progress_reward,
    _order_route_progress,
    check_map_spec_order_route_coverage,
    measure_order_route_coverage,
    sample_synthetic_l1_directives,
    validate_order_route_coverage,
)
from mapgen.sim.core.hierarchy_joint import _lower_watch_yaw_and_pitch_shaping
from mapgen.sim.core.map_bridge import (
    DEFAULT_EXTRA_ROUTED_ORDER_AREAS,
    DEFAULT_MAX_ALL_PAIRS_AREAS,
    map_spec_from_simmap,
)
from mapgen.sim.core.map_bridge_nav import build_area_spatial_grid
from mapgen.sim.core.state import (
    NO_INDEX,
    TEAM_SECURITY,
    BucketCaps,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.train_runner import CoreTrainConfig, default_training_map_spec
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone


def _make_u_corridor_tables(*, with_area_grid: bool = False, batch_size: int | None = None) -> SimStaticTables:
    """Build a 5-area nav graph with a U-shaped detour around a wall plus an unreachable island.

    Layout (XY):
        Area 1 (0, 200) ---200u--- Area 2 (200, 200)
               |                          |
             200u         [WALL]        200u
               |                          |
        Area 0 (0, 0)              Area 3 (200, 0)        Area 4 (1000, 0) [unreachable]

    Walking from Area 0 (0, 0) toward the doorway at Area 1 (0, 200) INCREASES straight-line
    distance to Area 3 (200, 0), while DECREASING the smooth route distance.
    """
    base_spec = default_training_map_spec()
    area_cap = 8
    centers_np = np.zeros((area_cap, 3), dtype=np.float32)
    centers_np[0] = [0.0, 0.0, 0.0]
    centers_np[1] = [0.0, 200.0, 0.0]
    centers_np[2] = [200.0, 200.0, 0.0]
    centers_np[3] = [200.0, 0.0, 0.0]
    centers_np[4] = [1000.0, 0.0, 0.0]

    walk_dist_np = np.full((area_cap, area_cap), np.float32(np.inf), dtype=np.float32)
    walk_next_np = np.full((area_cap, area_cap), NO_INDEX, dtype=np.int32)
    for i in range(5):
        walk_dist_np[i, i] = 0.0
        walk_next_np[i, i] = i

    chain = [(0, 1, 200.0), (1, 2, 200.0), (2, 3, 200.0)]
    for u, v, d in chain:
        walk_dist_np[u, v] = d
        walk_dist_np[v, u] = d
        walk_next_np[u, v] = v
        walk_next_np[v, u] = u

    # Shortest paths along 0 <-> 1 <-> 2 <-> 3 (Area 4 stays disconnected).
    for k in range(4):
        for i in range(4):
            for j in range(4):
                cand = walk_dist_np[i, k] + walk_dist_np[k, j]
                if cand < walk_dist_np[i, j]:
                    walk_dist_np[i, j] = cand
                    walk_next_np[i, j] = walk_next_np[i, k]

    area_grid: jax.Array | None = None
    area_grid_meta: jax.Array | None = None
    if with_area_grid:
        grid_np, meta_np = build_area_spatial_grid(centers_np, num_areas=5, grid_size=16, k_nearest=4)
        area_grid = jnp.asarray(grid_np, dtype=jnp.int32)
        area_grid_meta = jnp.asarray(meta_np, dtype=jnp.float32)

    centers = jnp.asarray(centers_np, dtype=jnp.float32)
    walk_dist = jnp.asarray(walk_dist_np, dtype=jnp.float32)
    walk_next = jnp.asarray(walk_next_np, dtype=jnp.int32)
    num_areas = jnp.int32(5)

    if batch_size is not None:
        centers = jnp.broadcast_to(centers[None, ...], (batch_size, area_cap, 3))
        walk_dist = jnp.broadcast_to(walk_dist[None, ...], (batch_size, area_cap, area_cap))
        walk_next = jnp.broadcast_to(walk_next[None, ...], (batch_size, area_cap, area_cap))
        num_areas = jnp.full((batch_size,), 5, dtype=jnp.int32)
        if area_grid is not None and area_grid_meta is not None:
            area_grid = jnp.broadcast_to(area_grid[None, ...], (batch_size, *area_grid.shape))
            area_grid_meta = jnp.broadcast_to(area_grid_meta[None, ...], (batch_size, *area_grid_meta.shape))

    return base_spec.tables._replace(
        area_centers=centers,
        walk_dist=walk_dist,
        walk_next=walk_next,
        num_areas=num_areas,
        area_grid=area_grid,
        area_grid_meta=area_grid_meta,
    )


def _make_pair_states(
    prev_pos_ba: np.ndarray,
    next_pos_ba: np.ndarray,
    prev_area_ba: np.ndarray,
    next_area_ba: np.ndarray,
) -> tuple[SimState, SimState]:
    """Build minimal ``(prev_state, next_state)`` with all agents alive, standing, level pitch."""
    batch_size, num_agents = prev_area_ba.shape
    caps = BucketCaps(agents=num_agents, areas=8, rays=0)
    base = init_empty_state(jax.random.PRNGKey(0), batch_size=batch_size, caps=caps)
    vel = jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32).at[:, :, 0].set(150.0)
    prev_ag = base.agents._replace(
        alive=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        team=jnp.full((batch_size, num_agents), jnp.int8(TEAM_SECURITY), dtype=jnp.int8),
        pos=jnp.asarray(prev_pos_ba, dtype=jnp.float32),
        vel=vel,
        yaw=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        pitch=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        area_idx=jnp.asarray(prev_area_ba, dtype=jnp.int32),
    )
    next_ag = prev_ag._replace(
        pos=jnp.asarray(next_pos_ba, dtype=jnp.float32),
        area_idx=jnp.asarray(next_area_ba, dtype=jnp.int32),
    )
    return base._replace(agents=prev_ag), base._replace(agents=next_ag)


@pytest.mark.parametrize("with_area_grid", [False, True])
def test_l0_directive_rewards_detour_around_wall_and_penalizes_wall_press(with_area_grid: bool) -> None:
    """Walking toward the doorway rewards L0 even though straight-line hypot to target increases."""
    tables = _make_u_corridor_tables(with_area_grid=with_area_grid)
    # Lane 0: moves +20u toward doorway (0, 200) -> straight-line hypot to (200, 0) INCREASES, route DECREASES by 20u.
    # Lane 1: presses +20u straight toward wall/target (200, 0) -> straight-line hypot DECREASES, route INCREASES.
    prev_pos = np.zeros((2, 2, 3), dtype=np.float32)
    next_pos = np.zeros((2, 2, 3), dtype=np.float32)
    next_pos[0, 0, :2] = [0.0, 20.0]
    next_pos[1, 0, :2] = [20.0, 0.0]
    areas = np.zeros((2, 2), dtype=np.int32)
    prev_state, next_state = _make_pair_states(prev_pos, next_pos, areas, areas)

    directive = L1Directive(
        has_directive=jnp.ones((2, 2), dtype=jnp.bool_),
        target_xy=jnp.broadcast_to(jnp.asarray([200.0, 0.0], dtype=jnp.float32), (2, 2, 2)),
        watch_yaw=jnp.zeros((2, 2), dtype=jnp.float32),
        urgency=jnp.ones((2, 2), dtype=jnp.float32),
        utility_intent=jnp.zeros((2, 2), dtype=jnp.bool_),
        utility_kind=jnp.zeros((2, 2), dtype=jnp.int8),
    )
    action = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32)

    rew = _directive_obedience_shaping(
        prev_state,
        next_state,
        directive,
        action,
        controlled_agent=0,
        scale=1.0,
        tables=tables,
        directive_look_align_reward=0.0,
        no_vis_spin_penalty=0.0,
        no_vis_transit_crouch_penalty=0.0,
    )
    # Lane 0: exact +20u route progress * scale.
    expected_detour = _DIRECTIVE_MOVE_PROGRESS_SCALE * 20.0
    assert float(rew[0]) == pytest.approx(expected_detour, abs=1e-5)
    # Lane 1: moving straight toward the wall increases distance to doorway (0, 200) -> negative reward.
    assert float(rew[1]) < 0.0

    # Joint unfrozen L0 shaping matches the same route-progress sign and value.
    joint_rew, _ = _lower_watch_yaw_and_pitch_shaping(
        prev_state,
        next_state,
        directive,
        watch_yaw_reward=0.0,
        directive_move_reward=_DIRECTIVE_MOVE_PROGRESS_SCALE,
        no_vis_spin_penalty=0.0,
        no_vis_transit_crouch_penalty=0.0,
        n_att=None,
        controlled_agent=0,
        tables=tables,
    )
    assert float(joint_rew[0]) == pytest.approx(expected_detour, abs=1e-5)
    assert float(joint_rew[1]) < 0.0


@pytest.mark.parametrize("with_area_grid", [False, True])
def test_l1_order_progress_rewards_detour_in_single_and_team_modes(with_area_grid: bool) -> None:
    """L1 _l2_order_progress_reward uses route distance around walls in both single and team modes."""
    tables = _make_u_corridor_tables(with_area_grid=with_area_grid)
    # Agent 0 takes the detour (+Y toward doorway); Agent 1 presses toward wall (+X).
    prev_pos = np.zeros((2, 2, 3), dtype=np.float32)
    next_pos = np.zeros((2, 2, 3), dtype=np.float32)
    next_pos[0, 0, :2] = [0.0, 20.0]
    next_pos[0, 1, :2] = [20.0, 0.0]
    next_pos[1, 0, :2] = [0.0, 20.0]
    next_pos[1, 1, :2] = [20.0, 0.0]
    areas = np.zeros((2, 2), dtype=np.int32)
    prev_state, next_state = _make_pair_states(prev_pos, next_pos, areas, areas)

    orders = BotOrder(
        goal_kind=jnp.asarray([[GOAL_MOVE, GOAL_MOVE], [GOAL_LEAVE, GOAL_LEAVE]], dtype=jnp.int8),
        target_xy=jnp.broadcast_to(jnp.asarray([200.0, 0.0], dtype=jnp.float32), (2, 2, 2)),
        urgency=jnp.ones((2, 2), dtype=jnp.float32),
        utility_intent=jnp.zeros((2, 2), dtype=jnp.bool_),
        has_order=jnp.ones((2,), dtype=jnp.bool_),
    )

    team_rew = _l2_order_progress_reward(prev_state, next_state, orders, tables=tables, n_att=2)
    expected_move = _L2_ORDER_PROGRESS_SCALE * 20.0
    # Lane 0 (GOAL_MOVE): agent 0 detour is positive, agent 1 wall-press is negative.
    assert float(team_rew[0, 0]) == pytest.approx(expected_move, abs=1e-5)
    assert float(team_rew[0, 1]) < 0.0
    # Lane 1 (GOAL_LEAVE): moving along route toward target is negative; moving away from doorway is positive.
    assert float(team_rew[1, 0]) == pytest.approx(-expected_move, abs=1e-5)
    assert float(team_rew[1, 1]) > 0.0

    # Single-agent mode (n_att=None) matches agent 0 of team mode.
    single_rew = _l2_order_progress_reward(
        prev_state,
        next_state,
        orders,
        tables=tables,
        n_att=None,
        controlled_agent=0,
    )
    assert float(single_rew[0]) == pytest.approx(float(team_rew[0, 0]), abs=1e-6)
    assert float(single_rew[1]) == pytest.approx(float(team_rew[1, 0]), abs=1e-6)


def test_same_area_uses_smooth_straight_line_progress() -> None:
    """Within the target's nav area, progress uses exact straight-line hypot to target_xy."""
    tables = _make_u_corridor_tables(with_area_grid=True)
    prev_pos = np.zeros((1, 2, 3), dtype=np.float32)
    next_pos = np.zeros((1, 2, 3), dtype=np.float32)
    prev_pos[0, 0, :2] = [170.0, 0.0]
    next_pos[0, 0, :2] = [185.0, 0.0]
    areas = np.full((1, 2), 3, dtype=np.int32)
    prev_state, next_state = _make_pair_states(prev_pos, next_pos, areas, areas)

    target_xy = jnp.broadcast_to(jnp.asarray([210.0, 0.0], dtype=jnp.float32), (1, 2, 2))
    directive = L1Directive(
        has_directive=jnp.ones((1, 2), dtype=jnp.bool_),
        target_xy=target_xy,
        watch_yaw=jnp.zeros((1, 2), dtype=jnp.float32),
        urgency=jnp.ones((1, 2), dtype=jnp.float32),
        utility_intent=jnp.zeros((1, 2), dtype=jnp.bool_),
        utility_kind=jnp.zeros((1, 2), dtype=jnp.int8),
    )
    action = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32)
    l0_rew = _directive_obedience_shaping(
        prev_state,
        next_state,
        directive,
        action,
        controlled_agent=0,
        scale=1.0,
        tables=tables,
        directive_look_align_reward=0.0,
        no_vis_spin_penalty=0.0,
        no_vis_transit_crouch_penalty=0.0,
    )
    assert float(l0_rew[0]) == pytest.approx(_DIRECTIVE_MOVE_PROGRESS_SCALE * 15.0, abs=1e-5)

    orders = BotOrder(
        goal_kind=jnp.full((1, 2), jnp.int8(GOAL_TAKE), dtype=jnp.int8),
        target_xy=target_xy,
        urgency=jnp.ones((1, 2), dtype=jnp.float32),
        utility_intent=jnp.zeros((1, 2), dtype=jnp.bool_),
        has_order=jnp.ones((1,), dtype=jnp.bool_),
    )
    l1_rew = _l2_order_progress_reward(prev_state, next_state, orders, tables=tables, n_att=None, controlled_agent=0)
    # Within arrival radius (25u <= 128u), GOAL_TAKE earns both progress and hold bonus.
    assert float(l1_rew[0]) == pytest.approx(_L2_ORDER_PROGRESS_SCALE * 15.0 + _L2_ORDER_HOLD_BONUS, abs=1e-5)


@pytest.mark.parametrize("with_area_grid", [False, True])
def test_off_mesh_target_snaps_to_nearest_valid_area(with_area_grid: bool) -> None:
    """Target inside a wall or off the nav mesh snaps to nearest valid area and routes cleanly."""
    tables = _make_u_corridor_tables(with_area_grid=with_area_grid)
    prev_pos = np.zeros((1, 2, 3), dtype=np.float32)
    next_pos = np.zeros((1, 2, 3), dtype=np.float32)
    next_pos[0, 0, :2] = [0.0, 15.0]
    areas = np.zeros((1, 2), dtype=np.int32)
    prev_state, next_state = _make_pair_states(prev_pos, next_pos, areas, areas)

    # Off-mesh point (260, -50) is closest to Area 3 (200, 0).
    off_mesh_target = jnp.broadcast_to(jnp.asarray([260.0, -50.0], dtype=jnp.float32), (1, 2, 2))
    orders = BotOrder(
        goal_kind=jnp.full((1, 2), jnp.int8(GOAL_MOVE), dtype=jnp.int8),
        target_xy=off_mesh_target,
        urgency=jnp.ones((1, 2), dtype=jnp.float32),
        utility_intent=jnp.zeros((1, 2), dtype=jnp.bool_),
        has_order=jnp.ones((1,), dtype=jnp.bool_),
    )
    rew = _l2_order_progress_reward(prev_state, next_state, orders, tables=tables, n_att=None, controlled_agent=0)
    assert float(rew[0]) == pytest.approx(_L2_ORDER_PROGRESS_SCALE * 15.0, abs=1e-5)


@pytest.mark.parametrize("with_area_grid", [False, True])
def test_unreachable_target_returns_zero_progress_without_nan_or_inf(with_area_grid: bool) -> None:
    """Unreachable target produces exact 0.0 progress reward with no NaN or inf for L0 and L1."""
    tables = _make_u_corridor_tables(with_area_grid=with_area_grid)
    prev_pos = np.zeros((4, 2, 3), dtype=np.float32)
    next_pos = np.zeros((4, 2, 3), dtype=np.float32)
    next_pos[:, 0, :2] = [20.0, 0.0]
    areas = np.zeros((4, 2), dtype=np.int32)
    prev_state, next_state = _make_pair_states(prev_pos, next_pos, areas, areas)

    # Area 4 at (1000, 0) is disconnected (walk_dist = inf, walk_next = -1).
    unreachable_target = jnp.broadcast_to(jnp.asarray([1000.0, 0.0], dtype=jnp.float32), (4, 2, 2))

    directive = L1Directive(
        has_directive=jnp.ones((4, 2), dtype=jnp.bool_),
        target_xy=unreachable_target,
        watch_yaw=jnp.zeros((4, 2), dtype=jnp.float32),
        urgency=jnp.ones((4, 2), dtype=jnp.float32),
        utility_intent=jnp.zeros((4, 2), dtype=jnp.bool_),
        utility_kind=jnp.zeros((4, 2), dtype=jnp.int8),
    )
    action = jnp.zeros((4, FLAT_ACTION_DIM), dtype=jnp.float32)
    l0_rew = _directive_obedience_shaping(
        prev_state,
        next_state,
        directive,
        action,
        controlled_agent=0,
        scale=1.0,
        tables=tables,
        directive_look_align_reward=0.0,
        no_vis_spin_penalty=0.0,
        no_vis_transit_crouch_penalty=0.0,
    )
    assert np.all(np.isfinite(np.asarray(l0_rew)))
    assert np.all(np.asarray(l0_rew) == 0.0)

    orders = BotOrder(
        goal_kind=jnp.asarray(
            [[GOAL_MOVE, GOAL_MOVE], [GOAL_TAKE, GOAL_TAKE], [GOAL_HOLD, GOAL_HOLD], [GOAL_LEAVE, GOAL_LEAVE]],
            dtype=jnp.int8,
        ),
        target_xy=unreachable_target,
        urgency=jnp.ones((4, 2), dtype=jnp.float32),
        utility_intent=jnp.zeros((4, 2), dtype=jnp.bool_),
        has_order=jnp.ones((4,), dtype=jnp.bool_),
    )
    l1_rew = _l2_order_progress_reward(prev_state, next_state, orders, tables=tables, n_att=2)
    assert np.all(np.isfinite(np.asarray(l1_rew)))
    assert np.all(np.asarray(l1_rew) == 0.0)


def test_batched_tables_jit_and_boundary_symmetry() -> None:
    """Route progress compiles cleanly under jax.jit with batched tables and is symmetric across area borders."""
    tables = _make_u_corridor_tables(with_area_grid=True, batch_size=2)
    # Lane 0 crosses from Area 0 (0, 95) -> Area 1 (0, 105); Lane 1 crosses back Area 1 (0, 105) -> Area 0 (0, 95).
    prev_xy = jnp.asarray([[0.0, 95.0], [0.0, 105.0]], dtype=jnp.float32)
    next_xy = jnp.asarray([[0.0, 105.0], [0.0, 95.0]], dtype=jnp.float32)
    prev_area = jnp.asarray([0, 1], dtype=jnp.int32)
    next_area = jnp.asarray([1, 0], dtype=jnp.int32)
    target_xy = jnp.asarray([[200.0, 0.0], [200.0, 0.0]], dtype=jnp.float32)

    @jax.jit
    def _run(
        p_xy: jax.Array,
        n_xy: jax.Array,
        p_a: jax.Array,
        n_a: jax.Array,
        t_xy: jax.Array,
        *,
        tbl: SimStaticTables,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _order_route_progress(p_xy, n_xy, p_a, n_a, t_xy, tables=tbl, delta_clip=35.0)

    delta, next_d, reach = _run(prev_xy, next_xy, prev_area, next_area, target_xy, tbl=tables)
    assert bool(jnp.all(reach))
    assert bool(jnp.all(jnp.isfinite(delta)))
    assert bool(jnp.all(jnp.isfinite(next_d)))
    # Forward crossing is positive, reverse crossing is exact opposite (net 0 across boundary oscillation).
    assert float(delta[0]) > 0.0
    assert float(delta[0] + delta[1]) == pytest.approx(0.0, abs=1e-5)


def _make_large_walled_grid_sim_map(grid_n: int = 20, step_u: float = 96.0) -> SimMap:
    """Build a ``grid_n x grid_n`` (> 256 areas) nav grid with a wall dividing left/right halves.

    A doorway at the top row (``y == grid_n - 1``) connects the left half (``x < mid``) and
    right half (``x >= mid``), forcing a multi-hop detour around the dividing wall.
    """
    mid = grid_n // 2
    areas: list[SimArea] = []
    half = 0.45 * step_u
    for ix in range(grid_n):
        for iy in range(grid_n):
            aid = ix * grid_n + iy + 1
            cx = float(ix) * step_u + step_u
            cy = float(iy) * step_u + step_u
            corners = (
                (cx - half, cy - half, 0.0),
                (cx + half, cy - half, 0.0),
                (cx + half, cy + half, 0.0),
                (cx - half, cy + half, 0.0),
            )
            areas.append(SimArea(id=aid, center=(cx, cy, 0.0), corners=corners, attributes=0, place=""))

    edges: list[SimEdge] = []
    for ix in range(grid_n):
        for iy in range(grid_n):
            u = ix * grid_n + iy + 1
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = ix + dx, iy + dy
                if not (0 <= nx < grid_n and 0 <= ny < grid_n):
                    continue
                # Wall between columns (mid - 1) and mid except doorway at top row (iy == grid_n - 1).
                if ((ix == mid - 1 and nx == mid) or (ix == mid and nx == mid - 1)) and iy < grid_n - 1:
                    continue
                v = nx * grid_n + ny + 1
                edges.append(SimEdge(source=u, target=v, distance=step_u, seconds=step_u / 200.0, kind="walk"))

    att_area = areas[0]
    def_area = areas[-1]
    obj_area = areas[mid * grid_n + (grid_n // 2)]
    stage = SimStage(
        index=0,
        objective=SimObjective(kind="capture_zone", position=obj_area.center, nav_areas=(obj_area.id,)),
        attacker_spawn=SimZone(
            name="att", team=TEAM_SECURITY, spawn_points=(att_area.center,), nav_areas=(att_area.id,)
        ),
        defender_spawn=SimZone(name="def", team=2, spawn_points=(def_area.center,), nav_areas=(def_area.id,)),
    )
    return SimMap(
        map_name="synthetic_large_walled",
        attacking_team=TEAM_SECURITY,
        areas=tuple(areas),
        edges=tuple(edges),
        stages=(stage,),
        visibility=np.zeros((0, 0), dtype=np.uint8),
    )


def test_sparse_large_map_expands_routed_targets_and_achieves_high_order_coverage() -> None:
    """Large sparse maps (> 256 areas) add distributed routed targets and hit >= 95% order coverage."""
    sim_map = _make_large_walled_grid_sim_map(grid_n=20, step_u=96.0)
    assert len(sim_map.areas) == 400
    assert len(sim_map.areas) > DEFAULT_MAX_ALL_PAIRS_AREAS

    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=0, weapon_stats_doc=None)
    num_areas = spec.valid_area_count
    walk_dist_np = np.asarray(jax.device_get(spec.tables.walk_dist[:num_areas, :num_areas]), dtype=np.float32)

    # Routed target columns are finite from almost every area in the connected component.
    routed_col_counts = np.sum(np.isfinite(walk_dist_np), axis=0)
    full_routed_cols = np.flatnonzero(routed_col_counts >= num_areas - 1)
    assert full_routed_cols.size >= DEFAULT_EXTRA_ROUTED_ORDER_AREAS
    assert full_routed_cols.size < num_areas  # Remains sparse, not full all-pairs.

    # Pre-training route coverage check succeeds and hits >= 95% (ideally 100%) while preserving short orders.
    cov = check_map_spec_order_route_coverage(spec, seed=7, num_samples=512, min_coverage=MIN_ORDER_ROUTE_COVERAGE)
    assert cov["total_movement_orders"] > 0.0
    assert cov["route_coverage"] >= MIN_ORDER_ROUTE_COVERAGE
    assert cov["nav_route_share"] >= 0.80

    # Verify detour reward around the dividing wall pays positive progress for a routed target on the other side.
    # Start on left side of wall at (ix=mid-1, iy=0); pick a routed target on right side (ix >= mid, iy <= 5).
    wta = spec.tables.walk_target_areas
    routed_areas = (
        [int(np.asarray(jax.device_get(wta))[int(c)]) for c in full_routed_cols]
        if wta is not None
        else [int(c) for c in full_routed_cols]
    )
    right_routed = [a for a in routed_areas if a >= 0 and (a // 20) >= 10 and (a % 20) <= 5]
    assert right_routed, "Expected distributed routed targets on the right side of the dividing wall"
    tgt_idx = right_routed[0]
    start_idx = 9 * 20 + 0  # (ix=9, iy=0), immediately left of wall
    centers_np = np.asarray(jax.device_get(spec.tables.area_centers), dtype=np.float32)
    start_xy = centers_np[start_idx, :2]
    tgt_xy = centers_np[tgt_idx, :2]

    # Moving +Y toward the top doorway reduces route distance even though straight-line distance may not.
    prev_xy = jnp.asarray([start_xy, start_xy], dtype=jnp.float32)
    next_xy = jnp.asarray([start_xy + np.asarray([0.0, 20.0]), start_xy + np.asarray([20.0, 0.0])], dtype=jnp.float32)
    areas_arr = jnp.asarray([start_idx, start_idx], dtype=jnp.int32)
    tgt_arr = jnp.asarray([tgt_xy, tgt_xy], dtype=jnp.float32)
    delta, _, reach = _order_route_progress(
        prev_xy, next_xy, areas_arr, areas_arr, tgt_arr, tables=spec.tables, delta_clip=35.0
    )
    assert bool(jnp.all(reach))
    assert float(delta[0]) > 15.0  # Detour toward doorway earns positive progress.
    assert float(delta[1]) < 0.0  # Pressing straight into the wall earns negative progress.


def test_short_unrouted_offset_pays_straight_line_only_when_sdf_free() -> None:
    """Short unrouted orders pay straight-line progress when SDF-free and 0.0 when blocked by a wall."""
    tables = _make_u_corridor_tables(with_area_grid=False)
    # Build a 32x32 SDF grid (512u x 512u at CELL=16u): open everywhere except a vertical wall at x in [128, 160).
    sdf_open = np.full((32, 32), 64.0, dtype=np.float32)
    sdf_walled = sdf_open.copy()
    sdf_walled[8:10, :] = -16.0  # Solid wall at x in [128, 160)

    # Place Area 0 at (64, 64) and Area 3 at (224, 64) (distance 160u <= 512u), but REMOVE walk route 0 -> 3
    # to simulate an unrouted target area on a sparse map.
    centers_np = np.asarray(jax.device_get(tables.area_centers), dtype=np.float32).copy()
    centers_np[0] = [64.0, 64.0, 0.0]
    centers_np[3] = [224.0, 64.0, 0.0]
    walk_dist_np = np.asarray(jax.device_get(tables.walk_dist), dtype=np.float32).copy()
    walk_next_np = np.asarray(jax.device_get(tables.walk_next), dtype=np.int32).copy()
    walk_dist_np[0, 3] = np.float32(np.inf)
    walk_next_np[0, 3] = NO_INDEX

    open_tables = tables._replace(
        area_centers=jnp.asarray(centers_np),
        walk_dist=jnp.asarray(walk_dist_np),
        walk_next=jnp.asarray(walk_next_np),
        hull_sdf_stand=jnp.asarray(sdf_open),
    )
    walled_tables = open_tables._replace(hull_sdf_stand=jnp.asarray(sdf_walled))

    prev_xy = jnp.asarray([[64.0, 64.0]], dtype=jnp.float32)
    next_xy = jnp.asarray([[84.0, 64.0]], dtype=jnp.float32)
    cur_area = jnp.asarray([0], dtype=jnp.int32)
    target_xy = jnp.asarray([[224.0, 64.0]], dtype=jnp.float32)

    delta_open, _, reach_open = _order_route_progress(
        prev_xy, next_xy, cur_area, cur_area, target_xy, tables=open_tables, delta_clip=35.0
    )
    assert bool(reach_open[0])
    assert float(delta_open[0]) == pytest.approx(20.0, abs=1e-5)

    delta_walled, _, reach_walled = _order_route_progress(
        prev_xy, next_xy, cur_area, cur_area, target_xy, tables=walled_tables, delta_clip=35.0
    )
    assert not bool(reach_walled[0])
    assert float(delta_walled[0]) == 0.0


def test_route_coverage_guard_raises_below_threshold() -> None:
    """validate_order_route_coverage raises ValueError when movement order route coverage < 95%."""
    tables = _make_u_corridor_tables(with_area_grid=True)
    # 10 agents at Area 0 (0, 0), all ordered to unreachable Area 4 (1000, 0) -> 0% route coverage.
    pos_xy = jnp.zeros((2, 5, 2), dtype=jnp.float32)
    area_idx = jnp.zeros((2, 5), dtype=jnp.int32)
    unrouted_dir = L1Directive(
        has_directive=jnp.ones((2, 5), dtype=jnp.bool_),
        target_xy=jnp.broadcast_to(jnp.asarray([1000.0, 0.0], dtype=jnp.float32), (2, 5, 2)),
        watch_yaw=jnp.zeros((2, 5), dtype=jnp.float32),
        urgency=jnp.ones((2, 5), dtype=jnp.float32),
        utility_intent=jnp.zeros((2, 5), dtype=jnp.bool_),
        utility_kind=jnp.zeros((2, 5), dtype=jnp.int8),
    )

    stats = measure_order_route_coverage(pos_xy, area_idx, unrouted_dir, tables)
    assert stats["total_movement_orders"] == 10.0
    assert stats["route_coverage"] == 0.0
    assert stats["unrouted_share"] == 1.0

    with pytest.raises(ValueError, match="below required minimum"):
        validate_order_route_coverage(pos_xy, area_idx, unrouted_dir, tables, context="unit_test")

    # Sanity check: synthetic directives sampled on the same graph pass the guard cleanly.
    caps = BucketCaps(agents=5, areas=8, rays=0)
    base = init_empty_state(jax.random.PRNGKey(0), batch_size=2, caps=caps)
    state = base._replace(
        agents=base.agents._replace(
            alive=jnp.ones((2, 5), dtype=jnp.bool_),
            active_mask=jnp.ones((2, 5), dtype=jnp.bool_),
            pos=jnp.zeros((2, 5, 3), dtype=jnp.float32),
            area_idx=area_idx,
        )
    )
    sampled = sample_synthetic_l1_directives(jax.random.PRNGKey(1), state, tables)
    ok_stats = validate_order_route_coverage(pos_xy, area_idx, sampled, tables, context="unit_test_ok")
    assert ok_stats["route_coverage"] >= MIN_ORDER_ROUTE_COVERAGE


def test_compact_routed_targets_caps_width_without_area_cap_blowup() -> None:
    """Compact routed target pool stays <= MAX_COMPACT_ROUTED_TARGETS (512) even when area_cap > 512."""
    sim_map = _make_large_walled_grid_sim_map(grid_n=25, step_u=96.0)
    assert len(sim_map.areas) == 625  # area_cap = 1024 > MAX_COMPACT_ROUTED_TARGETS (512)
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, weapon_stats_doc=None)
    assert int(spec.tables.area_centers.shape[0]) == 1024

    cur_area = jnp.zeros((3, 4), dtype=jnp.int32)
    compact = _compact_routed_targets_ba(cur_area, spec.tables)
    assert int(compact.cand_valid.shape[-1]) == MAX_COMPACT_ROUTED_TARGETS
    assert compact.cand_valid.shape == (3, 4, MAX_COMPACT_ROUTED_TARGETS)
    assert compact.target_xy.shape == (MAX_COMPACT_ROUTED_TARGETS, 2)
    assert bool(jnp.all(compact.has_any))

    # Also verify batched 3D tables path stays compact at <= MAX_COMPACT_ROUTED_TARGETS.
    walk_cols = int(spec.tables.walk_dist.shape[-1])
    batched_tables = spec.tables._replace(
        area_centers=jnp.broadcast_to(spec.tables.area_centers[None, ...], (3, 1024, 3)),
        walk_dist=jnp.broadcast_to(spec.tables.walk_dist[None, ...], (3, 1024, walk_cols)),
        walk_next=jnp.broadcast_to(spec.tables.walk_next[None, ...], (3, 1024, walk_cols)),
        walk_target_col=(
            None
            if spec.tables.walk_target_col is None
            else jnp.broadcast_to(spec.tables.walk_target_col[None, ...], (3, 1024))
        ),
        walk_target_areas=(
            None
            if spec.tables.walk_target_areas is None
            else jnp.broadcast_to(spec.tables.walk_target_areas[None, ...], (3, walk_cols))
        ),
        num_areas=jnp.full((3,), spec.valid_area_count, dtype=jnp.int32),
    )
    compact_3d = _compact_routed_targets_ba(cur_area, batched_tables)
    assert compact_3d.cand_valid.shape == (3, 4, MAX_COMPACT_ROUTED_TARGETS)
    assert compact_3d.target_xy.shape == (3, MAX_COMPACT_ROUTED_TARGETS, 2)
    assert bool(jnp.all(compact_3d.has_any))


def test_compact_routed_targets_survives_disconnected_batch0_agent0() -> None:
    """When batch 0 agent 0 sits on a disconnected area, the rest of the batch keeps full routed targets."""
    sim_map = _make_large_walled_grid_sim_map(grid_n=20, step_u=96.0)
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, weapon_stats_doc=None)
    num_areas = spec.valid_area_count
    # Disconnect area 0 (make its outgoing walk_dist inf except self) so agent (0, 0) is isolated.
    wd_np = np.asarray(jax.device_get(spec.tables.walk_dist), dtype=np.float32).copy()
    wn_np = np.asarray(jax.device_get(spec.tables.walk_next), dtype=np.int32).copy()
    wd_np[0, :] = np.float32(np.inf)
    wn_np[0, :] = NO_INDEX
    wd_np[0, 0] = np.float32(0.0)
    wn_np[0, 0] = 0
    tables = spec.tables._replace(
        walk_dist=jnp.asarray(wd_np),
        walk_next=jnp.asarray(wn_np),
        objective_area_idx=None,  # Verify agent-row probing alone recovers without objective_area_idx.
    )

    batch_size, n_agents = 8, 4
    area_idx = jnp.full((batch_size, n_agents), 50, dtype=jnp.int32).at[0, 0].set(0)
    compact = _compact_routed_targets_ba(area_idx, tables)
    # Full routed target pool (~259 areas) is recovered despite agent (0, 0) being isolated.
    valid_targets = int(jnp.sum(compact.target_idx >= 0))
    assert valid_targets >= DEFAULT_EXTRA_ROUTED_ORDER_AREAS
    # Connected agents (all except (0, 0)) have full routed targets and >= 95% order coverage.
    assert bool(jnp.all(compact.has_any.at[0, 0].set(True)))

    centers_np = np.asarray(jax.device_get(tables.area_centers), dtype=np.float32)
    pos = jnp.asarray(centers_np[np.asarray(area_idx)], dtype=jnp.float32)
    caps = BucketCaps(agents=n_agents, areas=int(spec.config.caps.areas), rays=0)
    base = init_empty_state(jax.random.PRNGKey(11), batch_size=batch_size, caps=caps)
    alive_connected = jnp.ones((batch_size, n_agents), dtype=jnp.bool_).at[0, 0].set(False)
    state = base._replace(
        agents=base.agents._replace(
            alive=jnp.ones((batch_size, n_agents), dtype=jnp.bool_),
            active_mask=jnp.ones((batch_size, n_agents), dtype=jnp.bool_),
            pos=pos,
            area_idx=area_idx,
        )
    )
    sampled = sample_synthetic_l1_directives(jax.random.PRNGKey(12), state, tables)
    cov = validate_order_route_coverage(
        pos[..., :2], area_idx, sampled, tables, alive_mask=alive_connected, context="disconnected_b0a0"
    )
    assert cov["route_coverage"] >= MIN_ORDER_ROUTE_COVERAGE
    assert num_areas == 400


def test_border_crossing_asymmetric_jump_telescopes_to_zero() -> None:
    """Crossing back and forth across an asymmetric 80u nav-area border jump sums to exact 0.0."""
    # Area 0 at (0, 0), Area 1 at (0, 200), Area 2 at (200, 200), Area 3 at (200, 0).
    # Create an 80u route jump across the 0 <-> 1 border by moving 10u across the midpoint while
    # walk_dist[0, 3]=600 and walk_dist[1, 3]=400 (with an off-center crossing at (0, 140) <-> (0, 150)
    # plus a 120u detour jump on area 0 -> 1).
    tables = _make_u_corridor_tables(with_area_grid=False)
    wd_np = np.asarray(jax.device_get(tables.walk_dist), dtype=np.float32).copy()
    # Set walk_dist[1, 3] = 480u while walk_dist[2, 3] = 200u so crossing 0 -> 1 drops route_dist by > 100u.
    wd_np[1, 3] = 480.0
    tables = tables._replace(walk_dist=jnp.asarray(wd_np))

    assert _DIRECTIVE_MOVE_DELTA_CLIP >= 400.0
    assert _L2_ORDER_DELTA_CLIP >= 400.0

    # Lane 0 crosses Area 0 -> Area 1 (route_dist drops ~80u); Lane 1 crosses Area 1 -> Area 0 (rises ~80u).
    prev_xy = jnp.asarray([[0.0, 95.0], [0.0, 105.0]], dtype=jnp.float32)
    next_xy = jnp.asarray([[0.0, 105.0], [0.0, 95.0]], dtype=jnp.float32)
    prev_area = jnp.asarray([0, 1], dtype=jnp.int32)
    next_area = jnp.asarray([1, 0], dtype=jnp.int32)
    target_xy = jnp.asarray([[200.0, 0.0], [200.0, 0.0]], dtype=jnp.float32)

    delta, _, reach = _order_route_progress(
        prev_xy,
        next_xy,
        prev_area,
        next_area,
        target_xy,
        tables=tables,
        delta_clip=_DIRECTIVE_MOVE_DELTA_CLIP,
    )
    assert bool(jnp.all(reach))
    assert abs(float(delta[0])) > 50.0  # Unclipped beyond the old 35u clip.
    assert float(delta[0] + delta[1]) == pytest.approx(0.0, abs=1e-5)


def test_combat_spawn_picker_ignores_extra_routed_order_areas() -> None:
    """Combat spawn walk_dist mask is identical with extra_routed_order_areas=256 vs 0."""
    sim_map = _make_large_walled_grid_sim_map(grid_n=20, step_u=96.0)
    spec_256 = map_spec_from_simmap(
        sim_map, num_agents=4, num_rays=0, weapon_stats_doc=None, extra_routed_order_areas=256
    )
    spec_0 = map_spec_from_simmap(sim_map, num_agents=4, num_rays=0, weapon_stats_doc=None, extra_routed_order_areas=0)

    # Raw walk_dist differs dramatically (256 extra routed columns vs 0).
    raw_256 = np.asarray(jax.device_get(spec_256.tables.walk_dist), dtype=np.float32)
    raw_0 = np.asarray(jax.device_get(spec_0.tables.walk_dist), dtype=np.float32)
    assert int(np.sum(np.isfinite(raw_256))) > int(np.sum(np.isfinite(raw_0))) + 50_000

    # Combat spawn picker's _broadcast_area_tables masks out the 256 extra columns -> identical routed distances!
    _, _, wd_spawn_256, valid_256, _ = _broadcast_area_tables(spec_256.tables, batch_size=4)
    _, _, wd_spawn_0, valid_0, _ = _broadcast_area_tables(spec_0.tables, batch_size=4)
    np.testing.assert_array_equal(np.asarray(jax.device_get(valid_256)), np.asarray(jax.device_get(valid_0)))
    assert spec_256.tables.walk_target_areas is not None
    assert spec_0.tables.walk_target_areas is not None
    wta_256 = np.asarray(jax.device_get(spec_256.tables.walk_target_areas), dtype=np.int32)
    wta_0 = np.asarray(jax.device_get(spec_0.tables.walk_target_areas), dtype=np.int32)
    wd_256_np = np.asarray(jax.device_get(wd_spawn_256[0]), dtype=np.float32)
    wd_0_np = np.asarray(jax.device_get(wd_spawn_0[0]), dtype=np.float32)
    # Every original objective/spawn target column matches bit-for-bit, and extra columns have no multi-hop entries.
    orig_targets = {int(t) for t in wta_0.tolist() if int(t) >= 0}
    for col_0, tgt in enumerate(wta_0.tolist()):
        if tgt >= 0:
            col_256 = int(np.flatnonzero(wta_256 == tgt)[0])
            np.testing.assert_array_equal(wd_256_np[:, col_256], wd_0_np[:, col_0])
    wn_256_np = np.asarray(jax.device_get(spec_256.tables.walk_next), dtype=np.int32)
    for col_256, tgt in enumerate(wta_256.tolist()):
        if tgt >= 0 and tgt not in orig_targets:
            # Non-direct multi-hop entries in extra columns must be masked to inf.
            non_direct = wn_256_np[:, col_256] != tgt
            assert np.all(np.isinf(wd_256_np[non_direct, col_256]))


def test_l0_curriculum_session_runs_route_coverage_guard() -> None:
    """Default L0 curriculum session builder fails fast when a map has < 95% order route coverage."""
    train_l0_path = Path(__file__).resolve().parents[2] / "scripts" / "train" / "train_l0.py"
    spec = importlib.util.spec_from_file_location("_test_train_l0_guard", train_l0_path)
    assert spec is not None
    assert spec.loader is not None
    train_l0_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = train_l0_mod
    try:
        spec.loader.exec_module(train_l0_mod)
    finally:
        sys.modules.pop(spec.name, None)

    sim_map = _make_large_walled_grid_sim_map(grid_n=4, step_u=96.0)
    map_spec = map_spec_from_simmap(sim_map, max_all_pairs_areas=256)
    # Break walk_dist so no multi-hop targets are routed and clear SDF so straight-line is blocked too.
    bad_sdf = (
        jnp.full_like(map_spec.tables.hull_sdf_stand, -10.0) if map_spec.tables.hull_sdf_stand is not None else None
    )
    bad_tables = map_spec.tables._replace(
        walk_dist=jnp.full_like(map_spec.tables.walk_dist, jnp.inf),
        hull_sdf_stand=bad_sdf,
    )
    bad_spec = map_spec._replace(tables=bad_tables)

    cfg = CoreTrainConfig(
        batch_size=2,
        include_l1_directive=True,
        directive_reward_scale=1.0,
    )
    with pytest.raises(ValueError, match="below required minimum"):
        train_l0_mod._build_l0_curriculum_session([bad_spec], cfg, train_l0_mod.DEFAULT_L0_CURRICULUM[0])
