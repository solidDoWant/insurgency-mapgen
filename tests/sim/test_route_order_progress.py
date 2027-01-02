"""Unit tests for smooth nav-route order progress reward for L0 directives and L1 orders."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.hierarchy_directives import (
    _DIRECTIVE_MOVE_PROGRESS_SCALE,
    _L2_ORDER_HOLD_BONUS,
    _L2_ORDER_PROGRESS_SCALE,
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_TAKE,
    BotOrder,
    L1Directive,
    _directive_obedience_shaping,
    _l2_order_progress_reward,
    _order_route_progress,
)
from mapgen.sim.core.hierarchy_joint import _lower_watch_yaw_and_pitch_shaping
from mapgen.sim.core.map_bridge_nav import build_area_spatial_grid
from mapgen.sim.core.state import (
    NO_INDEX,
    TEAM_SECURITY,
    BucketCaps,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.train_runner import default_training_map_spec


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
