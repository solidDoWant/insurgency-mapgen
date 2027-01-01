"""Unit tests for pure-JAX core movement physics and invariants."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.movement import (
    CRAWL_LOWER_SECONDS,
    MAX_PRONE_ENTER_PITCH,
    MAX_VIEW_PITCH,
    WEAPON_RAISE_SECONDS,
    MoveAction,
    idle_move_action,
    step_movement,
    weight_speed_factor,
)
from mapgen.sim.core.state import (
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    AgentState,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.hullfield import CELL, GRAVITY, HULL_HALF_WIDTH
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED, RUN_SPEED
from mapgen.sim.movement import PRONE_SPEED
from mapgen.sim.stamina import JUMP_TAKE, REGAIN, SPRINT_TAKE, stamina_max


def _make_tables(
    *,
    num_areas: int = 4,
    area_cap: int = 64,
    hull_grid: jax.Array | None = None,
    hull_free: jax.Array | None = None,
    hull_sdf_stand: jax.Array | None = None,
) -> SimStaticTables:
    centers = np.zeros((area_cap, 3), dtype=np.float32)
    for i in range(num_areas):
        centers[i] = [i * 200.0, 0.0, 0.0]
    return SimStaticTables(
        area_centers=jnp.asarray(centers, dtype=jnp.float32),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((256,), dtype=jnp.int32),
        edge_dst=jnp.zeros((256,), dtype=jnp.int32),
        edge_flags=jnp.zeros((256,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(num_areas),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        hull_grid=hull_grid,
        hull_free=hull_free,
        hull_sdf_stand=hull_sdf_stand,
    )


def _make_agents(batch: int = 1, num_agents: int = 2) -> tuple[SimConfig, AgentState]:
    caps = BucketCaps(agents=num_agents)
    config = SimConfig(caps=caps)
    state = init_empty_state(jax.random.PRNGKey(0), batch, caps)
    agents = state.agents._replace(
        alive=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        stamina=jnp.full((batch, num_agents), float(stamina_max(60.0)), dtype=jnp.float32),
        on_ground=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        pos=jnp.broadcast_to(
            jnp.asarray([[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]], dtype=jnp.float32)[None, :num_agents, :],
            (batch, num_agents, 3),
        ).copy(),
    )
    return config, agents


def _assert_no_float64(tree: object) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "dtype"):
            assert leaf.dtype != jnp.float64, f"unexpected float64 leaf with shape {leaf.shape}"


def test_speed_caps_by_stance_sprint_and_weight() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()

    def run_move(stance: int, sprint: bool, wf: float | None = None, steps: int = 20) -> float:
        cur = agents._replace(stance=jnp.full((1, 2), stance, dtype=jnp.int8))
        action = idle_move_action(1, 2)._replace(
            move_xy=jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=jnp.float32), (1, 2, 2)),
            want_stance=jnp.full((1, 2), stance, dtype=jnp.int8),
            want_sprint=jnp.full((1, 2), sprint, dtype=jnp.bool_),
        )
        weight_arr = None if wf is None else jnp.full((1, 2), wf, dtype=jnp.float32)
        for _ in range(steps):
            cur = step_movement(cur, action, tables, config, weight_factor=weight_arr)
        return float(jnp.linalg.norm(cur.vel[0, 0, :2]))

    v_run = run_move(STANCE_STAND, False)
    v_sprint = run_move(STANCE_STAND, True)
    v_crouch = run_move(STANCE_CROUCH, False)
    v_prone = run_move(STANCE_PRONE, False)
    v_heavy = run_move(STANCE_STAND, True, wf=float(weight_speed_factor(jnp.float32(640.0))))

    assert v_run == pytest.approx(RUN_SPEED, rel=1e-3)
    assert v_sprint == pytest.approx(MAX_SPEED, rel=1e-3)
    assert v_crouch == pytest.approx(MAX_CROUCH_SPEED, rel=1e-3)
    assert v_prone == pytest.approx(PRONE_SPEED, rel=1e-3)
    assert v_sprint > v_run > v_crouch > v_prone
    assert v_heavy < v_sprint
    assert v_heavy == pytest.approx(MAX_SPEED * 0.8, rel=1e-3)


def test_stamina_drain_and_recovery() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    full = float(stamina_max(60.0))

    sprint_action = idle_move_action(1, 2)._replace(
        move_xy=jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=jnp.float32), (1, 2, 2)),
        want_sprint=jnp.ones((1, 2), dtype=jnp.bool_),
    )
    after_sprint = step_movement(agents, sprint_action, tables, config)
    assert float(after_sprint.stamina[0, 0]) == pytest.approx(full - SPRINT_TAKE * config.dt, abs=1e-3)

    rest_action = idle_move_action(1, 2)
    after_recover = step_movement(after_sprint, rest_action, tables, config)
    expected = min(full, float(after_sprint.stamina[0, 0]) + REGAIN * config.dt)
    assert float(after_recover.stamina[0, 0]) == pytest.approx(expected, abs=1e-3)


def test_yaw_wrap_and_pitch_clamp() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    cur = agents._replace(
        yaw=jnp.full((1, 2), 175.0, dtype=jnp.float32),
        pitch=jnp.full((1, 2), 85.0, dtype=jnp.float32),
        motor=agents.motor._replace(turn_rate_scale=jnp.full((1, 2), 10.0, dtype=jnp.float32)),
    )
    action = idle_move_action(1, 2)._replace(
        yaw_delta=jnp.full((1, 2), 20.0, dtype=jnp.float32),
        pitch_delta=jnp.full((1, 2), 40.0, dtype=jnp.float32),
    )
    nxt = step_movement(cur, action, tables, config)
    assert -180.0 <= float(nxt.yaw[0, 0]) < 180.0
    assert float(nxt.yaw[0, 0]) == pytest.approx(-165.0, abs=1e-3)
    assert float(nxt.pitch[0, 0]) == pytest.approx(MAX_VIEW_PITCH, abs=1e-3)

    down_action = idle_move_action(1, 2)._replace(
        pitch_delta=jnp.full((1, 2), -500.0, dtype=jnp.float32),
    )
    for _ in range(10):
        nxt = step_movement(nxt, down_action, tables, config)
    assert float(nxt.pitch[0, 0]) == pytest.approx(-MAX_VIEW_PITCH, abs=1e-3)


def test_wall_slide_along_blocked_boundary() -> None:
    # Build a 64x64 walkable grid with a vertical solid wall at x >= 20 cells.
    grid = np.ones((64, 64), dtype=bool)
    wall_x_cell = 20
    grid[wall_x_cell:, :] = False
    tables = _make_tables(hull_grid=jnp.asarray(grid))
    config, agents = _make_agents(batch=1, num_agents=2)

    wall_world_x = wall_x_cell * CELL
    start_x = wall_world_x - HULL_HALF_WIDTH - 4.0
    cur = agents._replace(
        pos=jnp.asarray([[[start_x, 120.0, 0.0], [60.0, 120.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.full((1, 2), 45.0, dtype=jnp.float32),
    )
    diag = np.asarray([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], dtype=np.float32)
    action = idle_move_action(1, 2)._replace(
        move_xy=jnp.broadcast_to(jnp.asarray(diag), (1, 2, 2)),
    )
    for _ in range(15):
        cur = step_movement(cur, action, tables, config)

    # Agent 0 must never clip past the wall face minus its hull half-width, while sliding +Y.
    assert float(cur.pos[0, 0, 0]) <= wall_world_x - HULL_HALF_WIDTH + 1e-3
    assert float(cur.pos[0, 0, 1]) > 140.0


def test_edge_midpoint_post_blocks_footprint_clipping() -> None:
    # Place a single-cell thin post centered on the agent's Y centerline so it sits between
    # the two front corners (x + r, y +/- r) and only contacts the front edge midpoint (x + r, y).
    grid = np.ones((64, 64), dtype=bool)
    post_x_cell = 20
    post_y_cell = 20
    grid[post_x_cell, post_y_cell] = False
    tables = _make_tables(hull_grid=jnp.asarray(grid))
    config, agents = _make_agents(batch=1, num_agents=2)

    post_world_x = post_x_cell * CELL
    post_center_y = (post_y_cell + 0.5) * CELL
    start_x = post_world_x - HULL_HALF_WIDTH - 2.0
    cur = agents._replace(
        pos=jnp.asarray([[[start_x, post_center_y, 0.0], [60.0, 60.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.zeros((1, 2), dtype=jnp.float32),
    )
    action = idle_move_action(1, 2)._replace(
        move_xy=jnp.asarray([[[1.0, 0.0], [0.0, 0.0]]], dtype=jnp.float32),
    )
    for _ in range(10):
        cur = step_movement(cur, action, tables, config)

    assert float(cur.pos[0, 0, 0]) <= post_world_x - HULL_HALF_WIDTH + 1e-3


def test_pairwise_separation_on_slope_updates_floor_z() -> None:
    # Stepped slope rising along +X: flat at z=0 up to cell 22, z=14 at cells 23-27, z=24 at cells >= 28.
    floor_grid = np.zeros((64, 64), dtype=np.float32)
    floor_grid[23:28, :] = 14.0
    floor_grid[28:, :] = 24.0
    tables = _make_tables(hull_grid=jnp.asarray(floor_grid))
    config, agents = _make_agents(batch=1, num_agents=2)

    # Start both agents overlapping on the flat section so enemy separation pushes agent 1 onto the z=14 step.
    cur = agents._replace(
        pos=jnp.asarray([[[160.0, 160.0, 0.0], [162.0, 160.0, 0.0]]], dtype=jnp.float32),
        team=jnp.asarray([[2, 3]], dtype=jnp.int8),
        on_ground=jnp.ones((1, 2), dtype=jnp.bool_),
    )
    after_sep = step_movement(cur, idle_move_action(1, 2), tables, config)

    assert float(after_sep.pos[0, 1, 0]) > 168.0
    assert float(after_sep.pos[0, 1, 2]) == pytest.approx(14.0, abs=1e-3)

    # Subsequent uphill movement must continue smoothly onto the z=24 terrace without freezing.
    walk_up = idle_move_action(1, 2)._replace(
        move_xy=jnp.asarray([[[0.0, 0.0], [1.0, 0.0]]], dtype=jnp.float32),
    )
    nxt = after_sep
    for _ in range(10):
        nxt = step_movement(nxt, walk_up, tables, config)

    assert float(nxt.pos[0, 1, 0]) > float(after_sep.pos[0, 1, 0]) + 40.0
    assert float(nxt.pos[0, 1, 2]) == pytest.approx(24.0, abs=1e-3)


def test_jump_arc_and_fall_damage() -> None:
    floor_grid = jnp.zeros((64, 64), dtype=jnp.float32)
    tables = _make_tables(hull_grid=floor_grid)
    config, agents = _make_agents(batch=1, num_agents=2)
    start_stamina = float(agents.stamina[0, 0])
    cur = agents._replace(
        pos=jnp.asarray([[[120.0, 120.0, 0.0], [260.0, 120.0, 420.0]]], dtype=jnp.float32),
        on_ground=jnp.asarray([[True, False]], dtype=jnp.bool_),
    )
    jump_action = idle_move_action(1, 2)._replace(
        want_jump=jnp.asarray([[True, False]], dtype=jnp.bool_),
    )
    after_takeoff = step_movement(cur, jump_action, tables, config)
    assert bool(after_takeoff.motor.airborne_jump[0, 0])
    assert float(after_takeoff.pos[0, 0, 2]) > 0.0
    assert float(after_takeoff.stamina[0, 0]) == pytest.approx(start_stamina - JUMP_TAKE, abs=1e-2)

    # Release jump and step until both agents land.
    max_z = float(after_takeoff.pos[0, 0, 2])
    idle = idle_move_action(1, 2)
    nxt = after_takeoff
    for _ in range(20):
        nxt = step_movement(nxt, idle, tables, config)
        max_z = max(max_z, float(nxt.pos[0, 0, 2]))

    assert max_z > 30.0
    assert bool(nxt.on_ground[0, 0])
    assert float(nxt.pos[0, 0, 2]) == pytest.approx(0.0, abs=1e-3)
    assert float(nxt.health[0, 0]) == pytest.approx(100.0, abs=1e-3)

    # High drop on agent 1 deals fall damage matching engine gravity physics.
    expected_speed = float(np.sqrt(2.0 * GRAVITY * 420.0))
    assert expected_speed > 580.0
    assert float(nxt.health[0, 1]) < 100.0


def test_ladder_climb_vertical() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    cur = agents._replace(
        on_ladder=jnp.asarray([[True, False]], dtype=jnp.bool_),
        on_ground=jnp.asarray([[False, True]], dtype=jnp.bool_),
    )
    action = idle_move_action(1, 2)._replace(
        move_xy=jnp.asarray([[[1.0, 0.0], [0.0, 0.0]]], dtype=jnp.float32),
    )
    nxt = step_movement(cur, action, tables, config)
    assert float(nxt.pos[0, 0, 2]) > float(cur.pos[0, 0, 2]) + 10.0


def test_pairwise_agent_separation() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    # Place opposing-team agents almost on top of each other in the same z band.
    cur = agents._replace(
        pos=jnp.asarray([[[100.0, 100.0, 0.0], [105.0, 100.0, 0.0]]], dtype=jnp.float32),
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
    )
    nxt = step_movement(cur, idle_move_action(1, 2), tables, config)
    gap = float(jnp.linalg.norm(nxt.pos[0, 0, :2] - nxt.pos[0, 1, :2]))
    assert gap >= 2.0 * HULL_HALF_WIDTH - 1e-2


def test_area_index_update_ignores_padded_buckets() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables(num_areas=3, area_cap=64)
    # Place agent 0 near valid area 2 (x=400), agent 1 far out where padded areas lie at (0,0,0).
    cur = agents._replace(
        pos=jnp.asarray([[[390.0, 0.0, 0.0], [5.0, 0.0, 0.0]]], dtype=jnp.float32),
    )
    nxt = step_movement(cur, idle_move_action(1, 2), tables, config)
    assert int(nxt.area_idx[0, 0]) == 2
    assert int(nxt.area_idx[0, 1]) == 0


def test_prone_entry_blocked_when_looking_too_far_upward() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    want_prone = idle_move_action(1, 2)._replace(
        want_stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8),
    )

    # Standing or crouching while looking > 10 degrees upward ignores the prone order.
    for start_stance in (STANCE_STAND, STANCE_CROUCH):
        cur = agents._replace(
            stance=jnp.full((1, 2), start_stance, dtype=jnp.int8),
            pitch=jnp.asarray([[MAX_PRONE_ENTER_PITCH + 0.1, 45.0]], dtype=jnp.float32),
        )
        nxt = step_movement(cur, want_prone, tables, config)
        assert int(nxt.stance[0, 0]) == start_stance
        assert int(nxt.stance[0, 1]) == start_stance

    # Looking at or below 10 degrees upward (10, 0, or downward) allows entering prone.
    for start_stance in (STANCE_STAND, STANCE_CROUCH):
        for pitch_pair in ([MAX_PRONE_ENTER_PITCH, 0.0], [-30.0, -89.0]):
            cur = agents._replace(
                stance=jnp.full((1, 2), start_stance, dtype=jnp.int8),
                pitch=jnp.asarray([pitch_pair], dtype=jnp.float32),
            )
            nxt = step_movement(cur, want_prone, tables, config)
            assert int(nxt.stance[0, 0]) == STANCE_PRONE
            assert int(nxt.stance[0, 1]) == STANCE_PRONE

    # Already prone agents may look upward past 10 degrees without being forced out of prone.
    cur_prone = agents._replace(
        stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8),
        pitch=jnp.asarray([[45.0, 80.0]], dtype=jnp.float32),
    )
    look_up_prone = want_prone._replace(
        pitch_delta=jnp.full((1, 2), 5.0, dtype=jnp.float32),
    )
    nxt_prone = step_movement(cur_prone, look_up_prone, tables, config)
    assert int(nxt_prone.stance[0, 0]) == STANCE_PRONE
    assert int(nxt_prone.stance[0, 1]) == STANCE_PRONE
    assert float(nxt_prone.pitch[0, 0]) > 45.0
    assert float(nxt_prone.pitch[0, 1]) > 80.0


def test_prone_firing_freezes_movement_and_drops_jump_sprint_slide() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    cur = agents._replace(
        stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8),
        vel=jnp.asarray([[[PRONE_SPEED, 0.0, 0.0], [PRONE_SPEED, 0.0, 0.0]]], dtype=jnp.float32),
        on_ground=jnp.ones((1, 2), dtype=jnp.bool_),
    )
    action = idle_move_action(1, 2)._replace(
        move_xy=jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=jnp.float32), (1, 2, 2)),
        want_jump=jnp.ones((1, 2), dtype=jnp.bool_),
        want_sprint=jnp.ones((1, 2), dtype=jnp.bool_),
        want_slide=jnp.ones((1, 2), dtype=jnp.bool_),
        want_stance=jnp.asarray([[STANCE_PRONE, STANCE_STAND]], dtype=jnp.int8),
    )
    firing = jnp.asarray([[True, False]], dtype=jnp.bool_)
    nxt = step_movement(cur, action, tables, config, firing=firing)

    # Agent 0 is prone and firing: horizontal velocity freezes, position holds, and jump/sprint/slide are dropped.
    assert float(jnp.linalg.norm(nxt.vel[0, 0, :2])) == pytest.approx(0.0, abs=1e-5)
    assert float(nxt.pos[0, 0, 0]) == pytest.approx(float(cur.pos[0, 0, 0]), abs=1e-4)
    assert int(nxt.stance[0, 0]) == STANCE_PRONE
    assert bool(nxt.on_ground[0, 0])
    assert not bool(nxt.motor.airborne_jump[0, 0])
    assert float(nxt.motor.sprint_time[0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert int(nxt.motor.slide_ticks[0, 0]) == 0

    # Agent 1 is prone and not firing: allowed to rise to standing and move.
    assert int(nxt.stance[0, 1]) == STANCE_STAND
    assert float(jnp.linalg.norm(nxt.vel[0, 1, :2])) > 0.0


def test_prone_firing_allows_standing_up_after_cooldown() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()

    # While prone_cooldown is still active, rising is blocked by the cooldown even if requested.
    cur_cd = agents._replace(
        stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8),
        on_ground=jnp.ones((1, 2), dtype=jnp.bool_),
        motor=agents.motor._replace(prone_cooldown=jnp.asarray([[0.5, 0.0]], dtype=jnp.float32)),
    )
    action = idle_move_action(1, 2)._replace(
        want_stance=jnp.asarray([[STANCE_STAND, STANCE_CROUCH]], dtype=jnp.int8),
    )
    firing = jnp.ones((1, 2), dtype=jnp.bool_)

    nxt = step_movement(cur_cd, action, tables, config, firing=firing)
    # Agent 0 still has prone_cooldown > 0 so stays prone; Agent 1 has cooldown 0 so rises to crouch while firing.
    assert int(nxt.stance[0, 0]) == STANCE_PRONE
    assert int(nxt.stance[0, 1]) == STANCE_CROUCH
    assert int(nxt.motor.stance_from[0, 1]) == STANCE_PRONE
    assert float(nxt.motor.stance_timer[0, 1]) > 0.0

    # Once Agent 0's cooldown expires while fire is still held, Agent 0 rises to standing.
    cur_ready = cur_cd._replace(
        motor=cur_cd.motor._replace(prone_cooldown=jnp.zeros((1, 2), dtype=jnp.float32)),
    )
    nxt_ready = step_movement(cur_ready, action, tables, config, firing=firing)
    assert int(nxt_ready.stance[0, 0]) == STANCE_STAND
    assert int(nxt_ready.motor.stance_from[0, 0]) == STANCE_PRONE
    assert float(nxt_ready.motor.stance_timer[0, 0]) > 0.0


def test_prone_entry_blocked_when_airborne() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    want_prone = idle_move_action(1, 2)._replace(
        want_stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8),
    )

    for start_stance in (STANCE_STAND, STANCE_CROUCH):
        cur = agents._replace(
            stance=jnp.full((1, 2), start_stance, dtype=jnp.int8),
            on_ground=jnp.asarray([[False, True]], dtype=jnp.bool_),
            pos=jnp.asarray([[[0.0, 0.0, 80.0], [500.0, 0.0, 0.0]]], dtype=jnp.float32),
        )
        nxt = step_movement(cur, want_prone, tables, config)
        assert int(nxt.stance[0, 0]) == start_stance
        assert int(nxt.stance[0, 1]) == STANCE_PRONE


def test_stance_transition_cannot_be_reversed_midway() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()

    # Start rising from prone to standing (prone_cooldown = 0).
    cur = agents._replace(
        stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8),
        on_ground=jnp.ones((1, 2), dtype=jnp.bool_),
    )
    want_stand = idle_move_action(1, 2)._replace(
        want_stance=jnp.full((1, 2), STANCE_STAND, dtype=jnp.int8),
    )
    mid = step_movement(cur, want_stand, tables, config)
    assert int(mid.stance[0, 0]) == STANCE_STAND
    assert int(mid.motor.stance_from[0, 0]) == STANCE_PRONE
    assert float(mid.motor.stance_timer[0, 0]) > 0.0

    # Ordering prone or crouch mid-transition must be ignored until stance_timer completes.
    reverse = idle_move_action(1, 2)._replace(
        want_stance=jnp.asarray([[STANCE_PRONE, STANCE_CROUCH]], dtype=jnp.int8),
    )
    while float(mid.motor.stance_timer[0, 0]) > 1e-3:
        prev_timer = float(mid.motor.stance_timer[0, 0])
        mid = step_movement(mid, reverse, tables, config)
        assert int(mid.stance[0, 0]) == STANCE_STAND
        assert int(mid.stance[0, 1]) == STANCE_STAND
        assert float(mid.motor.stance_timer[0, 0]) < prev_timer

    # Once stance_timer reaches 0, the next stance order is accepted.
    done = step_movement(mid, reverse, tables, config)
    assert int(done.stance[0, 0]) == STANCE_PRONE
    assert int(done.stance[0, 1]) == STANCE_CROUCH


def test_prone_crawl_and_transition_weapon_ready_timer() -> None:
    caps = BucketCaps(agents=2)
    config = SimConfig(dt=0.1, caps=caps, enable_weapon_lowering=True)
    _, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()

    # Crawling prone lowers weapon after >= CRAWL_LOWER_SECONDS (0.25s).
    cur = agents._replace(stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8))
    crawl_act = idle_move_action(1, 2)._replace(
        move_xy=jnp.asarray([[[1.0, 0.0], [0.0, 0.0]]], dtype=jnp.float32),
        want_stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8),
    )
    # 0.2s of crawling (< 0.25s): weapon still ready.
    for _ in range(2):
        cur = step_movement(cur, crawl_act, tables, config)
    assert float(cur.motor.crawl_time[0, 0]) < CRAWL_LOWER_SECONDS
    assert float(cur.motor.weapon_ready_timer[0, 0]) == pytest.approx(0.0, abs=1e-5)

    # 0.3s of crawling (>= 0.25s): weapon lowered for crawling agent, stationary prone agent remains ready.
    cur = step_movement(cur, crawl_act, tables, config)
    assert float(cur.motor.crawl_time[0, 0]) >= CRAWL_LOWER_SECONDS
    assert float(cur.motor.weapon_ready_timer[0, 0]) == pytest.approx(WEAPON_RAISE_SECONDS, abs=1e-5)
    assert float(cur.motor.weapon_ready_timer[0, 1]) == pytest.approx(0.0, abs=1e-5)

    # Stopping crawl decelerates to rest (sv_stopspeed_prone = 45) and counts weapon_ready_timer back to 0.
    stop_act = idle_move_action(1, 2)._replace(
        want_stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8),
    )
    for _ in range(5):
        cur = step_movement(cur, stop_act, tables, config)
    assert float(cur.motor.weapon_ready_timer[0, 0]) == pytest.approx(0.0, abs=1e-5)

    # Entering prone lowers weapon for the duration of the prone transition.
    stand_cur = agents._replace(stance=jnp.full((1, 2), STANCE_STAND, dtype=jnp.int8))
    go_prone = idle_move_action(1, 2)._replace(
        want_stance=jnp.full((1, 2), STANCE_PRONE, dtype=jnp.int8),
    )
    trans = step_movement(stand_cur, go_prone, tables, config)
    assert float(trans.motor.stance_timer[0, 0]) > 0.0
    assert float(trans.motor.weapon_ready_timer[0, 0]) > 0.0

    # Disabling enable_weapon_lowering keeps weapon_ready_timer at 0.
    config_off = SimConfig(dt=0.1, caps=caps, enable_weapon_lowering=False)
    trans_off = step_movement(stand_cur, go_prone, tables, config_off)
    assert float(trans_off.motor.weapon_ready_timer[0, 0]) == pytest.approx(0.0, abs=1e-5)


def test_lean_refused_during_stance_change_airborne_and_ladder() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    want_lean_act = idle_move_action(1, 2)._replace(
        want_lean=jnp.ones((1, 2), dtype=jnp.int8),
    )

    # 1. Stance transition (agent 0 starts crouching while agent 1 stays standing as control).
    stance_act = want_lean_act._replace(
        want_stance=jnp.asarray([[STANCE_CROUCH, STANCE_STAND]], dtype=jnp.int8),
    )
    nxt_trans = step_movement(agents, stance_act, tables, config)
    assert float(nxt_trans.motor.stance_timer[0, 0]) > 0.0
    assert float(nxt_trans.motor.lean[0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert float(nxt_trans.motor.lean[0, 1]) > 0.0

    # 2. Airborne (agent 0) and on a ladder (agent 1): both stay at lean 0.
    air_and_ladder = agents._replace(
        on_ground=jnp.asarray([[False, True]], dtype=jnp.bool_),
        on_ladder=jnp.asarray([[False, True]], dtype=jnp.bool_),
        pos=jnp.asarray([[[0.0, 0.0, 80.0], [500.0, 0.0, 0.0]]], dtype=jnp.float32),
    )
    nxt_refused = step_movement(air_and_ladder, want_lean_act, tables, config)
    assert float(nxt_refused.motor.lean[0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert float(nxt_refused.motor.lean[0, 1]) == pytest.approx(0.0, abs=1e-6)

    # 3. Already leaning (lean=1.0): smoothly returns toward 0 during stance transition, airborne, and ladder.
    leaning = agents._replace(
        motor=agents.motor._replace(lean=jnp.ones((1, 2), dtype=jnp.float32)),
    )
    nxt_trans_ret = step_movement(leaning, stance_act, tables, config)
    assert 0.0 <= float(nxt_trans_ret.motor.lean[0, 0]) < 1.0
    assert float(nxt_trans_ret.motor.lean[0, 1]) == pytest.approx(1.0, abs=1e-5)

    leaning_air_ladder = air_and_ladder._replace(
        motor=air_and_ladder.motor._replace(lean=jnp.ones((1, 2), dtype=jnp.float32)),
    )
    nxt_al_ret = step_movement(leaning_air_ladder, want_lean_act, tables, config)
    assert 0.0 <= float(nxt_al_ret.motor.lean[0, 0]) < 1.0
    assert 0.0 <= float(nxt_al_ret.motor.lean[0, 1]) < 1.0


def test_lean_refused_with_deployed_bipod() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    want_lean_act = idle_move_action(1, 2)._replace(
        want_lean=jnp.ones((1, 2), dtype=jnp.int8),
    )

    # Agent 0 has bipod deployed; agent 1 is control without bipod.
    bipod_agents = agents._replace(
        weapon=agents.weapon._replace(bipod_deployed=jnp.asarray([[True, False]], dtype=jnp.bool_)),
    )
    nxt = step_movement(bipod_agents, want_lean_act, tables, config)
    assert float(nxt.motor.lean[0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert float(nxt.motor.lean[0, 1]) > 0.0

    # Already leaning with bipod deployed returns smoothly toward 0.
    leaning_bipod = bipod_agents._replace(
        motor=bipod_agents.motor._replace(lean=jnp.ones((1, 2), dtype=jnp.float32)),
    )
    nxt_ret = step_movement(leaning_bipod, want_lean_act, tables, config)
    assert 0.0 <= float(nxt_ret.motor.lean[0, 0]) < 1.0
    assert float(nxt_ret.motor.lean[0, 1]) == pytest.approx(1.0, abs=1e-5)

    # Disabling enable_bipod allows lean even if bipod_deployed is set.
    config_no_bipod = SimConfig(caps=config.caps, enable_bipod=False)
    nxt_off = step_movement(bipod_agents, want_lean_act, tables, config_no_bipod)
    assert float(nxt_off.motor.lean[0, 0]) > 0.0


def _make_wall_hull_tables(
    wall_distance: float,
    *,
    wall_on_left: bool,
    agent_xy: tuple[float, float] = (204.0, 204.0),
    grid_cells: int = 64,
) -> SimStaticTables:
    """Build a single-storey multi-floor hull grid with a solid wall beside ``agent_xy`` (facing +X)."""
    floors = np.zeros((1, grid_cells, grid_cells), dtype=np.float32)
    free = np.full((1, grid_cells, grid_cells), 200.0, dtype=np.float32)
    cy = (np.arange(grid_cells, dtype=np.float32) + 0.5) * float(CELL)
    wall_y = cy >= agent_xy[1] + wall_distance if wall_on_left else cy <= agent_xy[1] - wall_distance
    floors[0, :, wall_y] = np.nan
    free[0, :, wall_y] = np.nan
    return _make_tables(
        hull_grid=jnp.asarray(floors, dtype=jnp.float32),
        hull_free=jnp.asarray(free, dtype=jnp.float32),
    )


@pytest.mark.parametrize(
    ("lean_dir", "distance", "expected_blocked"),
    [
        (-1, 18.0, True),
        (-1, 20.0, True),
        (-1, 22.0, True),
        (-1, 28.0, False),
        (-1, 40.0, False),
        (1, 18.0, True),
        (1, 25.0, True),
        (1, 32.0, True),
        (1, 42.0, False),
        (1, 60.0, False),
    ],
)
def test_lean_refused_into_near_wall_at_measured_standing_distances(
    lean_dir: int,
    distance: float,
    expected_blocked: bool,
) -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    agent_xy = (204.0, 204.0)
    agents = agents._replace(
        pos=jnp.asarray([[[agent_xy[0], agent_xy[1], 0.0], [360.0, 200.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.zeros((1, 2), dtype=jnp.float32),
    )
    tables = _make_wall_hull_tables(distance, wall_on_left=(lean_dir < 0), agent_xy=agent_xy)
    act = idle_move_action(1, 2)._replace(
        want_lean=jnp.full((1, 2), lean_dir, dtype=jnp.int8),
    )
    nxt = step_movement(agents, act, tables, config)
    if expected_blocked:
        assert float(nxt.motor.lean[0, 0]) == pytest.approx(0.0, abs=1e-6)
    else:
        assert float(nxt.motor.lean[0, 0]) * lean_dir > 0.0


def test_lean_wall_check_direction_return_yaw_cover_and_multifloor() -> None:
    config, agents = _make_agents(batch=1, num_agents=2)
    agent_xy = (200.0, 200.0)
    base_agents = agents._replace(
        pos=jnp.asarray([[[agent_xy[0], agent_xy[1], 0.0], [360.0, 200.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.zeros((1, 2), dtype=jnp.float32),
    )

    # 1. Wall 16u on the left blocks left lean, allows right lean, and returns an existing left lean toward 0.
    left_wall_tables = _make_wall_hull_tables(16.0, wall_on_left=True, agent_xy=agent_xy)
    act_left = idle_move_action(1, 2)._replace(want_lean=jnp.full((1, 2), -1, dtype=jnp.int8))
    act_right = idle_move_action(1, 2)._replace(want_lean=jnp.full((1, 2), 1, dtype=jnp.int8))
    assert float(step_movement(base_agents, act_left, left_wall_tables, config).motor.lean[0, 0]) == pytest.approx(
        0.0, abs=1e-6
    )
    assert float(step_movement(base_agents, act_right, left_wall_tables, config).motor.lean[0, 0]) > 0.0

    leaning_left = base_agents._replace(
        motor=base_agents.motor._replace(lean=jnp.full((1, 2), -1.0, dtype=jnp.float32)),
    )
    ret = step_movement(leaning_left, act_left, left_wall_tables, config)
    assert -1.0 < float(ret.motor.lean[0, 0]) <= 0.0

    # 2. Yaw=90 deg (facing +Y, left is -X, right is +X): wall 16u at -X blocks left lean, allows right lean.
    grid_cells = 64
    floors_x = np.zeros((1, grid_cells, grid_cells), dtype=np.float32)
    free_x = np.full((1, grid_cells, grid_cells), 200.0, dtype=np.float32)
    cx = (np.arange(grid_cells, dtype=np.float32) + 0.5) * float(CELL)
    floors_x[0, cx <= (agent_xy[0] - 16.0), :] = np.nan
    free_x[0, cx <= (agent_xy[0] - 16.0), :] = np.nan
    x_wall_tables = _make_tables(
        hull_grid=jnp.asarray(floors_x, dtype=jnp.float32),
        hull_free=jnp.asarray(free_x, dtype=jnp.float32),
    )
    facing_y = base_agents._replace(yaw=jnp.full((1, 2), 90.0, dtype=jnp.float32))
    assert float(step_movement(facing_y, act_left, x_wall_tables, config).motor.lean[0, 0]) == pytest.approx(
        0.0, abs=1e-6
    )
    assert float(step_movement(facing_y, act_right, x_wall_tables, config).motor.lean[0, 0]) > 0.0

    # 3. Chest-high cover (z=40) 16u to the right still allows standing lean (eye drops from 64 to 53 >= 40).
    floors_cover = np.zeros((1, grid_cells, grid_cells), dtype=np.float32)
    free_cover = np.full((1, grid_cells, grid_cells), 200.0, dtype=np.float32)
    cy = (np.arange(grid_cells, dtype=np.float32) + 0.5) * float(CELL)
    floors_cover[0, :, cy <= (agent_xy[1] - 16.0)] = 40.0
    cover_tables = _make_tables(
        hull_grid=jnp.asarray(floors_cover, dtype=jnp.float32),
        hull_free=jnp.asarray(free_cover, dtype=jnp.float32),
    )
    assert float(step_movement(base_agents, act_right, cover_tables, config).motor.lean[0, 0]) > 0.0

    # 4. Multi-floor: upper-storey wall over lower-storey open doorway blocks upper agent but allows lower agent.
    floors_2f = np.full((2, grid_cells, grid_cells), np.nan, dtype=np.float32)
    free_2f = np.full((2, grid_cells, grid_cells), np.nan, dtype=np.float32)
    floors_2f[0, :, :] = 0.0
    free_2f[0, :, :] = 128.0
    floors_2f[1, :, :] = 144.0
    free_2f[1, :, :] = 128.0
    floors_2f[1, :, cy <= (agent_xy[1] - 16.0)] = np.nan
    free_2f[1, :, cy <= (agent_xy[1] - 16.0)] = np.nan
    two_floor_tables = _make_tables(
        hull_grid=jnp.asarray(floors_2f, dtype=jnp.float32),
        hull_free=jnp.asarray(free_2f, dtype=jnp.float32),
    )
    two_floor_agents = base_agents._replace(
        pos=jnp.asarray([[[agent_xy[0], agent_xy[1], 144.0], [agent_xy[0], agent_xy[1], 0.0]]], dtype=jnp.float32),
    )
    step_jit = jax.jit(lambda a, act: step_movement(a, act, two_floor_tables, config))
    nxt_2f = step_jit(two_floor_agents, act_right)
    _assert_no_float64(nxt_2f)
    assert float(nxt_2f.motor.lean[0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert float(nxt_2f.motor.lean[0, 1]) > 0.0


def test_jit_donate_vmap_disable_jit_parity_and_no_anti_patterns() -> None:
    config, agents = _make_agents(batch=4, num_agents=2)
    tables = _make_tables(hull_grid=jnp.ones((64, 64), dtype=jnp.bool_))
    action = MoveAction(
        move_xy=jnp.broadcast_to(jnp.asarray([1.0, 0.25], dtype=jnp.float32), (4, 2, 2)),
        yaw_delta=jnp.full((4, 2), 5.0, dtype=jnp.float32),
        pitch_delta=jnp.full((4, 2), -2.0, dtype=jnp.float32),
        want_stance=jnp.zeros((4, 2), dtype=jnp.int8),
        want_sprint=jnp.ones((4, 2), dtype=jnp.bool_),
        want_jump=jnp.zeros((4, 2), dtype=jnp.bool_),
        want_slide=jnp.zeros((4, 2), dtype=jnp.bool_),
        want_lean=jnp.ones((4, 2), dtype=jnp.int8),
    )

    jaxpr = jax.make_jaxpr(lambda a, act: step_movement(a, act, tables, config))(agents, action)
    jaxpr_text = str(jaxpr)
    assert "while" not in jaxpr_text
    assert "cond" not in jaxpr_text
    assert "pure_callback" not in jaxpr_text
    assert "io_callback" not in jaxpr_text
    assert "float64" not in jaxpr_text

    with jax.disable_jit():
        out_eager = step_movement(agents, action, tables, config)
    eager_leaves = [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(out_eager)]

    # Verify vmap over leading batch lanes matches direct batched call.
    def single_lane(a_single: object, act_single: MoveAction) -> object:
        a_b = jax.tree_util.tree_map(lambda x: x[None], a_single)
        act_b = jax.tree_util.tree_map(lambda x: x[None], act_single)
        res = step_movement(a_b, act_b, tables, config)
        return jax.tree_util.tree_map(lambda x: x[0], res)

    out_vmap = jax.vmap(single_lane)(agents, action)
    vmap_leaves = [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(out_vmap)]

    step_jit = jax.jit(lambda a, act: step_movement(a, act, tables, config), donate_argnums=(0,))
    out_jit = step_jit(agents, action)

    _assert_no_float64(out_jit)
    for l_jit, l_eager in zip(jax.tree_util.tree_leaves(out_jit), eager_leaves, strict=True):
        np.testing.assert_allclose(np.asarray(l_jit), l_eager, rtol=1e-5, atol=1e-5, equal_nan=True)
    for l_vmap, l_eager in zip(vmap_leaves, eager_leaves, strict=True):
        np.testing.assert_allclose(l_vmap, l_eager, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_area_spatial_grid_matches_bruteforce_area_index_update() -> None:
    from mapgen.sim.core.map_bridge_nav import build_area_spatial_grid  # noqa: PLC0415

    rng = np.random.default_rng(123)
    num_areas = 128
    area_cap = 256
    centers_np = np.zeros((area_cap, 3), dtype=np.float32)
    centers_np[:num_areas, :2] = rng.uniform(-1200.0, 1200.0, size=(num_areas, 2)).astype(np.float32)
    centers_np[:num_areas, 2] = rng.choice(np.asarray([0.0, 128.0, 256.0], dtype=np.float32), size=num_areas)
    area_grid_np, area_grid_meta_np = build_area_spatial_grid(centers_np, num_areas)

    base_tables = _make_tables(num_areas=num_areas, area_cap=area_cap)._replace(
        area_centers=jnp.asarray(centers_np, dtype=jnp.float32),
    )
    grid_tables = base_tables._replace(
        area_grid=jnp.asarray(area_grid_np, dtype=jnp.int32),
        area_grid_meta=jnp.asarray(area_grid_meta_np, dtype=jnp.float32),
    )

    config, agents = _make_agents(batch=16, num_agents=2)
    probe_pos = rng.uniform(-1300.0, 1300.0, size=(16, 2, 3)).astype(np.float32)
    probe_pos[..., 2] = rng.choice(np.asarray([0.0, 128.0, 256.0], dtype=np.float32), size=(16, 2))
    cur = agents._replace(pos=jnp.asarray(probe_pos, dtype=jnp.float32))
    act = idle_move_action(16, 2)

    nxt_brute = step_movement(cur, act, base_tables, config)
    nxt_grid = step_movement(cur, act, grid_tables, config)
    np.testing.assert_array_equal(np.asarray(nxt_grid.area_idx), np.asarray(nxt_brute.area_idx))


def test_crouch_and_prone_use_lower_stop_speed_than_standing() -> None:
    """Crouched and prone stances decelerate with sv_stopspeed_prone (45) instead of standing 75."""
    from mapgen.sim.core.movement import STOP_SPEED_LOW, STOP_SPEED_STAND  # noqa: PLC0415
    from mapgen.sim.weightmotion import FRICTION  # noqa: PLC0415

    assert float(STOP_SPEED_STAND) == pytest.approx(75.0)
    assert float(STOP_SPEED_LOW) == pytest.approx(45.0)

    config, agents = _make_agents(batch=1, num_agents=2)
    tables = _make_tables()
    init_speed = 40.0
    friction = float(FRICTION[0][1])

    def stop_one_step(stance: int) -> float:
        cur = agents._replace(
            stance=jnp.full((1, 2), stance, dtype=jnp.int8),
            vel=jnp.broadcast_to(jnp.asarray([init_speed, 0.0, 0.0], dtype=jnp.float32), (1, 2, 3)),
        )
        act = idle_move_action(1, 2)._replace(want_stance=jnp.full((1, 2), stance, dtype=jnp.int8))
        nxt = step_movement(cur, act, tables, config)
        return float(jnp.linalg.norm(nxt.vel[0, 0, :2]))

    v_stand = stop_one_step(STANCE_STAND)
    v_crouch = stop_one_step(STANCE_CROUCH)
    v_prone = stop_one_step(STANCE_PRONE)

    expected_stand = max(init_speed - STOP_SPEED_STAND * friction * config.dt, 0.0)
    expected_low = max(init_speed - STOP_SPEED_LOW * friction * config.dt, 0.0)
    assert v_stand == pytest.approx(expected_stand, abs=1e-4)
    assert v_crouch == pytest.approx(expected_low, abs=1e-4)
    assert v_prone == pytest.approx(expected_low, abs=1e-4)
    assert v_crouch > v_stand
    assert v_prone > v_stand
