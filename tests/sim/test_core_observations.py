"""Tests for ego-relative enemy, objective/waypoint, and directional hearing observations."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_obs import build_obs_agents_cuda
from mapgen.sim.core._obs_single_pallas import build_obs_agents_pallas
from mapgen.sim.core.ballistics import agent_eye_heights, stance_chest_heights
from mapgen.sim.core.scripted_policy import _ray_steering
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
)
from mapgen.sim.core.step import (
    BASE_OBS_DIM,
    COOKING_OBS_DIM,
    ENEMY_LIGHT_SPOT_DIM,
    ENEMY_OBS_DIM,
    FOOTSTEP_MAX_DIST,
    GUNSHOT_MAX_DIST,
    GUNSHOT_SUPPRESSED_SCALE,
    HEARING_OBS_DIM,
    L1_C4_ACTIVE_OBS_DIM,
    MACRO_OBS_DIM,
    OBJECTIVE_OBS_DIM,
    OBS_LAYOUT_VERSION,
    ORDNANCE_STOCK_OBS_DIM,
    TACTICAL_OBS_DIM,
    TEAMMATE_OBS_DIM,
    WEAPON_OBS_DIM,
    _build_obs,
    idle_sim_action,
    l0_obs_dim,
    obs_dim,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.step_obs import (
    _build_pallas_weapon_tables,
    build_obs,
    build_obs_agents,
    build_obs_single,
)
from mapgen.sim.map import MAX_RANGE

FORBIDDEN_PRIMITIVES = {
    "while",
    "while_loop",
    "pure_callback",
    "io_callback",
    "debug_callback",
}
FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}


def _tactical_slices(caps: BucketCaps) -> tuple[slice, slice, slice]:
    """Return ``(enemy_slice, objective_slice, hearing_slice)`` for ``caps``."""
    base = BASE_OBS_DIM + caps.rays * 3
    e_end = base + ENEMY_OBS_DIM
    o_end = e_end + OBJECTIVE_OBS_DIM
    h_end = o_end + HEARING_OBS_DIM
    return slice(base, e_end), slice(e_end, o_end), slice(o_end, h_end)


def _make_tables(
    caps: BucketCaps,
    *,
    centers: jax.Array | None = None,
    walk_next: jax.Array | None = None,
    num_areas: int = 0,
    objective_zones: jax.Array | None = None,
) -> SimStaticTables:
    """Build minimal read-only static tables for observation unit tests."""
    area_centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32) if centers is None else centers.astype(jnp.float32)
    wn = (
        jnp.full((caps.areas, caps.areas), NO_INDEX, dtype=jnp.int32)
        if walk_next is None
        else walk_next.astype(jnp.int32)
    )
    return SimStaticTables(
        area_centers=area_centers,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=wn,
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(num_areas, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        objective_zones=objective_zones,
    )


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    """Recursively collect primitive names from a ClosedJaxpr and nested subjaxprs."""
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param_val in eqn.params.values():
            if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
                names.update(_collect_primitive_names(param_val))
            elif isinstance(param_val, (tuple, list)):
                for item in param_val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names.update(_collect_primitive_names(item))
    return names


def test_obs_dim_preserves_scalar_and_ray_offsets() -> None:
    assert OBS_LAYOUT_VERSION == 8
    assert BASE_OBS_DIM == 37
    assert ENEMY_LIGHT_SPOT_DIM == 10
    assert COOKING_OBS_DIM == 2
    assert L1_C4_ACTIVE_OBS_DIM == 1
    assert MACRO_OBS_DIM == 10
    assert WEAPON_OBS_DIM == 10
    assert TEAMMATE_OBS_DIM == 20
    assert TACTICAL_OBS_DIM == ENEMY_OBS_DIM + OBJECTIVE_OBS_DIM + HEARING_OBS_DIM
    for rays in (0, 16, 32):
        caps = BucketCaps(agents=4, rays=rays)
        assert (
            l0_obs_dim(caps)
            == BASE_OBS_DIM
            + rays * 3
            + TACTICAL_OBS_DIM
            + WEAPON_OBS_DIM
            + TEAMMATE_OBS_DIM
            + ENEMY_LIGHT_SPOT_DIM
            + COOKING_OBS_DIM
        )
        assert obs_dim(caps) == l0_obs_dim(caps) + ORDNANCE_STOCK_OBS_DIM + L1_C4_ACTIVE_OBS_DIM + MACRO_OBS_DIM


def test_visible_enemy_ego_direction_distance_and_stance() -> None:
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(1), tables, config, batch_size=1)
    e_sl, _, _ = _tactical_slices(caps)

    # Agent 0 (Security) at origin facing +X; agent 1 (Security) teammate; agents 2, 3 (Insurgent).
    pos = jnp.asarray(
        [[[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [200.0, 0.0, 0.0], [600.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    yaw = jnp.zeros((1, 4), dtype=jnp.float32)
    pitch = jnp.zeros((1, 4), dtype=jnp.float32)
    team = jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8)
    stance = jnp.asarray([[STANCE_STAND, STANCE_STAND, STANCE_CROUCH, STANCE_PRONE]], dtype=jnp.int8)
    sight = jnp.zeros((1, 4, 4), dtype=jnp.bool_).at[0, 0, 2].set(True).at[0, 0, 3].set(True)

    # Ahead at 200u, crouched (picks nearest enemy 2 over farther enemy 3).
    st = state._replace(
        agents=state.agents._replace(pos=pos, yaw=yaw, pitch=pitch, team=team, stance=stance),
        perception=state.perception._replace(sight_matrix=sight),
    )
    obs = np.asarray(_build_obs(st, config, max_ticks=100, tables=tables))
    enemy_obs = obs[0, 0, e_sl]
    eye_0 = float(np.asarray(agent_eye_heights(st.agents))[0, 0])
    chest_crouch = float(np.asarray(stance_chest_heights(jnp.int8(STANCE_CROUCH))))
    chest_prone = float(np.asarray(stance_chest_heights(jnp.int8(STANCE_PRONE))))

    # Slot 0 is nearest enemy (agent 2 at 200u, crouched); slot 1 is farther enemy (agent 3 at 600u, prone).
    dz_2, dz_3 = chest_crouch - eye_0, chest_prone - eye_0
    dist_2, dist_3 = float(np.hypot(200.0, dz_2)), float(np.hypot(600.0, dz_3))
    np.testing.assert_allclose(enemy_obs[0], 1.0, atol=1e-5)
    np.testing.assert_allclose(enemy_obs[1:4], [200.0 / dist_2, 0.0, dz_2 / dist_2], atol=1e-5)
    np.testing.assert_allclose(
        enemy_obs[4:8],
        [np.tanh(dist_2 / 800.0), 0.0, np.rad2deg(np.arctan2(dz_2, 200.0)) / 90.0, STANCE_CROUCH / 2.0],
        atol=1e-5,
    )
    np.testing.assert_allclose(enemy_obs[14], 1.0, atol=1e-5)
    np.testing.assert_allclose(enemy_obs[15:18], [600.0 / dist_3, 0.0, dz_3 / dist_3], atol=1e-5)
    np.testing.assert_allclose([enemy_obs[18], enemy_obs[21]], [np.tanh(dist_3 / 800.0), STANCE_PRONE / 2.0], atol=1e-5)

    # To the right (negative Y when facing +X in Z-up right-handed coordinates).
    sight_only_2 = jnp.zeros((1, 4, 4), dtype=jnp.bool_).at[0, 0, 2].set(True)
    st_right = st._replace(
        agents=st.agents._replace(pos=pos.at[0, 2].set(jnp.asarray([0.0, -200.0, 0.0], dtype=jnp.float32))),
        perception=st.perception._replace(sight_matrix=sight_only_2),
    )
    obs_right = np.asarray(_build_obs(st_right, config, max_ticks=100, tables=tables))[0, 0, e_sl]
    np.testing.assert_allclose(obs_right[0], 1.0, atol=1e-5)
    np.testing.assert_allclose(obs_right[1:4], [0.0, 200.0 / dist_2, dz_2 / dist_2], atol=1e-5)
    np.testing.assert_allclose([obs_right[4], obs_right[5]], [np.tanh(dist_2 / 800.0), -0.5], atol=1e-5)

    # Behind and elevated at (-100, 0, +100).
    st_behind = st._replace(
        agents=st.agents._replace(
            pos=pos.at[0, 2].set(jnp.asarray([-100.0, 0.0, 100.0], dtype=jnp.float32)),
            stance=stance.at[0, 2].set(jnp.int8(STANCE_PRONE)),
        ),
        perception=st.perception._replace(sight_matrix=sight_only_2),
    )
    obs_behind = np.asarray(_build_obs(st_behind, config, max_ticks=100, tables=tables))[0, 0, e_sl]
    dz_behind = (100.0 + chest_prone) - eye_0
    dist_behind = float(np.hypot(100.0, dz_behind))
    np.testing.assert_allclose(obs_behind[1:4], [-100.0 / dist_behind, 0.0, dz_behind / dist_behind], atol=1e-5)
    np.testing.assert_allclose(abs(obs_behind[5]), 1.0, atol=1e-5)
    np.testing.assert_allclose(
        [obs_behind[6], obs_behind[7]],
        [np.rad2deg(np.arctan2(dz_behind, 100.0)) / 90.0, STANCE_PRONE / 2.0],
        atol=1e-5,
    )

    # Facing +Y (yaw=90 deg), enemy at (0, +150, 0) is straight ahead.
    st_yaw90 = st._replace(
        agents=st.agents._replace(
            pos=pos.at[0, 2].set(jnp.asarray([0.0, 150.0, 0.0], dtype=jnp.float32)),
            yaw=jnp.full((1, 4), 90.0, dtype=jnp.float32),
        ),
        perception=st.perception._replace(sight_matrix=sight_only_2),
    )
    obs_yaw90 = np.asarray(_build_obs(st_yaw90, config, max_ticks=100, tables=tables))[0, 0, e_sl]
    dist_y = float(np.hypot(150.0, dz_2))
    np.testing.assert_allclose(obs_yaw90[1:4], [150.0 / dist_y, 0.0, dz_2 / dist_y], atol=1e-5)
    np.testing.assert_allclose(obs_yaw90[5], 0.0, atol=1e-5)


def test_occluded_enemy_and_teammate_emit_all_zeros() -> None:
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(2), tables, config, batch_size=1)
    e_sl, _, _ = _tactical_slices(caps)

    pos = jnp.asarray(
        [[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [120.0, 50.0, 0.0], [200.0, -50.0, 0.0]]],
        dtype=jnp.float32,
    )
    team = jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8)
    # Teammate 1 is visible, enemies 2 and 3 are occluded (sight_matrix False).
    sight = jnp.zeros((1, 4, 4), dtype=jnp.bool_).at[0, 0, 1].set(True)
    st = state._replace(
        agents=state.agents._replace(pos=pos, team=team, yaw=jnp.zeros((1, 4), dtype=jnp.float32)),
        perception=state.perception._replace(sight_matrix=sight),
    )
    obs = np.asarray(_build_obs(st, config, max_ticks=100, tables=tables))
    np.testing.assert_array_equal(obs[0, 0, e_sl], np.zeros((ENEMY_OBS_DIM,), dtype=np.float32))


def test_active_objective_and_nav_waypoint_obs() -> None:
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([0.0, 200.0, 0.0], dtype=jnp.float32))
    centers = centers.at[2].set(jnp.asarray([400.0, 0.0, 0.0], dtype=jnp.float32))
    walk_next = jnp.full((caps.areas, caps.areas), NO_INDEX, dtype=jnp.int32)
    walk_next = walk_next.at[0, 2].set(1)
    walk_next = walk_next.at[1, 2].set(2)
    # Stage 0: capture zone ahead at (+400, 0, 0); stage 1: cache to the left at (0, +300, 0).
    obj_zones = jnp.asarray(
        [[400.0, 0.0, 0.0, 120.0, 0.0], [0.0, 300.0, 0.0, 120.0, 1.0]],
        dtype=jnp.float32,
    )
    tables = _make_tables(caps, centers=centers, walk_next=walk_next, num_areas=3, objective_zones=obj_zones)
    state, _ = sim_reset(jax.random.PRNGKey(3), tables, config, batch_size=1)
    _, o_sl, _ = _tactical_slices(caps)

    st = state._replace(
        agents=state.agents._replace(
            pos=jnp.zeros((1, 2, 3), dtype=jnp.float32),
            yaw=jnp.zeros((1, 2), dtype=jnp.float32),
            area_idx=jnp.asarray([[0, 2]], dtype=jnp.int32),
        ),
        objectives=state.objectives._replace(stage=jnp.asarray([0], dtype=jnp.int16)),
    )
    obs = np.asarray(_build_obs(st, config, max_ticks=100, tables=tables))
    # Agent 0: objective straight ahead (+X), next waypoint area 1 is to the left (+Y -> right=-1).
    obj_0 = obs[0, 0, o_sl]
    np.testing.assert_allclose(obj_0[:3], [1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(obj_0[3], 400.0 / MAX_RANGE, atol=1e-5)
    np.testing.assert_allclose(obj_0[4:7], [0.0, -1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(obj_0[7], 200.0 / MAX_RANGE, atol=1e-5)

    # Agent 1 already in goal area 2: waypoint falls back to objective position (distance 0 from pos? no, 400u ahead).
    obj_1 = obs[0, 1, o_sl]
    np.testing.assert_allclose(obj_1[:4], obj_1[4:8], atol=1e-5)

    # Stage 1 switches active objective to the cache on the left (+Y -> right=-1).
    st_s1 = st._replace(objectives=st.objectives._replace(stage=jnp.asarray([1], dtype=jnp.int16)))
    obs_s1 = np.asarray(_build_obs(st_s1, config, max_ticks=100, tables=tables))[0, 0, o_sl]
    np.testing.assert_allclose(obs_s1[:3], [0.0, -1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(obs_s1[3], 300.0 / MAX_RANGE, atol=1e-5)

    # Absent objective_zones yields all zeros safely.
    tables_no_obj = _make_tables(caps)
    obs_no_obj = np.asarray(_build_obs(st, config, max_ticks=100, tables=tables_no_obj))[0, 0, o_sl]
    np.testing.assert_array_equal(obs_no_obj, np.zeros((OBJECTIVE_OBS_DIM,), dtype=np.float32))

    # Disconnected walk_next zeros waypoint channels while keeping direct objective channels.
    tables_no_nav = _make_tables(caps, objective_zones=obj_zones)
    obs_no_nav = np.asarray(_build_obs(st, config, max_ticks=100, tables=tables_no_nav))[0, 0, o_sl]
    np.testing.assert_allclose(obs_no_nav[:3], [1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_array_equal(obs_no_nav[4:8], np.zeros((4,), dtype=np.float32))


@pytest.mark.parametrize(
    ("dist", "speed", "expected_int"),
    [
        (500.0, 150.0, 0.5),
        (500.0, 320.0, 0.5),
        (FOOTSTEP_MAX_DIST, 300.0, 0.0),
        (1800.0, 300.0, 0.0),
        (200.0, 0.0, 0.0),
    ],
)
def test_footstep_attenuation_curve_and_speed_independence(
    dist: float,
    speed: float,
    expected_int: float,
) -> None:
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False, enable_sound_perception=True)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(4), tables, config, batch_size=1)
    _, _, h_sl = _tactical_slices(caps)

    pos = jnp.asarray([[[0.0, 0.0, 0.0], [dist, 0.0, 0.0]]], dtype=jnp.float32)
    vel = jnp.asarray([[[0.0, 0.0, 0.0], [speed, 0.0, 0.0]]], dtype=jnp.float32)
    st = state._replace(
        agents=state.agents._replace(
            pos=pos,
            vel=vel,
            yaw=jnp.zeros((1, 2), dtype=jnp.float32),
            on_ground=jnp.ones((1, 2), dtype=jnp.bool_),
            team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        ),
    )
    obs = np.asarray(_build_obs(st, config, max_ticks=100, tables=tables))[0, 0, h_sl]
    # Channels: [shot_fwd, shot_right, shot_int, step_fwd, step_right, step_int].
    np.testing.assert_array_equal(obs[:3], np.zeros((3,), dtype=np.float32))
    np.testing.assert_allclose(obs[5], expected_int, atol=1e-4)
    if expected_int > 0.0:
        np.testing.assert_allclose(obs[3:5], [1.0, 0.0], atol=1e-5)
    else:
        np.testing.assert_array_equal(obs[3:5], np.zeros((2,), dtype=np.float32))


def test_gunshot_hearing_loudest_selection_and_disable_flag() -> None:
    caps = BucketCaps(agents=4, rays=0)
    config_on = SimConfig(dt=0.05, caps=caps, enable_rays=False, enable_sound_perception=True)
    config_off = SimConfig(dt=0.05, caps=caps, enable_rays=False, enable_sound_perception=False)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(5), tables, config_on, batch_size=1)
    _, _, h_sl = _tactical_slices(caps)

    # Agent 0 (Security) faces +X at origin.
    # Agent 1 (Security teammate) firing & moving right next to agent 0 must be ignored.
    # Agent 2 (Insurgent) at (0, -700, 0) moving & firing (to the right, louder).
    # Agent 3 (Insurgent) at (+1400, 0, 0) moving & firing (ahead, quieter).
    pos = jnp.asarray(
        [[[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, -700.0, 0.0], [1400.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    vel = jnp.asarray(
        [[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0], [200.0, 0.0, 0.0], [200.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    team = jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8)
    st = state._replace(
        agents=state.agents._replace(
            pos=pos,
            vel=vel,
            yaw=jnp.zeros((1, 4), dtype=jnp.float32),
            team=team,
            on_ground=jnp.ones((1, 4), dtype=jnp.bool_),
        ),
    )
    action = idle_sim_action(batch_size=1, num_agents=4)
    action = action._replace(combat=action.combat._replace(fire=jnp.asarray([[False, True, True, True]])))

    next_on, out_on = sim_step(jax.random.PRNGKey(6), st, action, tables, config_on)
    hear_on = np.asarray(out_on.obs)[0, 0, h_sl]
    # Loudest enemy gunshot and footstep are agent 2 (to the right, after one tick of movement).
    delta_2 = np.asarray(next_on.agents.pos[0, 2, :2] - next_on.agents.pos[0, 0, :2])
    dist_2 = float(np.linalg.norm(delta_2))
    expected_dir_2 = np.asarray([delta_2[0] / dist_2, -delta_2[1] / dist_2], dtype=np.float32)
    np.testing.assert_allclose(hear_on[:2], expected_dir_2, atol=1e-5)
    np.testing.assert_allclose(hear_on[2], 1.0 - dist_2 / GUNSHOT_MAX_DIST, atol=1e-4)
    np.testing.assert_allclose(hear_on[3:5], expected_dir_2, atol=1e-5)
    assert hear_on[5] > 0.0

    # Suppressed enemy beyond suppressed hearing range is silent.
    sup_range = GUNSHOT_MAX_DIST * GUNSHOT_SUPPRESSED_SCALE
    st_sup = st._replace(
        agents=st.agents._replace(
            pos=pos.at[0, 2]
            .set(jnp.asarray([0.0, -(sup_range + 200.0), 0.0], dtype=jnp.float32))
            .at[0, 3]
            .set(jnp.asarray([GUNSHOT_MAX_DIST + 200.0, 0.0, 0.0], dtype=jnp.float32)),
            weapon=st.agents.weapon._replace(suppressed_weapon=jnp.asarray([[False, False, True, False]])),
        ),
    )
    obs_sup = np.asarray(_build_obs(st_sup, config_on, max_ticks=100, tables=tables, fired=action.combat.fire))
    np.testing.assert_array_equal(obs_sup[0, 0, h_sl][:3], np.zeros((3,), dtype=np.float32))

    # Disabled sound perception zeros all hearing channels.
    _, out_off = sim_step(jax.random.PRNGKey(6), st, action, tables, config_off)
    hear_off = np.asarray(out_off.obs)[0, 0, h_sl]
    np.testing.assert_array_equal(hear_off, np.zeros((HEARING_OBS_DIM,), dtype=np.float32))

    # Deafened listener hears nothing.
    st_deaf = st._replace(perception=st.perception._replace(deaf_ticks=jnp.full((1, 4), 10, dtype=jnp.int16)))
    obs_deaf = np.asarray(_build_obs(st_deaf, config_on, max_ticks=100, tables=tables, fired=action.combat.fire))
    np.testing.assert_array_equal(obs_deaf[0, 0, h_sl], np.zeros((HEARING_OBS_DIM,), dtype=np.float32))


def test_jit_vs_eager_parity_no_forbidden_primitives_or_x64() -> None:
    caps = BucketCaps(agents=4, rays=16)
    config = SimConfig(dt=0.05, caps=caps, enable_sound_perception=True)
    obj_zones = jnp.asarray([[300.0, -100.0, 0.0, 120.0, 0.0]], dtype=jnp.float32)
    tables = _make_tables(caps, objective_zones=obj_zones)
    state, _ = sim_reset(jax.random.PRNGKey(7), tables, config, batch_size=2)
    action = idle_sim_action(batch_size=2, num_agents=4)
    action = action._replace(combat=action.combat._replace(fire=jnp.ones((2, 4), dtype=jnp.bool_)))

    with jax.disable_jit():
        _, out_eager = sim_step(jax.random.PRNGKey(8), state, action, tables, config)
    _, out_jit = jax.jit(sim_step, static_argnums=(4,))(jax.random.PRNGKey(8), state, action, tables, config)

    assert np.dtype(out_jit.obs.dtype) not in FORBIDDEN_64BIT_DTYPES
    np.testing.assert_allclose(np.asarray(out_jit.obs), np.asarray(out_eager.obs), atol=1e-5)

    closed = jax.make_jaxpr(sim_step, static_argnums=(4,))(jax.random.PRNGKey(8), state, action, tables, config)
    forbidden_found = _collect_primitive_names(closed) & FORBIDDEN_PRIMITIVES
    assert not forbidden_found, f"forbidden primitives found: {sorted(forbidden_found)}"

    # Confirm scripted policy ray steering slices rays cleanly before trailing tactical channels.
    open_dir, avoid_dir, cover_dir = _ray_steering(out_jit.obs, wall_avoid_dist=0.25)
    assert open_dir.shape == (2, 4, 2)
    assert avoid_dir.shape == (2, 4, 2)
    assert cover_dir.shape == (2, 4, 2)
    assert bool(jnp.all(jnp.isfinite(open_dir)))


def test_enemy_pitch_eye_to_chest_parity_and_stance_shift(monkeypatch: pytest.MonkeyPatch) -> None:
    """All 5 enemy obs builders match eye-to-chest pitch across stances/ledges and track eye_height shifts."""
    caps = BucketCaps(agents=6, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(42), tables, config, batch_size=2)
    e_sl, _, _ = _tactical_slices(caps)

    # Lane 0: flat (dz=0) targets in stand, crouch, prone; observers in stand (motor.eye_height=0 fallback),
    # crouch (44u), and prone (18u).
    # Lane 1: elevated ledge (+48u) targets in stand, crouch, prone; observers with explicit motor.eye_height.
    pos = jnp.asarray(
        [
            [
                [0.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [0.0, 20.0, 0.0],
                [250.0, 0.0, 0.0],
                [350.0, 40.0, 0.0],
                [450.0, -30.0, 0.0],
            ],
            [
                [0.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [0.0, 20.0, 0.0],
                [250.0, 0.0, 48.0],
                [350.0, 40.0, 48.0],
                [450.0, -30.0, 48.0],
            ],
        ],
        dtype=jnp.float32,
    )
    team = jnp.broadcast_to(
        jnp.asarray(
            [[TEAM_SECURITY, TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT, TEAM_INSURGENT]],
            dtype=jnp.int8,
        ),
        (2, 6),
    )
    stance = jnp.broadcast_to(
        jnp.asarray(
            [[STANCE_STAND, STANCE_CROUCH, STANCE_PRONE, STANCE_STAND, STANCE_CROUCH, STANCE_PRONE]], dtype=jnp.int8
        ),
        (2, 6),
    )
    eye_h = jnp.asarray(
        [
            [0.0, 44.0, 18.0, 64.0, 44.0, 18.0],
            [64.0, 44.0, 18.0, 64.0, 44.0, 18.0],
        ],
        dtype=jnp.float32,
    )
    sight = jnp.zeros((2, 6, 6), dtype=jnp.bool_).at[:, :3, 3:].set(True)
    st = state._replace(
        agents=state.agents._replace(
            pos=pos,
            yaw=jnp.zeros((2, 6), dtype=jnp.float32),
            pitch=jnp.zeros((2, 6), dtype=jnp.float32),
            team=team,
            stance=stance,
            motor=state.agents.motor._replace(eye_height=eye_h),
        ),
        perception=state.perception._replace(sight_matrix=sight),
    )

    ref_full = np.asarray(build_obs(st, config, max_ticks=100, tables=tables, l0_only=True))
    w_tbl, e_tbl, r_idx = _build_pallas_weapon_tables(tables)
    width = l0_obs_dim(caps)

    pallas_out = np.asarray(
        build_obs_agents_pallas(
            st,
            config,
            start_agent=0,
            stop_agent=3,
            obs_width=width,
            l0_only=True,
            tables=tables,
            fired=None,
            enemy_yaw_known=None,
            weapon_obs_table=w_tbl,
            enemy_prop_table_with_knife=e_tbl,
            first_rocket_idx=r_idx,
            aim_noise=None,
            weapon_dropout=None,
            interpret=True,
        )
    )
    np.testing.assert_allclose(pallas_out, ref_full[:, :3, :], rtol=1e-5, atol=1e-5)

    if cuda_ffi_available():
        cuda_out = np.asarray(
            build_obs_agents_cuda(
                st,
                config,
                start_agent=0,
                stop_agent=3,
                obs_width=width,
                l0_only=True,
                tables=tables,
                fired=None,
                enemy_yaw_known=None,
                weapon_obs_table=w_tbl,
                enemy_prop_table_with_knife=e_tbl,
                first_rocket_idx=r_idx,
                aim_noise=None,
                weapon_dropout=None,
            )
        )
        np.testing.assert_allclose(cuda_out, ref_full[:, :3, :], rtol=1e-5, atol=1e-5)

    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    monkeypatch.setenv("MAPGEN_OBS_SINGLE_PALLAS", "0")
    slice_out = np.asarray(
        build_obs_agents(st, config, start_agent=0, stop_agent=3, max_ticks=100, tables=tables, l0_only=True)
    )
    np.testing.assert_allclose(slice_out, ref_full[:, :3, :], rtol=1e-5, atol=1e-5)
    for agent_i in range(3):
        single_out = np.asarray(
            build_obs_single(st, config, agent_idx=agent_i, max_ticks=100, tables=tables, l0_only=True)
        )
        np.testing.assert_allclose(single_out, ref_full[:, agent_i, :], rtol=1e-5, atol=1e-5)

    # Standing up from crouch (+20u eye_height) must shift pitch_err_norm to match exact eye-to-chest aim pitch.
    st_crouch = st._replace(
        agents=st.agents._replace(
            stance=st.agents.stance.at[:, 0].set(jnp.int8(STANCE_CROUCH)),
            motor=st.agents.motor._replace(eye_height=st.agents.motor.eye_height.at[:, 0].set(jnp.float32(44.0))),
        ),
    )
    st_stand = st._replace(
        agents=st.agents._replace(
            stance=st.agents.stance.at[:, 0].set(jnp.int8(STANCE_STAND)),
            motor=st.agents.motor._replace(eye_height=st.agents.motor.eye_height.at[:, 0].set(jnp.float32(64.0))),
        ),
    )
    obs_crouch = np.asarray(build_obs(st_crouch, config, max_ticks=100, tables=tables, l0_only=True))
    obs_stand = np.asarray(build_obs(st_stand, config, max_ticks=100, tables=tables, l0_only=True))

    chest_stand = float(np.asarray(stance_chest_heights(jnp.int8(STANCE_STAND))))
    for lane, tgt_z in ((0, 0.0), (1, 48.0)):
        exp_pitch_crouch = np.rad2deg(np.arctan2((tgt_z + chest_stand) - 44.0, 250.0)) / 90.0
        exp_pitch_stand = np.rad2deg(np.arctan2((tgt_z + chest_stand) - 64.0, 250.0)) / 90.0
        got_crouch = float(obs_crouch[lane, 0, e_sl][6])
        got_stand = float(obs_stand[lane, 0, e_sl][6])
        np.testing.assert_allclose(got_crouch, exp_pitch_crouch, atol=1e-5)
        np.testing.assert_allclose(got_stand, exp_pitch_stand, atol=1e-5)
        assert got_stand < got_crouch - 0.04
