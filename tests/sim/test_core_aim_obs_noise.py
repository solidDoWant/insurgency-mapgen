"""Unit tests for human aim-center and horizon pitch observation noise in unified core."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters_actions import FLAT_ACTION_DIM
from mapgen.sim.core.ballistics import agent_eye_heights, stance_chest_heights
from mapgen.sim.core.movement import MAX_VIEW_PITCH
from mapgen.sim.core.state import (
    NO_INDEX,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
    init_gear_state,
)
from mapgen.sim.core.step import idle_sim_action, sim_step
from mapgen.sim.core.step_obs import (
    AIM_OBS_NOISE_ADS_BASE_DEG,
    AIM_OBS_NOISE_ADS_MOVE_DEG,
    AIM_OBS_NOISE_HIP_BASE_DEG,
    AIM_OBS_NOISE_HIP_MOVE_DEG,
    AIM_OBS_NOISE_LASER_BASE_DEG,
    AIM_OBS_NOISE_LASER_MOVE_DEG,
    AIM_OBS_NOISE_MOVE_SPEED_REF,
    AIM_OBS_NOISE_SELF_PITCH_DEG,
    BASE_OBS_DIM,
    ENEMY_OBS_DIM,
    OBS_LAYOUT_VERSION,
    build_obs,
    obs_dim,
)
from mapgen.sim.core.train_runner_config import CoreTrainConfig

SELF_PITCH_IDX = 5
ENEMY_YAW_ERR_OFFSET = 5
ENEMY_PITCH_ERR_OFFSET = 6
FORBIDDEN_PRIMITIVES = {
    "while",
    "while_loop",
    "cond",
    "pure_callback",
    "io_callback",
    "debug_callback",
}
FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}


def _enemy_slice(caps: BucketCaps) -> slice:
    """Return the flat observation slice for the visible enemy feature block."""
    start = BASE_OBS_DIM + caps.rays * 3
    return slice(start, start + ENEMY_OBS_DIM)


def _make_tables(caps: BucketCaps) -> SimStaticTables:
    """Build minimal read-only static tables for observation noise tests."""
    return SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), NO_INDEX, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(0, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
    )


def _make_duel_state(
    batch_size: int,
    caps: BucketCaps,
    *,
    seed: int = 17,
    sights_up: float = 0.0,
    laser_on: bool = False,
    has_laser: bool = True,
    horiz_speed: float = 0.0,
    self_pitch_deg: float = 0.0,
    enemy_visible: bool = True,
    include_gear: bool = True,
) -> SimState:
    """Build a batched 2-agent state with agent 0 facing agent 1 along +X."""
    state = init_empty_state(jax.random.key(seed), batch_size, caps)
    agents = state.agents
    pos = agents.pos.at[:, 0, :].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[:, 1, :].set(jnp.asarray([400.0, 0.0, 0.0], dtype=jnp.float32))
    vel = agents.vel.at[:, 0, 0].set(jnp.float32(horiz_speed))
    pitch = agents.pitch.at[:, 0].set(jnp.float32(self_pitch_deg))
    team = agents.team.at[:, 0].set(jnp.int8(TEAM_SECURITY)).at[:, 1].set(jnp.int8(TEAM_INSURGENT))
    alive = agents.alive.at[:, :2].set(True)
    active = agents.active_mask.at[:, :2].set(True)
    weapon = agents.weapon._replace(
        sights_up=agents.weapon.sights_up.at[:, 0].set(jnp.float32(sights_up)),
    )
    agents = agents._replace(
        pos=pos,
        vel=vel,
        pitch=pitch,
        team=team,
        alive=alive,
        active_mask=active,
        weapon=weapon,
    )
    sight = state.perception.sight_matrix.at[:, 0, 1].set(enemy_visible).at[:, 1, 0].set(enemy_visible)
    perc = state.perception._replace(sight_matrix=sight)
    gear = None
    if include_gear:
        gear = init_gear_state(batch_size, caps, has_laser=has_laser)
        gear = gear._replace(laser_on=gear.laser_on.at[:, 0].set(laser_on))
    return state._replace(agents=agents, perception=perc, gear=gear)


def test_aim_obs_noise_disabled_is_bit_for_bit_identical() -> None:
    """When aim_obs_noise_scale == 0.0 (default), observations are exact and PRNG-invariant."""
    caps = BucketCaps(agents=2, rays=16)
    tables = _make_tables(caps)
    cfg_default = SimConfig(caps=caps, enable_rays=True)
    cfg_zero = SimConfig(caps=caps, enable_rays=True, aim_obs_noise_scale=0.0)
    assert cfg_default.aim_obs_noise_scale == 0.0

    state_a = _make_duel_state(16, caps, seed=1, horiz_speed=120.0, self_pitch_deg=12.5)
    state_b = state_a._replace(
        tick=state_a.tick + jnp.int32(42),
        rng_key=jax.random.split(jax.random.key(999), 16),
    )

    obs_default = np.asarray(build_obs(state_a, cfg_default, max_ticks=600, tables=tables))
    obs_zero = np.asarray(build_obs(state_a, cfg_zero, max_ticks=600, tables=tables))
    obs_diff_rng = np.asarray(build_obs(state_b, cfg_zero, max_ticks=600, tables=tables))

    assert np.array_equal(obs_default, obs_zero)
    assert np.array_equal(obs_default, obs_diff_rng)
    assert np.allclose(obs_zero[:, 0, SELF_PITCH_IDX], 12.5 / 90.0, atol=1e-6)
    enemy_blk = obs_zero[:, 0, _enemy_slice(caps)]
    assert np.allclose(enemy_blk[:, ENEMY_YAW_ERR_OFFSET], 0.0, atol=1e-6)
    eye_0 = float(np.asarray(agent_eye_heights(state_a.agents))[0, 0])
    chest_1 = float(np.asarray(stance_chest_heights(state_a.agents.stance))[0, 1])
    expected_pitch_deg = math.degrees(math.atan2(chest_1 - eye_0, 400.0)) - 12.5
    assert np.allclose(enemy_blk[:, ENEMY_PITCH_ERR_OFFSET], expected_pitch_deg / 90.0, atol=1e-6)


@pytest.mark.parametrize("bad_scale", [-0.1, float("nan"), float("inf"), float("-inf")])
def test_aim_obs_noise_scale_validation_rejects_invalid_values(bad_scale: float) -> None:
    """SimConfig and CoreTrainConfig reject negative or non-finite aim_obs_noise_scale."""
    with pytest.raises(ValueError, match="aim_obs_noise_scale"):
        SimConfig(aim_obs_noise_scale=bad_scale)
    with pytest.raises(ValueError, match="aim_obs_noise_scale"):
        CoreTrainConfig(aim_obs_noise_scale=bad_scale)


def test_aim_obs_noise_is_deterministic_per_key_and_tick() -> None:
    """Same (rng_key, tick) reproduces bit-exact obs; advancing tick draws fresh noise."""
    caps = BucketCaps(agents=2, rays=16)
    tables = _make_tables(caps)
    cfg = SimConfig(caps=caps, enable_rays=True, aim_obs_noise_scale=1.0)

    state = _make_duel_state(32, caps, seed=7)
    obs_1 = np.asarray(build_obs(state, cfg, max_ticks=600, tables=tables))
    obs_2 = np.asarray(build_obs(state, cfg, max_ticks=600, tables=tables))
    obs_next_tick = np.asarray(
        build_obs(state._replace(tick=state.tick + jnp.int32(1)), cfg, max_ticks=600, tables=tables)
    )

    assert np.array_equal(obs_1, obs_2)
    assert not np.array_equal(obs_1[:, 0, SELF_PITCH_IDX], obs_next_tick[:, 0, SELF_PITCH_IDX])
    esl = _enemy_slice(caps)
    assert not np.array_equal(
        obs_1[:, 0, esl][:, ENEMY_YAW_ERR_OFFSET], obs_next_tick[:, 0, esl][:, ENEMY_YAW_ERR_OFFSET]
    )


def test_aim_obs_noise_hierarchy_on_enemy_yaw_and_pitch() -> None:
    """Measured std over batched lanes obeys ADS(still) < laser(still) < laser(walk) < hip(still) < hip(walk)."""
    batch_size = 1024
    caps = BucketCaps(agents=2, rays=0)
    tables = _make_tables(caps)
    cfg = SimConfig(caps=caps, enable_rays=False, aim_obs_noise_scale=1.0)
    esl = _enemy_slice(caps)

    scenarios = {
        "ads_still": (1.0, False, 0.0, AIM_OBS_NOISE_ADS_BASE_DEG),
        "laser_still": (0.0, True, 0.0, AIM_OBS_NOISE_LASER_BASE_DEG),
        "ads_walk": (1.0, False, AIM_OBS_NOISE_MOVE_SPEED_REF, AIM_OBS_NOISE_ADS_BASE_DEG + AIM_OBS_NOISE_ADS_MOVE_DEG),
        "laser_walk": (
            0.0,
            True,
            AIM_OBS_NOISE_MOVE_SPEED_REF,
            AIM_OBS_NOISE_LASER_BASE_DEG + AIM_OBS_NOISE_LASER_MOVE_DEG,
        ),
        "hip_still": (0.0, False, 0.0, AIM_OBS_NOISE_HIP_BASE_DEG),
        "hip_walk": (
            0.0,
            False,
            AIM_OBS_NOISE_MOVE_SPEED_REF,
            AIM_OBS_NOISE_HIP_BASE_DEG + AIM_OBS_NOISE_HIP_MOVE_DEG,
        ),
    }

    yaw_stds: dict[str, float] = {}
    pitch_stds: dict[str, float] = {}
    for name, (sights_up, laser_on, speed, expected_deg) in scenarios.items():
        state = _make_duel_state(
            batch_size,
            caps,
            seed=101,
            sights_up=sights_up,
            laser_on=laser_on,
            horiz_speed=speed,
        )
        obs = np.asarray(build_obs(state, cfg, max_ticks=600, tables=tables))
        enemy_blk = obs[:, 0, esl]
        yaw_deg = enemy_blk[:, ENEMY_YAW_ERR_OFFSET] * 180.0
        pitch_deg = enemy_blk[:, ENEMY_PITCH_ERR_OFFSET] * 90.0
        yaw_std = float(np.std(yaw_deg))
        pitch_std = float(np.std(pitch_deg))
        yaw_stds[name] = yaw_std
        pitch_stds[name] = pitch_std
        assert math.isclose(yaw_std, expected_deg, rel_tol=0.12), f"{name} yaw_std={yaw_std:.3f} vs {expected_deg:.3f}"
        assert math.isclose(pitch_std, expected_deg, rel_tol=0.12), (
            f"{name} pitch_std={pitch_std:.3f} vs {expected_deg:.3f}"
        )

    assert (
        yaw_stds["ads_still"]
        < yaw_stds["laser_still"]
        < yaw_stds["laser_walk"]
        < yaw_stds["hip_still"]
        < yaw_stds["hip_walk"]
    )
    assert (
        pitch_stds["ads_still"]
        < pitch_stds["laser_still"]
        < pitch_stds["laser_walk"]
        < pitch_stds["hip_still"]
        < pitch_stds["hip_walk"]
    )

    # Half scale halves the measured angular noise standard deviation.
    cfg_half = SimConfig(caps=caps, enable_rays=False, aim_obs_noise_scale=0.5)
    hip_state = _make_duel_state(batch_size, caps, seed=101, sights_up=0.0, laser_on=False, horiz_speed=0.0)
    obs_half = np.asarray(build_obs(hip_state, cfg_half, max_ticks=600, tables=tables))
    yaw_std_half = float(np.std(obs_half[:, 0, esl][:, ENEMY_YAW_ERR_OFFSET] * 180.0))
    assert math.isclose(yaw_std_half, 0.5 * yaw_stds["hip_still"], rel_tol=1e-4)


def test_self_pitch_noise_and_clamping() -> None:
    """Self pitch gets ~1.5 deg horizon noise when enabled, 0 when disabled, and respects pitch bounds."""
    batch_size = 1024
    caps = BucketCaps(agents=2, rays=0)
    tables = _make_tables(caps)
    cfg_on = SimConfig(caps=caps, enable_rays=False, aim_obs_noise_scale=1.0)
    cfg_off = SimConfig(caps=caps, enable_rays=False, aim_obs_noise_scale=0.0)

    state_level = _make_duel_state(batch_size, caps, seed=55, self_pitch_deg=0.0)
    obs_on = np.asarray(build_obs(state_level, cfg_on, max_ticks=600, tables=tables))
    obs_off = np.asarray(build_obs(state_level, cfg_off, max_ticks=600, tables=tables))

    assert float(np.std(obs_off[:, 0, SELF_PITCH_IDX] * 90.0)) == 0.0
    self_pitch_std = float(np.std(obs_on[:, 0, SELF_PITCH_IDX] * 90.0))
    assert math.isclose(self_pitch_std, AIM_OBS_NOISE_SELF_PITCH_DEG, rel_tol=0.12)

    # Extreme pitches stay clamped within [-MAX_VIEW_PITCH / 90, +MAX_VIEW_PITCH / 90].
    max_norm = MAX_VIEW_PITCH / 90.0
    for extreme_pitch in (MAX_VIEW_PITCH, -MAX_VIEW_PITCH):
        state_ext = _make_duel_state(256, caps, seed=77, self_pitch_deg=extreme_pitch)
        obs_ext = np.asarray(build_obs(state_ext, cfg_on, max_ticks=600, tables=tables))
        p_obs = obs_ext[:, 0, SELF_PITCH_IDX]
        assert np.all(np.isfinite(p_obs))
        assert float(np.max(p_obs)) <= max_norm + 1e-6
        assert float(np.min(p_obs)) >= -max_norm - 1e-6


def test_occluded_enemy_stays_zero_and_missing_laser_falls_back_to_hipfire() -> None:
    """Occluded enemies emit exact zeros even with noise on; laser_on without has_laser uses bare hipfire."""
    batch_size = 512
    caps = BucketCaps(agents=2, rays=0)
    tables = _make_tables(caps)
    cfg = SimConfig(caps=caps, enable_rays=False, aim_obs_noise_scale=1.0)
    esl = _enemy_slice(caps)

    state_occ = _make_duel_state(batch_size, caps, seed=21, enemy_visible=False)
    obs_occ = np.asarray(build_obs(state_occ, cfg, max_ticks=600, tables=tables))
    assert np.all(obs_occ[:, 0, esl] == 0.0)

    state_no_laser = _make_duel_state(batch_size, caps, seed=21, laser_on=True, has_laser=False)
    obs_no_laser = np.asarray(build_obs(state_no_laser, cfg, max_ticks=600, tables=tables))
    yaw_std = float(np.std(obs_no_laser[:, 0, esl][:, ENEMY_YAW_ERR_OFFSET] * 180.0))
    assert math.isclose(yaw_std, AIM_OBS_NOISE_HIP_BASE_DEG, rel_tol=0.12)


def test_obs_schema_unchanged_and_jit_pure_32bit() -> None:
    """Zero obs_dim/layout/action schema changes; build_obs and sim_step trace cleanly in 32-bit JAX."""
    caps = BucketCaps(agents=2, rays=16)
    assert OBS_LAYOUT_VERSION == 8
    assert FLAT_ACTION_DIM == 19
    assert obs_dim(caps) == 271

    tables = _make_tables(caps)
    cfg = SimConfig(caps=caps, enable_rays=False, aim_obs_noise_scale=1.0)
    state = _make_duel_state(4, caps, seed=3)

    jaxpr = jax.make_jaxpr(lambda s: build_obs(s, cfg, max_ticks=600, tables=tables))(state)
    primitives = {eqn.primitive.name for eqn in jaxpr.jaxpr.eqns}
    assert primitives.isdisjoint(FORBIDDEN_PRIMITIVES)
    for outvar in jaxpr.jaxpr.outvars:
        out_dtype = getattr(outvar.aval, "dtype", None)
        if out_dtype is not None:
            assert np.dtype(out_dtype) not in FORBIDDEN_64BIT_DTYPES

    jitted_build = jax.jit(lambda s: build_obs(s, cfg, max_ticks=600, tables=tables))
    obs = jitted_build(state)
    assert obs.shape == (4, 2, obs_dim(caps))
    assert obs.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(obs)))

    # End-to-end sim_step compatibility with aim_obs_noise_scale=1.0.
    action = idle_sim_action(4, caps.agents)
    _, step_out = jax.jit(lambda k, s, a: sim_step(k, s, a, tables, cfg, max_ticks=600))(
        jax.random.key(9), state, action
    )
    assert step_out.obs.shape == (4, 2, obs_dim(caps))
    assert bool(jnp.all(jnp.isfinite(step_out.obs)))
