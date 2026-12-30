"""Tests for weapon light, laser, and night-vision toggles in the unified simulator core."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,
    GEAR_OBS_DIM,
    GEAR_TOGGLE_DIM,
    gear_toggle_obs_dim,
    make_level0_env,
    make_level1_env,
    make_level2_env,
)
from mapgen.sim.core.scripted_policy import scripted_sim_action
from mapgen.sim.core.sight import DEFAULT_NIGHT_DARK_RANGE_SCALE, step_perception
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
    init_gear_state,
)
from mapgen.sim.core.step import idle_sim_action, l0_obs_dim, obs_dim, sim_reset, sim_step, step_gear_toggles
from mapgen.sim.map import MAX_RANGE

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_tables(caps: BucketCaps) -> SimStaticTables:
    """Build minimal open-space static tables with valid area centers and sight table."""
    area_centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    area_rects = jnp.tile(jnp.asarray([-2000.0, -2000.0, 2000.0, 2000.0], dtype=jnp.float32), (caps.areas, 1))
    area_heights = jnp.tile(jnp.asarray([0.0, 128.0], dtype=jnp.float32), (caps.areas, 1))
    edge_src = jnp.zeros((caps.edges,), dtype=jnp.int32)
    edge_dst = jnp.zeros((caps.edges,), dtype=jnp.int32)
    edge_flags = jnp.zeros((caps.edges,), dtype=jnp.int16)
    walk_next = jnp.zeros((caps.areas, caps.areas), dtype=jnp.int32)
    walk_dist = jnp.zeros((caps.areas, caps.areas), dtype=jnp.float32)
    sight_table = jnp.ones((caps.areas, caps.areas), dtype=jnp.bool_)
    return SimStaticTables(
        area_centers=area_centers,
        area_rects=area_rects,
        area_heights=area_heights,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_flags=edge_flags,
        walk_next=walk_next,
        walk_dist=walk_dist,
        num_areas=jnp.int32(1),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=sight_table,
    )


def _make_config(caps: BucketCaps, *, is_night_map: bool = False) -> SimConfig:
    return SimConfig(
        caps=caps,
        enable_lean=False,
        enable_slide=False,
        enable_prone=False,
        enable_jump=False,
        enable_stamina=False,
        enable_bipod=False,
        enable_sights=False,
        enable_weapon_lowering=False,
        enable_explosives=False,
        enable_rays=True,
        is_night_map=is_night_map,
    )


def test_step_gear_toggles_alive_dead_and_none() -> None:
    caps = BucketCaps(areas=64, edges=256, doors=16, breakables=16, agents=4, rays=16)
    state = init_empty_state(jax.random.PRNGKey(0), 2, caps)
    alive = jnp.asarray([[True, False, True, True], [True, True, False, True]], dtype=jnp.bool_)
    active = jnp.asarray([[True, True, False, True], [True, True, True, True]], dtype=jnp.bool_)
    agents = state.agents._replace(alive=alive, active_mask=active)
    gear = init_gear_state(2, caps)

    # None leaves gear unchanged.
    unchanged = step_gear_toggles(agents, gear, None)
    assert not bool(jnp.any(unchanged.light_on))
    assert not bool(jnp.any(unchanged.laser_on))
    assert not bool(jnp.any(unchanged.nvg_on))

    # Explicit ON orders: only live and active agents turn on.
    all_on = jnp.ones((2, 4, 3), dtype=jnp.float32)
    after_on = step_gear_toggles(agents, gear, all_on)
    expected = alive & active
    assert jnp.array_equal(after_on.light_on, expected)
    assert jnp.array_equal(after_on.laser_on, expected)
    assert jnp.array_equal(after_on.nvg_on, expected)

    # Sending 1.0 a second time keeps gear ON (idempotent, not a flip).
    after_on_again = step_gear_toggles(agents, after_on, all_on)
    assert jnp.array_equal(after_on_again.light_on, expected)
    assert jnp.array_equal(after_on_again.laser_on, expected)
    assert jnp.array_equal(after_on_again.nvg_on, expected)

    # Sending <= 0.5 for laser turns only laser OFF while light and NVG stay ON.
    laser_off = jnp.ones((2, 4, 3), dtype=jnp.float32).at[..., 1].set(0.5)
    after_laser_off = step_gear_toggles(agents, after_on_again, laser_off)
    assert jnp.array_equal(after_laser_off.light_on, expected)
    assert not bool(jnp.any(after_laser_off.laser_on))
    assert jnp.array_equal(after_laser_off.nvg_on, expected)

    # Dead/inactive agents keep their previous state frozen even on explicit OFF.
    frozen_on = after_on_again._replace(light_on=jnp.ones((2, 4), dtype=jnp.bool_))
    after_all_off = step_gear_toggles(agents, frozen_on, jnp.zeros((2, 4, 3), dtype=jnp.float32))
    assert jnp.array_equal(after_all_off.light_on, ~expected)


def test_step_gear_toggles_requires_equipped_ownership() -> None:
    caps = BucketCaps(areas=64, edges=256, doors=16, breakables=16, agents=3, rays=16)
    state = init_empty_state(jax.random.PRNGKey(5), 1, caps)
    agents = state.agents._replace(
        alive=jnp.ones((1, 3), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 3), dtype=jnp.bool_),
    )
    has_light = jnp.asarray([[False, True, True]], dtype=jnp.bool_)
    has_laser = jnp.asarray([[True, False, True]], dtype=jnp.bool_)
    has_nvg = jnp.asarray([[True, True, False]], dtype=jnp.bool_)
    gear = init_gear_state(1, caps, has_light=has_light, has_laser=has_laser, has_nvg=has_nvg)

    after = step_gear_toggles(agents, gear, jnp.ones((1, 3, 3), dtype=jnp.float32))
    assert jnp.array_equal(after.light_on, has_light)
    assert jnp.array_equal(after.laser_on, has_laser)
    assert jnp.array_equal(after.nvg_on, has_nvg)
    # Ownership flags are preserved through the step.
    assert jnp.array_equal(after.has_light, has_light)
    assert jnp.array_equal(after.has_laser, has_laser)
    assert jnp.array_equal(after.has_nvg, has_nvg)

    # Scalar False disables a slot for all agents.
    no_light = init_gear_state(1, caps, has_light=False)
    after_no_light = step_gear_toggles(agents, no_light, jnp.ones((1, 3, 3), dtype=jnp.float32))
    assert not bool(jnp.any(after_no_light.light_on))
    assert bool(jnp.all(after_no_light.laser_on))
    assert bool(jnp.all(after_no_light.nvg_on))


def test_sim_step_toggles_gear_from_none_and_initialized() -> None:
    caps = BucketCaps(areas=64, edges=256, doors=16, breakables=16, agents=2, rays=16)
    tables = _make_tables(caps)
    config = _make_config(caps)
    state, _ = sim_reset(jax.random.PRNGKey(1), tables, config, batch_size=1)
    assert state.gear is None

    # Default action with gear_toggles=None keeps state.gear as None.
    idle = idle_sim_action(1, 2)
    next_none, _ = sim_step(jax.random.PRNGKey(2), state, idle, tables, config, max_ticks=100)
    assert next_none.gear is None

    # Providing gear_toggles initializes and applies toggles for alive agents.
    toggles = jnp.asarray([[[True, False, True], [False, True, False]]], dtype=jnp.bool_)
    act = idle._replace(gear_toggles=toggles)
    next_on, _ = sim_step(jax.random.PRNGKey(3), state, act, tables, config, max_ticks=100)
    assert next_on.gear is not None
    assert bool(next_on.gear.light_on[0, 0])
    assert not bool(next_on.gear.laser_on[0, 0])
    assert bool(next_on.gear.nvg_on[0, 0])
    assert not bool(next_on.gear.light_on[0, 1])
    assert bool(next_on.gear.laser_on[0, 1])
    assert not bool(next_on.gear.nvg_on[0, 1])


def test_night_map_sight_nvg_and_weapon_light() -> None:
    caps = BucketCaps(areas=64, edges=256, doors=16, breakables=16, agents=2, rays=16)
    tables = _make_tables(caps)
    day_cfg = _make_config(caps, is_night_map=False)
    night_cfg = _make_config(caps, is_night_map=True)

    # Place two facing agents halfway to MAX_RANGE: visible in daytime, beyond dark night range.
    mid_dist = MAX_RANGE * (DEFAULT_NIGHT_DARK_RANGE_SCALE + 0.25)
    state, _ = sim_reset(jax.random.PRNGKey(10), tables, night_cfg, batch_size=1)
    pos = jnp.asarray([[[0.0, 0.0, 0.0], [mid_dist, 0.0, 0.0]]], dtype=jnp.float32)
    yaw = jnp.asarray([[0.0, 180.0]], dtype=jnp.float32)
    pitch = jnp.zeros((1, 2), dtype=jnp.float32)
    agents = state.agents._replace(
        pos=pos,
        yaw=yaw,
        pitch=pitch,
        area_idx=jnp.zeros((1, 2), dtype=jnp.int32),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
    )
    key = jax.random.PRNGKey(11)

    # Daytime: both agents see each other even with all gear off.
    gear_off = init_gear_state(1, caps)
    perc_day = step_perception(key, agents, state.perception, state.world, tables, day_cfg, gear=gear_off)
    assert bool(perc_day.sight_matrix[0, 0, 1])
    assert bool(perc_day.sight_matrix[0, 1, 0])

    # Night, no gear: neither sees the other beyond dark range.
    perc_dark = step_perception(key, agents, state.perception, state.world, tables, night_cfg, gear=gear_off)
    assert not bool(perc_dark.sight_matrix[0, 0, 1])
    assert not bool(perc_dark.sight_matrix[0, 1, 0])

    # Night, agent 0 wears NVG: agent 0 sees agent 1, but agent 1 still cannot see agent 0.
    gear_nvg = gear_off._replace(nvg_on=jnp.asarray([[True, False]], dtype=jnp.bool_))
    perc_nvg = step_perception(key, agents, state.perception, state.world, tables, night_cfg, gear=gear_nvg)
    assert bool(perc_nvg.sight_matrix[0, 0, 1])
    assert not bool(perc_nvg.sight_matrix[0, 1, 0])

    # Night, agent 0 turns on weapon light while facing agent 1:
    # agent 0 sees agent 1 AND agent 1 spots lit agent 0 from the front cone.
    gear_light = gear_off._replace(light_on=jnp.asarray([[True, False]], dtype=jnp.bool_))
    perc_light = step_perception(key, agents, state.perception, state.world, tables, night_cfg, gear=gear_light)
    assert bool(perc_light.sight_matrix[0, 0, 1])
    assert bool(perc_light.sight_matrix[0, 1, 0])

    # Night, agent 0 turns away (facing -x while agent 1 is at +x) with flashlight on:
    # agent 1 looking at agent 0's back cannot spot them at long range.
    agents_back = agents._replace(yaw=jnp.asarray([[180.0, 180.0]], dtype=jnp.float32))
    perc_back = step_perception(key, agents_back, state.perception, state.world, tables, night_cfg, gear=gear_light)
    assert not bool(perc_back.sight_matrix[0, 1, 0])

    # Night, laser alone does not change detection range.
    gear_laser = gear_off._replace(laser_on=jnp.asarray([[True, False]], dtype=jnp.bool_))
    perc_laser = step_perception(key, agents, state.perception, state.world, tables, night_cfg, gear=gear_laser)
    assert not bool(perc_laser.sight_matrix[0, 0, 1])
    assert not bool(perc_laser.sight_matrix[0, 1, 0])


@pytest.mark.parametrize("use_jit", [False, True])
def test_adapters_gear_toggles_flag_and_backward_compat(use_jit: bool) -> None:
    caps = BucketCaps(areas=64, edges=256, doors=16, breakables=16, agents=2, rays=16)
    tables = _make_tables(caps)
    config = _make_config(caps, is_night_map=True)

    # Backward compatibility when gear_toggles=False (default).
    spec_off, reset_off, step_off = make_level0_env(tables, config, batch_size=2, max_ticks=32)
    assert spec_off.action_spec.shape == (FLAT_ACTION_DIM,)
    assert spec_off.obs_spec.shape == (l0_obs_dim(caps),)
    state_off, obs_off = reset_off(jax.random.PRNGKey(20), tables)
    assert obs_off.shape == (2, l0_obs_dim(caps))
    assert state_off.gear is None
    act_off = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32)
    next_off, out_off = step_off(jax.random.PRNGKey(21), state_off, act_off, tables)
    assert out_off.obs.shape == (2, l0_obs_dim(caps))
    assert next_off.gear is None

    # Enabled mode appends 3 action channels and 3 obs flags.
    spec_on, reset_on, step_on = make_level0_env(tables, config, batch_size=2, max_ticks=32, gear_toggles=True)
    assert spec_on.action_spec.shape == (FLAT_ACTION_DIM + GEAR_TOGGLE_DIM,)
    assert spec_on.obs_spec.shape == (l0_obs_dim(caps) + GEAR_OBS_DIM,)
    assert gear_toggle_obs_dim(caps) == obs_dim(caps) + GEAR_OBS_DIM

    def _run_three_steps(key: jax.Array, *, jit_calls: bool) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        k0, k1, k2, k3 = jax.random.split(key, 4)
        run_reset = jax.jit(lambda k: reset_on(k, tables)) if jit_calls else (lambda k: reset_on(k, tables))
        run_step = (
            jax.jit(lambda k, s, a: step_on(k, s, a, tables))
            if jit_calls
            else (lambda k, s, a: step_on(k, s, a, tables))
        )
        st0, o0 = run_reset(k0)
        # Order light and NVG ON on lane 0, laser ON on lane 1.
        act = jnp.zeros((2, FLAT_ACTION_DIM + GEAR_TOGGLE_DIM), dtype=jnp.float32)
        act = act.at[0, FLAT_ACTION_DIM].set(1.0)
        act = act.at[0, FLAT_ACTION_DIM + 2].set(1.0)
        act = act.at[1, FLAT_ACTION_DIM + 1].set(1.0)
        st1, out1 = run_step(k1, st0, act)
        # Sending the exact same ON orders a second time keeps gear ON (no flip).
        st2, out2 = run_step(k2, st1, act)
        # Sending 0.0 for light on lane 0 turns light OFF while keeping NVG ON.
        act3 = act.at[0, FLAT_ACTION_DIM].set(0.0)
        _, out3 = run_step(k3, st2, act3)
        assert st1.gear is not None
        return (
            o0[:, -GEAR_OBS_DIM:],
            out1.obs[:, -GEAR_OBS_DIM:],
            out2.obs[:, -GEAR_OBS_DIM:],
            out3.obs[:, -GEAR_OBS_DIM:],
        )

    if use_jit:
        g0, g1, g2, g3 = _run_three_steps(jax.random.PRNGKey(30), jit_calls=True)
    else:
        with jax.disable_jit():
            g0, g1, g2, g3 = _run_three_steps(jax.random.PRNGKey(30), jit_calls=False)

    assert jnp.array_equal(g0, jnp.zeros((2, 3), dtype=jnp.float32))
    assert jnp.array_equal(g1, jnp.asarray([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=jnp.float32))
    assert jnp.array_equal(g2, jnp.asarray([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=jnp.float32))
    assert jnp.array_equal(g3, jnp.asarray([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=jnp.float32))


def test_adapters_level1_and_level2_gear_toggles_shapes() -> None:
    caps = BucketCaps(areas=64, edges=256, doors=16, breakables=16, agents=2, rays=16)
    tables = _make_tables(caps)
    config = _make_config(caps, is_night_map=True)

    for factory, stride in ((make_level1_env, 2), (make_level2_env, 2)):
        spec, reset_fn, step_fn = factory(
            tables,
            config,
            decision_stride=stride,
            batch_size=1,
            max_ticks=20,
            gear_toggles=True,
        )
        assert spec.action_spec.shape == (FLAT_ACTION_DIM + GEAR_TOGGLE_DIM,)
        assert spec.obs_spec.shape == (gear_toggle_obs_dim(caps),)
        state, obs = reset_fn(jax.random.PRNGKey(40), tables)
        assert obs.shape == (1, gear_toggle_obs_dim(caps))
        act = jnp.zeros((1, FLAT_ACTION_DIM + GEAR_TOGGLE_DIM), dtype=jnp.float32)
        next_state, out = step_fn(jax.random.PRNGKey(41), state, act, tables)
        assert out.obs.shape == (1, gear_toggle_obs_dim(caps))
        assert next_state.gear is not None


def test_scripted_policy_night_and_day_toggles() -> None:
    caps = BucketCaps(areas=64, edges=256, doors=16, breakables=16, agents=2, rays=16)
    tables = _make_tables(caps)
    day_cfg = _make_config(caps, is_night_map=False)
    night_cfg = _make_config(caps, is_night_map=True)

    state, _ = sim_reset(jax.random.PRNGKey(50), tables, night_cfg, batch_size=1)
    state = state._replace(
        agents=state.agents._replace(
            team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
            alive=jnp.asarray([[True, False]], dtype=jnp.bool_),
            active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        ),
        gear=init_gear_state(1, caps),
    )

    # Night map: scripted/stock bots keep flashlight, laser, and NVG off.
    night_act = scripted_sim_action(jax.random.PRNGKey(51), state, tables, night_cfg)
    assert night_act.gear_toggles is not None
    assert not bool(jnp.any(night_act.gear_toggles))

    after_night, _ = sim_step(jax.random.PRNGKey(52), state, night_act, tables, night_cfg, max_ticks=64)
    assert after_night.gear is not None
    assert not bool(jnp.any(after_night.gear.light_on))
    assert not bool(jnp.any(after_night.gear.laser_on))
    assert not bool(jnp.any(after_night.gear.nvg_on))

    # Even if a live bot starts with gear on, scripted policy orders all gear off on night and day maps.
    assert state.gear is not None
    lit_state = state._replace(
        gear=state.gear._replace(
            light_on=jnp.ones((1, 2), dtype=jnp.bool_),
            laser_on=jnp.ones((1, 2), dtype=jnp.bool_),
            nvg_on=jnp.ones((1, 2), dtype=jnp.bool_),
        )
    )
    night_off_act = scripted_sim_action(jax.random.PRNGKey(53), lit_state, tables, night_cfg)
    assert night_off_act.gear_toggles is not None
    assert not bool(jnp.any(night_off_act.gear_toggles))
    after_off, _ = sim_step(jax.random.PRNGKey(54), lit_state, night_off_act, tables, night_cfg, max_ticks=64)
    assert after_off.gear is not None
    assert not bool(after_off.gear.light_on[0, 0])
    assert not bool(after_off.gear.laser_on[0, 0])
    assert not bool(after_off.gear.nvg_on[0, 0])
    # Dead agent stays frozen.
    assert bool(after_off.gear.light_on[0, 1])

    # Day map also orders all gear off.
    day_act = scripted_sim_action(jax.random.PRNGKey(55), lit_state, tables, day_cfg)
    assert day_act.gear_toggles is not None
    assert not bool(jnp.any(day_act.gear_toggles))

    # Day and night maps with gear=None leave gear_toggles=None for backward compatibility.
    state_no_gear = state._replace(gear=None)
    day_none_act = scripted_sim_action(jax.random.PRNGKey(56), state_no_gear, tables, day_cfg)
    night_none_act = scripted_sim_action(jax.random.PRNGKey(57), state_no_gear, tables, night_cfg)
    assert day_none_act.gear_toggles is None
    assert night_none_act.gear_toggles is None


def test_core_modules_no_forbidden_primitives_or_x64() -> None:
    forbidden_attrs = {"while_loop", "cond"}
    forbidden_jnp_dtypes = {"float64", "int64"}
    for rel in (
        "src/mapgen/sim/core/state.py",
        "src/mapgen/sim/core/sight.py",
        "src/mapgen/sim/core/step.py",
        "src/mapgen/sim/core/adapters.py",
        "src/mapgen/sim/core/scripted_policy.py",
    ):
        source = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(f"Forbidden attribute {node.attr!r} found in {rel}:{node.lineno}")
            if (
                isinstance(node, ast.Attribute)
                and node.attr in forbidden_jnp_dtypes
                and isinstance(node.value, ast.Name)
                and node.value.id == "jnp"
            ):
                raise AssertionError(f"Forbidden JAX dtype jnp.{node.attr} found in {rel}:{node.lineno}")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "jit"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "jax"
            ):
                raise AssertionError(f"Unexpected nested jax.jit call in {rel}:{node.lineno}")
