"""Tests for low-arc flash throws, variable defender counts, and L1 server-bot opponent mix."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import (
    FLAT_ACTION_DIM,
    CoreTrainConfig,
    default_training_map_spec,
    make_level1_env_from_map_spec,
    make_level2_env_from_map_spec,
    sim_reset,
    train_level1_core,
    train_level2_core,
)
from mapgen.sim.core.explosives import (
    DEFAULT_GRAVITY,
    ORD_FLASH,
    default_explosives_tables,
    step_explosives,
)
from mapgen.sim.core.scripted_policy import (
    ScriptedPolicyParams,
    aggressive_bot_scripted_params,
    build_low_arc_flash_action,
    default_l1_opponent_mix,
    defensive_bot_scripted_params,
    low_arc_flash_throw_velocity,
    low_arc_throw_velocity,
    make_opponent_mix_npc_policy,
    server_bot_scripted_params,
    solve_low_arc_pitch,
)
from mapgen.sim.core.state import STANCE_CROUCH, STANCE_STAND, TEAM_NONE

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_PRIMITIVES = {
    "while",
    "while_loop",
    "cond",
    "pure_callback",
    "io_callback",
    "debug_callback",
    "host_callback",
    "outside_call",
}


def _collect_primitives(closed_jaxpr: Any) -> set[str]:
    """Recursively collect primitive names from a ClosedJaxpr and nested subjaxprs."""
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param_val in eqn.params.values():
            if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
                names.update(_collect_primitives(param_val))
            elif isinstance(param_val, (tuple, list)):
                for item in param_val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names.update(_collect_primitives(item))
    return names


def _assert_no_64bit(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        dtype = getattr(leaf, "dtype", None)
        if dtype is None or jnp.issubdtype(dtype, jax.dtypes.prng_key):
            continue
        assert np.dtype(dtype) not in FORBIDDEN_64BIT_DTYPES, f"unexpected 64-bit dtype: {dtype}"


def _simulate_point_flight(
    origin: np.ndarray,
    vel: np.ndarray,
    flight_s: float,
    *,
    gravity: float = DEFAULT_GRAVITY,
    restitution: float = 0.45,
    friction: float = 0.65,
    dt: float = 0.002,
) -> np.ndarray:
    """Integrate a ballistic point projectile with floor bounce for physics verification."""
    pos = origin.astype(np.float64).copy()
    v = vel.astype(np.float64).copy()
    steps = round(flight_s / dt)
    for _ in range(steps):
        v[2] -= gravity * dt
        pos += v * dt
        if pos[2] < 0.0:
            pos[2] = -pos[2] * restitution
            v[0] *= friction
            v[1] *= friction
            v[2] = abs(v[2]) * restitution
            if v[2] < 15.0:
                v[2] = 0.0
    return pos


@pytest.fixture(scope="module")
def default_map_4() -> Any:
    return default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)


@pytest.fixture(scope="module")
def default_map_8() -> Any:
    return default_training_map_spec(num_agents=8, num_rays=8, enable_rays=True)


@pytest.mark.parametrize(
    ("wall_height", "total_dist"),
    [
        (100.0, 1000.0),
        (180.0, 1000.0),
        (260.0, 1000.0),
        (100.0, 600.0),
        (180.0, 600.0),
    ],
)
def test_low_arc_flash_clears_cover_and_bursts_near_target_height(
    wall_height: float,
    total_dist: float,
) -> None:
    """Low-arc solver clears cover walls and bursts far below the high lob arc."""
    origin = jnp.asarray([0.0, 0.0, 52.0], dtype=jnp.float32)
    target = jnp.asarray([total_dist, 0.0, 45.0], dtype=jnp.float32)
    cover_dist = jnp.float32(total_dist - 400.0)
    cover_z = jnp.float32(wall_height)
    speed = 1150.0
    fuse_s = 1.4

    pitch_low, ok = solve_low_arc_pitch(
        origin,
        target,
        speed=speed,
        gravity=DEFAULT_GRAVITY,
        cover_dist=cover_dist,
        cover_z=cover_z,
        cover_margin=12.0,
    )
    assert bool(ok) is True
    _assert_no_64bit((pitch_low, ok))

    # Compare against the upper ballistic root that would lob high above the target.
    v2 = speed * speed
    dz = float(target[2] - origin[2])
    disc = v2 * v2 - DEFAULT_GRAVITY * (DEFAULT_GRAVITY * total_dist * total_dist + 2.0 * dz * v2)
    pitch_high = math.atan((v2 + math.sqrt(disc)) / (DEFAULT_GRAVITY * total_dist))
    assert float(pitch_low) < pitch_high

    # Verify clearance above the cover crest at cover_dist.
    vel_low = low_arc_throw_velocity(
        origin,
        target,
        speed=speed,
        gravity=DEFAULT_GRAVITY,
        cover_dist=cover_dist,
        cover_z=cover_z,
        cover_margin=12.0,
    )
    _assert_no_64bit(vel_low)
    t_cover = float(cover_dist) / float(vel_low[0])
    z_at_cover = float(origin[2]) + float(vel_low[2]) * t_cover - 0.5 * DEFAULT_GRAVITY * t_cover * t_cover
    assert z_at_cover >= wall_height + 11.5

    # Verify burst height after the flash fuse is dramatically lower than the high lob arc.
    vel_high = np.asarray([speed * math.cos(pitch_high), 0.0, speed * math.sin(pitch_high)], dtype=np.float64)
    burst_low = _simulate_point_flight(np.asarray(origin), np.asarray(vel_low), fuse_s)
    burst_high = _simulate_point_flight(np.asarray(origin), vel_high, fuse_s)
    assert burst_high[2] > 700.0
    assert burst_low[2] < burst_high[2] - 400.0


def test_low_arc_flash_unobstructed_and_jit_parity_and_explosives_step(default_map_4: Any) -> None:
    """Unobstructed low-arc flash hits target Z, matches jit/eager, and runs in step_explosives."""
    origin = jnp.asarray([[0.0, 0.0, 52.0], [100.0, 50.0, 52.0]], dtype=jnp.float32)
    target = jnp.asarray([[800.0, 0.0, 45.0], [700.0, 50.0, 45.0]], dtype=jnp.float32)

    def _solve(o: jax.Array, t: jax.Array) -> tuple[jax.Array, jax.Array]:
        return solve_low_arc_pitch(o, t, speed=1150.0, gravity=DEFAULT_GRAVITY)

    jaxpr = jax.make_jaxpr(_solve)(origin, target)
    assert not (_collect_primitives(jaxpr) & FORBIDDEN_PRIMITIVES)

    with jax.disable_jit():
        pitch_eager, ok_eager = _solve(origin, target)
        vel_eager = low_arc_flash_throw_velocity(
            jnp.asarray([[0.0, 0.0, 0.0], [100.0, 50.0, 0.0]], dtype=jnp.float32),
            jnp.asarray([[800.0, 0.0, 0.0], [700.0, 50.0, 0.0]], dtype=jnp.float32),
        )
    pitch_jit, ok_jit = jax.jit(_solve)(origin, target)
    vel_jit = jax.jit(low_arc_flash_throw_velocity)(
        jnp.asarray([[0.0, 0.0, 0.0], [100.0, 50.0, 0.0]], dtype=jnp.float32),
        jnp.asarray([[800.0, 0.0, 0.0], [700.0, 50.0, 0.0]], dtype=jnp.float32),
    )
    np.testing.assert_allclose(np.asarray(pitch_jit), np.asarray(pitch_eager), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(ok_jit), np.asarray(ok_eager))
    np.testing.assert_allclose(np.asarray(vel_jit), np.asarray(vel_eager), atol=1e-4)

    # Confirm the projectile passes right through target height at target XY.
    t_arr = 800.0 / float(vel_jit[0, 0])
    z_arr = 52.0 + float(vel_jit[0, 2]) * t_arr - 0.5 * DEFAULT_GRAVITY * t_arr * t_arr
    np.testing.assert_allclose(z_arr, 45.0, atol=1.0)

    # Unreachable cover height falls back gracefully without NaNs.
    pitch_fallback, _ = solve_low_arc_pitch(
        origin[0],
        target[0],
        speed=1150.0,
        gravity=DEFAULT_GRAVITY,
        cover_dist=400.0,
        cover_z=5000.0,
    )
    assert bool(jnp.isfinite(pitch_fallback))

    # End-to-end execution through core step_explosives.
    spec = default_map_4
    state, _ = jax.jit(lambda k: sim_reset(k, spec.tables, spec.config, batch_size=2, rules=spec.rules))(
        jax.random.key(5)
    )
    throw_mask = jnp.asarray([[True, False, False, False], [True, False, False, False]], dtype=jnp.bool_)
    target_pos = jnp.broadcast_to(jnp.asarray([[[600.0, 0.0, 0.0]]], dtype=jnp.float32), (2, 4, 3))
    ord_action = build_low_arc_flash_action(state.agents.pos, target_pos, throw_mask, cover_dist=300.0, cover_z=120.0)
    assert bool(jnp.all(ord_action.throw_kind[:, 0] == ORD_FLASH))
    tables = spec.tables._replace(explosive_tables=default_explosives_tables())
    out = jax.jit(
        lambda k, a, p, w, oa: step_explosives(k, a, p, w, oa, tables, spec.config),
    )(
        jax.random.key(6),
        state.agents,
        state.perception,
        state.world,
        ord_action,
    )
    _assert_no_64bit(out)
    assert bool(jnp.all(out.world.ordnance_active[:, 0]))
    assert bool(jnp.all(jnp.isfinite(out.world.ordnance_pos)))


def test_variable_defender_counts_in_level2_no_recompile_and_fixed_shapes(default_map_8: Any) -> None:
    """Level-2 variable defender counts stay in [min, max], keep fixed shapes, and avoid recompiles."""
    spec = default_training_map_spec(num_agents=16, num_rays=8, enable_rays=True)
    batch_size = 16
    _, reset_fn, step_fn = make_level2_env_from_map_spec(
        spec,
        decision_stride=2,
        batch_size=batch_size,
        min_defenders=2,
        max_defenders=6,
    )
    jaxpr = jax.make_jaxpr(reset_fn)(jax.random.key(0), spec.tables)
    assert not (_collect_primitives(jaxpr) & FORBIDDEN_PRIMITIVES)

    jitted_reset = jax.jit(reset_fn)
    jitted_step = jax.jit(step_fn)
    zero_action = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)

    att_team = spec.rules.attacking_team
    observed_counts: set[int] = set()
    cache_size_after_first = -1

    jitted_any = cast(Any, jitted_reset)
    for seed in range(6):
        state, obs = jitted_reset(jax.random.key(100 + seed), spec.tables)
        if cache_size_after_first < 0:
            cache_size_after_first = int(jitted_any._cache_size())
        else:
            assert int(jitted_any._cache_size()) == cache_size_after_first

        _assert_no_64bit((state, obs))
        assert state.agents.active_mask.shape == (batch_size, 16)

        is_att = state.agents.team == att_team
        is_def = (state.agents.team != att_team) & (state.agents.team != TEAM_NONE)
        att_counts = np.asarray(jnp.sum(state.agents.active_mask & is_att, axis=1))
        def_counts = np.asarray(jnp.sum(state.agents.active_mask & is_def, axis=1))
        # All 8 attackers remain active; active defender count stays inside [2, 6].
        assert np.all(att_counts == 8)
        assert np.all((def_counts >= 2) & (def_counts <= 6))
        # Inactive defenders must also be marked not alive.
        inactive_def = (~state.agents.active_mask) & is_def
        assert not bool(jnp.any(state.agents.alive & inactive_def))
        observed_counts.update(int(c) for c in def_counts.tolist())

        next_state, out = jitted_step(jax.random.key(200 + seed), state, zero_action, spec.tables)
        assert next_state.agents.active_mask.shape == (batch_size, 16)
        assert bool(jnp.all(jnp.isfinite(out.obs)))

    assert len(observed_counts) >= 3, f"expected varied defender counts, saw {observed_counts}"

    # When max_defenders exceeds the map's defender slots (4 on an 8-agent map), counts clamp cleanly.
    spec_small = default_map_8
    _, reset_small, _ = make_level2_env_from_map_spec(
        spec_small,
        batch_size=16,
        min_defenders=2,
        max_defenders=6,
    )
    st_small, _ = jax.jit(reset_small)(jax.random.key(42), spec_small.tables)
    is_def_small = (st_small.agents.team != spec_small.rules.attacking_team) & (st_small.agents.team != TEAM_NONE)
    small_counts = np.asarray(jnp.sum(st_small.agents.active_mask & is_def_small, axis=1))
    assert np.all((small_counts >= 2) & (small_counts <= 4))


def test_variable_defender_validation_and_default_backward_compat(default_map_8: Any) -> None:
    """Default None preserves fixed map counts; invalid bounds raise ValueError."""
    spec = default_map_8
    _, reset_fixed, _ = make_level2_env_from_map_spec(spec, batch_size=4)
    st_fixed, _ = jax.jit(reset_fixed)(jax.random.key(1), spec.tables)
    assert bool(jnp.all(st_fixed.agents.active_mask))

    with pytest.raises(ValueError, match="min_defenders must be >= 1"):
        make_level2_env_from_map_spec(spec, batch_size=2, min_defenders=0, max_defenders=2)
    with pytest.raises(ValueError, match="min_defenders"):
        make_level2_env_from_map_spec(spec, batch_size=2, min_defenders=5, max_defenders=3)
    with pytest.raises(ValueError, match="min_defenders"):
        CoreTrainConfig(min_defenders=4, max_defenders=2)


def test_l1_server_bot_opponent_mix_behavior_and_jit_parity(default_map_4: Any) -> None:
    """Opponent mix blends aggressive and defensive server-bot params across batch lanes cleanly."""
    spec = default_map_4
    agg = aggressive_bot_scripted_params(spec.tables, spec.rules)
    dfn = defensive_bot_scripted_params(spec.tables, spec.rules)
    srv = server_bot_scripted_params(spec.tables, spec.rules)
    assert agg.arrive_radius < srv.arrive_radius < dfn.arrive_radius
    assert agg.cover_health_threshold < srv.cover_health_threshold < dfn.cover_health_threshold
    assert agg.aim_error_deg > srv.aim_error_deg > 0.0
    assert dfn.aim_error_deg > 0.0

    mix = default_l1_opponent_mix()
    assert len(mix) == 2
    npc_mix = make_opponent_mix_npc_policy(mix, weights=(0.5, 0.5))

    # Set health=45 (below defensive threshold 65, above aggressive threshold 25) so lanes diverge cleanly.
    state, _ = jax.jit(lambda k: sim_reset(k, spec.tables, spec.config, batch_size=4, rules=spec.rules))(
        jax.random.key(7)
    )
    state = state._replace(
        agents=state.agents._replace(health=jnp.full((4, 4), 45.0, dtype=jnp.float32)),
        perception=state.perception._replace(sight_matrix=jnp.zeros((4, 4, 4), dtype=jnp.bool_)),
    )
    jaxpr = jax.make_jaxpr(lambda k, s: npc_mix(k, s, spec.tables, spec.config, rules=spec.rules))(
        jax.random.key(8), state
    )
    assert not (_collect_primitives(jaxpr) & FORBIDDEN_PRIMITIVES)

    act_mix = jax.jit(lambda k, s: npc_mix(k, s, spec.tables, spec.config, rules=spec.rules))(jax.random.key(9), state)
    _assert_no_64bit(act_mix)
    # Lanes 0-1 (aggressive) stay standing; lanes 2-3 (defensive) crouch for cover at health=45.
    assert bool(jnp.all(act_mix.move.want_stance[:2] == STANCE_STAND))
    assert bool(jnp.all(act_mix.move.want_stance[2:] == STANCE_CROUCH))

    # Run inside make_level1_env_from_map_spec under both jit and disable_jit with exact parity.
    _, reset_fn, step_fn = make_level1_env_from_map_spec(
        spec,
        decision_stride=1,
        batch_size=4,
        opponent_mix=mix,
        opponent_mix_weights=(0.5, 0.5),
    )
    zero_action = jnp.zeros((4, FLAT_ACTION_DIM), dtype=jnp.float32)

    def _rollout(key: jax.Array) -> tuple[jax.Array, jax.Array]:
        k_rst, k_step = jax.random.split(key)
        st, _ = reset_fn(k_rst, spec.tables)
        nxt, out = step_fn(k_step, st, zero_action, spec.tables)
        return nxt.agents.pos, out.obs

    with jax.disable_jit():
        pos_eager, obs_eager = _rollout(jax.random.key(33))
    pos_jit, obs_jit = jax.jit(_rollout)(jax.random.key(33))
    np.testing.assert_allclose(np.asarray(pos_jit), np.asarray(pos_eager), atol=1e-4)
    np.testing.assert_allclose(np.asarray(obs_jit), np.asarray(obs_eager), atol=1e-4)

    # Validation guards.
    with pytest.raises(ValueError, match="at most one"):
        make_level1_env_from_map_spec(spec, batch_size=2, npc_policy=npc_mix, opponent_mix=mix)
    with pytest.raises(ValueError, match="non-empty"):
        make_opponent_mix_npc_policy(())
    with pytest.raises(ValueError, match="weights length"):
        make_opponent_mix_npc_policy(mix, weights=(1.0,))
    with pytest.raises(ValueError, match="non-negative"):
        make_opponent_mix_npc_policy((ScriptedPolicyParams(),), weights=(-1.0,))


def test_train_runner_wires_variable_defenders_and_l1_opponent_mix(tmp_path: Path) -> None:
    """train_level1_core and train_level2_core run end-to-end with opponent mix and variable defenders."""
    l1_dir = tmp_path / "l1_mix"
    l1_cfg = CoreTrainConfig(
        iterations=2,
        batch_size=4,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=2,
        use_pfsp=True,
        l1_opponent_mix_weights=(0.5, 0.5),
        checkpoint_every=0,
        seed=17,
    )
    l1_res = train_level1_core(None, l1_dir, l1_cfg)
    assert l1_res.steps_completed == 2
    l1_info = json.loads(l1_res.run_info_path.read_text(encoding="utf-8"))
    assert l1_info["opponent_mix_count"] == 2
    assert l1_info["npc_policy"] == "opponent_mix_npc_policy"

    l2_dir = tmp_path / "l2_var_def"
    l2_cfg = CoreTrainConfig(
        iterations=2,
        batch_size=4,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=8,
        num_rays=8,
        decision_stride=2,
        min_defenders=2,
        max_defenders=4,
        checkpoint_every=0,
        seed=19,
    )
    l2_res = train_level2_core(None, l2_dir, l2_cfg)
    assert l2_res.steps_completed == 2
    l2_info = json.loads(l2_res.run_info_path.read_text(encoding="utf-8"))
    assert l2_info["min_defenders"] == 2
    assert l2_info["max_defenders"] == 4
