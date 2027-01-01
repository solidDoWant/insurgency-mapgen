"""Tests for the pure-JAX bm2_respawn plugin extension on the unified simulator core."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core import (
    BucketCaps,
    DeathEvent,
    HookContext,
    ObjectiveRules,
    SimConfig,
    SimStaticTables,
    TickEvent,
    extension_state_by_name,
    idle_sim_action,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.ext_respawn import (
    BETTERBOTS_PRESET,
    RESPAWN_PLUGIN_NAME,
    RESPAWN_PLUGIN_VERSION,
    RespawnExtState,
    default_respawn_settings,
    make_betterbots_policy_params,
    make_respawn_extension,
)
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_PRIMITIVES = {
    "while",
    "while_loop",
    "pure_callback",
    "io_callback",
    "debug_callback",
}


def _make_tables(caps: BucketCaps, *, num_stages: int = 2) -> SimStaticTables:
    """Build synthetic multi-stage static tables with separated objectives and spawns."""
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    obj_zones = jnp.asarray(
        [[1000.0 * i, 0.0, 0.0, 160.0, 0.0] for i in range(num_stages)],
        dtype=jnp.float32,
    )
    # Shape [S, 2, 3]: attacker spawn, defender spawn
    spawn_zones = jnp.asarray(
        [[[1000.0 * i - 2500.0, 0.0, 0.0], [1000.0 * i + 200.0, 0.0, 0.0]] for i in range(num_stages)],
        dtype=jnp.float32,
    )
    return SimStaticTables(
        area_centers=centers,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        objective_zones=obj_zones,
        spawn_zones=spawn_zones,
    )


def _assert_no_64bit(tree: object) -> None:
    """Assert every array leaf in ``tree`` uses strictly 32-bit or narrower dtypes."""
    for leaf in jax.tree_util.tree_leaves(tree):
        dtype = getattr(leaf, "dtype", None)
        if dtype is not None:
            assert np.dtype(dtype) not in FORBIDDEN_64BIT_DTYPES, f"Found 64-bit leaf with dtype {dtype}"


def _collect_jaxpr_primitives(jaxpr: object) -> set[str]:
    """Recursively collect primitive names present in ``jaxpr``."""
    found: set[str] = set()
    eqns = getattr(jaxpr, "eqns", ())
    for eqn in eqns:
        found.add(eqn.primitive.name)
        for val in eqn.params.values():
            if hasattr(val, "eqns"):
                found.update(_collect_jaxpr_primitives(val))
            elif hasattr(val, "jaxpr"):
                found.update(_collect_jaxpr_primitives(val.jaxpr))
            elif isinstance(val, (tuple, list)):
                for item in val:
                    if hasattr(item, "eqns"):
                        found.update(_collect_jaxpr_primitives(item))
                    elif hasattr(item, "jaxpr"):
                        found.update(_collect_jaxpr_primitives(item.jaxpr))
    return found


def _make_config(agents: int = 8) -> SimConfig:
    return SimConfig(dt=0.5, caps=BucketCaps(agents=agents))


def _make_teams(batch_size: int, num_agents: int, num_attackers: int = 2) -> jax.Array:
    row = [TEAM_SECURITY] * num_attackers + [TEAM_INSURGENT] * (num_agents - num_attackers)
    return jnp.tile(jnp.asarray(row, dtype=jnp.int8)[None, :], (batch_size, 1))


def test_metadata_and_profile_defaults() -> None:
    ext_main = make_respawn_extension(profile="main", num_humans=6)
    ext_test = make_respawn_extension(profile="test", num_humans=6)

    assert ext_main.name == RESPAWN_PLUGIN_NAME
    assert ext_main.version == RESPAWN_PLUGIN_VERSION
    assert ext_main.default_settings["counterattack_type"] == 1
    assert ext_main.default_settings["final_counterattack_type"] == 1
    assert ext_test.default_settings["counterattack_type"] == 2
    assert ext_test.default_settings["final_counterattack_type"] == 2

    with pytest.raises(ValueError, match="profile"):
        default_respawn_settings(profile="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="num_humans"):
        default_respawn_settings(num_humans=0)


def test_betterbots_preset_and_policy_params() -> None:
    assert BETTERBOTS_PRESET["bot_recoil_multiplier"] == 0.3
    assert BETTERBOTS_PRESET["bot_attackdelay_base"] == 0.75
    assert BETTERBOTS_PRESET["bot_vis_recognizetime_base"] == 0.8
    assert BETTERBOTS_PRESET["bot_aim_aimtracking_base"] == 0.4
    assert BETTERBOTS_PRESET["ins_bot_radio_range"] == 1500.0

    params = make_betterbots_policy_params(fire_angle_deg=12.0)
    assert params.fire_angle_deg == 12.0
    assert params.aim_error_deg < 5.2
    assert params.cover_suppression_threshold == 0.25


def test_zero_overhead_when_no_extensions() -> None:
    cfg = _make_config()
    tables = _make_tables(cfg.caps)
    key = jax.random.PRNGKey(0)
    state, _obs = sim_reset(key, tables, cfg, batch_size=2)
    assert state.ext_state is None
    next_state, _step_out = sim_step(key, state, idle_sim_action(2, cfg.caps.agents), tables, cfg)
    assert next_state.ext_state is None


@pytest.mark.parametrize("disable_jit", [False, True])
def test_pool_init_and_zero_64bit_under_jit_and_eager(disable_jit: bool) -> None:
    cfg = _make_config()
    tables = _make_tables(cfg.caps)
    ext = make_respawn_extension(profile="main", num_humans=6)
    key = jax.random.PRNGKey(1)

    ctx_mgr = jax.disable_jit() if disable_jit else jax.default_matmul_precision("default")
    with ctx_mgr:
        reset_fn = (
            sim_reset if disable_jit else jax.jit(sim_reset, static_argnames=("batch_size", "config", "extensions"))
        )
        step_fn = sim_step if disable_jit else jax.jit(sim_step, static_argnames=("config", "extensions"))
        state, _obs = reset_fn(key, tables, cfg, batch_size=2, extensions=(ext,))
        rs: RespawnExtState = extension_state_by_name(state.ext_state, (ext,), RESPAWN_PLUGIN_NAME)
        assert isinstance(rs, RespawnExtState)
        assert np.all(np.asarray(rs.pool_size) == 30)
        assert np.all(np.asarray(rs.remaining) == 30)
        assert np.allclose(np.asarray(rs.reinforce_countdown), 360.0)
        assert np.all(~np.asarray(rs.counterattack_active))
        assert np.allclose(np.asarray(rs.idle_check_timer), 25.0)
        _assert_no_64bit(rs)
        _assert_no_64bit(state)

        action = idle_sim_action(2, cfg.caps.agents)
        next_state, _step_out = step_fn(key, state, action, tables, cfg, extensions=(ext,))
        _assert_no_64bit(next_state)


def test_no_forbidden_primitives_in_jaxpr() -> None:
    cfg = _make_config()
    tables = _make_tables(cfg.caps)
    ext = make_respawn_extension(profile="main", num_humans=6)
    key = jax.random.PRNGKey(2)
    state, _obs = sim_reset(key, tables, cfg, batch_size=2, extensions=(ext,))
    action = idle_sim_action(2, cfg.caps.agents)

    def _step_once(k: jax.Array, s: object, a: object) -> object:
        return sim_step(k, s, a, tables, cfg, extensions=(ext,))  # ty: ignore[invalid-argument-type]

    closed = jax.make_jaxpr(_step_once)(key, state, action)
    found = _collect_jaxpr_primitives(closed.jaxpr)
    bad = found & FORBIDDEN_PRIMITIVES
    assert not bad, f"Found forbidden JAX primitives: {sorted(bad)}"


def test_one_bot_per_second_respawn_rate_limit() -> None:
    cfg = _make_config(agents=6)
    tables = _make_tables(cfg.caps)
    ext = make_respawn_extension(profile="main", num_humans=6)
    ctx = HookContext(tables=tables, config=cfg, settings=ext.default_settings)
    key = jax.random.PRNGKey(3)
    state, _obs = sim_reset(key, tables, cfg, batch_size=1, extensions=(ext,))
    teams = _make_teams(1, 6, num_attackers=2)
    agents = state.agents._replace(
        team=teams,
        active_mask=jnp.ones((1, 6), dtype=jnp.bool_),
        alive=jnp.asarray([[True, True, False, False, False, False]], dtype=jnp.bool_),
        health=jnp.asarray([[100.0, 100.0, 0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
    )
    state = state._replace(agents=agents)
    rs: RespawnExtState = extension_state_by_name(state.ext_state, (ext,), RESPAWN_PLUGIN_NAME)
    # Mark three defender bots as ready to respawn immediately.
    rs = rs._replace(
        pending_respawn_timer=jnp.asarray([[-1.0, -1.0, 0.0, 0.0, 0.0, -1.0]], dtype=jnp.float32),
        last_bot_respawn_sec=jnp.asarray([-1], dtype=jnp.int32),
    )
    assert ext.on_tick is not None

    # Tick 0 (t=0.0s, sec=0): exactly 1 bot respawns.
    ev0 = TickEvent(
        tick=jnp.asarray([0], dtype=jnp.int32),
        dt=0.5,
        active_lane=jnp.asarray([True]),
        stage_captured=jnp.asarray([False]),
        cache_damage=jnp.asarray([0.0]),
        fired=jnp.zeros((1, 6), dtype=jnp.bool_),
    )
    state, rs = ext.on_tick(jax.random.PRNGKey(10), state, rs, ev0, ctx)
    assert int(jnp.sum(state.agents.alive[0, 2:])) == 1
    assert int(rs.remaining[0]) == 29

    # Tick 1 (t=0.5s, still sec=0): throttled, no additional bot respawns.
    ev1 = ev0._replace(tick=jnp.asarray([1], dtype=jnp.int32))
    state, rs = ext.on_tick(jax.random.PRNGKey(11), state, rs, ev1, ctx)
    assert int(jnp.sum(state.agents.alive[0, 2:])) == 1
    assert int(rs.remaining[0]) == 29

    # Tick 2 (t=1.0s, sec=1): second bot respawns.
    ev2 = ev0._replace(tick=jnp.asarray([2], dtype=jnp.int32))
    state, rs = ext.on_tick(jax.random.PRNGKey(12), state, rs, ev2, ctx)
    assert int(jnp.sum(state.agents.alive[0, 2:])) == 2
    assert int(rs.remaining[0]) == 28


def test_counterattack_type_one_vs_type_two_on_death() -> None:
    cfg = _make_config(agents=4)
    tables = _make_tables(cfg.caps)
    ext_main = make_respawn_extension(profile="main", num_humans=6)
    ext_test = make_respawn_extension(profile="test", num_humans=6)
    ctx_main = HookContext(tables=tables, config=cfg, settings=ext_main.default_settings)
    ctx_test = HookContext(tables=tables, config=cfg, settings=ext_test.default_settings)

    key = jax.random.PRNGKey(4)
    state, _obs = sim_reset(key, tables, cfg, batch_size=1, extensions=(ext_main,))
    teams = _make_teams(1, 4, num_attackers=2)
    agents = state.agents._replace(
        team=teams,
        active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
        alive=jnp.asarray([[True, True, False, True]], dtype=jnp.bool_),
    )
    state = state._replace(agents=agents)

    rs_base: RespawnExtState = extension_state_by_name(state.ext_state, (ext_main,), RESPAWN_PLUGIN_NAME)
    rs_base = rs_base._replace(
        remaining=jnp.asarray([5], dtype=jnp.int32),
        counterattack_active=jnp.asarray([True]),
    )
    death_ev = DeathEvent(
        died=jnp.asarray([[False, False, True, False]]),
        bullet_kills=jnp.zeros((1, 4), dtype=jnp.int32),
        bullet_damage=jnp.zeros((1, 4), dtype=jnp.float32),
        blast_damage=jnp.zeros((1, 4), dtype=jnp.float32),
    )

    assert ext_main.on_death is not None
    assert ext_test.on_death is not None
    _, rs_main = ext_main.on_death(key, state, rs_base, death_ev, ctx_main)
    _, rs_test = ext_test.on_death(key, state, rs_base, death_ev, ctx_test)

    # Type 1 leaves pool finite (5); type 2 tops pool up to pool_size + 1 (31).
    assert int(rs_main.remaining[0]) == 5
    assert 1.0 <= float(rs_main.pending_respawn_timer[0, 2]) < 2.0
    assert int(rs_test.remaining[0]) == 31
    assert 1.0 <= float(rs_test.pending_respawn_timer[0, 2]) < 2.0


def test_reinforcement_countdown_refill_and_subsequent_reset() -> None:
    cfg = _make_config(agents=4)
    tables = _make_tables(cfg.caps)
    # 4 humans * 5 = 20 pool; threshold = 20 // 3 + 18 = 24; refill = 20 // 4 = 5.
    ext = make_respawn_extension(profile="main", num_humans=4)
    ctx = HookContext(tables=tables, config=cfg, settings=ext.default_settings)
    key = jax.random.PRNGKey(5)
    state, _obs = sim_reset(key, tables, cfg, batch_size=1, extensions=(ext,))
    teams = _make_teams(1, 4, num_attackers=2)
    state = state._replace(
        agents=state.agents._replace(
            team=teams,
            active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
            alive=jnp.asarray([[True, True, False, True]]),
        )
    )
    rs: RespawnExtState = extension_state_by_name(state.ext_state, (ext,), RESPAWN_PLUGIN_NAME)
    rs = rs._replace(
        remaining=jnp.asarray([10], dtype=jnp.int32),
        reinforce_countdown=jnp.asarray([0.5], dtype=jnp.float32),
    )

    assert ext.on_tick is not None
    ev = TickEvent(
        tick=jnp.asarray([0], dtype=jnp.int32),
        dt=0.5,
        active_lane=jnp.asarray([True]),
        stage_captured=jnp.asarray([False]),
        cache_damage=jnp.asarray([0.0]),
        fired=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    _, rs_next = ext.on_tick(key, state, rs, ev, ctx)
    # 10 + (20 // 4) + 1 dead defender = 16; countdown resets to 300s.
    assert int(rs_next.remaining[0]) == 16
    assert float(rs_next.reinforce_countdown[0]) == pytest.approx(300.0)
    # Scheduled with delay in [1.0, 2.0) and ticked down by dt=0.5 in the same step.
    assert 0.5 <= float(rs_next.pending_respawn_timer[0, 2]) < 1.5


def test_stage_capture_and_counterattack_end_reset_pool() -> None:
    cfg = _make_config(agents=4)
    tables = _make_tables(cfg.caps, num_stages=2)
    ext = make_respawn_extension(
        profile="main",
        num_humans=6,
        settings={"counter_chance": 1.0},
    )
    ctx = HookContext(tables=tables, config=cfg, settings=ext.default_settings)
    key = jax.random.PRNGKey(6)
    state, _obs = sim_reset(key, tables, cfg, batch_size=1, extensions=(ext,))
    teams = _make_teams(1, 4, num_attackers=2)
    state = state._replace(
        agents=state.agents._replace(
            team=teams,
            active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
            alive=jnp.ones((1, 4), dtype=jnp.bool_),
        )
    )
    rs: RespawnExtState = extension_state_by_name(state.ext_state, (ext,), RESPAWN_PLUGIN_NAME)
    rs = rs._replace(
        remaining=jnp.asarray([7], dtype=jnp.int32),
        reinforce_countdown=jnp.asarray([42.0], dtype=jnp.float32),
    )

    assert ext.on_tick is not None
    cap_ev = TickEvent(
        tick=jnp.asarray([0], dtype=jnp.int32),
        dt=0.5,
        active_lane=jnp.asarray([True]),
        stage_captured=jnp.asarray([True]),
        cache_damage=jnp.asarray([0.0]),
        fired=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    state_ca, rs_ca = ext.on_tick(key, state, rs, cap_ev, ctx)
    assert int(rs_ca.remaining[0]) == 30
    assert float(rs_ca.reinforce_countdown[0]) == pytest.approx(360.0)
    assert bool(rs_ca.counterattack_active[0])
    assert bool(state_ca.objectives.counterattack[0])
    assert 40.0 <= float(rs_ca.counterattack_timer[0]) <= 150.0

    # Expire counterattack timer and verify pool & countdown reset.
    rs_expiring = rs_ca._replace(
        remaining=jnp.asarray([3], dtype=jnp.int32),
        reinforce_countdown=jnp.asarray([12.0], dtype=jnp.float32),
        counterattack_timer=jnp.asarray([0.5], dtype=jnp.float32),
    )
    end_ev = cap_ev._replace(stage_captured=jnp.asarray([False]))
    state_end, rs_end = ext.on_tick(key, state_ca, rs_expiring, end_ev, ctx)
    assert not bool(rs_end.counterattack_active[0])
    assert not bool(state_end.objectives.counterattack[0])
    assert int(rs_end.remaining[0]) == 30
    assert float(rs_end.reinforce_countdown[0]) == pytest.approx(360.0)


def test_final_capture_kills_all_bots_and_zeroes_pool() -> None:
    cfg = _make_config(agents=4)
    tables = _make_tables(cfg.caps, num_stages=2)
    ext = make_respawn_extension(profile="main", num_humans=6, settings={"counter_chance": 0.0})
    ctx = HookContext(tables=tables, config=cfg, settings=ext.default_settings)
    key = jax.random.PRNGKey(7)
    state, _obs = sim_reset(key, tables, cfg, batch_size=1, extensions=(ext,))
    teams = _make_teams(1, 4, num_attackers=2)
    state = state._replace(
        agents=state.agents._replace(
            team=teams,
            active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
            alive=jnp.ones((1, 4), dtype=jnp.bool_),
            health=jnp.full((1, 4), FULL_HEALTH, dtype=jnp.float32),
        ),
        objectives=state.objectives._replace(stage=jnp.asarray([1], dtype=jnp.int16)),
    )
    rs: RespawnExtState = extension_state_by_name(state.ext_state, (ext,), RESPAWN_PLUGIN_NAME)
    assert ext.on_tick is not None
    cap_ev = TickEvent(
        tick=jnp.asarray([0], dtype=jnp.int32),
        dt=0.5,
        active_lane=jnp.asarray([True]),
        stage_captured=jnp.asarray([True]),
        cache_damage=jnp.asarray([0.0]),
        fired=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    state_out, rs_out = ext.on_tick(key, state, rs, cap_ev, ctx)
    assert int(rs_out.remaining[0]) == 0
    assert bool(rs_out.counterattack_active[0])
    assert float(rs_out.counterattack_timer[0]) == pytest.approx(180.0)
    assert bool(jnp.all(state_out.agents.alive[0, :2]))
    assert bool(jnp.all(~state_out.agents.alive[0, 2:]))


def test_idle_bot_slay_and_refund_normal_and_counterattack() -> None:
    cfg = _make_config(agents=4)
    tables = _make_tables(cfg.caps, num_stages=2)
    ext = make_respawn_extension(profile="main", num_humans=6)
    ctx = HookContext(tables=tables, config=cfg, settings=ext.default_settings)
    key = jax.random.PRNGKey(8)
    state, _obs = sim_reset(key, tables, cfg, batch_size=1, extensions=(ext,))
    teams = _make_teams(1, 4, num_attackers=2)
    # Defender 2 is idle and far (>1000u from obj at 0,0,0); defender 3 is close (200u).
    pos = jnp.asarray([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1500.0, 0.0, 0.0], [200.0, 0.0, 0.0]]], dtype=jnp.float32)
    state = state._replace(
        agents=state.agents._replace(
            team=teams,
            active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
            alive=jnp.ones((1, 4), dtype=jnp.bool_),
            health=jnp.full((1, 4), FULL_HEALTH, dtype=jnp.float32),
            pos=pos,
        )
    )
    rs: RespawnExtState = extension_state_by_name(state.ext_state, (ext,), RESPAWN_PLUGIN_NAME)
    rs = rs._replace(
        remaining=jnp.asarray([10], dtype=jnp.int32),
        idle_check_timer=jnp.asarray([0.5], dtype=jnp.float32),
        idle_last_pos=pos,
    )
    assert ext.on_tick is not None
    ev = TickEvent(
        tick=jnp.asarray([0], dtype=jnp.int32),
        dt=0.5,
        active_lane=jnp.asarray([True]),
        stage_captured=jnp.asarray([False]),
        cache_damage=jnp.asarray([0.0]),
        fired=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    state_out, rs_out = ext.on_tick(key, state, rs, ev, ctx)
    assert not bool(state_out.agents.alive[0, 2])
    assert bool(state_out.agents.alive[0, 3])
    assert int(rs_out.remaining[0]) == 11
    assert float(rs_out.idle_check_timer[0]) == pytest.approx(25.0)

    # During counterattack, the idle check period switches to 15s.
    rs_ca = rs_out._replace(
        counterattack_active=jnp.asarray([True]),
        counterattack_timer=jnp.asarray([10.0], dtype=jnp.float32),
        idle_check_timer=jnp.asarray([0.5], dtype=jnp.float32),
    )
    _, rs_ca_out = ext.on_tick(key, state_out, rs_ca, ev, ctx)
    assert float(rs_ca_out.idle_check_timer[0]) == pytest.approx(15.0)


def test_full_sim_step_rollout_with_respawn_extension() -> None:
    cfg = _make_config(agents=4)
    tables = _make_tables(cfg.caps, num_stages=2)
    ext = make_respawn_extension(profile="main", num_humans=6)
    rules = ObjectiveRules(num_stages=2, counterattack_disable=True)
    key = jax.random.PRNGKey(9)
    state, _obs = sim_reset(key, tables, cfg, batch_size=2, rules=rules, extensions=(ext,))
    action = idle_sim_action(2, cfg.caps.agents)

    step_jit = jax.jit(sim_step, static_argnames=("config", "rules", "extensions"))
    for i in range(4):
        state, _step_out = step_jit(
            jax.random.PRNGKey(100 + i), state, action, tables, cfg, rules=rules, extensions=(ext,)
        )
    rs: RespawnExtState = extension_state_by_name(state.ext_state, (ext,), RESPAWN_PLUGIN_NAME)
    assert np.all(np.asarray(rs.pool_size) == 30)
    assert np.all(np.asarray(rs.idle_check_timer) < 25.0)
    _assert_no_64bit(state)


def test_final_counterattack_bot_respawn_uses_regressed_spawn_stage() -> None:
    """During the final objective's counterattack, respawning defenders use stage - 2 spawns."""
    cfg = _make_config(agents=4)
    tables = _make_tables(cfg.caps, num_stages=4)
    ext = make_respawn_extension(profile="main", num_humans=6)
    ctx = HookContext(tables=tables, config=cfg, settings=ext.default_settings)
    key = jax.random.PRNGKey(19)
    state, _obs = sim_reset(key, tables, cfg, batch_size=1, extensions=(ext,))
    teams = _make_teams(1, 4, num_attackers=2)
    # Place lane on final stage (3) with defender 2 dead and ready to respawn during counterattack.
    state = state._replace(
        agents=state.agents._replace(
            team=teams,
            active_mask=jnp.ones((1, 4), dtype=jnp.bool_),
            alive=jnp.asarray([[True, True, False, True]], dtype=jnp.bool_),
        ),
        objectives=state.objectives._replace(
            stage=jnp.asarray([3], dtype=jnp.int16),
            counterattack=jnp.asarray([True]),
        ),
    )
    rs: RespawnExtState = extension_state_by_name(state.ext_state, (ext,), RESPAWN_PLUGIN_NAME)
    rs = rs._replace(
        remaining=jnp.asarray([5], dtype=jnp.int32),
        counterattack_active=jnp.asarray([True]),
        counterattack_timer=jnp.asarray([60.0], dtype=jnp.float32),
        pending_respawn_timer=jnp.asarray([[-1.0, -1.0, 0.0, -1.0]], dtype=jnp.float32),
        last_bot_respawn_sec=jnp.asarray([-1], dtype=jnp.int32),
    )
    assert ext.on_tick is not None
    ev = TickEvent(
        tick=jnp.asarray([0], dtype=jnp.int32),
        dt=0.5,
        active_lane=jnp.asarray([True]),
        stage_captured=jnp.asarray([False]),
        cache_damage=jnp.asarray([0.0]),
        fired=jnp.zeros((1, 4), dtype=jnp.bool_),
    )
    state_out, _rs_out = ext.on_tick(key, state, rs, ev, ctx)
    assert bool(state_out.agents.alive[0, 2])
    # Stage 1 (3 - 2) defender spawn in _make_tables is at x = 1 * 1000 + 300 = 1300.
    assert tables.spawn_zones is not None
    expected_pos = np.asarray(tables.spawn_zones[1, 1, :3])
    np.testing.assert_allclose(np.asarray(state_out.agents.pos[0, 2]), expected_pos, atol=1e-4)
