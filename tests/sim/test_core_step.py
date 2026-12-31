"""Unit and integration tests for the fused pure-JAX core step pipeline and env adapter."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import mapgen.sim.core as core_pkg
import mapgen.sim.core.step as step_mod
from mapgen.sim.core import (
    BucketCaps,
    CombatAction,
    MoveAction,
    ObjectiveRules,
    OrdnanceAction,
    SimAction,
    SimConfig,
    SimState,
    SimStaticTables,
    idle_sim_action,
    make_sim_env,
    obs_dim,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.state import (
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
)
from mapgen.sim.env_contract import (
    EnvSpec,
    PRNGKey,
    ResetFn,
    RolloutCarry,
    StepFn,
    StepOut,
    auto_reset_step,
    make_jitted_rollout,
)

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_PRIMITIVES = {
    "while",
    "while_loop",
    "cond",
    "pure_callback",
    "io_callback",
    "debug_callback",
}


def _make_tables(
    caps: BucketCaps,
    *,
    objective_zones: jax.Array | None = None,
    spawn_zones: jax.Array | None = None,
) -> SimStaticTables:
    """Build minimal read-only static map tables matching ``caps``."""
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([-200.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([200.0, 0.0, 0.0], dtype=jnp.float32))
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
        num_edges=jnp.asarray(2, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        objective_zones=objective_zones,
        spawn_zones=spawn_zones,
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


def _assert_no_64bit_leaves(tree: Any) -> None:
    """Assert every array leaf in ``tree`` avoids 64-bit numeric dtypes."""
    for leaf in jax.tree_util.tree_leaves(tree):
        dtype = getattr(leaf, "dtype", None)
        if dtype is not None:
            assert np.dtype(dtype) not in FORBIDDEN_64BIT_DTYPES, f"unexpected 64-bit dtype: {dtype}"


def _dummy_policy(
    key: PRNGKey,
    policy_params: jax.Array,
    policy_state: jax.Array,
    obs: jax.Array,
) -> tuple[SimAction, jax.Array, dict[str, jax.Array]]:
    """Pure-JAX dummy policy emitting valid ``SimAction`` PyTrees from observation shapes."""
    del policy_params
    batch_size, num_agents, _ = obs.shape
    k_move, k_fire = jax.random.split(key)
    move_xy = jax.random.uniform(k_move, (batch_size, num_agents, 2), dtype=jnp.float32, minval=-1.0, maxval=1.0)
    fire = jax.random.bernoulli(k_fire, p=0.2, shape=(batch_size, num_agents))
    action = SimAction(
        move=MoveAction(
            move_xy=move_xy,
            yaw_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            pitch_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            want_stance=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
            want_sprint=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_jump=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_slide=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_lean=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        ),
        combat=CombatAction(
            fire=fire,
            reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            switch_slot=jnp.full((batch_size, num_agents), -1, dtype=jnp.int8),
            sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        ),
        ordnance=OrdnanceAction(
            throw_kind=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
            throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        ),
    )
    next_policy_state = policy_state + jnp.int32(1)
    return action, next_policy_state, {"step_counter": next_policy_state}


def test_no_import_time_jax_arrays_and_exports() -> None:
    for name, value in vars(step_mod).items():
        assert not isinstance(value, jax.Array), f"unexpected module-level JAX array: {name}"
    for symbol in (
        "step_movement",
        "step_perception",
        "step_ballistics",
        "step_explosives",
        "step_objectives",
        "SimAction",
        "idle_sim_action",
        "sim_reset",
        "sim_step",
        "make_sim_env",
        "MoveAction",
        "CombatAction",
        "OrdnanceAction",
        "ObjectiveRules",
        "idle_move_action",
    ):
        assert hasattr(core_pkg, symbol), f"missing export {symbol}"


def test_jit_step_donate_argnums_and_no_64bit_leaves() -> None:
    caps = BucketCaps(agents=4, rays=16)
    config = SimConfig(dt=0.05, caps=caps)
    tables = _make_tables(caps)
    state, init_obs = sim_reset(jax.random.PRNGKey(1), tables, config, batch_size=4)
    action = idle_sim_action(batch_size=4, num_agents=4)

    _assert_no_64bit_leaves(state)
    _assert_no_64bit_leaves(init_obs)
    assert init_obs.shape == (4, 4, obs_dim(caps))
    assert init_obs.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(init_obs)))

    jitted_step = jax.jit(sim_step, static_argnums=(4,), donate_argnums=(1,))
    next_state, out = jitted_step(jax.random.PRNGKey(2), state, action, tables, config)
    assert isinstance(next_state, SimState)
    assert isinstance(out, StepOut)
    _assert_no_64bit_leaves(next_state)
    _assert_no_64bit_leaves(out)
    assert out.obs.shape == (4, 4, obs_dim(caps))
    assert bool(jnp.all(jnp.isfinite(out.obs)))
    np.testing.assert_array_equal(np.asarray(next_state.tick), np.ones((4,), dtype=np.int32))
    np.testing.assert_array_equal(
        np.asarray(out.reset_mask),
        np.asarray(jnp.logical_or(out.terminated, out.truncated)),
    )

    # Second call exercises donated carry reuse across consecutive steps.
    state2, out2 = jitted_step(jax.random.PRNGKey(3), next_state, action, tables, config)
    np.testing.assert_array_equal(np.asarray(state2.tick), np.full((4,), 2, dtype=np.int32))
    _assert_no_64bit_leaves(state2)
    _assert_no_64bit_leaves(out2)


def test_make_sim_env_rollout_scan_with_auto_reset_and_donate_carry() -> None:
    batch_size = 8
    num_agents = 4
    horizon = 32
    caps = BucketCaps(agents=num_agents, rays=16)
    config = SimConfig(dt=0.05, caps=caps)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)
    tables = _make_tables(caps)

    spec, reset_fn, raw_step_fn = make_sim_env(
        tables,
        config,
        batch_size=batch_size,
        rules=rules,
        max_ticks=10,
    )
    assert isinstance(spec, EnvSpec)
    assert isinstance(reset_fn, ResetFn)
    assert isinstance(raw_step_fn, StepFn)
    assert spec.batch_size == batch_size
    assert spec.num_agents == num_agents
    assert spec.max_episode_steps == 10

    auto_step_fn = auto_reset_step(raw_step_fn, reset_fn)
    jitted_rollout = make_jitted_rollout(auto_step_fn, _dummy_policy, horizon=horizon, donate_carry=True)

    state0, obs0 = reset_fn(jax.random.PRNGKey(10), tables)
    policy_state0 = jnp.zeros((batch_size,), dtype=jnp.int32)
    carry0 = RolloutCarry(env_state=state0, obs=obs0, policy_state=policy_state0)

    final_carry, traj = jitted_rollout(jax.random.PRNGKey(11), carry0, jnp.zeros((1,), dtype=jnp.float32), tables)
    _assert_no_64bit_leaves(final_carry)
    _assert_no_64bit_leaves(traj)

    assert traj.obs.shape == (horizon, batch_size, num_agents, obs_dim(caps))
    assert traj.reward.shape == (horizon, batch_size, num_agents)
    assert traj.terminated.shape == (horizon, batch_size)
    assert traj.truncated.shape == (horizon, batch_size)
    assert traj.reset_mask.shape == (horizon, batch_size)
    assert "final_obs" in traj.info
    assert traj.info["final_obs"].shape == (horizon, batch_size, num_agents, obs_dim(caps))
    assert bool(jnp.all(jnp.isfinite(traj.obs)))
    assert bool(jnp.all(jnp.isfinite(traj.info["final_obs"])))
    # With max_ticks=10 and horizon=32, episodes truncate and auto-reset multiple times.
    assert int(jnp.sum(traj.truncated)) >= batch_size * 2
    assert bool(jnp.all(jnp.isin(traj.reward, jnp.asarray([-1.0, 0.0, 1.0], dtype=jnp.float32))))


def test_determinism_across_identical_prng_keys() -> None:
    caps = BucketCaps(agents=4, rays=16)
    config = SimConfig(dt=0.05, caps=caps)
    tables = _make_tables(caps)
    key_reset = jax.random.PRNGKey(42)
    key_step = jax.random.PRNGKey(99)
    action = idle_sim_action(batch_size=4, num_agents=4)

    state_a, obs_a = sim_reset(key_reset, tables, config, batch_size=4)
    state_b, obs_b = sim_reset(key_reset, tables, config, batch_size=4)
    np.testing.assert_array_equal(np.asarray(obs_a), np.asarray(obs_b))
    jax.tree.map(lambda x, y: np.testing.assert_array_equal(np.asarray(x), np.asarray(y)), state_a, state_b)

    next_a, out_a = sim_step(key_step, state_a, action, tables, config)
    next_b, out_b = sim_step(key_step, state_b, action, tables, config)
    jax.tree.map(lambda x, y: np.testing.assert_array_equal(np.asarray(x), np.asarray(y)), next_a, next_b)
    np.testing.assert_array_equal(np.asarray(out_a.obs), np.asarray(out_b.obs))
    np.testing.assert_array_equal(np.asarray(out_a.reward), np.asarray(out_b.reward))
    np.testing.assert_array_equal(np.asarray(out_a.terminated), np.asarray(out_b.terminated))
    np.testing.assert_array_equal(np.asarray(out_a.truncated), np.asarray(out_b.truncated))


def test_final_obs_preserved_on_termination_and_truncation() -> None:
    batch_size = 2
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=False)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)
    tables = _make_tables(caps)

    _, reset_fn, raw_step_fn = make_sim_env(tables, config, batch_size=batch_size, rules=rules, max_ticks=3)
    auto_step_fn = auto_reset_step(raw_step_fn, reset_fn)

    state, _ = reset_fn(jax.random.PRNGKey(7), tables)
    # Lane 0: eliminate attackers so it terminates on this step.
    # Lane 1: advance tick to 2 so it truncates on this step.
    is_att = state.agents.team == TEAM_SECURITY
    alive = jnp.where(jnp.arange(batch_size)[:, None] == 0, ~is_att, state.agents.alive)
    health = jnp.where(alive, state.agents.health, jnp.float32(0.0))
    state = state._replace(
        tick=jnp.asarray([0, 2], dtype=jnp.int32),
        agents=state.agents._replace(alive=alive, health=health),
    )

    next_state, out = auto_step_fn(jax.random.PRNGKey(8), state, idle_sim_action(batch_size, 4), tables)
    assert bool(out.terminated[0])
    assert not bool(out.truncated[0])
    assert not bool(out.terminated[1])
    assert bool(out.truncated[1])
    assert bool(jnp.all(out.reset_mask))

    # Both lanes were reset back to tick 0 and ongoing outcome.
    np.testing.assert_array_equal(np.asarray(next_state.tick), np.zeros((batch_size,), dtype=np.int32))
    np.testing.assert_array_equal(
        np.asarray(next_state.objectives.outcome),
        np.full((batch_size,), OUTCOME_ONGOING, dtype=np.int8),
    )

    # final_obs holds the pre-reset terminal/truncated observations, distinct from reset obs.
    final_obs = out.info["final_obs"]
    assert not np.allclose(np.asarray(final_obs[0]), np.asarray(out.obs[0]))
    assert not np.allclose(np.asarray(final_obs[1]), np.asarray(out.obs[1]))
    # Lane 0 attackers died -> alive flag (index 8) is 0 in final_obs and 1 in reset obs.
    assert float(final_obs[0, 0, 8]) == 0.0
    assert float(out.obs[0, 0, 8]) == 1.0
    # Lane 1 round clock (trailing macro block offset 5, index -5) ticked down in final_obs and reset back to full.
    assert float(final_obs[1, 0, -5]) < float(out.obs[1, 0, -5])


def test_terminal_lane_freeze_and_outcome_only_rewards() -> None:
    batch_size = 4
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 200.0, 0.0]], dtype=jnp.float32)
    tables = _make_tables(caps, objective_zones=obj_zones)
    rules = ObjectiveRules(num_stages=1, capture_time=1.0, counterattack_disable=True, round_time_ticks=50)

    state, _ = sim_reset(jax.random.PRNGKey(21), tables, config, batch_size=batch_size, rules=rules)
    is_att = state.agents.team == TEAM_SECURITY
    is_def = state.agents.team == TEAM_INSURGENT

    # Lane 0: ongoing (zero reward even when attackers stand in zone making progress).
    # Lane 1: attack win on this step (attacker in zone, progress >= 0.99, no defenders in zone).
    # Lane 2: defend win on this step (all attackers dead).
    # Lane 3: timeout on this step (counter_ticks = 1, no capture).
    pos = state.agents.pos
    pos = pos.at[0, :2].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[1, :2].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[1, 2:].set(jnp.asarray([1000.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[0, 2:].set(jnp.asarray([1000.0, 0.0, 0.0], dtype=jnp.float32))

    alive = state.agents.alive.at[2].set(~is_att[2])
    health = jnp.where(alive, state.agents.health, jnp.float32(0.0))
    cap_prog = jnp.asarray([0.0, 0.99, 0.0, 0.0], dtype=jnp.float32)
    counter_ticks = jnp.asarray([50, 50, 50, 1], dtype=jnp.int32)

    state = state._replace(
        agents=state.agents._replace(pos=pos, alive=alive, health=health),
        objectives=state.objectives._replace(capture_progress=cap_prog, counter_ticks=counter_ticks),
    )

    action = idle_sim_action(batch_size, 4)
    state_1, out_1 = sim_step(jax.random.PRNGKey(22), state, action, tables, config, rules=rules, max_ticks=100)

    np.testing.assert_array_equal(
        np.asarray(out_1.info["outcome"]),
        np.asarray([OUTCOME_ONGOING, OUTCOME_ATTACK_WIN, OUTCOME_DEFEND_WIN, OUTCOME_TIMEOUT], dtype=np.int8),
    )
    # Ongoing lane earns strictly 0.0 (no shaping).
    np.testing.assert_array_equal(np.asarray(out_1.reward[0]), np.zeros((4,), dtype=np.float32))
    # Attack win: +1 attackers, -1 defenders.
    np.testing.assert_array_equal(
        np.asarray(out_1.reward[1]),
        np.where(np.asarray(is_att[1]), 1.0, np.where(np.asarray(is_def[1]), -1.0, 0.0)).astype(np.float32),
    )
    # Defend win and round timeout: +1 defenders, -1 attackers.
    np.testing.assert_array_equal(
        np.asarray(out_1.reward[2]),
        np.where(np.asarray(is_def[2]), 1.0, np.where(np.asarray(is_att[2]), -1.0, 0.0)).astype(np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(out_1.reward[3]),
        np.where(np.asarray(is_def[3]), 1.0, np.where(np.asarray(is_att[3]), -1.0, 0.0)).astype(np.float32),
    )
    assert bool(jnp.all(jnp.isin(out_1.reward, jnp.asarray([-1.0, 0.0, 1.0], dtype=jnp.float32))))

    # Stepping again without reset freezes lanes 1, 2, 3 while advancing lane 0.
    move_action = action._replace(
        move=action.move._replace(move_xy=jnp.ones((batch_size, 4, 2), dtype=jnp.float32)),
        combat=action.combat._replace(fire=jnp.ones((batch_size, 4), dtype=jnp.bool_)),
    )
    state_2, out_2 = sim_step(jax.random.PRNGKey(23), state_1, move_action, tables, config, rules=rules, max_ticks=100)
    assert int(state_2.tick[0]) == 2
    for done_lane in (1, 2, 3):
        assert int(state_2.tick[done_lane]) == 1
        np.testing.assert_array_equal(np.asarray(out_2.reward[done_lane]), np.zeros((4,), dtype=np.float32))
        jax.tree.map(
            lambda prev, nxt, lane=done_lane: np.testing.assert_array_equal(
                np.asarray(prev[lane]), np.asarray(nxt[lane])
            ),
            state_1,
            state_2,
        )


def test_jaxpr_has_no_while_loop_or_host_callbacks() -> None:
    caps = BucketCaps(agents=4, rays=16)
    config = SimConfig(dt=0.05, caps=caps)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(5), tables, config, batch_size=2)
    action = idle_sim_action(batch_size=2, num_agents=4)

    closed = jax.make_jaxpr(sim_step, static_argnums=(4,))(jax.random.PRNGKey(6), state, action, tables, config)
    primitives = _collect_primitive_names(closed)
    forbidden_found = primitives & FORBIDDEN_PRIMITIVES
    assert not forbidden_found, f"forbidden primitives found in sim_step jaxpr: {sorted(forbidden_found)}"


def test_flash_timers_decrement_by_one_per_step() -> None:
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.05, caps=caps)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(31), tables, config, batch_size=2)
    initial_blind = jnp.full((2, 4), 10, dtype=jnp.int16)
    initial_deaf = jnp.full((2, 4), 7, dtype=jnp.int16)
    state = state._replace(perception=state.perception._replace(blind_ticks=initial_blind, deaf_ticks=initial_deaf))
    action = idle_sim_action(batch_size=2, num_agents=4)

    next_state, _ = sim_step(jax.random.PRNGKey(32), state, action, tables, config)
    np.testing.assert_array_equal(np.asarray(next_state.perception.blind_ticks), np.full((2, 4), 9, dtype=np.int16))
    np.testing.assert_array_equal(np.asarray(next_state.perception.deaf_ticks), np.full((2, 4), 6, dtype=np.int16))


def test_attacker_timeout_truncation_scores_attacker_loss_and_defender_win() -> None:
    """Expiring max_ticks without termination awards -1.0 to attackers and +1.0 to defenders once."""
    batch_size = 2
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 200.0, 0.0]], dtype=jnp.float32)
    tables = _make_tables(caps, objective_zones=obj_zones)
    rules = ObjectiveRules(num_stages=1, capture_time=1.0, counterattack_disable=True, round_time_ticks=100)

    state, _ = sim_reset(jax.random.PRNGKey(41), tables, config, batch_size=batch_size, rules=rules)
    is_att = np.asarray(state.agents.team == TEAM_SECURITY)
    is_def = np.asarray(state.agents.team == TEAM_INSURGENT)

    # Lane 0: reaches max_ticks=5 without terminating -> truncated attacker loss (-1.0) / defender win (+1.0).
    # Lane 1: captures on exact max_ticks=5 -> terminated attack win (+1.0 attackers / -1.0 defenders).
    pos = state.agents.pos
    pos = pos.at[0, :2].set(jnp.asarray([-1000.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[0, 2:].set(jnp.asarray([1000.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[1, :2].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[1, 2:].set(jnp.asarray([1000.0, 0.0, 0.0], dtype=jnp.float32))
    state = state._replace(
        tick=jnp.asarray([4, 4], dtype=jnp.int32),
        agents=state.agents._replace(pos=pos),
        objectives=state.objectives._replace(capture_progress=jnp.asarray([0.0, 0.99], dtype=jnp.float32)),
    )

    action = idle_sim_action(batch_size, 4)
    state_1, out_1 = sim_step(jax.random.PRNGKey(42), state, action, tables, config, rules=rules, max_ticks=5)

    assert not bool(out_1.terminated[0])
    assert bool(out_1.truncated[0])
    assert int(out_1.info["outcome"][0]) == OUTCOME_ONGOING
    expected_timeout_rew = np.where(is_def[0], 1.0, np.where(is_att[0], -1.0, 0.0)).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(out_1.reward[0]), expected_timeout_rew)
    np.testing.assert_array_equal(np.asarray(state_1.episode_return[0]), expected_timeout_rew)

    assert bool(out_1.terminated[1])
    assert not bool(out_1.truncated[1])
    assert int(out_1.info["outcome"][1]) == OUTCOME_ATTACK_WIN
    expected_win_rew = np.where(is_att[1], 1.0, np.where(is_def[1], -1.0, 0.0)).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(out_1.reward[1]), expected_win_rew)

    # Stepping a truncated lane again without reset does not double-count the timeout penalty.
    _, out_2 = sim_step(jax.random.PRNGKey(43), state_1, action, tables, config, rules=rules, max_ticks=5)
    np.testing.assert_array_equal(np.asarray(out_2.reward[0]), np.zeros((4,), dtype=np.float32))


def test_sim_step_prone_crawl_lowering_and_transition_fire_gating() -> None:
    """Crawling prone lowers weapon and blocks fire; prone+fire freezes movement; stationary prone fires."""
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    rules = ObjectiveRules(num_stages=1, capture_time=10.0, counterattack_disable=True, round_time_ticks=100)
    state, _ = sim_reset(jax.random.PRNGKey(50), tables, config, batch_size=1, rules=rules)

    # Agent 0: crawling prone; Agent 1: stationary prone at -30 deg (unblocked); Agent 2: standing -> prone.
    agents = state.agents._replace(
        stance=jnp.asarray([[STANCE_PRONE, STANCE_PRONE, 0, 0]], dtype=jnp.int8),
        pitch=jnp.asarray([[0.0, -30.0, 0.0, 0.0]], dtype=jnp.float32),
    )
    state = state._replace(agents=agents)
    start_clip_0 = int(state.agents.weapon.ammo_in_clip[0, 0])
    start_clip_1 = int(state.agents.weapon.ammo_in_clip[0, 1])
    start_clip_2 = int(state.agents.weapon.ammo_in_clip[0, 2])

    # Crawl agent 0 for 0.3s (>= 0.25s) while agent 1 fires stationary prone at -30 deg.
    crawl_act = idle_sim_action(1, 4)
    crawl_act = crawl_act._replace(
        move=crawl_act.move._replace(
            move_xy=crawl_act.move.move_xy.at[0, 0].set(jnp.asarray([1.0, 0.0], dtype=jnp.float32)),
            want_stance=jnp.asarray([[STANCE_PRONE, STANCE_PRONE, 0, 0]], dtype=jnp.int8),
        ),
        combat=crawl_act.combat._replace(
            fire=jnp.asarray([[False, True, False, False]], dtype=jnp.bool_),
        ),
    )
    cur = state
    for i in range(3):
        cur, _ = sim_step(jax.random.PRNGKey(51 + i), cur, crawl_act, tables, config, rules=rules)

    # Agent 1 (stationary prone at -30 deg) fired normally; Agent 0 has lowered weapon from crawling.
    assert int(cur.agents.weapon.ammo_in_clip[0, 1]) < start_clip_1
    assert float(cur.agents.motor.weapon_ready_timer[0, 0]) > 0.0

    # Agent 0 tries to fire while still ordering crawl + jump: freezes movement and fires 0 rounds.
    # Agent 2 starts going prone while ordering fire: fires 0 rounds during transition.
    fire_while_crawl = idle_sim_action(1, 4)
    fire_while_crawl = fire_while_crawl._replace(
        move=fire_while_crawl.move._replace(
            move_xy=fire_while_crawl.move.move_xy.at[0, 0].set(jnp.asarray([1.0, 0.0], dtype=jnp.float32)),
            want_stance=jnp.asarray([[STANCE_PRONE, STANCE_PRONE, STANCE_PRONE, 0]], dtype=jnp.int8),
            want_jump=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        ),
        combat=fire_while_crawl.combat._replace(
            fire=jnp.asarray([[True, False, True, False]], dtype=jnp.bool_),
        ),
    )
    cur, _ = sim_step(jax.random.PRNGKey(60), cur, fire_while_crawl, tables, config, rules=rules)
    assert int(cur.agents.weapon.ammo_in_clip[0, 0]) == start_clip_0
    assert float(jnp.linalg.norm(cur.agents.vel[0, 0, :2])) == 0.0
    assert int(cur.agents.stance[0, 0]) == STANCE_PRONE
    assert bool(cur.agents.on_ground[0, 0])
    assert int(cur.agents.weapon.ammo_in_clip[0, 2]) == start_clip_2

    # Continue holding fire until weapon_ready_timer and prone transition complete; both then fire.
    hold_fire = idle_sim_action(1, 4)
    hold_fire = hold_fire._replace(
        move=hold_fire.move._replace(
            want_stance=jnp.asarray([[STANCE_PRONE, STANCE_PRONE, STANCE_PRONE, 0]], dtype=jnp.int8),
        ),
        combat=hold_fire.combat._replace(
            fire=jnp.asarray([[True, False, True, False]], dtype=jnp.bool_),
        ),
    )
    for i in range(6):
        cur, _ = sim_step(jax.random.PRNGKey(61 + i), cur, hold_fire, tables, config, rules=rules)
    assert int(cur.agents.weapon.ammo_in_clip[0, 0]) < start_clip_0
    assert int(cur.agents.weapon.ammo_in_clip[0, 2]) < start_clip_2


def test_sim_step_prone_fire_key_stand_up_and_freeze() -> None:
    """Holding fire while prone allows standing up and freezes crawl even when empty or reloading."""
    caps = BucketCaps(agents=4, rays=0)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    rules = ObjectiveRules(num_stages=1, capture_time=10.0, counterattack_disable=True, round_time_ticks=100)
    state, _ = sim_reset(jax.random.PRNGKey(70), tables, config, batch_size=1, rules=rules)

    # All four agents start prone on the ground with zero prone cooldown:
    # - Agent 0: full clip, holds fire and orders stand -> rises out of prone.
    # - Agent 1: empty clip, holds fire and orders crawl -> stays still (movement frozen).
    # - Agent 2: reloading, holds fire and orders crawl -> stays still (movement frozen).
    # - Agent 3: empty clip, fire released and orders crawl -> crawls normally.
    w = state.agents.weapon._replace(
        ammo_in_clip=jnp.asarray([[30, 0, 10, 0]], dtype=jnp.int16),
        reload_kind=jnp.asarray([[0, 0, 1, 0]], dtype=jnp.int8),
        reload_timer=jnp.asarray([[0.0, 0.0, 1.0, 0.0]], dtype=jnp.float32),
    )
    agents = state.agents._replace(
        pos=jnp.asarray(
            [[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0], [300.0, 0.0, 0.0]]],
            dtype=jnp.float32,
        ),
        yaw=jnp.zeros((1, 4), dtype=jnp.float32),
        stance=jnp.full((1, 4), STANCE_PRONE, dtype=jnp.int8),
        on_ground=jnp.ones((1, 4), dtype=jnp.bool_),
        weapon=w,
    )
    state = state._replace(agents=agents)
    start_x = np.asarray(state.agents.pos[0, :, 0]).copy()

    act = idle_sim_action(1, 4)
    act = act._replace(
        move=act.move._replace(
            move_xy=jnp.asarray([[[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]], dtype=jnp.float32),
            want_stance=jnp.asarray([[STANCE_STAND, STANCE_PRONE, STANCE_PRONE, STANCE_PRONE]], dtype=jnp.int8),
        ),
        combat=act.combat._replace(
            fire=jnp.asarray([[True, True, True, False]], dtype=jnp.bool_),
        ),
    )
    nxt, _ = sim_step(jax.random.PRNGKey(71), state, act, tables, config, rules=rules)

    # Agent 0 rises out of prone while holding fire.
    assert int(nxt.agents.stance[0, 0]) == STANCE_STAND
    assert int(nxt.agents.motor.stance_from[0, 0]) == STANCE_PRONE

    # Agents 1 and 2 hold fire while empty/reloading: prone crawl stays frozen.
    for idx in (1, 2):
        assert int(nxt.agents.stance[0, idx]) == STANCE_PRONE
        assert float(jnp.linalg.norm(nxt.agents.vel[0, idx, :2])) == 0.0
        assert float(nxt.agents.pos[0, idx, 0]) == float(start_x[idx])

    # Agent 3 releases fire while empty: crawls normally.
    assert int(nxt.agents.stance[0, 3]) == STANCE_PRONE
    assert float(jnp.linalg.norm(nxt.agents.vel[0, 3, :2])) > 0.0
    assert float(nxt.agents.pos[0, 3, 0]) > float(start_x[3])


def test_sim_step_subsystem_disable_flags_trace_cleanly() -> None:
    """Disabling doors/pickups/objectives/explosives on SimConfig traces cleanly under jit with finite outputs."""
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(
        dt=0.1,
        caps=caps,
        enable_doors=False,
        enable_pickups=False,
        enable_objectives=False,
        enable_explosives=False,
    )
    tables = _make_tables(caps)
    rules = ObjectiveRules(num_stages=1, capture_time=10.0, counterattack_disable=True, round_time_ticks=100)
    state, _ = sim_reset(jax.random.PRNGKey(80), tables, config, batch_size=2, rules=rules)
    act = idle_sim_action(2, 2)

    jitted_step = jax.jit(lambda k, s, a: sim_step(k, s, a, tables, config, rules=rules, max_ticks=100))
    nxt, out = jitted_step(jax.random.PRNGKey(81), state, act)

    assert np.all(np.asarray(nxt.tick) == 1)
    assert bool(jnp.all(jnp.isfinite(out.obs)))
    assert not bool(jnp.any(out.info["stage_captured"]))
    assert "pickup_ordered" not in out.info
    np.testing.assert_array_equal(np.asarray(nxt.world.door_open), np.asarray(state.world.door_open))
    np.testing.assert_array_equal(
        np.asarray(nxt.objectives.capture_progress), np.asarray(state.objectives.capture_progress)
    )
