"""Unit tests for the JAX-native mid-episode hard-state snapshot ring buffer and reset-pool mixing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.train_runner_config import CoreTrainConfig
from mapgen.sim.env_contract import (
    ArraySpec,
    AutoResetStep,
    EnvSpec,
    HardStateRingBuffer,
    PRNGKey,
    RolloutCarry,
    StepOut,
    SyntheticGridEnv,
    _mix_hard_states_into_pool,
    _sanitize_hard_snapshot,
    auto_reset_step,
    init_hard_state_buffer,
    make_step_out,
    rollout_scan,
    update_hard_state_buffer,
)
from mapgen.sim.rl_trainer_core import (
    TrainerConfig,
    init_train_state,
    make_dynamic_ppo_hparams,
    make_train_step,
    make_train_step_with_dynamic_hparams,
    make_train_step_with_params,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRAIN_SCRIPTS_DIR = _REPO_ROOT / "scripts" / "train"


def _load_train_script(name: str) -> Any:
    """Import one of ``scripts/train/train_l{0,1,2}.py`` without running main."""
    if str(_TRAIN_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_TRAIN_SCRIPTS_DIR))
    script_path = _TRAIN_SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_{name}", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _MarkerState(NamedTuple):
    """Minimal pure-JAX env state with unique episode token, tick, episode_return, and rng_key."""

    token: jax.Array  # uint32[B]
    step_count: jax.Array  # int32[B]
    episode_return: jax.Array  # float32[B]
    rng_key: jax.Array  # typed PRNG key[B]


class _MarkerParams(NamedTuple):
    fail_step: jax.Array  # int32 scalar


def _make_marker_env(batch_size: int, *, fail_step: int = 6) -> tuple[EnvSpec, Any, Any]:
    """Build a minimal batched pure-JAX env where episodes fail with negative return at ``fail_step``."""
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(2,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(), dtype=jnp.int32, low=0.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=fail_step,
    )

    def _obs(state: _MarkerState) -> jax.Array:
        return jnp.stack(
            [state.token.astype(jnp.float32), state.step_count.astype(jnp.float32)],
            axis=-1,
        )

    def reset_fn(key: PRNGKey, params: _MarkerParams) -> tuple[_MarkerState, jax.Array]:
        del params
        k_tok, k_rng = jax.random.split(key)
        # Fresh tokens live in [1, 1_000_000] so we can distinguish fresh vs snapshotted states.
        token = jax.random.randint(k_tok, (batch_size,), minval=1, maxval=1_000_000, dtype=jnp.uint32)
        rng_keys = jax.random.split(k_rng, batch_size)
        state = _MarkerState(
            token=token,
            step_count=jnp.zeros((batch_size,), dtype=jnp.int32),
            episode_return=jnp.zeros((batch_size,), dtype=jnp.float32),
            rng_key=rng_keys,
        )
        return state, _obs(state)

    def raw_step_fn(
        key: PRNGKey,
        state: _MarkerState,
        action: jax.Array,
        params: _MarkerParams,
    ) -> tuple[_MarkerState, StepOut]:
        del key
        next_step = state.step_count + jnp.int32(1)
        # Action == 1 succeeds immediately (+5.0); otherwise fail at params.fail_step (-1.0).
        succeeded = action.astype(jnp.int32) == jnp.int32(1)
        failed = (~succeeded) & (next_step >= params.fail_step)
        terminated = succeeded | failed
        truncated = jnp.zeros((batch_size,), dtype=jnp.bool_)
        reward = jnp.where(succeeded, jnp.float32(5.0), jnp.where(failed, jnp.float32(-1.0), jnp.float32(-0.1)))
        next_return = state.episode_return + reward
        next_state = _MarkerState(
            token=state.token,
            step_count=next_step,
            episode_return=next_return,
            rng_key=state.rng_key,
        )
        out = make_step_out(
            obs=_obs(next_state),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={
                "episode_return": next_return,
                "deaths": failed.astype(jnp.float32),
            },
        )
        return next_state, out

    return spec, reset_fn, raw_step_fn


def test_default_mix_prob_zero_is_bit_identical_to_reset_pool() -> None:
    """Default ``hard_state_mix_prob=0.0`` leaves carry/buffer None and is bit-identical to the baseline reset pool."""
    env = SyntheticGridEnv(batch_size=8, grid_size=4, max_episode_steps=6, auto_reset=False)
    params = env.default_params()
    cfg_default = TrainerConfig(horizon=12, hidden_dim=16, num_minibatches=2, num_epochs=2)
    cfg_explicit_zero = TrainerConfig(
        horizon=12,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=2,
        hard_state_mix_prob=0.0,
        hard_state_buffer_size=64,
        hard_state_lead_ticks=4,
    )

    state_a = init_train_state(jax.random.key(7), env.spec, env.reset, params, cfg_default)
    state_b = init_train_state(jax.random.key(7), env.spec, env.reset, params, cfg_explicit_zero)
    assert state_a.carry.hard_state_buffer is None
    assert state_b.carry.hard_state_buffer is None

    step_a = make_train_step(env.spec, env.step_raw, env.reset, params, cfg_default, auto_reset=True)
    step_b = make_train_step(env.spec, env.step_raw, env.reset, params, cfg_explicit_zero, auto_reset=True)

    for i in range(3):
        state_a, metrics_a = step_a(jax.random.key(100 + i), state_a)
        state_b, metrics_b = step_b(jax.random.key(100 + i), state_b)
        assert "hard_state_buffer_count" not in metrics_a
        assert metrics_a.keys() == metrics_b.keys()
        for k in metrics_a:
            np.testing.assert_array_equal(np.asarray(metrics_a[k]), np.asarray(metrics_b[k]))
        for la, lb in zip(
            jax.tree_util.tree_leaves(state_a.params),
            jax.tree_util.tree_leaves(state_b.params),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(la), np.asarray(lb))


def test_failure_snapshot_extraction_captures_lead_ticks_and_wraps_cleanly() -> None:
    """Verify pre-failure snapshots capture exact ``t - lead_ticks`` states, skip successes, and wrap past C."""
    batch_size = 4
    horizon = 10
    lead_ticks = 3
    capacity = 6
    _, reset_fn, raw_step_fn = _make_marker_env(batch_size, fail_step=6)
    params = _MarkerParams(fail_step=jnp.int32(6))

    s0, o0 = reset_fn(jax.random.key(0), params)
    buf = init_hard_state_buffer(s0, o0, capacity=capacity)
    assert int(buf.count) == 0
    assert int(buf.write_ptr) == 0
    assert buf.states.token.shape == (capacity,)
    assert buf.obs.shape == (capacity, 2)

    # Lanes 0, 1 fail at step_count == 6 (t = 5); lanes 2, 3 succeed at t = 5 (action == 1).
    def mixed_outcome_policy(
        key: PRNGKey, policy_params: jax.Array, policy_state: jax.Array, obs: jax.Array
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        tick = policy_state[0]
        succeed_lanes = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
        act = jnp.where(tick == jnp.int32(5), succeed_lanes, jnp.zeros((batch_size,), dtype=jnp.int32))
        return act, policy_state + jnp.int32(1), {}

    carry0 = RolloutCarry(s0, o0, jnp.zeros((batch_size,), dtype=jnp.int32), hard_state_buffer=buf)
    final_carry, traj = jax.jit(
        lambda k, c: rollout_scan(
            k,
            c,
            jnp.zeros((), jnp.float32),
            params,
            step_fn=raw_step_fn,
            policy_fn=mixed_outcome_policy,
            horizon=horizon,
            reset_fn=reset_fn,
            hard_state_mix_prob=0.25,
            hard_state_lead_ticks=lead_ticks,
            hard_state_max_snapshots=32,
        )
    )(jax.random.key(1), carry0)

    updated_buf = final_carry.hard_state_buffer
    assert isinstance(updated_buf, HardStateRingBuffer)
    # Exactly 2 lanes (0 and 1) failed at t=5 (>= lead_ticks=3); lanes 2 and 3 succeeded and must be skipped.
    assert int(updated_buf.count) == 2
    assert int(updated_buf.write_ptr) == 2

    # At t_fail = 5, t_snap = 5 - 3 = 2 -> pre-step state at t=2 has step_count == 2!
    snap_steps = np.asarray(updated_buf.states.step_count[:2])
    snap_tokens = {int(v) for v in np.asarray(updated_buf.states.token[:2])}
    expected_tokens = {int(s0.token[0]), int(s0.token[1])}
    np.testing.assert_array_equal(snap_steps, np.asarray([2, 2], dtype=np.int32))
    assert snap_tokens == expected_tokens
    np.testing.assert_array_equal(np.asarray(updated_buf.obs[:2, 1]), np.asarray([2.0, 2.0], dtype=np.float32))

    # Now push 5 more rounds of 2 failures each (total 12 writes > capacity 6) to verify clean ring wraparound.
    cur_buf = updated_buf
    for step_idx in range(5):
        # Reuse update_hard_state_buffer directly with synthetic trajectories tagged by step_idx.
        t_states = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf[None, ...], (horizon, *leaf.shape)), s0)
        tag_tok = jnp.full((horizon, batch_size), 100 + step_idx, dtype=jnp.uint32)
        t_states = t_states._replace(token=tag_tok)
        cur_buf = jax.jit(
            lambda k, b, ts: update_hard_state_buffer(k, b, ts, traj, lead_ticks=lead_ticks, max_snapshots=32)
        )(jax.random.key(10 + step_idx), cur_buf, t_states)

    assert int(cur_buf.count) == capacity
    assert int(cur_buf.write_ptr) == (2 + 5 * 2) % capacity  # 12 % 6 == 0
    # Latest 3 rounds (step_idx 2, 3, 4 -> tokens 102, 103, 104) should completely fill the 6 slots.
    assert {int(v) for v in np.asarray(cur_buf.states.token)} == {102, 103, 104}

    # Edge case: lead_ticks >= horizon extracts 0 snapshots cleanly without out-of-bounds errors.
    t_states = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf[None, ...], (horizon, *leaf.shape)), s0)
    unchanged_buf = jax.jit(
        lambda k, b, ts: update_hard_state_buffer(k, b, ts, traj, lead_ticks=horizon + 5, max_snapshots=32)
    )(jax.random.key(99), cur_buf, t_states)
    assert int(unchanged_buf.count) == int(cur_buf.count)
    assert int(unchanged_buf.write_ptr) == int(cur_buf.write_ptr)


def test_sanitize_snapshot_resets_episode_counters_and_refreshes_rng_key() -> None:
    """Verify snapshot sanitization zeros episode_return/outcome/done and takes fresh rng_key."""

    class _NestedObj(NamedTuple):
        outcome: jax.Array
        stage: jax.Array

    class _RichState(NamedTuple):
        tick: jax.Array
        episode_return: jax.Array
        done: jax.Array
        rng_key: jax.Array
        objectives: _NestedObj

    snap = _RichState(
        tick=jnp.asarray([42, 77], dtype=jnp.int32),
        episode_return=jnp.asarray([-3.5, 1.2], dtype=jnp.float32),
        done=jnp.asarray([True, True], dtype=jnp.bool_),
        rng_key=jax.random.split(jax.random.key(1), 2),
        objectives=_NestedObj(
            outcome=jnp.asarray([2, 1], dtype=jnp.int8),
            stage=jnp.asarray([3, 2], dtype=jnp.int16),
        ),
    )
    fresh = _RichState(
        tick=jnp.asarray([0, 0], dtype=jnp.int32),
        episode_return=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        done=jnp.asarray([False, False], dtype=jnp.bool_),
        rng_key=jax.random.split(jax.random.key(999), 2),
        objectives=_NestedObj(
            outcome=jnp.asarray([0, 0], dtype=jnp.int8),
            stage=jnp.asarray([0, 0], dtype=jnp.int16),
        ),
    )

    sanitized = _sanitize_hard_snapshot(snap, fresh)
    # Mid-episode state (tick, stage) is preserved.
    np.testing.assert_array_equal(np.asarray(sanitized.tick), np.asarray([42, 77]))
    np.testing.assert_array_equal(np.asarray(sanitized.objectives.stage), np.asarray([3, 2]))
    # Episode counters & terminal flags are cleared.
    np.testing.assert_array_equal(np.asarray(sanitized.episode_return), np.asarray([0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(sanitized.done), np.asarray([False, False]))
    np.testing.assert_array_equal(np.asarray(sanitized.objectives.outcome), np.asarray([0, 0], dtype=np.int8))
    # PRNG key is refreshed from fresh reset state.
    np.testing.assert_array_equal(
        np.asarray(jax.random.key_data(sanitized.rng_key)),
        np.asarray(jax.random.key_data(fresh.rng_key)),
    )


def test_reset_pool_mixes_hard_snapshots_and_fresh_states() -> None:
    """Verify pool mixing draws snapshots with probability ``mix_prob`` once buffer is populated."""
    batch_size = 64
    _, reset_fn, _ = _make_marker_env(batch_size, fail_step=6)
    params = _MarkerParams(fail_step=jnp.int32(6))
    fresh_s, fresh_o = reset_fn(jax.random.key(1), params)

    # Create a populated buffer whose snapshots have sentinel tokens >= 2_000_000 and step_count == 4.
    buf = init_hard_state_buffer(fresh_s, fresh_o, capacity=8)
    sentinel_tokens = jnp.arange(2_000_000, 2_000_008, dtype=jnp.uint32)
    sentinel_steps = jnp.full((8,), 4, dtype=jnp.int32)
    sentinel_obs = jnp.stack([sentinel_tokens.astype(jnp.float32), sentinel_steps.astype(jnp.float32)], axis=-1)
    populated_buf = HardStateRingBuffer(
        states=buf.states._replace(
            token=sentinel_tokens,
            step_count=sentinel_steps,
            episode_return=jnp.full((8,), -2.5, dtype=jnp.float32),
        ),
        obs=sentinel_obs,
        count=jnp.int32(8),
        write_ptr=jnp.int32(0),
    )

    # Empty buffer (count == 0) must return 100% fresh states even at mix_prob == 1.0.
    empty_s, empty_o = _mix_hard_states_into_pool(jax.random.key(2), fresh_s, fresh_o, buf, 1.0)
    np.testing.assert_array_equal(np.asarray(empty_s.token), np.asarray(fresh_s.token))
    np.testing.assert_array_equal(np.asarray(empty_o), np.asarray(fresh_o))

    # mix_prob == 1.0 with populated buffer -> 100% snapshot states with zeroed episode_return.
    all_hard_s, all_hard_o = _mix_hard_states_into_pool(jax.random.key(3), fresh_s, fresh_o, populated_buf, 1.0)
    assert np.all(np.asarray(all_hard_s.token) >= 2_000_000)
    assert np.all(np.asarray(all_hard_s.step_count) == 4)
    np.testing.assert_array_equal(np.asarray(all_hard_s.episode_return), np.zeros((batch_size,), dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(all_hard_o[:, 1]), np.full((batch_size,), 4.0, dtype=np.float32))

    # mix_prob == 0.5 -> strictly a mix of snapshot and fresh states.
    mixed_s, _ = _mix_hard_states_into_pool(jax.random.key(4), fresh_s, fresh_o, populated_buf, 0.5)
    n_hard = int(np.sum(np.asarray(mixed_s.token) >= 2_000_000))
    assert 0 < n_hard < batch_size, f"expected mix of hard and fresh states, got {n_hard}/{batch_size}"


def test_end_to_end_train_step_with_hard_state_pool_zero_recompiles() -> None:
    """End-to-end train_step with ``hard_state_mix_prob > 0.0`` populates buffer, stays finite, and has 0 recompiles."""
    env = SyntheticGridEnv(batch_size=8, grid_size=5, max_episode_steps=6, auto_reset=False)
    params = env.default_params()
    cfg = TrainerConfig(
        horizon=12,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=2,
        hard_state_mix_prob=0.25,
        hard_state_buffer_size=32,
        hard_state_lead_ticks=3,
    )

    trace_count = 0
    orig_step_raw = env.step_raw

    def tracing_step_raw(key: PRNGKey, state: Any, action: jax.Array, params: Any) -> tuple[Any, StepOut]:
        nonlocal trace_count
        trace_count += 1
        return orig_step_raw(key, state, action, params)

    wrapped = auto_reset_step(tracing_step_raw, env.reset)
    assert isinstance(wrapped, AutoResetStep)

    state = init_train_state(jax.random.key(11), env.spec, env.reset, params, cfg)
    assert state.carry.hard_state_buffer is not None
    assert int(state.carry.hard_state_buffer.count) == 0

    train_step = make_train_step_with_params(env.spec, wrapped, env.reset, cfg, auto_reset=False)

    # Step 1 compiles once; steps 2..5 must trigger ZERO additional traces/recompiles.
    state, m0 = train_step(jax.random.key(100), state, params)
    traces_after_first = trace_count
    assert traces_after_first >= 1
    assert "hard_state_buffer_count" in m0

    for i in range(1, 5):
        state, metrics = train_step(jax.random.key(100 + i), state, params)
        assert int(state.step) == i + 1
        assert trace_count == traces_after_first, "Unexpected XLA recompile across train steps!"
        for k, v in metrics.items():
            assert np.all(np.isfinite(np.asarray(v))), f"non-finite metric {k}={v}"

    assert state.carry.hard_state_buffer is not None
    assert int(state.carry.hard_state_buffer.count) > 0

    # Also verify make_train_step_with_dynamic_hparams works cleanly with hard_state_mix_prob > 0.
    state_dyn = init_train_state(jax.random.key(12), env.spec, env.reset, params, cfg)
    train_step_dyn = make_train_step_with_dynamic_hparams(
        env.spec, auto_reset_step(env.step_raw, env.reset), env.reset, cfg, auto_reset=False
    )
    dyn_hp = make_dynamic_ppo_hparams(learning_rate=3e-4, clip_eps=0.2, ent_coef=0.01)
    for i in range(2):
        state_dyn, m_dyn = train_step_dyn(jax.random.key(200 + i), state_dyn, params, dyn_hp)
        assert np.all(np.isfinite(np.asarray(m_dyn["policy_loss"])))
    assert state_dyn.carry.hard_state_buffer is not None
    assert int(state_dyn.carry.hard_state_buffer.count) > 0


def test_config_validation_and_forwarding() -> None:
    """Validate hard-state fields on TrainerConfig and CoreTrainConfig and verify forwarding."""
    core_cfg = CoreTrainConfig(hard_state_mix_prob=0.2, hard_state_buffer_size=128, hard_state_lead_ticks=15)
    rl_cfg = core_cfg.to_rl_trainer_config(level="level0")
    assert rl_cfg.hard_state_mix_prob == pytest.approx(0.2)
    assert rl_cfg.hard_state_buffer_size == 128
    assert rl_cfg.hard_state_lead_ticks == 15

    with pytest.raises(ValueError, match="hard_state_mix_prob"):
        TrainerConfig(hard_state_mix_prob=-0.1)
    with pytest.raises(ValueError, match="hard_state_mix_prob"):
        TrainerConfig(hard_state_mix_prob=1.5)
    with pytest.raises(ValueError, match="hard_state_buffer_size"):
        TrainerConfig(hard_state_buffer_size=0)
    with pytest.raises(ValueError, match="hard_state_lead_ticks"):
        TrainerConfig(hard_state_lead_ticks=-1)
    with pytest.raises(ValueError, match="hard_state_mix_prob"):
        CoreTrainConfig(hard_state_mix_prob=float("nan"))
    with pytest.raises(ValueError, match="hard_state_buffer_size"):
        CoreTrainConfig(hard_state_buffer_size=0)
    with pytest.raises(ValueError, match="hard_state_lead_ticks"):
        CoreTrainConfig(hard_state_lead_ticks=-2)


@pytest.mark.parametrize(
    ("script_name", "extra_required"),
    [
        ("train_l0", []),
        ("train_l1", ["--l0-checkpoint", "/tmp/fake_l0"]),
        ("train_l2", []),
    ],
)
def test_cli_flag_parsing_train_scripts(script_name: str, extra_required: list[str]) -> None:
    """Verify ``--hard-state-*`` CLI flags parse with defaults, custom values, and validation in L0/L1/L2."""
    mod = _load_train_script(script_name)
    parser = mod.build_parser()
    base_args = ["--maps-dir", "/tmp/maps", "--out-dir", "/tmp/out", *extra_required]

    # Defaults
    ns_default = parser.parse_args(base_args)
    assert ns_default.hard_state_mix_prob == pytest.approx(0.0)
    assert ns_default.hard_state_buffer_size == 256
    assert ns_default.hard_state_lead_ticks == 20
    plan_default = mod.build_plan(ns_default)
    assert plan_default["hyperparams"]["hard_state_mix_prob"] == pytest.approx(0.0)
    assert plan_default["hyperparams"]["hard_state_buffer_size"] == 256
    assert plan_default["hyperparams"]["hard_state_lead_ticks"] == 20

    # Custom values
    ns_custom = parser.parse_args(
        [
            *base_args,
            "--hard-state-mix-prob",
            "0.2",
            "--hard-state-buffer-size",
            "512",
            "--hard-state-lead-ticks",
            "30",
        ]
    )
    plan_custom = mod.build_plan(ns_custom)
    assert plan_custom["hyperparams"]["hard_state_mix_prob"] == pytest.approx(0.2)
    assert plan_custom["hyperparams"]["hard_state_buffer_size"] == 512
    assert plan_custom["hyperparams"]["hard_state_lead_ticks"] == 30

    # Invalid values rejected by build_plan
    ns_bad_prob = parser.parse_args([*base_args, "--hard-state-mix-prob", "1.5"])
    with pytest.raises(ValueError, match="hard-state-mix-prob"):
        mod.build_plan(ns_bad_prob)

    ns_bad_size = parser.parse_args([*base_args, "--hard-state-buffer-size", "0"])
    with pytest.raises(ValueError, match="hard-state-buffer-size"):
        mod.build_plan(ns_bad_size)

    ns_bad_lead = parser.parse_args([*base_args, "--hard-state-lead-ticks", "-5"])
    with pytest.raises(ValueError, match="hard-state-lead-ticks"):
        mod.build_plan(ns_bad_lead)
