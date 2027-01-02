"""Targeted unit tests for L1/L2 Speedup Wave 2A:

1. Multi-agent ``agents_per_env`` reset pooling in ``AutoResetStep`` / ``_take_from_reset_pool``,
   full-team L1 ``AutoResetStep`` wiring, and ``[:n_att]`` reset observation slicing.
2. Hoisted ``order_target_area`` and carried ``(prev_order_dist, prev_order_reach)`` across L1's
   multi-tick stride scan with exact numerical parity.
3. ``_prepare_rollout_chunks`` gating ``boot_v`` to ``t=-1`` when ``~any(gae_truncated)`` and
   ``RecurrentActorCritic.eval_sequence_with_raw`` preserving BF16 ``hidden_init`` dtype.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core.hierarchy_directives as hd_mod
import mapgen.sim.rl_trainer_core as rtc_mod
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.hierarchy_directives import (
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_TAKE,
    L1_DIRECTIVE_DIM,
    BotOrder,
    _init_l2_order_route_state,
    _l2_order_progress_reward,
    _l2_order_progress_reward_with_next,
)
from mapgen.sim.core.hierarchy_l1 import (
    _reset_level1_sim_state,
    make_level1_hierarchical_env,
)
from mapgen.sim.core.state import NO_INDEX, TEAM_SECURITY, BucketCaps, SimState, SimStaticTables, init_empty_state
from mapgen.sim.core.step import OBS_LAYOUT_VERSION, l0_obs_dim
from mapgen.sim.core.train_runner import default_training_map_spec
from mapgen.sim.env_contract import (
    ArraySpec,
    AutoResetStep,
    EnvSpec,
    PRNGKey,
    RolloutBatch,
    RolloutCarry,
    StepOut,
    make_step_out,
    rollout_scan,
)
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_ppo import cast_bf16, compute_gae
from mapgen.sim.rl_trainer_core import (
    PPOHyperParams,
    RecurrentActorCritic,
    TrainerConfig,
    TrainState,
    _ppo_chunk_loss,
    _prepare_rollout_chunks,
    _resolve_gae_done_flags,
    cast_params_for_bf16_forward,
    init_train_state,
)


class _TeamTaggedState(NamedTuple):
    """Minimal multi-agent env state: leading axis ``B``, while obs/done have leading axis ``B * n_att``."""

    token: jax.Array  # uint32[B, 2]
    step_count: jax.Array  # int32[B]


def _make_team_tagged_env(
    env_batch: int,
    n_att: int,
    *,
    max_steps: int = 3,
) -> tuple[Any, Any]:
    """Build a minimal pure-JAX multi-agent env with ``B`` states and ``B * n_att`` flat obs/done."""
    agent_ids = jnp.arange(n_att, dtype=jnp.float32)[None, :]  # (1, n_att)

    def _obs_from_state(state: _TeamTaggedState) -> jax.Array:
        tok0 = jnp.broadcast_to(state.token[:, 0:1].astype(jnp.float32), (env_batch, n_att))
        tok1 = jnp.broadcast_to(state.token[:, 1:2].astype(jnp.float32), (env_batch, n_att))
        step_f = jnp.broadcast_to(state.step_count[:, None].astype(jnp.float32), (env_batch, n_att))
        aid = jnp.broadcast_to(agent_ids, (env_batch, n_att))
        return jnp.stack([tok0, tok1, step_f, aid], axis=-1).reshape((env_batch * n_att, 4))

    def reset_fn(key: PRNGKey, params: jax.Array) -> tuple[_TeamTaggedState, jax.Array]:
        del params
        state = _TeamTaggedState(
            token=jax.random.bits(key, shape=(env_batch, 2), dtype=jnp.uint32),
            step_count=jnp.zeros((env_batch,), dtype=jnp.int32),
        )
        return state, _obs_from_state(state)

    def raw_step_fn(
        key: PRNGKey,
        state: _TeamTaggedState,
        action: jax.Array,
        params: jax.Array,
    ) -> tuple[_TeamTaggedState, StepOut]:
        del key, params
        next_step = state.step_count + jnp.int32(1)
        # Action is (B * n_att,); env terminates if agent 0 outputs 1.
        act_ba = action.reshape((env_batch, n_att))
        term_b = act_ba[:, 0].astype(jnp.int32) == jnp.int32(1)
        trunc_b = (next_step >= jnp.int32(max_steps)) & (~term_b)
        next_state = _TeamTaggedState(token=state.token, step_count=next_step)
        obs = _obs_from_state(next_state)
        term_flat = jnp.broadcast_to(term_b[:, None], (env_batch, n_att)).reshape((env_batch * n_att,))
        trunc_flat = jnp.broadcast_to(trunc_b[:, None], (env_batch, n_att)).reshape((env_batch * n_att,))
        rew_flat = jnp.ones((env_batch * n_att,), dtype=jnp.float32)
        return next_state, make_step_out(obs, rew_flat, term_flat, trunc_flat)

    return reset_fn, raw_step_fn


def test_auto_reset_step_supports_agents_per_env() -> None:
    """AutoResetStep.__call__ handles ``B`` states with ``B * n_att`` flat obs/masks."""
    env_batch = 4
    n_att = 2
    policy_batch = env_batch * n_att
    base_reset, raw_step = _make_team_tagged_env(env_batch, n_att, max_steps=100)
    params = jnp.zeros((), dtype=jnp.float32)

    seen_mask_shapes: list[tuple[int, ...]] = []

    def _select_state(mask: jax.Array, reset_s: _TeamTaggedState, stepped_s: _TeamTaggedState) -> _TeamTaggedState:
        seen_mask_shapes.append(tuple(mask.shape))
        return _TeamTaggedState(
            token=jnp.where(mask[:, None], reset_s.token, stepped_s.token),
            step_count=jnp.where(mask, reset_s.step_count, stepped_s.step_count),
        )

    wrapped = AutoResetStep(raw_step, base_reset, select_state_fn=_select_state, agents_per_env=n_att)
    st0, _ = base_reset(jax.random.key(0), params)
    act = jnp.zeros((env_batch, n_att), dtype=jnp.int32).at[[1, 3], 0].set(1).reshape((policy_batch,))
    with jax.disable_jit():
        st1, out1 = wrapped(jax.random.key(1), st0, act, params)
    assert seen_mask_shapes == [(env_batch,)]
    assert st1.step_count.shape == (env_batch,)
    assert out1.obs.shape == (policy_batch, 4)
    np.testing.assert_array_equal(np.asarray(st1.step_count), np.array([1, 0, 1, 0], dtype=np.int32))
    obs1_ba = np.asarray(out1.obs).reshape((env_batch, n_att, 4))
    for b in (0, 2):
        np.testing.assert_array_equal(obs1_ba[b, :, 0], np.float32(st0.token[b, 0]))
        np.testing.assert_array_equal(obs1_ba[b, :, 2], 1.0)
    for b in (1, 3):
        np.testing.assert_array_equal(obs1_ba[b, :, 0], np.float32(st1.token[b, 0]))
        np.testing.assert_array_equal(obs1_ba[b, :, 2], 0.0)
        np.testing.assert_array_equal(obs1_ba[b, :, 3], np.array([0.0, 1.0], dtype=np.float32))


def test_reset_pool_supports_agents_per_env() -> None:
    """Pooled rollout_scan with agents_per_env=n_att amortizes reset_fn and pairs state+obs per env slot."""
    env_batch = 4
    n_att = 2
    policy_batch = env_batch * n_att
    horizon = 12
    base_reset, raw_step = _make_team_tagged_env(env_batch, n_att, max_steps=100)
    params = jnp.zeros((), dtype=jnp.float32)
    st0, obs0 = base_reset(jax.random.key(0), params)

    reset_calls = 0

    def counting_reset(key: PRNGKey, params: jax.Array) -> tuple[_TeamTaggedState, jax.Array]:
        nonlocal reset_calls
        reset_calls += 1
        return base_reset(key, params)

    # Terminate 1 env lane on ticks 0, 2, 4, 6, 8, 10 (6 total env resets across 12 ticks; B=4 -> 2 reset calls).
    schedule = np.zeros((horizon, env_batch, n_att), dtype=np.int32)
    for idx, t in enumerate((0, 2, 4, 6, 8, 10)):
        schedule[t, idx % env_batch, 0] = 1
    schedule_flat = jnp.asarray(schedule.reshape((horizon, policy_batch)), dtype=jnp.int32)

    def schedule_policy(
        key: PRNGKey,
        policy_params: jax.Array,
        policy_state: jax.Array,
        obs: jax.Array,
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        tick = policy_state[0]
        return schedule_flat[tick], policy_state + jnp.int32(1), {}

    carry0 = RolloutCarry(st0, obs0, jnp.zeros((policy_batch,), dtype=jnp.int32))
    with jax.disable_jit():
        final_carry, traj = rollout_scan(
            jax.random.key(42),
            carry0,
            jnp.zeros((), dtype=jnp.float32),
            params,
            step_fn=raw_step,
            policy_fn=schedule_policy,
            horizon=horizon,
            reset_fn=counting_reset,
            agents_per_env=n_att,
        )

    assert reset_calls == 2, f"Expected 2 pooled reset calls (init + 1 refill), got {reset_calls}"
    seen_tokens: set[tuple[int, int]] = {(int(st0.token[b, 0]), int(st0.token[b, 1])) for b in range(env_batch)}
    obs_all = np.asarray(traj.obs).reshape((horizon, env_batch, n_att, 4))
    final_obs_all = np.asarray(traj.info["final_obs"]).reshape((horizon, env_batch, n_att, 4))
    reset_masks = np.asarray(traj.reset_mask).reshape((horizon, env_batch, n_att))
    final_carry_obs = np.asarray(final_carry.obs).reshape((env_batch, n_att, 4))

    for t in range(horizon):
        next_obs_t = obs_all[t + 1] if t + 1 < horizon else final_carry_obs
        for b in range(env_batch):
            if reset_masks[t, b, 0]:
                # Both attacker slots must share the exact same fresh unseen token and step_count == 0.
                assert next_obs_t[b, 0, 2] == 0.0
                assert next_obs_t[b, 1, 2] == 0.0
                assert next_obs_t[b, 0, 0] == next_obs_t[b, 1, 0]
                assert next_obs_t[b, 0, 1] == next_obs_t[b, 1, 1]
                assert next_obs_t[b, 0, 3] == 0.0
                assert next_obs_t[b, 1, 3] == 1.0
                tok = (int(next_obs_t[b, 0, 0]), int(next_obs_t[b, 0, 1]))
                assert tok not in seen_tokens, f"Duplicate reset token {tok} at t={t}, b={b}"
                seen_tokens.add(tok)
            else:
                np.testing.assert_array_equal(next_obs_t[b], final_obs_all[t, b])


def test_l1_team_env_returns_auto_reset_step_and_slices_reset_obs_exactly() -> None:
    """Full-team L1 returns AutoResetStep(agents_per_env=n_att) and slices reset obs bit-exactly."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    n_att = map_spec.config.caps.agents // 2
    batch_size = 2

    # Verify _reset_level1_sim_state(..., obs_stop_agent=n_att) is bit-exact with full _build_obs[:, :n_att, :].
    for rand_stage, rand_clock in ((False, False), (True, True)):
        key = jax.random.key(17 if rand_stage else 13)
        st_full, obs_full = _reset_level1_sim_state(
            key,
            map_spec.tables,
            map_spec.config,
            resolved_batch=batch_size,
            active_rules=map_spec.rules,
            resolved_max_ticks=60,
            randomize_stage=rand_stage,
            randomize_round_clock=rand_clock,
            obs_stop_agent=None,
        )
        st_slice, obs_slice = _reset_level1_sim_state(
            key,
            map_spec.tables,
            map_spec.config,
            resolved_batch=batch_size,
            active_rules=map_spec.rules,
            resolved_max_ticks=60,
            randomize_stage=rand_stage,
            randomize_round_clock=rand_clock,
            obs_stop_agent=n_att,
        )
        assert obs_slice.shape == (batch_size, n_att, obs_full.shape[-1])
        np.testing.assert_array_equal(np.asarray(obs_slice), np.asarray(obs_full[:, :n_att, :]))
        np.testing.assert_array_equal(np.asarray(st_slice.agents.pos), np.asarray(st_full.agents.pos))

    # Verify make_level1_hierarchical_env(..., control_full_team=True, auto_reset=True) wraps in AutoResetStep.
    lower_obs_d = l0_obs_dim(map_spec.config.caps) + L1_DIRECTIVE_DIM
    lower_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(lower_obs_d,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(14,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=batch_size * n_att,
        num_agents=1,
        max_episode_steps=10,
    )
    lower_cfg = TrainerConfig(hidden_dim=16, use_obs_norm=True)
    lower_model = RecurrentActorCritic.from_spec(lower_spec, lower_cfg)
    lower_policy = LoadedCorePolicy(
        params=lower_model.init_params(jax.random.key(0)),
        obs_norm=init_running_stats((lower_obs_d,)),
        popart_state=init_popart(),
        meta={
            "obs_dim": lower_obs_d,
            "action_dim": 14,
            "obs_layout_version": OBS_LAYOUT_VERSION,
            "config": {"use_obs_norm": True, "obs_clip": 10.0},
        },
        act_fn=lambda *_a, **_kw: (jnp.zeros((1,)), jnp.zeros((1,)), jnp.zeros((1,))),
    )
    _, _, step_auto = make_level1_hierarchical_env(
        map_spec.tables,
        map_spec.config,
        lower_policy=lower_policy,
        decision_stride=2,
        batch_size=batch_size,
        rules=map_spec.rules,
        max_ticks=12,
        auto_reset=True,
        control_full_team=True,
    )
    assert isinstance(step_auto, AutoResetStep)
    assert step_auto.agents_per_env == n_att

    _, _, step_raw = make_level1_hierarchical_env(
        map_spec.tables,
        map_spec.config,
        lower_policy=lower_policy,
        decision_stride=2,
        batch_size=batch_size,
        rules=map_spec.rules,
        max_ticks=12,
        auto_reset=False,
        control_full_team=True,
    )
    assert not isinstance(step_raw, AutoResetStep)


def _make_u_corridor_tables() -> SimStaticTables:
    """Build a 5-area U-corridor nav graph with an unreachable island (area 4)."""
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
    for u, v, d in ((0, 1, 200.0), (1, 2, 200.0), (2, 3, 200.0)):
        walk_dist_np[u, v] = walk_dist_np[v, u] = d
        walk_next_np[u, v] = v
        walk_next_np[v, u] = u
    for k in range(4):
        for i in range(4):
            for j in range(4):
                cand = walk_dist_np[i, k] + walk_dist_np[k, j]
                if cand < walk_dist_np[i, j]:
                    walk_dist_np[i, j] = cand
                    walk_next_np[i, j] = walk_next_np[i, k]
    return base_spec.tables._replace(
        area_centers=jnp.asarray(centers_np, dtype=jnp.float32),
        walk_dist=jnp.asarray(walk_dist_np, dtype=jnp.float32),
        walk_next=jnp.asarray(walk_next_np, dtype=jnp.int32),
        num_areas=jnp.int32(5),
        area_grid=None,
        area_grid_meta=None,
    )


def _make_sim_state(pos_ba: np.ndarray, area_ba: np.ndarray) -> SimState:
    batch_size, num_agents = area_ba.shape
    caps = BucketCaps(agents=num_agents, areas=8, rays=0)
    base = init_empty_state(jax.random.PRNGKey(0), batch_size=batch_size, caps=caps)
    ag = base.agents._replace(
        alive=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        team=jnp.full((batch_size, num_agents), jnp.int8(TEAM_SECURITY), dtype=jnp.int8),
        pos=jnp.asarray(pos_ba, dtype=jnp.float32),
        area_idx=jnp.asarray(area_ba, dtype=jnp.int32),
    )
    return base._replace(agents=ag)


@pytest.mark.parametrize("n_att", [2, None])
def test_l1_hoisted_order_route_progress_matches_unhoisted_and_reduces_calls(
    n_att: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hoisting target_area + carrying (prev_dist, prev_reach) is bit-exact and cuts route calls in half."""
    tables = _make_u_corridor_tables()
    # 7 states (6 transitions): includes unreachable area 4 -> reachable area 0 transition on tick 0->1.
    positions = [
        np.array([[[1000.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 10.0, 0.0], [180.0, 10.0, 0.0]]], dtype=np.float32),
        np.array([[[0.0, 0.0, 0.0], [0.0, 20.0, 0.0]], [[0.0, 40.0, 0.0], [195.0, 5.0, 0.0]]], dtype=np.float32),
        np.array([[[0.0, 25.0, 0.0], [0.0, 55.0, 0.0]], [[0.0, 90.0, 0.0], [200.0, 0.0, 0.0]]], dtype=np.float32),
        np.array([[[0.0, 80.0, 0.0], [10.0, 190.0, 0.0]], [[20.0, 200.0, 0.0], [190.0, 10.0, 0.0]]], dtype=np.float32),
        np.array([[[0.0, 150.0, 0.0], [50.0, 200.0, 0.0]], [[80.0, 200.0, 0.0], [150.0, 50.0, 0.0]]], dtype=np.float32),
        np.array(
            [[[10.0, 200.0, 0.0], [120.0, 200.0, 0.0]], [[150.0, 200.0, 0.0], [200.0, 180.0, 0.0]]], dtype=np.float32
        ),
        np.array(
            [[[60.0, 200.0, 0.0], [190.0, 190.0, 0.0]], [[200.0, 160.0, 0.0], [200.0, 100.0, 0.0]]], dtype=np.float32
        ),
    ]
    areas = [
        np.array([[4, 0], [0, 3]], dtype=np.int32),
        np.array([[0, 0], [0, 3]], dtype=np.int32),
        np.array([[0, 0], [0, 3]], dtype=np.int32),
        np.array([[0, 1], [1, 3]], dtype=np.int32),
        np.array([[1, 1], [1, 3]], dtype=np.int32),
        np.array([[1, 2], [2, 2]], dtype=np.int32),
        np.array([[1, 2], [2, 3]], dtype=np.int32),
    ]
    states = [_make_sim_state(p, a) for p, a in zip(positions, areas, strict=True)]
    orders = BotOrder(
        goal_kind=jnp.asarray([[GOAL_TAKE, GOAL_MOVE], [GOAL_HOLD, GOAL_LEAVE]], dtype=jnp.int8),
        target_xy=jnp.broadcast_to(jnp.asarray([200.0, 0.0], dtype=jnp.float32), (2, 2, 2)),
        urgency=jnp.asarray([[0.9, 0.5], [0.7, 0.3]], dtype=jnp.float32),
        utility_intent=jnp.zeros((2, 2), dtype=jnp.bool_),
        has_order=jnp.ones((2,), dtype=jnp.bool_),
    )

    # Reference: unhoisted per-tick _l2_order_progress_reward.
    ref_rewards = [
        _l2_order_progress_reward(states[k], states[k + 1], orders, tables=tables, n_att=n_att, controlled_agent=0)
        for k in range(6)
    ]

    # Hoisted + carried: count calls to _resolve_target_area_xy and _smooth_route_distance_bm.
    resolve_calls = 0
    smooth_calls = 0
    orig_resolve = hd_mod._resolve_target_area_xy
    orig_smooth = hd_mod._smooth_route_distance_bm

    def _counting_resolve(*args: Any, **kwargs: Any) -> Any:
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    def _counting_smooth(*args: Any, **kwargs: Any) -> Any:
        nonlocal smooth_calls
        smooth_calls += 1
        return orig_smooth(*args, **kwargs)

    monkeypatch.setattr(hd_mod, "_resolve_target_area_xy", _counting_resolve)
    monkeypatch.setattr(hd_mod, "_smooth_route_distance_bm", _counting_smooth)

    target_area, prev_d, prev_r = _init_l2_order_route_state(states[0], orders, tables, n_att=n_att, controlled_agent=0)
    hoisted_rewards = []
    for k in range(6):
        rew, prev_d, prev_r = _l2_order_progress_reward_with_next(
            states[k],
            states[k + 1],
            orders,
            tables=tables,
            n_att=n_att,
            controlled_agent=0,
            target_area=target_area,
            prev_route_dist=prev_d,
            prev_route_reach=prev_r,
        )
        hoisted_rewards.append(rew)

    assert resolve_calls == 1, f"Expected 1 _resolve_target_area_xy call, got {resolve_calls}"
    assert smooth_calls == 7, f"Expected 7 _smooth_route_distance_bm calls (1 init + 6 ticks), got {smooth_calls}"
    for k in range(6):
        np.testing.assert_array_equal(np.asarray(hoisted_rewards[k]), np.asarray(ref_rewards[k]))


def test_prepare_rollout_chunks_gates_boot_v_to_last_step_when_not_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_prepare_rollout_chunks evaluates predict_value once at t=-1 when ~any(gae_truncated), bit-exact with full."""
    t_len, batch_size, obs_d, act_d, h_dim = 8, 4, 6, 3, 12
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_d,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(act_d,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=t_len,
    )
    cfg = TrainerConfig(horizon=t_len, hidden_dim=h_dim, value_mode="popart", use_obs_norm=False)
    model = RecurrentActorCritic.from_spec(spec, cfg)

    def _dummy_reset(key: PRNGKey, params: Any) -> tuple[jax.Array, jax.Array]:
        del params
        return jnp.zeros((batch_size,), dtype=jnp.int32), jax.random.normal(key, (batch_size, obs_d), dtype=jnp.float32)

    state: TrainState = init_train_state(jax.random.key(0), spec, _dummy_reset, jnp.zeros(()), cfg)
    k1, k2, k3, k4, k5, k6 = jax.random.split(jax.random.key(1), 6)
    obs = jax.random.normal(k1, (t_len, batch_size, obs_d), dtype=jnp.float32)
    final_obs = jax.random.normal(k2, (t_len, batch_size, obs_d), dtype=jnp.float32)
    rewards = jax.random.normal(k3, (t_len, batch_size), dtype=jnp.float32)
    actions = jax.random.uniform(k4, (t_len, batch_size, act_d), minval=-1.0, maxval=1.0, dtype=jnp.float32)
    h_in = jax.random.normal(k5, (t_len, batch_size, h_dim), dtype=jnp.float32)
    h_out = jax.random.normal(k6, (t_len, batch_size, h_dim), dtype=jnp.float32)
    old_v = jnp.linspace(-1.0, 1.0, t_len * batch_size, dtype=jnp.float32).reshape((t_len, batch_size))
    old_lp = jnp.zeros((t_len, batch_size), dtype=jnp.float32)
    terminated = jnp.zeros((t_len, batch_size), dtype=jnp.bool_).at[2, 1].set(True)
    truncated = jnp.zeros((t_len, batch_size), dtype=jnp.bool_).at[5, 2].set(True)

    bundle = (state.params, state.obs_stats, state.popart_state)
    full_boot_v = jax.vmap(lambda h_t, o_t: model.predict_value(bundle, h_t, o_t))(h_out, final_obs)

    # Case A: terminal_timeout == truncated -> gae_truncated is all False -> only 1 predict_value call!
    traj_no_trunc = RolloutBatch(
        obs=obs,
        action=actions,
        reward=rewards,
        terminated=terminated,
        truncated=truncated,
        reset_mask=terminated | truncated,
        info={"final_obs": final_obs, "terminal_timeout": truncated},
        policy_aux={
            "log_prob": old_lp,
            "value": old_v,
            "raw_action": actions,
            "hidden_in": h_in,
            "hidden_out": h_out,
            "prev_done": jnp.zeros((t_len, batch_size), dtype=jnp.bool_),
        },
    )
    gae_term_a, gae_trunc_a = _resolve_gae_done_flags(traj_no_trunc)
    assert not bool(jnp.any(gae_trunc_a))
    _, ref_ret_a = compute_gae(
        rewards, old_v, full_boot_v, gae_term_a, gae_trunc_a, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda
    )

    predict_calls = 0
    orig_predict = RecurrentActorCritic.predict_value

    def _counting_predict(self: RecurrentActorCritic, b: Any, h: jax.Array, o: jax.Array) -> jax.Array:
        nonlocal predict_calls
        predict_calls += 1
        return orig_predict(self, b, h, o)

    monkeypatch.setattr(RecurrentActorCritic, "predict_value", _counting_predict)
    with jax.disable_jit():
        _, _, _, ret_a, _, _ = _prepare_rollout_chunks(state, traj_no_trunc, rewards, model=model, config=cfg)
    assert predict_calls == 1, f"Expected 1 predict_value call when ~any(gae_truncated), got {predict_calls}"
    np.testing.assert_allclose(np.asarray(ret_a), np.asarray(ref_ret_a), rtol=1e-6, atol=1e-6)

    # Case B: non-terminal truncation (no terminal_timeout) -> gae_truncated has True -> exact parity with full boot_v.
    traj_with_trunc = traj_no_trunc._replace(info={"final_obs": final_obs})
    gae_term_b, gae_trunc_b = _resolve_gae_done_flags(traj_with_trunc)
    assert bool(jnp.any(gae_trunc_b))
    _, ref_ret_b = compute_gae(
        rewards, old_v, full_boot_v, gae_term_b, gae_trunc_b, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda
    )
    monkeypatch.setattr(RecurrentActorCritic, "predict_value", orig_predict)
    _, _, _, ret_b, _, _ = _prepare_rollout_chunks(state, traj_with_trunc, rewards, model=model, config=cfg)
    np.testing.assert_array_equal(np.asarray(ret_b), np.asarray(ref_ret_b))


def test_eval_sequence_with_raw_keeps_bf16_hidden_carry_and_finite_grads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """eval_sequence_with_raw casts hidden_init to encoded.dtype (bf16) and produces finite fp32 grads."""
    t_len, batch_size, obs_d, act_d, h_dim = 6, 4, 16, 4, 16
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_d,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(act_d,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=t_len,
    )
    cfg = TrainerConfig(horizon=t_len, hidden_dim=h_dim, use_bf16=True, use_obs_norm=False)
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params_fp32 = model.init_params(jax.random.key(0))
    params_bf16 = cast_params_for_bf16_forward(params_fp32)

    k1, k2, k3 = jax.random.split(jax.random.key(1), 3)
    obs_seq = jax.random.normal(k1, (t_len, batch_size, obs_d), dtype=jnp.float32)
    act_seq = jax.random.uniform(k2, (t_len, batch_size, act_d), minval=-0.9, maxval=0.9, dtype=jnp.float32)
    h_init_fp32 = jax.random.normal(k3, (batch_size, h_dim), dtype=jnp.float32)
    prev_done = jnp.zeros((t_len, batch_size), dtype=jnp.bool_).at[3, 1].set(True)

    seen_carry_dtypes: list[Any] = []
    seen_input_dtypes: list[Any] = []
    orig_scan = rtc_mod.fused_gru_scan

    def _inspect_scan(gru_p: Any, carry: jax.Array, inputs: jax.Array, done: jax.Array, **kw: Any) -> Any:
        seen_carry_dtypes.append(carry.dtype)
        seen_input_dtypes.append(inputs.dtype)
        return orig_scan(gru_p, carry, inputs, done, **kw)

    monkeypatch.setattr(rtc_mod, "fused_gru_scan", _inspect_scan)
    lp_bf16, v_bf16, ent_bf16, pi_bf16 = model.eval_sequence_with_raw(
        params_bf16,
        h_init_fp32,
        cast_bf16(obs_seq),
        act_seq,
        prev_done,
        raw_action_seq=act_seq,
    )
    assert seen_carry_dtypes == [jnp.bfloat16]
    assert seen_input_dtypes == [jnp.bfloat16]
    assert bool(jnp.all(jnp.isfinite(lp_bf16)))
    assert bool(jnp.all(jnp.isfinite(v_bf16)))
    assert bool(jnp.all(jnp.isfinite(ent_bf16)))
    assert bool(jnp.all(jnp.isfinite(pi_bf16)))

    # Verify FP32 path still uses FP32 carry.
    seen_carry_dtypes.clear()
    lp_fp32, v_fp32, _, _ = model.eval_sequence_with_raw(
        params_fp32, h_init_fp32, obs_seq, act_seq, prev_done, raw_action_seq=act_seq
    )
    assert seen_carry_dtypes == [jnp.float32]
    np.testing.assert_allclose(np.asarray(lp_bf16, dtype=np.float32), np.asarray(lp_fp32), rtol=5e-2, atol=5e-2)
    np.testing.assert_allclose(np.asarray(v_bf16, dtype=np.float32), np.asarray(v_fp32), rtol=5e-2, atol=5e-2)

    # Verify gradients through _ppo_chunk_loss under BF16 are finite FP32 master grads.
    monkeypatch.setattr(rtc_mod, "fused_gru_scan", orig_scan)
    chunk = rtc_mod._TrajectoryChunks(
        obs=cast_bf16(obs_seq),
        action=act_seq,
        raw_action=act_seq,
        old_log_prob=lp_fp32.astype(jnp.float32),
        old_value=v_fp32.astype(jnp.float32),
        advantage=jnp.ones((t_len, batch_size), dtype=jnp.float32),
        returns=v_fp32.astype(jnp.float32) + jnp.float32(0.5),
        hidden_in=jnp.broadcast_to(h_init_fp32[None, ...], (t_len, batch_size, h_dim)),
        prev_done=prev_done,
        valid_mask=jnp.ones((t_len, batch_size), dtype=jnp.bool_),
        cat_mask=None,
    )
    hp = PPOHyperParams(
        clip_eps=cfg.clip_eps,
        value_clip_eps=cfg.vf_clip_eps,
        value_coef=cfg.vf_coef,
        entropy_coef=cfg.ent_coef,
        use_bf16=True,
    )
    (loss, _aux), grads = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(params_fp32, chunk, model, hp)
    assert bool(jnp.isfinite(loss))
    for leaf in jax.tree.leaves(grads):
        assert leaf.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(leaf)))
