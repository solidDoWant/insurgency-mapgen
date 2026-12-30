"""Focused unit tests for core RL/PPO pipeline correctness fixes.

Covers dead-agent valid-mask gating, tanh-Gaussian raw-action log-prob and Jacobian
entropy stability, terminal-timeout GAE bootstrap suppression, and Level-2 inner
Level-1 stride gating.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core import MapSpec, default_training_map_spec
from mapgen.sim.core.adapters import (
    DEFAULT_DENSE_SHAPING,
    FLAT_ACTION_DIM,
    compute_dense_step_shaping_per_agent,
    make_level1_env,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.exams import make_l0_combat_env_from_map_spec
from mapgen.sim.core.hierarchy import (
    COMMANDER_ACTION_DIM,
    L1_ACTION_DIM,
    l1_order_obs_dim,
    make_level1_hierarchical_env,
    make_level2_commander_env,
)
from mapgen.sim.core.state import TEAM_SECURITY
from mapgen.sim.core.step import idle_sim_action, obs_dim, sim_reset, sim_step
from mapgen.sim.env_contract import ArraySpec, EnvSpec, StepOut, make_step_out
from mapgen.sim.rl_dist import (
    tanh_gaussian_entropy_from_raw,
    tanh_gaussian_entropy_proxy,
    tanh_gaussian_log_prob,
    tanh_gaussian_sample_with_raw,
)
from mapgen.sim.rl_norm import (
    init_popart,
    init_running_stats,
    popart_update,
    update_running_stats,
)
from mapgen.sim.rl_trainer_core import (
    RecurrentActorCritic,
    TrainerConfig,
    _ppo_chunk_loss,
    _TrajectoryChunks,
    init_train_state,
    make_train_step,
)


def _tiny_map_spec(num_agents: int = 4, *, enable_rays: bool = False) -> MapSpec:
    return default_training_map_spec(num_agents=num_agents, num_rays=4, enable_rays=enable_rays)


def _make_dummy_loaded_policy(obs_size: int, *, level: str = "level1", stride: int = 6) -> LoadedCorePolicy:
    """Create a deterministic LoadedCorePolicy with non-zero GRU weights for stride tests."""
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_size,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=1,
        num_agents=1,
        max_episode_steps=10,
    )
    cfg = TrainerConfig(horizon=4, hidden_dim=8, num_minibatches=1, num_epochs=1)
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params = model.init_params(jax.random.PRNGKey(123))
    # Bias encoder and actor slightly so tick-0 output is guaranteed non-zero.
    params = params._replace(
        enc_b1=params.enc_b1 + jnp.float32(0.5),
        pi_b=params.pi_b + jnp.float32(0.25),
    )

    def _act_fn(obs: jax.Array, hidden: jax.Array, done: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        next_h, feat = model.gru_step(params.gru, hidden, model.encode(params, obs), done)
        act = jnp.tanh(feat @ params.pi_w + params.pi_b)
        val = jnp.zeros((obs.shape[0],), dtype=jnp.float32)
        return act, val, next_h

    return LoadedCorePolicy(
        params=params,
        obs_norm=init_running_stats((obs_size,)),
        popart_state=init_popart(()),
        meta={
            "obs_dim": obs_size,
            "action_dim": FLAT_ACTION_DIM,
            "level": level,
            "config": {"decision_stride": stride, "use_obs_norm": False, "action_dist": "tanh_gaussian"},
        },
        act_fn=_act_fn,
    )


def test_valid_mask_zeros_dead_tick_gradients_and_protects_running_stats() -> None:
    """Masked-out dead ticks contribute zero loss, zero gradients, and zero running-stat drift."""
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(4,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(2,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=4,
        num_agents=1,
        max_episode_steps=8,
    )
    cfg = TrainerConfig(horizon=4, hidden_dim=8, num_minibatches=1, num_epochs=1)
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params = model.init_params(jax.random.PRNGKey(7))
    hp = cfg.ppo_hyperparams()

    t_len, batch = 4, 4
    obs = jax.random.normal(jax.random.PRNGKey(8), (t_len, batch, 4), dtype=jnp.float32)
    raw_u = jax.random.normal(jax.random.PRNGKey(9), (t_len, batch, 2), dtype=jnp.float32)
    act = jnp.tanh(raw_u)
    old_lp = jnp.zeros((t_len, batch), dtype=jnp.float32)
    old_v = jnp.zeros((t_len, batch), dtype=jnp.float32)
    adv = jnp.ones((t_len, batch), dtype=jnp.float32)
    ret = jnp.ones((t_len, batch), dtype=jnp.float32)
    h_in = jnp.zeros((t_len, batch, cfg.hidden_dim), dtype=jnp.float32)
    p_done = jnp.zeros((t_len, batch), dtype=jnp.bool_)

    # 1. All-False valid_mask produces finite zero loss and identically zero gradients.
    all_dead = jnp.zeros((t_len, batch), dtype=jnp.bool_)
    dead_chunk = _TrajectoryChunks(obs, act, raw_u, old_lp, old_v, adv, ret, h_in, p_done, all_dead)
    (loss_dead, aux_dead), grads_dead = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(params, dead_chunk, model, hp)
    assert float(loss_dead) == 0.0
    assert all(float(x) == 0.0 for x in aux_dead)
    for leaf in jax.tree.leaves(grads_dead):
        assert bool(jnp.all(leaf == 0.0))

    # 2. Corrupting masked-out lanes does not alter loss, aux metrics, or gradients.
    half_mask = jnp.broadcast_to(jnp.array([True, True, False, False])[None, :], (t_len, batch))
    chunk_clean = _TrajectoryChunks(obs, act, raw_u, old_lp, old_v, adv, ret, h_in, p_done, half_mask)
    adv_corrupt = adv.at[:, 2:].set(jnp.float32(1e4))
    ret_corrupt = ret.at[:, 2:].set(jnp.float32(-1e4))
    old_lp_corrupt = old_lp.at[:, 2:].set(jnp.float32(50.0))
    chunk_corrupt = _TrajectoryChunks(
        obs, act, raw_u, old_lp_corrupt, old_v, adv_corrupt, ret_corrupt, h_in, p_done, half_mask
    )
    (l_a, aux_a), g_a = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(params, chunk_clean, model, hp)
    (l_b, aux_b), g_b = jax.value_and_grad(_ppo_chunk_loss, has_aux=True)(params, chunk_corrupt, model, hp)
    np.testing.assert_allclose(float(l_a), float(l_b), rtol=1e-6, atol=1e-6)
    for xa, xb in zip(aux_a, aux_b, strict=True):
        np.testing.assert_allclose(float(xa), float(xb), rtol=1e-6, atol=1e-6)
    for la, lb in zip(jax.tree.leaves(g_a), jax.tree.leaves(g_b), strict=True):
        np.testing.assert_allclose(np.asarray(la), np.asarray(lb), rtol=1e-5, atol=1e-5)

    # 3. Masked update_running_stats and popart_update ignore dead entries completely.
    obs_clean = jnp.ones((t_len, batch, 4), dtype=jnp.float32) * 2.0
    obs_dirty = obs_clean.at[:, 2:, :].set(jnp.float32(1e5))
    rs = update_running_stats(init_running_stats((4,)), obs_dirty, mask=half_mask)
    np.testing.assert_allclose(np.asarray(rs.mean), np.full((4,), 2.0, dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(np.asarray(rs.var), np.zeros((4,), dtype=np.float32), atol=1e-5)
    assert float(rs.count) == 8.0

    # All-false mask leaves running stats and PopArt untouched.
    rs_unchanged = update_running_stats(rs, obs_dirty, mask=all_dead)
    np.testing.assert_array_equal(np.asarray(rs_unchanged.mean), np.asarray(rs.mean))
    assert float(rs_unchanged.count) == float(rs.count)

    pa_w = jnp.ones((8, 1), dtype=jnp.float32)
    pa_b = jnp.zeros((1,), dtype=jnp.float32)
    ret_dirty = jnp.ones((t_len, batch), dtype=jnp.float32).at[:, 2:].set(jnp.float32(1e5))
    for beta in (None, 0.1):
        pa_s, _, _ = popart_update(init_popart(()), pa_w, pa_b, ret_dirty, beta=beta, mask=half_mask)
        np.testing.assert_allclose(float(pa_s.mean), 1.0, atol=1e-5)
        assert float(pa_s.count) == 8.0


def test_team_env_emits_valid_mask_and_gates_dead_agent_dense_shaping() -> None:
    """Full-team env marks dead attackers False in valid_mask and stops dense shaping after death."""
    map_spec = _tiny_map_spec(num_agents=4)
    _, reset_fn, step_fn = make_level1_env(
        map_spec.tables,
        map_spec.config,
        decision_stride=1,
        batch_size=1,
        rules=map_spec.rules,
        auto_reset=False,
        control_full_team=True,
    )
    state, _ = jax.jit(reset_fn)(jax.random.PRNGKey(11), map_spec.tables)
    # Mark attacker slot 0 dead before stepping; attacker slot 1 remains alive.
    alive_mod = state.agents.alive.at[0, 0].set(False)
    state_dead0 = state._replace(agents=state.agents._replace(alive=alive_mod))

    zero_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32)
    _, out = jax.jit(step_fn)(jax.random.PRNGKey(12), state_dead0, zero_act, map_spec.tables)
    vm = np.asarray(jax.device_get(out.info["valid_mask"]))
    assert vm.shape == (2,)
    assert not bool(vm[0])
    assert bool(vm[1])

    # Hierarchical full-team L1 env also emits valid_mask gating dead attackers.
    l0_policy = _make_dummy_loaded_policy(obs_dim(map_spec.config.caps), level="level0", stride=1)
    _, h_reset, h_step = make_level1_hierarchical_env(
        map_spec.tables,
        map_spec.config,
        lower_policy=l0_policy,
        decision_stride=1,
        batch_size=1,
        rules=map_spec.rules,
        auto_reset=False,
        control_full_team=True,
    )
    h_state, _ = jax.jit(h_reset)(jax.random.PRNGKey(13), map_spec.tables)
    h_alive_mod = h_state.sim_state.agents.alive.at[0, 0].set(False)
    h_state_dead0 = h_state._replace(
        sim_state=h_state.sim_state._replace(agents=h_state.sim_state.agents._replace(alive=h_alive_mod))
    )
    h_zero_act = jnp.zeros((2, L1_ACTION_DIM), dtype=jnp.float32)
    _, h_out = jax.jit(h_step)(jax.random.PRNGKey(14), h_state_dead0, h_zero_act, map_spec.tables)
    h_vm = np.asarray(jax.device_get(h_out.info["valid_mask"]))
    assert h_vm.shape == (2,)
    assert not bool(h_vm[0])
    assert bool(h_vm[1])

    # Dense shaping: already-dead agent gets 0.0 from capture progress, while death tick still gets death_penalty.
    next_prog = state.objectives.capture_progress + jnp.float32(0.5)
    next_state = state._replace(objectives=state.objectives._replace(capture_progress=next_prog))
    step_info = {
        "damage_dealt": jnp.zeros((1, 4), dtype=jnp.float32),
        "kills": jnp.zeros((1, 4), dtype=jnp.int32),
        "deaths": jnp.array([[1, 0, 0, 0]], dtype=jnp.int32),
        "stage_captured": jnp.array([False]),
    }
    # When prev_state has agent 0 already dead, agent 0 gets 0.0 while alive attacker 1 gets capture delta shaping.
    shaped_already_dead = np.asarray(
        compute_dense_step_shaping_per_agent(
            state_dead0,
            next_state,
            step_info,
            attacking_team=TEAM_SECURITY,
            shaping=DEFAULT_DENSE_SHAPING,
        )
    )
    assert float(shaped_already_dead[0, 0]) == 0.0
    assert float(shaped_already_dead[0, 1]) > 0.0

    # When prev_state has agent 0 alive (the death transition tick itself), agent 0 receives death_penalty.
    step_info_death_only = dict(step_info)
    shaped_death_tick = np.asarray(
        compute_dense_step_shaping_per_agent(
            state,
            state,
            step_info_death_only,
            attacking_team=TEAM_SECURITY,
            shaping=DEFAULT_DENSE_SHAPING,
        )
    )
    np.testing.assert_allclose(float(shaped_death_tick[0, 0]), DEFAULT_DENSE_SHAPING.death_penalty, atol=1e-6)


def test_tanh_gaussian_raw_action_exact_log_prob_and_bounded_entropy() -> None:
    """Passing raw_action keeps epoch-0 KL exact on saturated samples and bounds log_std entropy growth."""
    # Saturated mean forces action == +-1.0 in float32.
    mean = jnp.array([[15.0, -15.0]], dtype=jnp.float32)
    log_std = jnp.array([[0.0, 0.0]], dtype=jnp.float32)
    action, raw_u, old_lp = tanh_gaussian_sample_with_raw(jax.random.PRNGKey(31), mean, log_std)
    assert bool(jnp.all(jnp.abs(action) == 1.0))

    # Exact recovery with raw_action; without raw_action, clipped atanh diverges badly.
    lp_exact = tanh_gaussian_log_prob(mean, log_std, action, raw_action=raw_u)
    lp_clamped = tanh_gaussian_log_prob(mean, log_std, action)
    np.testing.assert_allclose(np.asarray(lp_exact), np.asarray(old_lp), atol=1e-6)
    assert float(jnp.abs(lp_clamped[0] - old_lp[0])) > 1.0

    # Verify _ppo_chunk_loss has zero approx_kl at epoch 0 even with deeply saturated raw_action.
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(3,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(2,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=2,
        num_agents=1,
        max_episode_steps=4,
    )
    cfg = TrainerConfig(horizon=2, hidden_dim=8, num_minibatches=1, num_epochs=1)
    assert cfg.log_std_max == 0.5
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params = model.init_params(jax.random.PRNGKey(32))
    params = params._replace(pi_b=jnp.array([15.0, -15.0], dtype=jnp.float32))

    obs_seq = jnp.zeros((2, 2, 3), dtype=jnp.float32)
    h_in = jnp.zeros((2, 2, cfg.hidden_dim), dtype=jnp.float32)
    p_done = jnp.zeros((2, 2), dtype=jnp.bool_)
    _, feats = model.gru_step(params.gru, h_in[0], model.encode(params, obs_seq[0]), p_done[0])
    act0, _lp0, raw0 = model._sample_action(jax.random.PRNGKey(33), params, feats)
    act_seq = jnp.stack([act0, act0], axis=0)
    raw_seq = jnp.stack([raw0, raw0], axis=0)
    # Recompute exact rollout log_prob for both steps under the same model.
    lp_seq, _, _ = model.eval_sequence(params, h_in[0], obs_seq, act_seq, p_done, raw_action_seq=raw_seq)
    chunk = _TrajectoryChunks(
        obs_seq,
        act_seq,
        raw_seq,
        lp_seq,
        jnp.zeros((2, 2), dtype=jnp.float32),
        jnp.ones((2, 2), dtype=jnp.float32),
        jnp.ones((2, 2), dtype=jnp.float32),
        h_in,
        p_done,
        jnp.ones((2, 2), dtype=jnp.bool_),
    )
    _, aux = _ppo_chunk_loss(params, chunk, model, cfg.ppo_hyperparams())
    approx_kl = float(aux[3])
    np.testing.assert_allclose(approx_kl, 0.0, atol=1e-6)
    assert bool(jnp.all(jnp.abs(act0) == 1.0))

    # Jacobian-corrected entropy is strictly smaller than pre-tanh Gaussian entropy and has
    # negative d(ent)/d(log_std) at large log_std, pulling log_std back down instead of blowing up.
    large_ls = jnp.array([1.5, 1.5], dtype=jnp.float32)
    zero_mean = jnp.zeros((2,), dtype=jnp.float32)
    keys = jax.random.split(jax.random.PRNGKey(34), 256)

    def _mean_ent(ls: jax.Array) -> jax.Array:
        def _one(k: jax.Array) -> jax.Array:
            a, u, _ = tanh_gaussian_sample_with_raw(k, zero_mean, ls)
            return tanh_gaussian_entropy_from_raw(zero_mean, ls, a, raw_action=u)

        return jnp.mean(jax.vmap(_one)(keys))

    ent_val, grad_ls = jax.value_and_grad(_mean_ent)(large_ls)
    pre_tanh_ent = float(tanh_gaussian_entropy_proxy(zero_mean, large_ls))
    assert float(ent_val) < pre_tanh_ent
    assert bool(jnp.all(grad_ls < 0.0))


def test_timeout_emits_terminal_timeout_and_suppresses_gae_bootstrap() -> None:
    """Core timeouts emit terminal_timeout=True and trainer GAE does not bootstrap past them."""
    # 1. sim_step emits terminal_timeout=True on max_ticks while preserving truncated=True.
    map_spec = _tiny_map_spec(num_agents=4)
    state, _ = sim_reset(jax.random.PRNGKey(51), map_spec.tables, map_spec.config, batch_size=1, rules=map_spec.rules)
    state = state._replace(tick=jnp.array([4], dtype=jnp.int32))
    _, out = sim_step(
        jax.random.PRNGKey(52),
        state,
        idle_sim_action(1, 4),
        map_spec.tables,
        map_spec.config,
        rules=map_spec.rules,
        max_ticks=5,
    )
    assert bool(out.truncated[0])
    assert not bool(out.terminated[0])
    assert bool(out.info["terminal_timeout"][0])

    # 2. Combat duel env emits terminal_timeout=True on max_ticks.
    ray_spec = _tiny_map_spec(num_agents=4, enable_rays=True)

    def _idle_npc(
        key: jax.Array,
        state: Any,
        tables: Any,
        config: Any,
        *,
        rules: Any = None,
    ) -> Any:
        del key, tables, rules
        return idle_sim_action(int(state.tick.shape[0]), config.caps.agents)

    _, duel_reset, duel_step = make_l0_combat_env_from_map_spec(
        ray_spec,
        max_ticks=2,
        batch_size=1,
        auto_reset=False,
        npc_policy=_idle_npc,
    )
    d_st, _ = jax.jit(duel_reset)(jax.random.PRNGKey(53), ray_spec.tables)
    zero_flat = jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32)
    d_st, _ = jax.jit(duel_step)(jax.random.PRNGKey(54), d_st, zero_flat, ray_spec.tables)
    _, d_out = jax.jit(duel_step)(jax.random.PRNGKey(55), d_st, zero_flat, ray_spec.tables)
    assert bool(d_out.truncated[0])
    assert bool(d_out.info["terminal_timeout"][0])

    # 3. Trainer GAE with terminal_timeout=True produces exact return=-1.0 (no gamma*V bootstrap),
    # whereas standard truncated=True without terminal_timeout bootstraps gamma*V(s_T).
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(2,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(1,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=2,
        num_agents=1,
        max_episode_steps=1,
    )

    def _make_timeout_env(*, emit_terminal_timeout: bool) -> tuple[Any, Any]:
        def _reset(key: jax.Array, params: None) -> tuple[jax.Array, jax.Array]:
            del key, params
            return jnp.zeros((2,), dtype=jnp.int32), jnp.ones((2, 2), dtype=jnp.float32)

        def _step(key: jax.Array, st: jax.Array, act: jax.Array, params: None) -> tuple[jax.Array, StepOut]:
            del key, act, params
            obs = jnp.ones((2, 2), dtype=jnp.float32)
            rew = jnp.full((2,), -1.0, dtype=jnp.float32)
            term = jnp.zeros((2,), dtype=jnp.bool_)
            trunc = jnp.ones((2,), dtype=jnp.bool_)
            info: dict[str, Any] = {"final_obs": obs}
            if emit_terminal_timeout:
                info["terminal_timeout"] = trunc
            return st + 1, make_step_out(obs, rew, term, trunc, info=info)

        return _reset, _step

    cfg = TrainerConfig(
        horizon=2,
        hidden_dim=8,
        num_minibatches=1,
        num_epochs=1,
        gamma=0.99,
        gae_lambda=0.95,
        use_obs_norm=False,
    )
    r_tt, s_tt = _make_timeout_env(emit_terminal_timeout=True)
    r_std, s_std = _make_timeout_env(emit_terminal_timeout=False)

    st_tt = init_train_state(jax.random.PRNGKey(60), spec, r_tt, None, cfg)
    # Give critic a large positive bias (+5.0) so bootstrapping would shift return from -1.0 to ~+3.95.
    st_tt = st_tt._replace(params=st_tt.params._replace(v_b=jnp.array([5.0], dtype=jnp.float32)))
    st_std = init_train_state(jax.random.PRNGKey(60), spec, r_std, None, cfg)
    st_std = st_std._replace(params=st_std.params._replace(v_b=jnp.array([5.0], dtype=jnp.float32)))

    step_tt = make_train_step(spec, s_tt, r_tt, None, cfg, auto_reset=False)
    step_std = make_train_step(spec, s_std, r_std, None, cfg, auto_reset=False)

    next_tt, _ = step_tt(jax.random.PRNGKey(61), st_tt)
    next_std, _ = step_std(jax.random.PRNGKey(61), st_std)

    # PopArt mean tracks the exact GAE returns: -1.0 when terminal_timeout suppresses bootstrap,
    # vs ~ -1.0 + 0.99 * 5.0 = +3.95 when standard truncation bootstraps V(s_T).
    np.testing.assert_allclose(float(next_tt.popart_state.mean), -1.0, atol=1e-4)
    assert float(next_std.popart_state.mean) > 2.5


def test_level2_commander_gates_inner_l1_policy_on_lower_stride() -> None:
    """Level-2 Team Commander steps frozen L1 policy only on tick % lower_stride == 0."""
    map_spec = _tiny_map_spec(num_agents=4)
    l1_obs_size = l1_order_obs_dim(map_spec.config.caps)
    l1_policy = _make_dummy_loaded_policy(l1_obs_size, level="level1", stride=6)

    _, reset_fn, step_fn = make_level2_commander_env(
        map_spec.tables,
        map_spec.config,
        decision_stride=1,
        batch_size=1,
        rules=map_spec.rules,
        auto_reset=False,
        lower_policy=l1_policy,
        npc_policy=None,
    )
    jitted_step = jax.jit(step_fn)
    state, _ = jax.jit(reset_fn)(jax.random.PRNGKey(70), map_spec.tables)
    cmd_act = jnp.zeros((1, COMMANDER_ACTION_DIM), dtype=jnp.float32)

    # Tick 0 (0 % 6 == 0): L1 updates lower_hidden and last_lower_action from zeros.
    st_after_t0, _ = jitted_step(jax.random.PRNGKey(71), state, cmd_act, map_spec.tables)
    h_t0 = np.asarray(jax.device_get(st_after_t0.lower_hidden))
    act_t0 = np.asarray(jax.device_get(st_after_t0.last_lower_action))
    assert float(np.max(np.abs(h_t0))) > 1e-4
    assert float(np.max(np.abs(act_t0))) > 1e-4

    # Ticks 1..5 (tick % 6 != 0): L1 GRU hidden and cached action stay strictly frozen.
    cur = st_after_t0
    for tick in range(1, 6):
        cur, _ = jitted_step(jax.random.PRNGKey(71 + tick), cur, cmd_act, map_spec.tables)
        np.testing.assert_array_equal(np.asarray(jax.device_get(cur.lower_hidden)), h_t0)
        np.testing.assert_array_equal(np.asarray(jax.device_get(cur.last_lower_action)), act_t0)

    # Tick 6 (6 % 6 == 0): L1 updates again.
    st_after_t6, _ = jitted_step(jax.random.PRNGKey(77), cur, cmd_act, map_spec.tables)
    h_t6 = np.asarray(jax.device_get(st_after_t6.lower_hidden))
    assert float(np.max(np.abs(h_t6 - h_t0))) > 1e-5
