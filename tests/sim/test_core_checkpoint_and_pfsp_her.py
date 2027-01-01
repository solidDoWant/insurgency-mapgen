"""Tests for unified-core checkpoint save/resume/load and real PFSP & HER training wiring."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen import cli
from mapgen.sim.core import (
    CHECKPOINT_SCHEMA_VERSION,
    FLAT_ACTION_DIM,
    META_NAME,
    OBS_LAYOUT_VERSION,
    WEIGHTS_NAME,
    CoreTrainConfig,
    CoreTrainResult,
    build_obs,
    compute_checkpoint_digest,
    decode_flat_action,
    default_training_map_spec,
    extract_commander_obs,
    load_core_checkpoint,
    load_core_policy,
    make_level0_env_from_map_spec,
    save_core_checkpoint,
    train_level0_core,
)
from mapgen.sim.core.adapters import _extract_commander_obs
from mapgen.sim.core.bvh import build_sight_bvh
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import TEAM_SECURITY
from mapgen.sim.core.step import _build_obs
from mapgen.sim.core.train_runner import (
    STAGES_NAME,
    STAGES_SCHEMA_VERSION,
    _build_pfsp_env,
    _clone_tree,
    _compute_single_map_digest,
    update_pfsp_win_rate,
)
from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    PRNGKey,
    StepOut,
    make_step_out,
)
from mapgen.sim.heartbeat import HEARTBEAT_NAME
from mapgen.sim.heartbeat import SCHEMA as HEARTBEAT_SCHEMA
from mapgen.sim.rl_norm import init_running_stats
from mapgen.sim.rl_trainer_core import (
    RecurrentActorCritic,
    RecurrentPolicyState,
    TrainerConfig,
    init_train_state,
    make_train_step,
)


def _make_sparse_goal_env(
    *,
    batch_size: int = 4,
    obs_dim: int = 4,
    action_dim: int = 2,
    max_steps: int = 6,
) -> tuple[EnvSpec, Any, Any, jax.Array]:
    """Build a minimal sparse-reward goal env emitting explicit achieved/desired goals in info."""
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32, low=-5.0, high=5.0),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=max_steps,
    )
    unreachable_goal = jnp.full((batch_size, 2), 100.0, dtype=jnp.float32)

    def reset_fn(key: PRNGKey, params: jax.Array) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        del params
        pos = jax.random.uniform(key, (batch_size, 2), minval=-0.2, maxval=0.2, dtype=jnp.float32)
        step = jnp.zeros((batch_size,), dtype=jnp.int32)
        obs = jnp.pad(pos, ((0, 0), (0, obs_dim - 2)))
        return (pos, step), obs

    def step_fn(
        key: PRNGKey,
        state: tuple[jax.Array, jax.Array],
        action: jax.Array,
        params: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array], StepOut]:
        del key, params
        pos, step = state
        next_pos = pos + 0.1 * action
        next_step = step + jnp.int32(1)
        obs = jnp.pad(next_pos, ((0, 0), (0, obs_dim - 2)))
        # Original reward is strictly 0 because unreachable_goal is far away.
        reward = jnp.zeros((batch_size,), dtype=jnp.float32)
        terminated = jnp.zeros((batch_size,), dtype=jnp.bool_)
        truncated = next_step >= jnp.int32(max_steps)
        info = {
            "achieved_goal": next_pos,
            "desired_goal": unreachable_goal,
            "final_obs": obs,
        }
        return (next_pos, next_step), make_step_out(
            obs=obs, reward=reward, terminated=terminated, truncated=truncated, info=info
        )

    return spec, reset_fn, step_fn, jnp.zeros((), dtype=jnp.float32)


def _assert_trees_equal(actual: Any, expected: Any, *, label: str) -> None:
    """Assert exact bit-level equality for every JAX array leaf in two matching PyTrees."""
    a_leaves, a_def = jax.tree_util.tree_flatten(actual)
    e_leaves, e_def = jax.tree_util.tree_flatten(expected)
    assert a_def == e_def, f"{label}: treedef mismatch"
    for idx, (a, e) in enumerate(zip(a_leaves, e_leaves, strict=True)):
        if isinstance(a, jax.Array) and isinstance(e, jax.Array):
            if jnp.issubdtype(a.dtype, jax.dtypes.prng_key):
                np.testing.assert_array_equal(
                    np.asarray(jax.random.key_data(a)),
                    np.asarray(jax.random.key_data(e)),
                    err_msg=f"{label}: key leaf {idx} mismatch",
                )
            else:
                np.testing.assert_array_equal(
                    np.asarray(a),
                    np.asarray(e),
                    err_msg=f"{label}: leaf {idx} mismatch",
                )
        else:
            assert a == e, f"{label}: scalar leaf {idx} mismatch ({a!r} != {e!r})"


def _short_timeout_map_spec(*, num_agents: int = 4, num_rays: int = 8, round_time_ticks: int = 4) -> MapSpec:
    """Build a synthetic walkable arena whose round clock expires quickly to produce real outcomes."""
    base = default_training_map_spec(num_agents=num_agents, num_rays=num_rays, enable_rays=True)
    short_rules = ObjectiveRules(
        num_stages=1,
        stage_is_cache=(False,),
        attacking_team=TEAM_SECURITY,
        round_time_ticks=round_time_ticks,
    )
    return base._replace(rules=short_rules)


def test_save_load_checkpoint_bit_identical_roundtrip(tmp_path: Path) -> None:
    """Checkpoint round-trip restores bit-identical params, obs_norm, popart, opt_state, key, and step."""
    spec, reset_fn, step_fn, env_params = _make_sparse_goal_env()
    cfg = TrainerConfig(
        horizon=4, hidden_dim=16, num_minibatches=2, num_epochs=2, use_obs_norm=True, value_mode="popart"
    )
    train_step = make_train_step(spec, step_fn, reset_fn, env_params, cfg, auto_reset=True)
    state = init_train_state(jax.random.key(0), spec, reset_fn, env_params, cfg)
    trained_state, _ = train_step(jax.random.key(1), state)
    # Snapshot before saving since future donated steps may free buffers.
    saved_params = _clone_tree(trained_state.params)
    saved_obs = _clone_tree(trained_state.obs_stats)
    saved_popart = _clone_tree(trained_state.popart_state)
    saved_opt = _clone_tree(trained_state.opt_state)
    saved_key = jax.random.key(42)

    ckpt_dir = tmp_path / "ckpt_step_000001"
    out = save_core_checkpoint(
        ckpt_dir,
        trained_state,
        level="level0",
        obs_dim=4,
        action_dim=2,
        config=cfg,
        step=int(trained_state.step),
        prng_key=saved_key,
        extra_meta={"tag": "unit_test"},
    )
    assert out == ckpt_dir
    assert (ckpt_dir / WEIGHTS_NAME).is_file()
    assert (ckpt_dir / META_NAME).is_file()

    meta = json.loads((ckpt_dir / META_NAME).read_text(encoding="utf-8"))
    assert meta["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert meta["level"] == "level0"
    assert meta["step"] == 1
    assert meta["obs_dim"] == 4
    assert meta["action_dim"] == 2
    assert meta["extra_meta"] == {"tag": "unit_test"}

    # Ensure archive contains zero pickled objects.
    with np.load(ckpt_dir / WEIGHTS_NAME, allow_pickle=False) as archive:
        assert len(archive.files) > 0

    fresh_template = init_train_state(jax.random.key(99), spec, reset_fn, env_params, cfg)
    loaded = load_core_checkpoint(ckpt_dir, fresh_template)
    assert loaded.step == 1
    assert int(loaded.train_state.step) == 1
    _assert_trees_equal(loaded.train_state.params, saved_params, label="params")
    _assert_trees_equal(loaded.train_state.obs_stats, saved_obs, label="obs_stats")
    _assert_trees_equal(loaded.train_state.popart_state, saved_popart, label="popart_state")
    _assert_trees_equal(loaded.train_state.opt_state, saved_opt, label="opt_state")
    _assert_trees_equal(loaded.prng_key, saved_key, label="prng_key")

    # Restored state must own distinct buffers so donated train_step executes immediately.
    ptrs = [leaf.unsafe_buffer_pointer() for leaf in jax.tree.leaves(loaded.train_state) if isinstance(leaf, jax.Array)]
    assert len(ptrs) == len(set(ptrs))
    resumed_state, resumed_metrics = train_step(jax.random.key(2), loaded.train_state)
    assert int(resumed_state.step) == 2
    assert all(bool(jnp.isfinite(v)) for v in resumed_metrics.values())


@pytest.mark.parametrize("action_dist", ["tanh_gaussian", "beta"])
def test_load_core_policy_matches_in_memory_inference(tmp_path: Path, action_dist: str) -> None:
    """Standalone load_core_policy matches in-memory RecurrentActorCritic outputs including obs_norm."""
    spec, reset_fn, step_fn, env_params = _make_sparse_goal_env()
    cfg = TrainerConfig(
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        action_dist=cast(Any, action_dist),
        use_obs_norm=True,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    train_step = make_train_step(spec, step_fn, reset_fn, env_params, cfg, auto_reset=True)
    state = init_train_state(jax.random.key(5), spec, reset_fn, env_params, cfg)
    state, _ = train_step(jax.random.key(6), state)
    assert float(state.obs_stats.count) > 0.0

    ckpt_dir = tmp_path / f"policy_{action_dist}"
    save_core_checkpoint(
        ckpt_dir,
        state,
        level="level0",
        obs_dim=4,
        action_dim=2,
        config=cfg,
        step=int(state.step),
        prng_key=jax.random.key(7),
    )

    loaded = load_core_policy(ckpt_dir)
    _assert_trees_equal(loaded.params, state.params, label="policy_params")
    _assert_trees_equal(loaded.obs_norm, state.obs_stats, label="policy_obs_norm")
    _assert_trees_equal(loaded.popart_state, state.popart_state, label="policy_popart")

    test_obs = jnp.asarray([[0.5, -0.3, 1.2, -0.7], [-1.0, 0.4, 0.0, 0.8]], dtype=jnp.float32)
    test_hidden = jax.random.normal(jax.random.key(8), (2, 16), dtype=jnp.float32)
    test_done = jnp.asarray([False, True], dtype=jnp.bool_)
    sample_key = jax.random.key(9)

    # In-memory reference forward pass.
    normed = model._norm_obs(test_obs, state.obs_stats)
    ref_next_h, ref_feat = model.gru_step(state.params.gru, test_hidden, model.encode(state.params, normed), test_done)
    ref_raw = (ref_feat @ state.params.pi_w + state.params.pi_b).astype(jnp.float32)
    ref_act, _, _ = model.step(
        sample_key,
        (state.params, state.obs_stats, state.popart_state),
        RecurrentPolicyState(test_hidden, test_done),
        test_obs,
    )

    # Batched deterministic check (verifies raw logits/means & hidden state).
    det_act, next_h, pi_raw = loaded.act_fn(test_obs, test_hidden, prev_done=test_done, deterministic=True)
    np.testing.assert_allclose(np.asarray(pi_raw), np.asarray(ref_raw), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(next_h), np.asarray(ref_next_h), atol=1e-6, rtol=1e-6)
    if action_dist == "tanh_gaussian":
        np.testing.assert_allclose(np.asarray(det_act), np.asarray(jnp.tanh(ref_raw)), atol=1e-6, rtol=1e-6)
    else:
        a_raw, b_raw = jnp.split(ref_raw, 2, axis=-1)
        alpha = jax.nn.softplus(a_raw) + 1.0
        beta = jax.nn.softplus(b_raw) + 1.0
        expected_det = 2.0 * (alpha / (alpha + beta)) - 1.0
        np.testing.assert_allclose(np.asarray(det_act), np.asarray(expected_det), atol=1e-6, rtol=1e-6)
        assert np.all((np.asarray(det_act) >= -1.0) & (np.asarray(det_act) <= 1.0))

    # Batched stochastic check with identical PRNG key.
    stoch_act, stoch_h, stoch_raw = loaded.act_fn(
        test_obs, test_hidden, key=sample_key, prev_done=test_done, deterministic=False
    )
    np.testing.assert_allclose(np.asarray(stoch_raw), np.asarray(ref_raw), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(stoch_h), np.asarray(ref_next_h), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(stoch_act), np.asarray(ref_act), atol=1e-6, rtol=1e-6)

    # Unbatched single-observation check.
    single_act, single_h, single_raw = loaded.act_fn(test_obs[0], test_hidden[0], prev_done=test_done[0])
    assert single_act.shape == (2,)
    assert single_h.shape == (16,)
    np.testing.assert_allclose(np.asarray(single_raw), np.asarray(pi_raw[0]), atol=1e-6, rtol=1e-6)


def test_checkpoint_atomic_overwrite_and_schema_validation(tmp_path: Path) -> None:
    """Overwriting an existing checkpoint directory leaves no stray temp dirs and rejects bad schema versions."""
    spec, reset_fn, _, env_params = _make_sparse_goal_env()
    cfg = TrainerConfig(horizon=4, hidden_dim=8, num_minibatches=2, num_epochs=1)
    state = init_train_state(jax.random.key(0), spec, reset_fn, env_params, cfg)

    latest = tmp_path / "latest"
    save_core_checkpoint(
        latest, state, level="level0", obs_dim=4, action_dim=2, config=cfg, step=1, prng_key=jax.random.key(1)
    )
    save_core_checkpoint(
        latest, state, level="level0", obs_dim=4, action_dim=2, config=cfg, step=2, prng_key=jax.random.key(2)
    )
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "latest"]
    assert leftovers == []
    assert load_core_policy(latest).meta["step"] == 2

    meta_path = latest / META_NAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["schema_version"] = 999
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_core_policy(latest)


def test_train_runner_periodic_checkpoints_and_resume(tmp_path: Path) -> None:
    """train_level0_core saves step checkpoints + latest, and resume_from continues step count and updates weights."""
    run1_dir = tmp_path / "run1"
    cfg1 = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        checkpoint_every=1,
        seed=13,
    )
    res1 = train_level0_core(None, run1_dir, cfg1)
    assert res1.steps_completed == 2
    assert res1.checkpoint_path == run1_dir / "checkpoints" / "latest"
    assert (run1_dir / "checkpoints" / "step_000001" / META_NAME).is_file()
    assert (run1_dir / "checkpoints" / "step_000002" / META_NAME).is_file()
    assert (run1_dir / "checkpoints" / "latest" / META_NAME).is_file()

    pol1 = load_core_policy(res1.checkpoint_path)
    assert pol1.meta["step"] == 2

    run2_dir = tmp_path / "run2"
    cfg2 = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        checkpoint_every=1,
        resume_from=res1.checkpoint_path,
        seed=99,
    )
    res2 = train_level0_core(None, run2_dir, cfg2)
    assert res2.steps_completed == 4
    assert res2.checkpoint_path == run2_dir / "checkpoints" / "latest"
    assert (run2_dir / "checkpoints" / "step_000003" / META_NAME).is_file()
    assert (run2_dir / "checkpoints" / "step_000004" / META_NAME).is_file()

    rows = [json.loads(line) for line in res2.metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["step"] for r in rows] == [3.0, 4.0]

    pol2 = load_core_policy(res2.checkpoint_path)
    assert pol2.meta["step"] == 4
    weight_diff = float(jnp.max(jnp.abs(pol2.params.enc_w1 - pol1.params.enc_w1)))
    assert weight_diff > 0.0, "Resumed training should update policy weights"


def test_cli_sim_train_resume_flag_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`mapgen sim train --resume <dir>` forwards resume_from into CoreTrainConfig."""
    captured: list[CoreTrainConfig] = []

    def _fake_train(maps: Any, run_dir: Path, cfg: CoreTrainConfig) -> CoreTrainResult:
        del maps
        captured.append(cfg)
        return CoreTrainResult(
            level="level0",
            run_dir=run_dir,
            steps_completed=1,
            final_metrics={},
            run_info_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            elapsed_seconds=0.01,
            checkpoint_path=run_dir / "checkpoints" / "latest",
        )

    from mapgen.sim.core import train_runner  # noqa: PLC0415

    monkeypatch.setattr(train_runner, "train_level0_core", _fake_train)
    monkeypatch.setattr(cli, "_require_checks", lambda run_dir, curriculum: None)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("seed: 1\nppo_iterations: 2\nrollout_episodes: 2\n", encoding="utf-8")
    resume_dir = tmp_path / "prev_ckpt"
    resume_dir.mkdir()

    rc = cli.main(
        [
            "sim",
            "train",
            "--config",
            str(cfg_path),
            "--run-dir",
            str(tmp_path / "out"),
            "--resume",
            str(resume_dir),
        ]
    )
    assert rc == 0
    assert len(captured) == 1
    assert captured[0].resume_from == resume_dir


def test_use_her_changes_ppo_loss_and_params_on_sparse_env() -> None:
    """HER relabeling feeds into GAE and PPO, changing loss and updated weights on sparse-reward trajectories."""
    spec, reset_fn, step_fn, env_params = _make_sparse_goal_env(batch_size=4, max_steps=6)
    cfg = TrainerConfig(
        horizon=6,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=2,
        learning_rate=1e-2,
        value_mode="popart",
    )
    init_state = init_train_state(jax.random.key(10), spec, reset_fn, env_params, cfg)
    state_no_her = _clone_tree(init_state)
    state_her = _clone_tree(init_state)

    step_no_her = make_train_step(spec, step_fn, reset_fn, env_params, cfg, auto_reset=True, use_her=False)
    step_her = make_train_step(
        spec,
        step_fn,
        reset_fn,
        env_params,
        cfg,
        auto_reset=True,
        use_her=True,
        her_strategy="future",
        her_relabel_prob=1.0,
        her_goal_tolerance=0.5,
    )

    out_no_her, m_no_her = step_no_her(jax.random.key(11), state_no_her)
    out_her, m_her = step_her(jax.random.key(11), state_her)

    assert "her_relabeled_frac" not in m_no_her
    assert float(m_no_her["mean_reward"]) == 0.0
    assert float(m_her["her_relabeled_frac"]) > 0.0
    assert float(m_her["her_mean_reward"]) > 0.0
    assert abs(float(m_her["value_loss"]) - float(m_no_her["value_loss"])) > 1e-4

    v_w_diff = float(jnp.max(jnp.abs(out_her.params.v_w - out_no_her.params.v_w)))
    pi_w_diff = float(jnp.max(jnp.abs(out_her.params.pi_w - out_no_her.params.pi_w)))
    assert v_w_diff > 1e-5
    assert pi_w_diff > 1e-5


def test_update_pfsp_win_rate_ema() -> None:
    """EMA win-rate updater moves scores away from 0.5 based on actual completed outcomes."""
    rates = jnp.full((3,), 0.5, dtype=jnp.float32)
    # Zero episodes leaves rate unchanged.
    assert float(update_pfsp_win_rate(rates, 0, 0.0, 0.0)[0]) == pytest.approx(0.5)
    # Loss shifts downward; win shifts upward.
    rates = update_pfsp_win_rate(rates, 0, 0.0, 4.0, ema_alpha=0.25)
    rates = update_pfsp_win_rate(rates, 1, 4.0, 4.0, ema_alpha=0.25)
    assert float(rates[0]) == pytest.approx(0.375)
    assert float(rates[1]) == pytest.approx(0.625)
    assert float(rates[2]) == pytest.approx(0.5)


def test_pfsp_populates_pool_updates_win_rates_and_runs_learned_opponents(tmp_path: Path) -> None:
    """PFSP populates a bounded snapshot pool, updates win rates from real terminations, and selects opponents."""
    map_spec = _short_timeout_map_spec(num_agents=4, num_rays=8, round_time_ticks=4)
    run_dir = tmp_path / "pfsp_run"
    cfg = CoreTrainConfig(
        iterations=5,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        use_pfsp=True,
        pfsp_pool_size=3,
        pfsp_mode="hard",
        checkpoint_every=5,
        seed=21,
    )
    res = train_level0_core(map_spec, run_dir, cfg)
    rows = [json.loads(line) for line in res.metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 5

    # Pool grows from scripted slot 0 up to pfsp_pool_size.
    assert rows[0]["pfsp_pool_size"] == 1.0
    assert rows[-1]["pfsp_pool_size"] == 3.0

    # Real round terminations occur so win rates leave constant 0.5.
    assert any(r["pfsp_episodes"] > 0.0 for r in rows)
    assert any(abs(r["pfsp_opponent_win_rate"] - 0.5) > 1e-4 for r in rows)

    # All logged opponent indices remain strictly inside active pool bounds.
    for row in rows:
        assert 0.0 <= row["pfsp_opponent_idx"] < row["pfsp_pool_size"]


def test_pfsp_env_switches_between_scripted_and_learned_opponent() -> None:
    """Setting use_learned_opp=True genuinely switches non-controlled agents from scripted to learned policy."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    cfg = CoreTrainConfig(batch_size=2, horizon=4, hidden_dim=16, num_agents=4, num_rays=8)
    rl_cfg = cfg.to_rl_trainer_config()
    probe_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(1,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=cfg.batch_size,
        num_agents=1,
        max_episode_steps=16,
    )
    del probe_spec
    # Build once via non-PFSP path to obtain exact compact L0 obs width for the opponent parameter tree.
    from mapgen.sim.core.step import l0_obs_dim  # noqa: PLC0415

    full_obs_dim = l0_obs_dim(map_spec.config.caps)
    rl_cfg = cfg.to_rl_trainer_config(level="level0", obs_width=full_obs_dim)
    env_spec_tmp = EnvSpec(
        obs_spec=ArraySpec(shape=(full_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=cfg.batch_size,
        num_agents=1,
        max_episode_steps=16,
    )
    model = RecurrentActorCritic.from_spec(env_spec_tmp, rl_cfg)
    opp_params = model.init_params(jax.random.key(77))
    # Bias pi_b strongly toward +x/-y movement so learned output diverges cleanly from scripted policy.
    opp_params = opp_params._replace(pi_b=jnp.full_like(opp_params.pi_b, 2.5))
    opp_stats = init_running_stats((full_obs_dim,))

    _, reset_fn, step_fn = _build_pfsp_env(
        "level0",
        map_spec,
        cfg,
        stride=1,
        rl_cfg=rl_cfg,
        init_opp_params=opp_params,
        init_opp_obs_stats=opp_stats,
        track_pickups=False,
    )

    k_rst, k_step = jax.random.split(jax.random.key(3))
    base_carry, _ = reset_fn(k_rst, map_spec.tables)
    zero_act = jnp.zeros((cfg.batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)

    carry_scripted = base_carry._replace(use_learned_opp=jnp.bool_(False))
    carry_learned = base_carry._replace(use_learned_opp=jnp.bool_(True))

    next_scripted, _ = step_fn(k_step, carry_scripted, zero_act, map_spec.tables)
    next_learned, _ = step_fn(k_step, carry_learned, zero_act, map_spec.tables)

    vel_scripted = np.asarray(next_scripted.env_state.agents.vel[:, 1:, :2], dtype=np.float32)
    vel_learned = np.asarray(next_learned.env_state.agents.vel[:, 1:, :2], dtype=np.float32)
    assert np.all(np.isfinite(vel_learned))
    assert float(np.max(np.abs(vel_learned - vel_scripted))) > 1e-2


def test_checkpoint_and_train_runner_ast_constraints() -> None:
    """New/updated core modules avoid while_loop, lax.cond, 64-bit dtypes, enable_x64, and nested jit."""
    repo_root = Path(__file__).resolve().parents[2]
    targets = [
        repo_root / "src" / "mapgen" / "sim" / "core" / "checkpoint.py",
        repo_root / "src" / "mapgen" / "sim" / "core" / "train_runner.py",
        repo_root / "src" / "mapgen" / "sim" / "core" / "train_runner_config.py",
        repo_root / "src" / "mapgen" / "sim" / "core" / "train_runner_pfsp.py",
        repo_root / "src" / "mapgen" / "sim" / "core" / "train_runner_loop.py",
    ]
    forbidden_attrs = {"while_loop", "cond", "float64", "int64", "enable_x64"}
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, (
                    f"Forbidden attribute {node.attr!r} in {path.name}:{node.lineno}"
                )
            elif isinstance(node, ast.Name):
                assert node.id not in {"float64", "int64"}, f"Forbidden name {node.id!r} in {path.name}:{node.lineno}"


def test_public_loader_hooks_and_aliases() -> None:
    """Public observation builder hooks and layout version are exported with private aliases preserved."""
    assert isinstance(OBS_LAYOUT_VERSION, int)
    assert OBS_LAYOUT_VERSION >= 1
    assert build_obs is _build_obs
    assert extract_commander_obs is _extract_commander_obs


def test_beta_actions_scale_to_signed_unit_interval_and_preserve_ppo_density(tmp_path: Path) -> None:
    """Beta policies on [-1, 1] emit negative actions when u < 0.5 during rollout and checkpoint inference."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    spec, reset_fn, step_fn = make_level0_env_from_map_spec(map_spec, batch_size=2, controlled_agent=0)
    cfg = TrainerConfig(
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        action_dist="beta",
        use_obs_norm=False,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    assert model.beta_signed is True
    params = model.init_params(jax.random.key(101))
    # Bias alpha near 1 and beta high so beta samples concentrate well below 0.5.
    low_alpha_high_beta = jnp.concatenate(
        [jnp.full((FLAT_ACTION_DIM,), -6.0), jnp.full((FLAT_ACTION_DIM,), 20.0)],
        axis=0,
    ).astype(jnp.float32)
    params = params._replace(
        pi_w=jnp.zeros_like(params.pi_w),
        pi_b=low_alpha_high_beta,
    )
    obs_norm = init_running_stats(cast(ArraySpec, spec.obs_spec).shape)
    state = init_train_state(jax.random.key(102), spec, reset_fn, map_spec.tables, cfg)
    state = state._replace(params=params, obs_stats=obs_norm)

    # Rollout path: model.step yields negative actions and decode_flat_action preserves negative yaw/move.
    obs = state.carry.obs
    hidden = jnp.zeros((2, cfg.hidden_dim), dtype=jnp.float32)
    done = jnp.zeros((2,), dtype=jnp.bool_)
    rollout_act, _, aux = model.step(
        jax.random.key(103),
        (params, obs_norm, state.popart_state),
        RecurrentPolicyState(hidden, done),
        obs,
    )
    assert np.all((np.asarray(rollout_act) >= -1.0) & (np.asarray(rollout_act) < 0.0))
    decoded = decode_flat_action(rollout_act, batch_size=2, num_agents=4, controlled_agent=0)
    assert float(jnp.max(decoded.move.move_xy[:, 0, 1])) < 0.0
    assert float(jnp.max(decoded.move.yaw_delta[:, 0])) < 0.0

    # PPO log_prob consistency: eval_sequence matches rollout log_prob exactly at step 0.
    eval_lp, _, eval_ent = model.eval_sequence(
        params,
        hidden,
        obs[None, ...],
        rollout_act[None, ...],
        done[None, ...],
    )
    np.testing.assert_allclose(np.asarray(eval_lp[0]), np.asarray(aux["log_prob"]), atol=1e-6, rtol=1e-6)
    assert bool(jnp.all(jnp.isfinite(eval_ent)))

    # Signed Beta density over [-1, 1] integrates to 1.0 on a 1D probe env.
    one_d_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(4,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(1,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=1,
        num_agents=1,
        max_episode_steps=4,
    )
    one_d_model = RecurrentActorCritic.from_spec(one_d_spec, cfg)
    one_d_params = one_d_model.init_params(jax.random.key(104))
    grid = jnp.linspace(-0.998, 0.998, 8001, dtype=jnp.float32)
    h1 = jnp.zeros((1, cfg.hidden_dim), dtype=jnp.float32)
    o1 = jnp.zeros((1, 4), dtype=jnp.float32)
    d1 = jnp.zeros((1,), dtype=jnp.bool_)
    lps = jax.vmap(
        lambda a: one_d_model.eval_sequence(one_d_params, h1, o1[None, ...], a.reshape((1, 1, 1)), d1[None, ...])[0][
            0, 0
        ]
    )(grid)
    integral = float(np.trapezoid(np.exp(np.asarray(lps)), np.asarray(grid)))
    assert integral == pytest.approx(1.0, abs=3e-3)

    # Checkpoint inference path: load_core_policy returns negative actions for both deterministic & stochastic.
    ckpt_dir = tmp_path / "beta_signed_policy"
    save_core_checkpoint(
        ckpt_dir,
        state,
        level="level0",
        obs_dim=int(cast(ArraySpec, spec.obs_spec).shape[0]),
        action_dim=FLAT_ACTION_DIM,
        config=cfg,
        step=1,
        prng_key=jax.random.key(105),
    )
    loaded = load_core_policy(ckpt_dir)
    det_act, _, _ = loaded.act_fn(obs, hidden, prev_done=done, deterministic=True)
    stoch_act, _, _ = loaded.act_fn(obs, hidden, key=jax.random.key(103), prev_done=done, deterministic=False)
    assert np.all((np.asarray(det_act) >= -1.0) & (np.asarray(det_act) < 0.0))
    np.testing.assert_allclose(np.asarray(stoch_act), np.asarray(rollout_act), atol=1e-6, rtol=1e-6)

    # Stepping the core env with rollout_act produces finite updated state.
    next_state, _ = step_fn(jax.random.key(106), state.carry.env_state, rollout_act, map_spec.tables)
    assert bool(jnp.all(jnp.isfinite(next_state.agents.pos)))


def test_train_core_populates_checkpoint_extra_meta(tmp_path: Path) -> None:
    """_train_core populates checkpoint extra_meta with loader compatibility fields and deterministic digest."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    map_spec = map_spec._replace(origin_xy=jnp.asarray([128.0, -64.0], dtype=jnp.float32))
    cfg = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=1,
        max_ticks=50,
        checkpoint_every=1,
        seed=17,
    )
    res1 = train_level0_core(map_spec, tmp_path / "run_a", cfg)
    res2 = train_level0_core(map_spec, tmp_path / "run_b", cfg)
    assert res1.checkpoint_path is not None
    assert res2.checkpoint_path is not None

    meta_latest = load_core_policy(res1.checkpoint_path).meta
    meta_periodic = load_core_policy(tmp_path / "run_a" / "checkpoints" / "step_000001").meta
    meta_repeat = load_core_policy(res2.checkpoint_path).meta

    extra = meta_latest["extra_meta"]
    assert extra == meta_periodic["extra_meta"]
    assert extra["obs_layout_version"] == OBS_LAYOUT_VERSION
    assert extra["maps"] == [map_spec.map_name]
    assert isinstance(extra["map_digest"], str)
    assert len(extra["map_digest"]) == 64
    assert extra["map_digest"] == meta_repeat["extra_meta"]["map_digest"]
    expected_single_digest = _compute_single_map_digest(map_spec)
    assert extra["map_digests"] == {map_spec.map_name: expected_single_digest}
    assert extra["map_digest"] == expected_single_digest
    assert extra["lower_checkpoint_digest"] is None
    assert extra["l0_checkpoint_digest"] is None
    assert extra["origin"] == [128.0, -64.0]
    assert extra["stride"] == 1
    assert extra["max_ticks"] == 50
    assert extra["dt"] == pytest.approx(float(map_spec.config.dt))
    assert extra["caps"] == {
        "areas": int(map_spec.config.caps.areas),
        "edges": int(map_spec.config.caps.edges),
        "agents": int(map_spec.config.caps.agents),
        "rays": int(map_spec.config.caps.rays),
    }
    assert extra["team"] == int(map_spec.rules.attacking_team)

    run_info = json.loads(res1.run_info_path.read_text(encoding="utf-8"))
    assert run_info["map_digests"] == {map_spec.map_name: expected_single_digest}
    assert run_info["lower_checkpoint_digest"] is None
    assert run_info["l0_checkpoint_digest"] is None


def test_compute_checkpoint_digest_and_multi_map_digests_and_live_status(tmp_path: Path) -> None:
    """Checkpoint digest changes on metadata/weight edits; multi-map runs emit per-map digests, stages, heartbeat."""
    map_a = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)._replace(map_name="arena_a")
    map_b = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)._replace(
        map_name="arena_b",
        origin_xy=jnp.asarray([64.0, 32.0], dtype=jnp.float32),
    )
    run_dir = tmp_path / "multimap_run"
    cfg = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        seed=23,
    )
    res = train_level0_core([map_a, map_b], run_dir, cfg)
    assert res.checkpoint_path is not None

    digest_a = _compute_single_map_digest(map_a)
    digest_b = _compute_single_map_digest(map_b)
    assert digest_a != digest_b

    meta = load_core_policy(res.checkpoint_path).meta
    extra = meta["extra_meta"]
    assert extra["maps"] == ["arena_a", "arena_b"]
    assert extra["map_digests"] == {"arena_a": digest_a, "arena_b": digest_b}
    assert len(extra["map_digest"]) == 64

    # Live dashboard status files emitted atomically in run_dir.
    stages_doc = json.loads((run_dir / STAGES_NAME).read_text(encoding="utf-8"))
    assert stages_doc["schema"] == STAGES_SCHEMA_VERSION
    assert stages_doc["current"] == "level0"
    assert stages_doc["step"] == 2
    assert stages_doc["stages"]["level0"]["state"] == "passed"

    beat_doc = json.loads((run_dir / HEARTBEAT_NAME).read_text(encoding="utf-8"))
    assert beat_doc["schema"] == HEARTBEAT_SCHEMA
    assert beat_doc["state"] == "stopped"
    assert beat_doc["reason"] == "finished"
    assert beat_doc["step"] == 2

    # compute_checkpoint_digest is deterministic and sensitive to meta.json and weights.npz edits.
    d1 = compute_checkpoint_digest(res.checkpoint_path)
    d2 = compute_checkpoint_digest(res.checkpoint_path)
    assert len(d1) == 64
    assert d1 == d2

    meta_path = res.checkpoint_path / META_NAME
    original_meta_text = meta_path.read_text(encoding="utf-8")
    edited_meta = json.loads(original_meta_text)
    edited_meta["step"] = 999
    meta_path.write_text(json.dumps(edited_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert compute_checkpoint_digest(res.checkpoint_path) != d1
    meta_path.write_text(original_meta_text, encoding="utf-8")
    assert compute_checkpoint_digest(res.checkpoint_path) == d1

    weights_path = res.checkpoint_path / WEIGHTS_NAME
    weights_path.write_bytes(weights_path.read_bytes() + b"\x00")
    assert compute_checkpoint_digest(res.checkpoint_path) != d1


def test_single_map_digest_invariant_to_sight_bvh_triangle_order() -> None:
    """Map digest is invariant to sight BVH triangle ordering, sensitive to edits, and fast."""
    base_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    rng = np.random.default_rng(12345)

    # Construct triangles with tied centroids across a grid so np.argpartition splits depend on input order.
    num_tris = 128
    centers = np.stack(
        [
            (np.arange(num_tris) % 4).astype(np.float32) * 100.0,
            ((np.arange(num_tris) // 4) % 4).astype(np.float32) * 100.0,
            np.zeros(num_tris, dtype=np.float32),
        ],
        axis=1,
    )
    d1 = rng.uniform(1.0, 25.0, size=(num_tris, 3)).astype(np.float32)
    d2 = rng.uniform(-25.0, -1.0, size=(num_tris, 3)).astype(np.float32)
    # Place vertices symmetrically around each cell center so triangles in the same cell share a centroid.
    v0 = centers - (d1 + d2) / np.float32(3.0)
    v1 = v0 + d1
    v2 = v0 + d2
    verts = np.concatenate([v0, v1, v2], axis=0)
    faces = np.stack(
        [
            np.arange(num_tris, dtype=np.int64),
            np.arange(num_tris, 2 * num_tris, dtype=np.int64),
            np.arange(2 * num_tris, 3 * num_tris, dtype=np.int64),
        ],
        axis=1,
    )

    perm = rng.permutation(num_tris)
    bvh_a = build_sight_bvh(verts, faces)
    bvh_b = build_sight_bvh(verts, faces[perm])
    # Confirm the two BVHs genuinely differ in raw leaf ordering.
    assert not np.array_equal(np.asarray(bvh_a.leaf_v0), np.asarray(bvh_b.leaf_v0))

    spec_a = base_spec._replace(tables=base_spec.tables._replace(sight_bvh=bvh_a))
    spec_b = base_spec._replace(tables=base_spec.tables._replace(sight_bvh=bvh_b))
    digest_a = _compute_single_map_digest(spec_a)
    digest_b = _compute_single_map_digest(spec_b)
    assert digest_a == digest_b

    # Modifying any single triangle coordinate must change the digest.
    verts_edited = verts.copy()
    verts_edited[0, 1] += np.float32(0.125)
    bvh_edited = build_sight_bvh(verts_edited, faces)
    spec_edited = base_spec._replace(tables=base_spec.tables._replace(sight_bvh=bvh_edited))
    assert _compute_single_map_digest(spec_edited) != digest_a

    # Empty BVH is handled cleanly and differs from having no BVH.
    empty_bvh = build_sight_bvh(np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int64))
    spec_empty = base_spec._replace(tables=base_spec.tables._replace(sight_bvh=empty_bvh))
    assert _compute_single_map_digest(spec_empty) != _compute_single_map_digest(base_spec)

    # Realistic triangle count (20k triangles) hashes quickly.
    large_n = 20_000
    lv0 = rng.uniform(-2000.0, 2000.0, size=(large_n, 3)).astype(np.float32)
    lv1 = lv0 + rng.uniform(1.0, 50.0, size=(large_n, 3)).astype(np.float32)
    lv2 = lv0 + rng.uniform(-50.0, -1.0, size=(large_n, 3)).astype(np.float32)
    large_verts = np.concatenate([lv0, lv1, lv2], axis=0)
    large_faces = np.stack(
        [
            np.arange(large_n, dtype=np.int64),
            np.arange(large_n, 2 * large_n, dtype=np.int64),
            np.arange(2 * large_n, 3 * large_n, dtype=np.int64),
        ],
        axis=1,
    )
    large_bvh = build_sight_bvh(large_verts, large_faces)
    spec_large = base_spec._replace(tables=base_spec.tables._replace(sight_bvh=large_bvh))
    # Materialize any lazy device buffers before timing the digest.
    jax.block_until_ready(spec_large.tables.sight_bvh)
    t0 = time.perf_counter()
    large_digest = _compute_single_map_digest(spec_large)
    elapsed = time.perf_counter() - t0
    assert len(large_digest) == 64
    assert elapsed < 0.1, f"20k-triangle map digest took {elapsed:.3f}s (expected < 0.1s)"


def test_batched_device_get_and_async_checkpoint_writer_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """save_core_checkpoint uses one batched jax.device_get; AsyncCheckpointWriter matches sync output and flushes."""
    from mapgen.sim.core.checkpoint import AsyncCheckpointWriter  # noqa: PLC0415

    spec, reset_fn, step_fn, env_params = _make_sparse_goal_env()
    cfg = TrainerConfig(
        horizon=4, hidden_dim=16, num_minibatches=2, num_epochs=1, use_obs_norm=True, value_mode="popart"
    )
    train_step = make_train_step(spec, step_fn, reset_fn, env_params, cfg, auto_reset=True)
    state = init_train_state(jax.random.key(0), spec, reset_fn, env_params, cfg)
    trained_state, _ = train_step(jax.random.key(1), state)
    prng_key = jax.random.key(55)

    device_get_calls = 0
    orig_device_get = jax.device_get

    def _counting_device_get(x: Any) -> Any:
        nonlocal device_get_calls
        device_get_calls += 1
        return orig_device_get(x)

    monkeypatch.setattr(jax, "device_get", _counting_device_get)
    sync_dir = tmp_path / "sync_ckpt"
    save_core_checkpoint(
        sync_dir,
        trained_state,
        level="level0",
        obs_dim=4,
        action_dim=2,
        config=cfg,
        step=1,
        prng_key=prng_key,
        extra_meta={"mode": "parity"},
    )
    assert device_get_calls == 1

    device_get_calls = 0
    async_dir = tmp_path / "async_ckpt"
    with AsyncCheckpointWriter() as writer:
        writer.save_core_checkpoint(
            async_dir,
            trained_state,
            level="level0",
            obs_dim=4,
            action_dim=2,
            config=cfg,
            step=1,
            prng_key=prng_key,
            extra_meta={"mode": "parity"},
        )
        assert device_get_calls == 1
    monkeypatch.undo()

    # Context exit must have flushed the background write completely.
    assert (async_dir / META_NAME).is_file()
    assert (async_dir / WEIGHTS_NAME).is_file()
    assert compute_checkpoint_digest(async_dir) == compute_checkpoint_digest(sync_dir)

    tmpl_a = init_train_state(jax.random.key(90), spec, reset_fn, env_params, cfg)
    tmpl_b = init_train_state(jax.random.key(91), spec, reset_fn, env_params, cfg)
    loaded_sync = load_core_checkpoint(sync_dir, tmpl_a)
    loaded_async = load_core_checkpoint(async_dir, tmpl_b)
    _assert_trees_equal(loaded_async.train_state.params, loaded_sync.train_state.params, label="async_params")
    _assert_trees_equal(loaded_async.train_state.obs_stats, loaded_sync.train_state.obs_stats, label="async_obs_stats")
    _assert_trees_equal(
        loaded_async.train_state.popart_state, loaded_sync.train_state.popart_state, label="async_popart"
    )
    _assert_trees_equal(loaded_async.train_state.opt_state, loaded_sync.train_state.opt_state, label="async_opt_state")
    _assert_trees_equal(loaded_async.prng_key, loaded_sync.prng_key, label="async_prng_key")


def test_stages_status_write_throttling_preserves_first_checkpoint_and_final_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_write_stages_status is throttled between rapid steps while still writing on step 1, checkpoints, and final."""
    from mapgen.sim.core import train_runner_loop as loop_mod  # noqa: PLC0415

    recorded_steps: list[tuple[str, int]] = []
    orig_write_stages = loop_mod._write_stages_status

    def _tracking_write_stages(run_dir: Path, stage: str, state: str, step: int) -> None:
        recorded_steps.append((state, int(step)))
        orig_write_stages(run_dir, stage, state, step)

    monkeypatch.setattr(loop_mod, "_write_stages_status", _tracking_write_stages)

    fake_now = [100.0]
    monkeypatch.setattr(loop_mod.time, "monotonic", lambda: fake_now[0])

    spec, reset_fn, _, env_params = _make_sparse_goal_env()
    rl_cfg = TrainerConfig(horizon=2, hidden_dim=8, num_minibatches=2, num_epochs=1)
    state = init_train_state(jax.random.key(0), spec, reset_fn, env_params, rl_cfg)
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)

    def _stub_step(_key: PRNGKey, ts: Any, _params: Any) -> tuple[Any, dict[str, jax.Array]]:
        # Advance clock by 6.0s only when step 5 flushes step 4 so we verify time-based unthrottling too.
        if int(ts.step) == 4:
            fake_now[0] += 6.0
        return ts._replace(step=ts.step + jnp.int32(1)), {"loss": jnp.float32(0.1)}

    run_dir = tmp_path / "throttled_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = CoreTrainConfig(
        iterations=6,
        batch_size=2,
        horizon=2,
        hidden_dim=8,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        checkpoint_every=3,
        seed=7,
    )
    loop_mod._run_training_loop(
        state,
        [_stub_step],
        [map_spec],
        None,
        level="level0",
        cfg=cfg,
        start_step=0,
        end_step=6,
        loop_key=jax.random.key(7),
        metrics_path=run_dir / "metrics.jsonl",
        checkpoints_dir=run_dir / "checkpoints",
        obs_width=4,
        act_width=2,
        ckpt_extra_meta={},
        track_pickups=False,
    )

    training_steps = [step for state_name, step in recorded_steps if state_name == "training"]
    # Step 1 (first), step 3 (checkpoint), step 4 (elapsed >= 5.0s), step 6 (checkpoint + final).
    # Steps 2 and 5 are throttled because elapsed time < 5.0s.
    assert training_steps == [1, 3, 4, 6]
