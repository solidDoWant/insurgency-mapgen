"""Focused unit tests for L0 rollout quick wins:

1. ``jax.lax.cond`` directive renewal gating and single-agent directive obs projection.
2. Device-resident padded ``fit_specs`` cache in ``_stage_active_env_params``.
3. Opt-in ``--smooth-curriculum-schedule`` cosine LR/clip_eps annealing in ``train_l0.py``.
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import hierarchy_directives as hd_mod
from mapgen.sim.core import train_runner_loop as loop_mod
from mapgen.sim.core.explosives import ORD_FRAG, ORD_NONE, ORD_SMOKE
from mapgen.sim.core.hierarchy_directives import (
    L1Directive,
    project_l1_directive_obs,
    project_l1_directive_obs_agent,
    wrap_level0_env_with_synthetic_directives,
)
from mapgen.sim.core.map_bridge import compute_common_map_pad_target
from mapgen.sim.core.step import sim_reset
from mapgen.sim.core.train_runner import CoreTrainConfig, StagedEnvParamsCache, default_training_map_spec
from mapgen.sim.env_contract import ArraySpec, EnvSpec, make_step_out
from mapgen.sim.rl_trainer_core import TrainerConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_l0() -> Any:
    script_path = _REPO_ROOT / "scripts" / "train" / "train_l0.py"
    scripts_dir = str(script_path.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("train_l0_quick_wins_test", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_project_l1_directive_obs_agent_matches_full_team_slice() -> None:
    """Single-agent directive projection matches slicing full-team projection bit-for-bit."""
    batch_size, num_agents = 4, 10
    key = jax.random.key(7)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    directive = L1Directive(
        has_directive=jax.random.bernoulli(k1, 0.7, (batch_size, num_agents)),
        target_xy=jax.random.uniform(k2, (batch_size, num_agents, 2), minval=-1000.0, maxval=1000.0),
        watch_yaw=jax.random.uniform(k3, (batch_size, num_agents), minval=-180.0, maxval=180.0),
        urgency=jax.random.uniform(k4, (batch_size, num_agents), minval=0.0, maxval=1.0),
        utility_intent=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        utility_kind=jnp.where(
            jax.random.bernoulli(k5, 0.3, (batch_size, num_agents)),
            jnp.int8(ORD_FRAG),
            jnp.int8(ORD_NONE),
        )
        .at[0, 3]
        .set(jnp.int8(ORD_SMOKE)),
    )
    agents = SimpleNamespace(
        pos=jax.random.uniform(jax.random.key(11), (batch_size, num_agents, 3), minval=-500.0, maxval=500.0),
        yaw=jax.random.uniform(jax.random.key(13), (batch_size, num_agents), minval=-180.0, maxval=180.0),
    )
    full = np.asarray(project_l1_directive_obs(directive, agents))
    for agent_idx in (0, 3, 9):
        single = np.asarray(project_l1_directive_obs_agent(directive, agents, agent_idx))
        np.testing.assert_allclose(single, full[:, agent_idx, :], rtol=0.0, atol=1e-6)


def _make_tick_counter_directive_env(
    map_spec: Any,
    *,
    batch_size: int = 2,
    directive_renew_ticks: int = 5,
) -> tuple[Any, Any]:
    base_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(4,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(15,), dtype=jnp.float32),
        batch_size=batch_size,
        num_agents=4,
        max_episode_steps=20,
    )

    def base_reset(key: jax.Array, params: Any) -> tuple[Any, jax.Array]:
        sim_state, _ = sim_reset(key, params, map_spec.config, batch_size=batch_size)
        return sim_state, jnp.zeros((batch_size, 4), dtype=jnp.float32)

    def base_step(key: jax.Array, state: Any, action: jax.Array, params: Any) -> tuple[Any, Any]:
        del key, action, params
        next_state = state._replace(tick=state.tick + jnp.int32(1))
        obs = jnp.zeros((batch_size, 4), dtype=jnp.float32)
        rew = jnp.zeros((batch_size,), dtype=jnp.float32)
        done = jnp.zeros((batch_size,), dtype=jnp.bool_)
        return next_state, make_step_out(obs, rew, done, done)

    _, reset_fn, step_fn = wrap_level0_env_with_synthetic_directives(
        base_spec,
        base_reset,
        base_step,
        controlled_agent=0,
        auto_reset=False,
        directive_renew_ticks=directive_renew_ticks,
        directive_reward_scale=0.0,
        directive_dropout_prob=0.2,
    )
    return reset_fn, step_fn


def test_directive_renew_lax_cond_gating_skips_non_renewal_and_matches_jit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """lax.cond skips directive sampling on non-renewal ticks and matches JIT output."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8)
    batch_size = 2
    runtime_renew_ticks: list[int] = []
    orig_sample = hd_mod._sample_l1_directives_with_dropout

    def _spy_sample(key: Any, sim_state: Any, *args: Any, **kwargs: Any) -> L1Directive:
        jax.debug.callback(lambda t: runtime_renew_ticks.append(int(np.asarray(t)[0])), sim_state.tick)
        return orig_sample(key, sim_state, *args, **kwargs)

    monkeypatch.setattr(hd_mod, "_sample_l1_directives_with_dropout", _spy_sample)
    reset_fn, step_fn = _make_tick_counter_directive_env(map_spec, batch_size=batch_size, directive_renew_ticks=5)

    tables = map_spec.tables
    action = jnp.zeros((batch_size, 15), dtype=jnp.float32)
    state_eager, obs_eager = reset_fn(jax.random.key(101), tables)
    jax.effects_barrier()
    assert runtime_renew_ticks == [0]
    initial_target = np.asarray(state_eager.directive.target_xy)

    step_keys = jax.random.split(jax.random.key(202), 6)
    jaxpr = jax.make_jaxpr(step_fn)(step_keys[0], state_eager, action, tables)
    assert any(eqn.primitive.name == "cond" for eqn in jaxpr.eqns)

    eager_obs_seq = [np.asarray(obs_eager)]
    for i in range(4):
        state_eager, out_eager = step_fn(step_keys[i], state_eager, action, tables)
        eager_obs_seq.append(np.asarray(out_eager.obs))
        np.testing.assert_array_equal(np.asarray(state_eager.directive.target_xy), initial_target)
    jax.effects_barrier()
    assert runtime_renew_ticks == [0]

    state_eager, out_eager = step_fn(step_keys[4], state_eager, action, tables)
    eager_obs_seq.append(np.asarray(out_eager.obs))
    jax.effects_barrier()
    assert runtime_renew_ticks == [0, 5]

    renewed_target = np.asarray(state_eager.directive.target_xy)
    state_eager, out_eager = step_fn(step_keys[5], state_eager, action, tables)
    eager_obs_seq.append(np.asarray(out_eager.obs))
    jax.effects_barrier()
    assert runtime_renew_ticks == [0, 5]
    np.testing.assert_array_equal(np.asarray(state_eager.directive.target_xy), renewed_target)

    runtime_renew_ticks.clear()
    jit_reset = jax.jit(reset_fn)
    jit_step = jax.jit(step_fn)
    state_jit, obs_jit = jit_reset(jax.random.key(101), tables)
    np.testing.assert_allclose(np.asarray(obs_jit), eager_obs_seq[0], rtol=1e-6, atol=1e-6)
    for i in range(6):
        state_jit, out_jit = jit_step(step_keys[i], state_jit, action, tables)
        np.testing.assert_allclose(np.asarray(out_jit.obs), eager_obs_seq[i + 1], rtol=1e-6, atol=1e-6)
    jax.effects_barrier()
    assert runtime_renew_ticks == [0, 5]
    np.testing.assert_allclose(
        np.asarray(state_jit.directive.target_xy), np.asarray(state_eager.directive.target_xy), rtol=1e-6, atol=1e-6
    )


def test_stage_active_env_params_device_cache_hit_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """_stage_active_env_params caches padded tables per (map_idx, pad_target) and respects memory/device guards."""
    spec_a = default_training_map_spec(num_agents=4, num_rays=8)
    spec_b = default_training_map_spec(num_agents=4, num_rays=8)
    specs = [spec_a, spec_b]
    pad_target = compute_common_map_pad_target(specs, unify_rules=True)
    default_dev = jax.devices()[0]

    pad_calls: list[int] = []
    orig_pad = loop_mod.pad_sim_static_tables

    def _spy_pad(tables: Any, target: Any, *, device: Any = None) -> Any:
        pad_calls.append(id(tables))
        return orig_pad(tables, target, device=device)

    monkeypatch.setattr(loop_mod, "pad_sim_static_tables", _spy_pad)

    cache: dict[tuple[int, Any], Any] = {}
    staged_0_first = loop_mod._stage_active_env_params(
        specs,
        None,
        map_idx=0,
        prev_map_idx=None,
        map_rotate_every=1,
        default_dev=default_dev,
        pad_target=pad_target,
        staged_cache=cache,
    )
    assert len(pad_calls) == 1
    staged_1_first = loop_mod._stage_active_env_params(
        specs,
        None,
        map_idx=1,
        prev_map_idx=0,
        map_rotate_every=1,
        default_dev=default_dev,
        pad_target=pad_target,
        staged_cache=cache,
    )
    assert len(pad_calls) == 2

    # Rotating back to 0 and 1 must be instant pointer-swap cache hits with zero re-padding.
    staged_0_second = loop_mod._stage_active_env_params(
        specs,
        None,
        map_idx=0,
        prev_map_idx=1,
        map_rotate_every=1,
        default_dev=default_dev,
        pad_target=pad_target,
        staged_cache=cache,
    )
    staged_1_second = loop_mod._stage_active_env_params(
        specs,
        None,
        map_idx=1,
        prev_map_idx=0,
        map_rotate_every=1,
        default_dev=default_dev,
        pad_target=pad_target,
        staged_cache=cache,
    )
    assert staged_0_second is staged_0_first
    assert staged_1_second is staged_1_first
    assert len(pad_calls) == 2

    # Budget guard: max_cache_bytes=0 must skip inserting into cache.
    tiny_cache: dict[tuple[int, Any], Any] = {}
    loop_mod._stage_active_env_params(
        specs,
        None,
        map_idx=0,
        prev_map_idx=None,
        map_rotate_every=1,
        default_dev=default_dev,
        pad_target=pad_target,
        staged_cache=tiny_cache,
        max_cache_bytes=0,
    )
    assert len(tiny_cache) == 0

    # Platform & map-count guards.
    cpu_dev = SimpleNamespace(platform="cpu")
    gpu_dev = SimpleNamespace(platform="gpu")
    assert loop_mod._should_cache_staged_env_params(cpu_dev, num_maps=8, pad_target=pad_target) is False
    assert loop_mod._should_cache_staged_env_params(gpu_dev, num_maps=1, pad_target=pad_target) is False
    assert loop_mod._should_cache_staged_env_params(gpu_dev, num_maps=8, pad_target=None) is False
    assert loop_mod._should_cache_staged_env_params(gpu_dev, num_maps=8, pad_target=pad_target) is True
    assert loop_mod._should_cache_staged_env_params(gpu_dev, num_maps=12, pad_target=pad_target) is True
    assert loop_mod._should_cache_staged_env_params(gpu_dev, num_maps=13, pad_target=pad_target) is False


def test_smooth_curriculum_schedule_cli_and_cosine_values(tmp_path: Path) -> None:
    """--smooth-curriculum-schedule defaults to False and smoothly cosine-anneals LR & clip_eps when enabled."""
    train_l0 = _load_train_l0()
    parser = train_l0.build_parser()

    args_default = parser.parse_args(["--maps-dir", str(tmp_path), "--out-dir", str(tmp_path / "default"), "--dry-run"])
    plan_default = train_l0.build_plan(args_default)
    assert plan_default["smooth_curriculum_schedule"] is False
    # Verify default PPO training knobs are untouched.
    assert plan_default["hyperparams"]["batch_size"] == 512
    assert plan_default["hyperparams"]["num_minibatches"] == 4
    assert plan_default["hyperparams"]["num_epochs"] == 4
    assert plan_default["hyperparams"]["staged_bptt_chunks"] == "64:1.0"

    args_smooth = parser.parse_args(
        [
            "--maps-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "smooth"),
            "--dry-run",
            "--smooth-curriculum-schedule",
        ]
    )
    plan_smooth = train_l0.build_plan(args_smooth)
    assert plan_smooth["smooth_curriculum_schedule"] is True

    start_stage = train_l0.curriculum_pass_for_index(0)
    end_stage = train_l0.curriculum_pass_for_index(4)
    total_steps = 500

    lr_1, clip_1, ent_1 = train_l0._smooth_curriculum_hparams_values(
        1,
        total_steps=total_steps,
        start_lr=start_stage.learning_rate,
        end_lr=end_stage.learning_rate,
        start_clip_eps=start_stage.clip_eps,
        end_clip_eps=end_stage.clip_eps,
        ent_coef=0.001,
    )
    assert lr_1 == pytest.approx(start_stage.learning_rate)
    assert clip_1 == pytest.approx(start_stage.clip_eps)
    assert ent_1 == pytest.approx(0.001)

    lr_end, clip_end, _ = train_l0._smooth_curriculum_hparams_values(
        total_steps,
        total_steps=total_steps,
        start_lr=start_stage.learning_rate,
        end_lr=end_stage.learning_rate,
        start_clip_eps=start_stage.clip_eps,
        end_clip_eps=end_stage.clip_eps,
        ent_coef=0.0003,
    )
    assert lr_end == pytest.approx(end_stage.learning_rate)
    assert clip_end == pytest.approx(end_stage.clip_eps)

    # Monotonically decreasing across steps and callable respects base_step offset.
    hparams_fn = train_l0._make_smooth_curriculum_hparams_fn(
        base_step=100,
        total_steps=11,
        start_lr=3e-4,
        end_lr=2.5e-5,
        start_clip_eps=0.20,
        end_clip_eps=0.08,
        ent_coef=0.0008,
    )
    lrs = [float(hparams_fn(100 + s).learning_rate) for s in range(1, 12)]
    clips = [float(hparams_fn(100 + s).clip_eps) for s in range(1, 12)]
    assert lrs[0] == pytest.approx(3e-4)
    assert lrs[5] == pytest.approx(0.5 * (3e-4 + 2.5e-5))
    assert lrs[-1] == pytest.approx(2.5e-5)
    assert all(a > b for a, b in itertools.pairwise(lrs))
    assert all(a > b for a, b in itertools.pairwise(clips))


def _build_recording_l0_session(
    train_l0: Any,
    *,
    pad_target: Any,
    batch_size: int = 2,
    obs_dim: int = 4,
    act_dim: int = 2,
) -> tuple[Any, list[tuple[int, Any]], list[tuple[int, Any]]]:
    dummy_env_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(act_dim,), dtype=jnp.float32),
        batch_size=batch_size,
        num_agents=4,
        max_episode_steps=20,
    )
    rl_cfg = TrainerConfig(horizon=4, hidden_dim=8, num_minibatches=1, num_epochs=1, learning_rate=3e-4)
    reset_params_seen: list[tuple[int, Any]] = []
    step_params_seen: list[tuple[int, Any]] = []

    def _make_reset_fn(map_idx: int) -> Any:
        def _reset(key: jax.Array, env_params: Any) -> tuple[Any, jax.Array]:
            del key
            reset_params_seen.append((map_idx, env_params))
            return jnp.zeros((batch_size,), dtype=jnp.int32), jnp.zeros((batch_size, obs_dim), dtype=jnp.float32)

        return _reset

    def _make_train_step(map_idx: int) -> Any:
        def _step(
            key: jax.Array, train_state: Any, env_params: Any, dyn_hparams: Any
        ) -> tuple[Any, dict[str, jax.Array]]:
            del key, dyn_hparams
            step_params_seen.append((map_idx, env_params))
            return train_state, {"reward_mean": jnp.float32(0.0)}

        return _step

    session = train_l0._L0CurriculumSession(
        env_specs=[dummy_env_spec, dummy_env_spec],
        reset_fns=[_make_reset_fn(0), _make_reset_fn(1)],
        train_steps=[_make_train_step(0), _make_train_step(1)],
        rl_cfg=rl_cfg,
        track_pickups=False,
        extract_state_fns=[None, None],
        pad_target=pad_target,
    )
    return session, reset_params_seen, step_params_seen


def test_l0_curriculum_shared_staged_cache_reuses_tables_and_refreshes_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sharing StagedEnvParamsCache across L0 curriculum passes pads each map once and refreshes stage params."""
    train_l0 = _load_train_l0()
    spec_a = default_training_map_spec(num_agents=4, num_rays=4)
    specs = [spec_a, spec_a._replace(map_name="map_b")]
    pad_target = compute_common_map_pad_target(specs, unify_rules=True)

    pad_calls: list[int] = []
    orig_pad = loop_mod.pad_sim_static_tables

    def _spy_pad(tables: Any, target: Any, *, device: Any = None) -> Any:
        pad_calls.append(id(tables))
        return orig_pad(tables, target, device=device)

    monkeypatch.setattr(loop_mod, "pad_sim_static_tables", _spy_pad)

    session, reset_params_seen, step_params_seen = _build_recording_l0_session(train_l0, pad_target=pad_target)
    staged_cache = StagedEnvParamsCache(jax.devices()[0], num_maps=len(specs), pad_target=pad_target, force_enable=True)
    assert staged_cache.enabled

    stage_1 = train_l0.curriculum_pass_for_index(0)
    stage_2 = train_l0.curriculum_pass_for_index(1)
    assert (stage_1.num_enemies, stage_1.aim_jitter_deg, stage_1.max_ticks) != (
        stage_2.num_enemies,
        stage_2.aim_jitter_deg,
        stage_2.max_ticks,
    )

    cfg = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=4,
        hidden_dim=8,
        num_minibatches=1,
        num_epochs=1,
        map_rotate_every=1,
        checkpoint_every=0,
        num_agents=4,
        num_rays=4,
        seed=7,
    )

    out_dir = tmp_path / "l0_shared_cache"
    try:
        _, state_1 = train_l0._train_l0_curriculum_pass_with_state(
            specs,
            out_dir,
            cfg,
            stage_1,
            compiled_session=session,
            initial_state=None,
            staged_cache=staged_cache,
        )
        # Pass 1 visits map 0 (at init and step 1) and map 1 (at step 2): padded once per map, no duplicate for map 0.
        assert len(pad_calls) == 2
        assert len(step_params_seen) == 2
        pass1_tables_by_map = {m_idx: env_p.tables for m_idx, env_p in step_params_seen}
        for _, env_p in step_params_seen:
            assert int(env_p.stage.num_enemies) == stage_1.num_enemies
            assert float(env_p.stage.aim_jitter_deg) == pytest.approx(stage_1.aim_jitter_deg)
            assert int(env_p.stage.max_ticks) == stage_1.max_ticks

        reset_params_seen.clear()
        step_params_seen.clear()

        train_l0._train_l0_curriculum_pass_with_state(
            specs,
            out_dir,
            cfg,
            stage_2,
            compiled_session=session,
            initial_state=state_1,
            staged_cache=staged_cache,
        )
        # Pass 2 reuses the cached padded tables for both maps with zero additional pad calls.
        assert len(pad_calls) == 2
        assert len(step_params_seen) == 2
        assert len(reset_params_seen) == 2
        for m_idx, env_p in [*reset_params_seen, *step_params_seen]:
            assert int(env_p.stage.num_enemies) == stage_2.num_enemies
            assert float(env_p.stage.aim_jitter_deg) == pytest.approx(stage_2.aim_jitter_deg)
            assert int(env_p.stage.max_ticks) == stage_2.max_ticks
            assert env_p.tables.walk_dist is pass1_tables_by_map[m_idx].walk_dist
    finally:
        staged_cache.clear()
    assert staged_cache.entries == {}
