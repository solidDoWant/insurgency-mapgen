"""Unit tests for unfrozen joint Level-0 + Level-1 co-adaptation and checkpoint persistence."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.checkpoint import compute_checkpoint_digest, load_core_policy
from mapgen.sim.core.exams_eval import evaluate_policy_on_map
from mapgen.sim.core.exams_metrics import (
    CoreExamConfig,
    CoreExamMetrics,
    _aggregate_exam_metrics,
    _ExamBatchOut,
    _metrics_from_batch_out,
)
from mapgen.sim.core.hierarchy_joint import build_lower_trainer_config, resolve_lower_num_minibatches
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    default_training_map_spec,
    train_level0_core,
    train_level1_core,
    train_level2_core,
)

_SCRIPTS_TRAIN_DIR = Path(__file__).resolve().parents[2] / "scripts" / "train"


def _load_train_script_module(name: str) -> Any:
    if str(_SCRIPTS_TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_TRAIN_DIR))
    script_path = _SCRIPTS_TRAIN_DIR / f"{name}.py"
    mod_name = f"_test_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _max_param_delta(params_a: Any, params_b: Any) -> float:
    deltas = jax.tree_util.tree_leaves(
        jax.tree.map(
            lambda a, b: float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32)))), params_a, params_b
        )
    )
    return max(deltas) if deltas else 0.0


def _all_params_finite(params: Any) -> bool:
    return all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(params))


def _train_tiny_l0_checkpoint(tmp_path: Path, *, num_agents: int = 4, num_rays: int = 8) -> tuple[Any, Path]:
    spec = default_training_map_spec(num_agents=num_agents, num_rays=num_rays)
    l0_dir = tmp_path / "l0_run"
    l0_cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=num_agents,
        num_rays=num_rays,
        max_ticks=32,
        include_l1_directive=True,
        checkpoint_every=0,
        seed=7,
    )
    res = train_level0_core(spec, l0_dir, l0_cfg, npc_policy=None)
    assert res.checkpoint_path is not None
    return spec, res.checkpoint_path


def test_frozen_l1_does_not_modify_lower_or_create_lower_subdir(tmp_path: Path) -> None:
    spec, l0_ckpt = _train_tiny_l0_checkpoint(tmp_path)
    l1_dir = tmp_path / "l1_frozen"
    cfg = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=2,
        max_ticks=32,
        lower_checkpoint=l0_ckpt,
        control_full_team=True,
        unfreeze_lower_lr_scale=0.0,
        checkpoint_every=1,
        seed=11,
    )
    res = train_level1_core(spec, l1_dir, cfg, npc_policy=None)
    assert res.checkpoint_path is not None
    assert not (res.checkpoint_path / "lower").exists()
    assert not (l1_dir / "checkpoints" / "step_000001" / "lower").exists()
    assert "lower_policy_loss" not in res.final_metrics
    assert "lower_kl_ref" not in res.final_metrics


@pytest.mark.parametrize("use_bf16", [False, True])
def test_joint_l1_unfreeze_updates_lower_logs_metrics_and_saves_loadable_ckpt(
    tmp_path: Path,
    use_bf16: bool,
) -> None:
    spec, l0_ckpt = _train_tiny_l0_checkpoint(tmp_path)
    base_l0 = load_core_policy(l0_ckpt)

    l1_dir = tmp_path / f"l1_joint_bf16_{int(use_bf16)}"
    cfg = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=2,
        learning_rate=1e-3,
        num_agents=4,
        num_rays=8,
        decision_stride=2,
        max_ticks=32,
        lower_checkpoint=l0_ckpt,
        control_full_team=True,
        unfreeze_lower_lr_scale=0.5,
        lower_kl_coef=0.05,
        lower_watch_yaw_reward=0.015,
        use_bf16=use_bf16,
        checkpoint_every=1,
        seed=13,
    )
    res = train_level1_core(spec, l1_dir, cfg, npc_policy=None)
    assert res.checkpoint_path is not None

    # Verify required joint L0 metrics and directive_active_frac are logged and finite.
    for metric_key in (
        "lower_policy_loss",
        "lower_value_loss",
        "lower_entropy",
        "lower_kl_ref",
        "lower_approx_kl",
        "directive_active_frac",
        "train_cache_damage",
    ):
        assert metric_key in res.final_metrics, f"missing metric {metric_key}"
        assert math.isfinite(res.final_metrics[metric_key]), f"non-finite {metric_key}"
    assert res.final_metrics["lower_kl_ref"] >= 0.0
    assert res.final_metrics["train_cache_damage"] >= 0.0
    assert 0.0 <= res.final_metrics["directive_active_frac"] <= 1.0

    # Both periodic step checkpoint and latest checkpoint must contain a loadable lower/ subdir,
    # and the parent L1 checkpoint's lower_checkpoint_digest must match the co-adapted lower/ digest.
    initial_l0_digest = compute_checkpoint_digest(l0_ckpt)
    step_ckpt = l1_dir / "checkpoints" / "step_000001"
    step_lower = step_ckpt / "lower"
    latest_lower = res.checkpoint_path / "lower"
    assert (step_lower / "meta.json").is_file()
    assert (latest_lower / "meta.json").is_file()

    step_l1_meta = load_core_policy(step_ckpt).meta["extra_meta"]
    latest_l1_meta = load_core_policy(res.checkpoint_path).meta["extra_meta"]
    assert step_l1_meta["lower_checkpoint_digest"] == compute_checkpoint_digest(step_lower)
    assert step_l1_meta["lower_checkpoint_digest"] != initial_l0_digest
    assert latest_l1_meta["lower_checkpoint_digest"] == compute_checkpoint_digest(latest_lower)
    assert latest_l1_meta["lower_checkpoint_digest"] != initial_l0_digest

    updated_l0 = load_core_policy(latest_lower)
    assert updated_l0.meta["level"] == "level0"
    assert updated_l0.meta["obs_dim"] == base_l0.meta["obs_dim"]
    assert updated_l0.meta["action_dim"] == base_l0.meta["action_dim"]
    assert _all_params_finite(updated_l0.params)

    # Lower params must actually move from the starting L0 checkpoint.
    delta = _max_param_delta(base_l0.params, updated_l0.params)
    assert delta > 0.0, "expected unfrozen L0 parameters to change during joint training"

    # Updated L0 obs_norm must remain preserved and finite.
    np.testing.assert_allclose(
        np.asarray(jax.device_get(updated_l0.obs_norm.mean)),
        np.asarray(jax.device_get(base_l0.obs_norm.mean)),
    )

    # Resume from the joint checkpoint and verify it restores lower/ and continues updating.
    resume_cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        learning_rate=1e-3,
        num_agents=4,
        num_rays=8,
        decision_stride=2,
        max_ticks=32,
        lower_checkpoint=l0_ckpt,
        resume_from=res.checkpoint_path,
        control_full_team=True,
        unfreeze_lower_lr_scale=0.5,
        lower_kl_coef=0.05,
        use_bf16=use_bf16,
        checkpoint_every=0,
        seed=19,
    )
    res2 = train_level1_core(spec, l1_dir, resume_cfg, npc_policy=None)
    assert res2.steps_completed == 3
    assert res2.checkpoint_path is not None
    resumed_l0 = load_core_policy(res2.checkpoint_path / "lower")
    assert _all_params_finite(resumed_l0.params)
    assert _max_param_delta(updated_l0.params, resumed_l0.params) > 0.0


def test_joint_l1_unfreeze_single_agent_mode(tmp_path: Path) -> None:
    spec, l0_ckpt = _train_tiny_l0_checkpoint(tmp_path)
    base_l0 = load_core_policy(l0_ckpt)
    l1_dir = tmp_path / "l1_joint_single"
    cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        learning_rate=1e-3,
        num_agents=4,
        num_rays=8,
        decision_stride=2,
        max_ticks=32,
        lower_checkpoint=l0_ckpt,
        control_full_team=False,
        unfreeze_lower_lr_scale=0.5,
        checkpoint_every=0,
        seed=23,
    )
    res = train_level1_core(spec, l1_dir, cfg, npc_policy=None)
    assert res.checkpoint_path is not None
    updated_l0 = load_core_policy(res.checkpoint_path / "lower")
    assert _all_params_finite(updated_l0.params)
    assert _max_param_delta(base_l0.params, updated_l0.params) > 0.0


def test_unfreeze_lower_fails_fast_on_unsupported_configs(tmp_path: Path) -> None:
    spec, l0_ckpt = _train_tiny_l0_checkpoint(tmp_path)

    # level0 has no lower policy -> ValueError.
    with pytest.raises(ValueError, match="level0"):
        train_level0_core(
            spec,
            tmp_path / "l0_bad",
            CoreTrainConfig(
                iterations=1,
                batch_size=2,
                horizon=4,
                hidden_dim=16,
                num_minibatches=2,
                num_epochs=1,
                num_agents=4,
                num_rays=8,
                unfreeze_lower_lr_scale=0.1,
            ),
            npc_policy=None,
        )

    # level1 without lower_checkpoint -> ValueError.
    with pytest.raises(ValueError, match="lower_checkpoint"):
        train_level1_core(
            spec,
            tmp_path / "l1_no_lower",
            CoreTrainConfig(
                iterations=1,
                batch_size=2,
                horizon=4,
                hidden_dim=16,
                num_minibatches=2,
                num_epochs=1,
                num_agents=4,
                num_rays=8,
                unfreeze_lower_lr_scale=0.1,
            ),
            npc_policy=None,
        )

    # level2 joint unfreeze must never silently no-op -> NotImplementedError.
    with pytest.raises(NotImplementedError, match="level2"):
        train_level2_core(
            spec,
            tmp_path / "l2_unfreeze",
            CoreTrainConfig(
                iterations=1,
                batch_size=2,
                horizon=4,
                hidden_dim=16,
                num_minibatches=2,
                num_epochs=1,
                num_agents=4,
                num_rays=8,
                l0_checkpoint=l0_ckpt,
                unfreeze_lower_lr_scale=0.1,
            ),
            npc_policy=None,
        )


def test_nested_lower_checkpoint_resolution_and_snapshot_preservation(tmp_path: Path) -> None:
    common = _load_train_script_module("_common")
    train_l2 = _load_train_script_module("train_l2")

    base_l0 = tmp_path / "base_l0"
    base_l0.mkdir()
    (base_l0 / "meta.json").write_text("{}", encoding="utf-8")

    # Checkpoint without lower/ falls back to base_l0.
    ckpt_frozen = tmp_path / "checkpoints" / "latest_frozen"
    ckpt_frozen.mkdir(parents=True)
    (ckpt_frozen / "meta.json").write_text("{}", encoding="utf-8")
    assert common.resolve_nested_lower_checkpoint(ckpt_frozen, base_l0) == base_l0

    # Checkpoint with lower/meta.json resolves to lower/.
    ckpt_joint = tmp_path / "checkpoints" / "latest"
    (ckpt_joint / "lower").mkdir(parents=True)
    (ckpt_joint / "meta.json").write_text("{}", encoding="utf-8")
    (ckpt_joint / "lower" / "meta.json").write_text("{}", encoding="utf-8")
    assert common.resolve_nested_lower_checkpoint(ckpt_joint, base_l0) == (ckpt_joint / "lower").resolve()

    # _snapshot_best copies lower/ into snap_step_000010 and best/.
    improved, best_score, snap_dir = common._snapshot_best(
        tmp_path / "checkpoints",
        ckpt_joint,
        step=10,
        score=1.5,
        best_score=0.0,
        always_snapshot=True,
    )
    assert improved
    assert best_score == pytest.approx(1.5)
    assert snap_dir is not None
    assert (snap_dir / "lower" / "meta.json").is_file()
    assert (tmp_path / "checkpoints" / "best" / "lower" / "meta.json").is_file()

    # train_l2 helper resolves <l1_checkpoint>/lower when --l0-checkpoint is omitted,
    # and respects explicit --l0-checkpoint when provided.
    assert train_l2.resolve_l2_l0_checkpoint(None, snap_dir, verify=True) == (snap_dir / "lower").resolve()
    assert train_l2.resolve_l2_l0_checkpoint(base_l0, snap_dir, verify=True) == base_l0.resolve()


def test_resolve_lower_num_minibatches_vram_budget() -> None:
    # Production RTX 4090 shape: bs=256, n_att=8 -> policy_batch=2048, H=64, stride=10.
    num_chunks = 64 * 2048
    stride = 10
    mb = resolve_lower_num_minibatches(num_chunks, stride, base_minibatches=8, requested=None)
    assert num_chunks % mb == 0
    assert mb >= 8
    tokens_per_mb = (num_chunks // mb) * stride
    assert tokens_per_mb <= 32_768


def test_exam_diagnostics_report_no_vis_crouch_and_speed() -> None:
    common = _load_train_script_module("_common")
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=16, seed=5)
    m = evaluate_policy_on_map(spec, None, cfg=cfg, mode="scripted", control_full_team=True)
    assert 0.0 <= m.no_vis_crouch_frac <= 1.0
    assert m.no_vis_median_speed_u_s >= 0.0
    assert math.isfinite(m.no_vis_crouch_frac)
    assert math.isfinite(m.no_vis_median_speed_u_s)

    baselines = common.BaselineMetricsBundle(scripted=m, random=m, idle=m)
    entry = common._format_exam_entry(
        checkpoint_name="snap_step_000001",
        stage="level1-8v8",
        step=1,
        policy_m=m,
        baselines=baselines,
        cfg=cfg,
    )
    assert "no_vis_crouch_frac" in entry["scores"]
    assert "no_vis_median_speed_u_s" in entry["scores"]


def test_lower_ent_coef_defaults_validation_and_joint_trainer_wiring() -> None:
    """CoreTrainConfig defaults lower_ent_coef=0.0012 and wires it into build_lower_trainer_config."""
    cfg = CoreTrainConfig(ent_coef=0.01)
    assert cfg.lower_ent_coef == pytest.approx(0.0012)
    assert cfg.cache_stage_prob == pytest.approx(0.0)

    with pytest.raises(ValueError, match="lower_ent_coef"):
        CoreTrainConfig(lower_ent_coef=-0.001)
    with pytest.raises(ValueError, match="cache_stage_prob"):
        CoreTrainConfig(cache_stage_prob=-0.1)
    with pytest.raises(ValueError, match="cache_stage_prob"):
        CoreTrainConfig(cache_stage_prob=1.1)

    stub_policy = SimpleNamespace(
        meta={
            "config": {
                "value_mode": "popart",
                "action_dist": "hybrid_bernoulli",
                "binary_action_indices": [6, 7, 8, 9, 10, 11, 12, 13],
            }
        },
        params=SimpleNamespace(
            enc_b1=jnp.zeros((16,), dtype=jnp.float32),
            v_b=jnp.zeros((1,), dtype=jnp.float32),
        ),
    )

    lower_cfg = build_lower_trainer_config(stub_policy, cfg, stride=6)  # ty: ignore[invalid-argument-type]
    assert lower_cfg.ent_coef == pytest.approx(0.0012)

    custom_cfg = CoreTrainConfig(ent_coef=0.01, lower_ent_coef=0.0005)
    lower_cfg_custom = build_lower_trainer_config(stub_policy, custom_cfg, stride=6)  # ty: ignore[invalid-argument-type]
    assert lower_cfg_custom.ent_coef == pytest.approx(0.0005)


def test_exam_metrics_summarizes_and_aggregates_cache_damage_per_episode() -> None:
    """CoreExamMetrics computes and episode-weight-averages cache_damage_per_episode."""
    zeros = jnp.zeros((2,), dtype=jnp.float32)
    batch = _ExamBatchOut(
        won=zeros,
        total_reward=zeros,
        kills=zeros,
        team_kills=zeros,
        deaths=zeros,
        objectives=zeros,
        damage_dealt=zeros,
        extreme_pitch_ticks=zeros,
        alive_ticks=jnp.ones((2,), dtype=jnp.float32),
        no_vis_extreme_pitch_ticks=zeros,
        no_vis_alive_ticks=zeros,
        aim_yaw_error_sum=zeros,
        aim_pitch_error_sum=zeros,
        aim_visible_ticks=zeros,
        empty_mag_reload_ticks=zeros,
        empty_mag_ticks=zeros,
        cache_damage=jnp.asarray([100.0, 50.0], dtype=jnp.float32),
    )
    m1 = _metrics_from_batch_out(batch, episodes=2)
    assert m1.cache_damage_per_episode == pytest.approx(75.0)

    m2 = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=0.0,
        kills_per_episode=0.0,
        deaths_per_episode=0.0,
        lives_ratio=0.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=0.0,
        episodes=6,
        cache_damage_per_episode=15.0,
    )
    agg = _aggregate_exam_metrics([m1, m2])
    assert agg.cache_damage_per_episode == pytest.approx((75.0 * 2 + 15.0 * 6) / 8)
