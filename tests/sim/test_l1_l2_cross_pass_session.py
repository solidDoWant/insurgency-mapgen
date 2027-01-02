"""Focused unit tests for L1 & L2 Cross-Pass Compiled Training Session (CoreTrainSession)."""

from __future__ import annotations

import dataclasses
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core.exams_eval as exams_eval_mod
import mapgen.sim.core.train_runner as runner_mod
from mapgen.sim.core.checkpoint import load_core_policy
from mapgen.sim.core.exams_metrics import CoreExamMetrics
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    CoreTrainSession,
    default_training_map_spec,
    train_level1_core,
    train_level2_core,
)

_TRAIN_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "train"


def _load_train_script(name: str) -> Any:
    if str(_TRAIN_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_TRAIN_SCRIPTS_DIR))
    return importlib.import_module(name)


def _two_synthetic_maps(*, counterattack_disable: bool = True, nav_scale: float | None = None) -> list[Any]:
    base = default_training_map_spec(num_agents=4, num_rays=4)
    rules = dataclasses.replace(base.rules, counterattack_disable=counterattack_disable)
    tables = (
        base.tables._replace(nav_progress_scale=jnp.asarray(nav_scale, dtype=jnp.float32))
        if nav_scale is not None
        else base.tables
    )
    m0 = base._replace(map_name="arena_a", rules=rules, tables=tables)
    m1 = base._replace(map_name="arena_b", rules=rules, tables=tables)
    return [m0, m1]


def _small_cfg(
    *,
    seed: int = 1,
    iterations: int = 2,
    decision_stride: int = 2,
    chunk_len: int | None = None,
    resume_from: Path | None = None,
    map_rotate_every: int = 1,
) -> CoreTrainConfig:
    return CoreTrainConfig(
        iterations=iterations,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=4,
        max_ticks=24,
        decision_stride=decision_stride,
        seed=seed,
        chunk_len=chunk_len,
        checkpoint_every=0,
        resume_from=resume_from,
        map_rotate_every=map_rotate_every,
        use_bf16=False,
    )


def _assert_checkpoints_bit_exact(ckpt_a: Path, ckpt_b: Path) -> None:
    """Assert every array in ``weights.npz`` matches bit-for-bit between two checkpoint dirs."""
    with (
        np.load(ckpt_a / "weights.npz", allow_pickle=False) as arc_a,
        np.load(ckpt_b / "weights.npz", allow_pickle=False) as arc_b,
    ):
        assert sorted(arc_a.files) == sorted(arc_b.files)
        for key in arc_a.files:
            np.testing.assert_array_equal(arc_a[key], arc_b[key], err_msg=f"Mismatch in weights.npz[{key!r}]")


def test_l1_session_reuses_compiled_steps_and_carries_across_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L1 CoreTrainSession compiles once, reuses train_steps & map_carries on pass 2, and skips disk reload."""
    compile_calls = 0
    disk_loads = 0
    orig_compile = runner_mod._compile_map_train_steps
    orig_load = runner_mod.load_core_checkpoint

    def _spy_compile(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    def _spy_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal disk_loads
        disk_loads += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "_compile_map_train_steps", _spy_compile)
    monkeypatch.setattr(runner_mod, "load_core_checkpoint", _spy_load)

    run_dir = tmp_path / "l1_run"
    with CoreTrainSession() as session:
        specs_p1 = _two_synthetic_maps(counterattack_disable=True, nav_scale=0.001)
        res1 = train_level1_core(
            specs_p1,
            run_dir,
            _small_cfg(seed=10, iterations=2),
            pad_to_common_shape=True,
            unify_rules=True,
            session=session,
        )
        assert res1.steps_completed == 2
        assert res1.checkpoint_path is not None
        assert session.compile_count == 1
        assert session.reuse_count == 0
        assert session.carry_reuse_count == 0
        assert compile_calls == 1
        assert disk_loads == 0
        assert session._bundle is not None
        steps_p1 = session._bundle.train_steps

        # Build in-memory policy before pass 2 donates train_state buffers.
        in_mem_pol = session.build_in_memory_policy(res1.checkpoint_path)
        disk_pol = load_core_policy(res1.checkpoint_path)
        assert in_mem_pol is not None
        for a, b in zip(
            jax.tree_util.tree_leaves(in_mem_pol.params),
            jax.tree_util.tree_leaves(disk_pol.params),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

        # Pass 2 varies nav_progress_scale (traced scalar) and seed, passing resume_from=latest.
        specs_p2 = _two_synthetic_maps(counterattack_disable=True, nav_scale=0.0)
        res2 = train_level1_core(
            specs_p2,
            run_dir,
            _small_cfg(seed=11, iterations=2, resume_from=res1.checkpoint_path),
            pad_to_common_shape=True,
            unify_rules=True,
            session=session,
        )
        assert res2.steps_completed == 4
        assert session.compile_count == 1
        assert session.reuse_count == 1
        assert session.carry_reuse_count == 1
        assert compile_calls == 1
        assert disk_loads == 0
        assert session._bundle is not None
        assert session._bundle.train_steps is steps_p1

        # Verify in_mem_pol from pass 1 remained intact after pass 2 donated train_state.
        obs_probe = jnp.zeros((int(disk_pol.meta["obs_dim"]),), dtype=jnp.float32)
        act_mem, h_mem, _ = in_mem_pol.act_fn(obs_probe, deterministic=True)
        act_disk, h_disk, _ = disk_pol.act_fn(obs_probe, deterministic=True)
        np.testing.assert_array_equal(np.asarray(act_mem), np.asarray(act_disk))
        np.testing.assert_array_equal(np.asarray(h_mem), np.asarray(h_disk))


def test_l2_session_reuses_compiled_steps_across_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L2 CoreTrainSession compiles once and reuses train_steps & map_carries on pass 2."""
    compile_calls = 0
    disk_loads = 0
    orig_compile = runner_mod._compile_map_train_steps
    orig_load = runner_mod.load_core_checkpoint

    def _spy_compile(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    def _spy_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal disk_loads
        disk_loads += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "_compile_map_train_steps", _spy_compile)
    monkeypatch.setattr(runner_mod, "load_core_checkpoint", _spy_load)

    run_dir = tmp_path / "l2_run"
    specs = _two_synthetic_maps(counterattack_disable=False)
    with CoreTrainSession() as session:
        res1 = train_level2_core(
            specs,
            run_dir,
            _small_cfg(seed=20, iterations=2, decision_stride=2),
            pad_to_common_shape=True,
            unify_rules=True,
            session=session,
        )
        assert res1.steps_completed == 2
        assert res1.checkpoint_path is not None
        assert session.compile_count == 1
        assert session.reuse_count == 0

        res2 = train_level2_core(
            specs,
            run_dir,
            _small_cfg(seed=21, iterations=2, decision_stride=2, resume_from=res1.checkpoint_path),
            pad_to_common_shape=True,
            unify_rules=True,
            session=session,
        )
        assert res2.steps_completed == 4
        assert session.compile_count == 1
        assert session.reuse_count == 1
        assert session.carry_reuse_count == 1
        assert compile_calls == 1
        assert disk_loads == 0


def test_session_invalidates_on_static_compile_key_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing counterattack_disable or chunk_len invalidates and rebuilds the compiled bundle cleanly."""
    compile_calls = 0
    disk_loads = 0
    orig_compile = runner_mod._compile_map_train_steps
    orig_load = runner_mod.load_core_checkpoint

    def _spy_compile(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    def _spy_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal disk_loads
        disk_loads += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "_compile_map_train_steps", _spy_compile)
    monkeypatch.setattr(runner_mod, "load_core_checkpoint", _spy_load)

    run_dir = tmp_path / "l1_inval"
    with CoreTrainSession() as session:
        specs_ca_off = _two_synthetic_maps(counterattack_disable=True, nav_scale=0.001)
        res1 = train_level1_core(
            specs_ca_off,
            run_dir,
            _small_cfg(seed=30, iterations=1, chunk_len=None),
            pad_to_common_shape=True,
            unify_rules=True,
            session=session,
        )
        assert session.compile_count == 1
        assert session.reuse_count == 0
        assert session._bundle is not None
        steps_1 = session._bundle.train_steps

        # 1. Toggle counterattack_disable: must invalidate bundle and reset carries (still 0 disk loads).
        specs_ca_on = _two_synthetic_maps(counterattack_disable=False, nav_scale=0.001)
        res2 = train_level1_core(
            specs_ca_on,
            run_dir,
            _small_cfg(seed=31, iterations=1, chunk_len=None, resume_from=res1.checkpoint_path),
            pad_to_common_shape=True,
            unify_rules=True,
            session=session,
        )
        assert res2.steps_completed == 2
        assert session.compile_count == 2
        assert session.reuse_count == 0
        assert session.carry_reuse_count == 0
        assert compile_calls == 2
        assert disk_loads == 0
        assert session._bundle is not None
        assert session._bundle.train_steps is not steps_1
        steps_2 = session._bundle.train_steps

        # 2. Change chunk_len: must invalidate bundle again.
        res3 = train_level1_core(
            specs_ca_on,
            run_dir,
            _small_cfg(seed=32, iterations=1, chunk_len=2, resume_from=res2.checkpoint_path),
            pad_to_common_shape=True,
            unify_rules=True,
            session=session,
        )
        assert res3.steps_completed == 3
        assert session.compile_count == 3
        assert session.reuse_count == 0
        assert session.carry_reuse_count == 0
        assert compile_calls == 3
        assert disk_loads == 0
        assert session._bundle is not None
        assert session._bundle.train_steps is not steps_2


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_in_memory_handoff_bit_exact_parity_with_disk_reload(tmp_path: Path, level: str) -> None:
    """In-memory cross-pass handoff produces bit-exact identical weights/opt_state/metrics to disk reload."""
    specs = _two_synthetic_maps(
        counterattack_disable=(level == "level1"), nav_scale=0.001 if level == "level1" else None
    )
    train_fn = train_level1_core if level == "level1" else train_level2_core

    # Reference path: cold disk checkpoint reload between Pass 1 and Pass 2.
    disk_dir = tmp_path / f"{level}_disk"
    disk_r1 = train_fn(
        specs,
        disk_dir,
        _small_cfg(seed=40, iterations=2),
        pad_to_common_shape=True,
        unify_rules=True,
    )
    assert disk_r1.checkpoint_path is not None
    disk_r2 = train_fn(
        specs,
        disk_dir,
        _small_cfg(seed=41, iterations=2, resume_from=disk_r1.checkpoint_path),
        pad_to_common_shape=True,
        unify_rules=True,
    )
    assert disk_r2.checkpoint_path is not None

    # Session path with preserve_map_carries=False (reuses compiled train_steps + in-memory state, resets carries).
    mem_dir = tmp_path / f"{level}_mem"
    with CoreTrainSession(preserve_map_carries=False) as session:
        mem_r1 = train_fn(
            specs,
            mem_dir,
            _small_cfg(seed=40, iterations=2),
            pad_to_common_shape=True,
            unify_rules=True,
            session=session,
        )
        assert mem_r1.checkpoint_path is not None
        mem_r2 = train_fn(
            specs,
            mem_dir,
            _small_cfg(seed=41, iterations=2, resume_from=mem_r1.checkpoint_path),
            pad_to_common_shape=True,
            unify_rules=True,
            session=session,
        )
        assert mem_r2.checkpoint_path is not None
        assert session.compile_count == 1
        assert session.reuse_count == 1

    assert mem_r2.steps_completed == disk_r2.steps_completed
    _assert_checkpoints_bit_exact(mem_r2.checkpoint_path, disk_r2.checkpoint_path)
    assert set(mem_r2.final_metrics.keys()) == set(disk_r2.final_metrics.keys())
    for k in disk_r2.final_metrics:
        np.testing.assert_allclose(mem_r2.final_metrics[k], disk_r2.final_metrics[k], rtol=0.0, atol=0.0)


def test_train_l1_and_l2_scripts_share_session_across_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train_l1.run_training and train_l2.run_training pass a single CoreTrainSession across all passes."""
    common = _load_train_script("_common")
    train_l1 = _load_train_script("train_l1")
    train_l2 = _load_train_script("train_l2")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "ministry_coop.simmap.json").write_text("{}", encoding="utf-8")
    (maps_dir / "heights_coop.simmap.json").write_text("{}", encoding="utf-8")
    l0_ckpt = tmp_path / "l0_ckpt"
    l0_ckpt.mkdir()
    (l0_ckpt / "meta.json").write_text(json.dumps({"level": "level0", "step": 10}), encoding="utf-8")

    base_spec = default_training_map_spec(num_agents=8, num_rays=8)
    sample_metrics = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=1.0,
        kills_per_episode=1.0,
        deaths_per_episode=1.0,
        lives_ratio=1.0,
        objectives_per_round=1.0,
        damage_dealt_per_episode=100.0,
        episodes=2,
    )

    def _stub_load_specs(paths: Any, **kwargs: Any) -> list[Any]:
        ca = bool(kwargs.get("counterattack_disable", False))
        return [
            base_spec._replace(
                map_name=Path(p).stem.replace(".simmap", ""),
                rules=dataclasses.replace(base_spec.rules, counterattack_disable=ca),
            )
            for p in paths
        ]

    # --- L1 ---
    l1_sessions: list[Any] = []

    def _stub_l1(_fit_specs: Any, run_dir: Path, cfg: Any, **kwargs: Any) -> Any:
        l1_sessions.append(kwargs.get("session"))
        latest = run_dir / "checkpoints" / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        step = len(l1_sessions) * int(cfg.iterations)
        (latest / "meta.json").write_text(json.dumps({"level": "level1", "step": step}), encoding="utf-8")
        return runner_mod.CoreTrainResult(
            level="level1",
            run_dir=run_dir,
            steps_completed=step,
            final_metrics={"mean_reward": 1.0},
            run_info_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            elapsed_seconds=0.1,
            checkpoint_path=latest,
        )

    monkeypatch.setattr(train_l1, "load_map_specs_with_rules", _stub_load_specs)
    monkeypatch.setattr(train_l1, "try_load_core_policy", lambda _p: None)
    monkeypatch.setattr(
        train_l1,
        "evaluate_cached_team_exam",
        lambda *_a, **kw: {
            "checkpoint": "snap_step_000002",
            "stage": "level1-8v8",
            "step": kw["step"],
            "scores": {"win_rate": 0.5},
        },
    )
    monkeypatch.setattr(runner_mod, "train_level1_core", _stub_l1)

    l1_args = train_l1.build_parser().parse_args(
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "run_l1"),
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "heights_coop",
            "--passes",
            "2",
            "--iterations-per-pass",
            "2",
            "--no-include-l2-order",
            "--no-check-lower-gates",
        ]
    )
    train_l1.run_training(l1_args)
    assert len(l1_sessions) == 2
    assert isinstance(l1_sessions[0], CoreTrainSession)
    assert l1_sessions[0] is l1_sessions[1]

    # --- L2 ---
    l2_sessions: list[Any] = []

    def _stub_l2(_fit_specs: Any, run_dir: Path, cfg: Any, **kwargs: Any) -> Any:
        l2_sessions.append(kwargs.get("session"))
        latest = run_dir / "checkpoints" / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        step = len(l2_sessions) * int(cfg.iterations)
        (latest / "meta.json").write_text(json.dumps({"level": "level2", "step": step}), encoding="utf-8")
        return runner_mod.CoreTrainResult(
            level="level2",
            run_dir=run_dir,
            steps_completed=step,
            final_metrics={"mean_reward": 1.0},
            run_info_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            elapsed_seconds=0.1,
            checkpoint_path=latest,
        )

    monkeypatch.setattr(train_l2, "load_map_specs_with_rules", _stub_load_specs)
    monkeypatch.setattr(train_l2, "try_load_core_policy", lambda _p: None)
    monkeypatch.setattr(exams_eval_mod, "evaluate_level2_commander_exam", lambda *_a, **_kw: sample_metrics)
    monkeypatch.setattr(
        train_l2.ExamBaselineCache,
        "get_or_compute_team_baselines",
        lambda *_a, **_kw: common.BaselineMetricsBundle(
            scripted=sample_metrics, random=sample_metrics, idle=sample_metrics
        ),
    )
    monkeypatch.setattr(runner_mod, "train_level2_core", _stub_l2)

    l2_args = train_l2.build_parser().parse_args(
        [
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "run_l2"),
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "heights_coop",
            "--passes",
            "2",
            "--iterations-per-pass",
            "2",
            "--no-check-lower-gates",
        ]
    )
    train_l2.run_training(l2_args)
    assert len(l2_sessions) == 2
    assert isinstance(l2_sessions[0], CoreTrainSession)
    assert l2_sessions[0] is l2_sessions[1]
