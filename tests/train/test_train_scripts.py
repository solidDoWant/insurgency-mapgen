"""CPU-only unit tests for the parameterized training scripts under ``scripts/train/``."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import Future
from pathlib import Path
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core.adapters as adapters_mod
import mapgen.sim.core.checkpoint as ckpt_mod
import mapgen.sim.core.exams_eval as exams_eval_mod
import mapgen.sim.core.exams_l0 as exams_l0_mod
import mapgen.sim.core.hierarchy as hierarchy_mod
import mapgen.sim.core.map_bridge as map_bridge_mod
import mapgen.sim.core.map_cache as map_cache_mod
import mapgen.sim.core.train_runner as runner_mod
import mapgen.sim.core.train_runner_loop as loop_mod
import mapgen.sim.core_replays as core_replays_mod
import mapgen.sim.rl_trainer_core as rl_core_mod
from mapgen.sim.core.exams_metrics import CoreExamConfig, CoreExamMetrics
from mapgen.sim.core.map_bridge import (
    compute_common_map_pad_target,
    pad_map_specs_to_common_shape,
    pad_single_map_spec,
)
from mapgen.sim.core.step import l0_obs_dim
from mapgen.sim.core.train_runner_config import _compute_single_map_digest, _tables_cache_signature
from mapgen.sim.core.train_runner_loop import _compile_map_reset_fns, _stage_active_env_params

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPTS_DIR = REPO_ROOT / "scripts" / "train"

_JAX_CACHE_ENV_KEYS = (
    "JAX_COMPILATION_CACHE_DIR",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
    "MAPGEN_CORE_MAPSPEC_CACHE",
)


@pytest.fixture(autouse=True)
def _restore_jax_cache_env() -> Iterator[None]:
    """Ensure configure_jax_cache / run_training never leak cache env vars across tests."""
    saved = {key: os.environ.get(key) for key in _JAX_CACHE_ENV_KEYS}
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _load_script_module(name: str) -> ModuleType:
    """Load a Python module directly from ``scripts/train/<name>.py``."""
    path = TRAIN_SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"train_script_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_cli(script_name: str, args: list[str]) -> tuple[int, dict[str, Any], str]:
    """Invoke a training script as a subprocess and parse its JSON stdout."""
    cmd = [sys.executable, str(TRAIN_SCRIPTS_DIR / script_name), *args]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "MAPGEN_SIM_DEVICE": "cpu",
    }
    completed = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, timeout=60)
    payload: dict[str, Any] = (
        json.loads(completed.stdout) if completed.returncode == 0 and completed.stdout.strip() else {}
    )
    return completed.returncode, payload, completed.stderr


def test_train_l0_dry_run_defaults_and_cli_overrides(tmp_path: Path) -> None:
    rc, plan, stderr = _run_cli(
        "train_l0.py",
        [
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l0"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--passes",
            "4",
            "--iterations-per-pass",
            "50",
            "--export-replays",
            "--dry-run",
        ],
    )
    assert rc == 0, stderr
    assert plan["level"] == "level0"
    assert plan["passes"] == 4
    assert plan["total_iterations"] == 200
    assert plan["export_replays"] is True
    hp = plan["hyperparams"]
    assert hp["batch_size"] == 512
    assert hp["use_bf16"] is True
    assert hp["staged_bptt_chunks"] == "64:1.0"
    assert plan["staged_bptt_chunk_schedule"] == [64, 64, 64, 64]
    assert hp["num_minibatches"] == 4
    assert hp["hidden_dim"] == 128
    assert hp["include_l1_directive"] is True
    assert hp["randomize_round_clock"] is True
    assert hp["pickup_order_prob"] == pytest.approx(0.15)
    assert hp["obs_min_std"] is None
    assert plan["use_curriculum"] is True
    assert len(plan["curriculum"]) == 4
    assert len(plan["fit_maps"]) == 9
    assert len(plan["exam_maps"]) == 4


def test_train_l0_dry_run_default_five_pass_curriculum_and_disable_flag(tmp_path: Path) -> None:
    rc, plan, stderr = _run_cli(
        "train_l0.py",
        [
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l0"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--dry-run",
        ],
    )
    assert rc == 0, stderr
    assert plan["passes"] == 5
    assert plan["use_curriculum"] is True
    assert plan["hyperparams"]["obs_min_std"] is None
    assert plan["hyperparams"]["horizon"] == 128
    assert plan["hyperparams"]["num_agents"] == 16
    assert plan["hyperparams"]["train_num_agents"] == 10

    curriculum = plan["curriculum"]
    assert len(curriculum) == 5
    expected_passes = [
        ("sight_in", 0, 1, 3.0, [150.0, 600.0], 0, 128, 3e-4, 0.20, 0.001, 0.15, 0.0, 0.25, 0.0, 0.0),
        ("ramp", 1, 3, 12.0, [150.0, 1400.0], 20, 128, 1.5e-4, 0.15, 0.0012, 0.25, 0.20, 0.25, 0.20, 0.20),
        ("combat_mid", 2, 5, 20.0, [150.0, 1800.0], 40, 128, 8e-5, 0.12, 0.0008, 0.25, 0.40, 0.45, 0.35, 0.35),
        ("combat_full", 3, 6, 25.0, [150.0, 2000.0], 60, 128, 5e-5, 0.10, 0.0005, 0.25, 0.45, 0.50, 0.45, 0.40),
        ("polish", 3, 6, 30.0, [150.0, 2200.0], 80, 128, 2.5e-5, 0.08, 0.0003, 0.25, 0.45, 0.45, 0.45, 0.40),
    ]
    for row, exp in zip(curriculum, expected_passes, strict=True):
        (
            name,
            allies,
            enemies,
            jitter,
            rng,
            delay,
            horizon,
            lr,
            clip,
            ent,
            occ,
            off_axis,
            low_ammo,
            long_range,
            pitch_stop,
        ) = exp
        assert row["name"] == name
        assert (row["num_allies"], row["num_enemies"], row["max_contact_delay_ticks"], row["horizon"]) == (
            allies,
            enemies,
            delay,
            horizon,
        )
        assert row["engagement_range"] == rng
        assert row["aim_jitter_deg"] == pytest.approx(jitter)
        assert row["learning_rate"] == pytest.approx(lr)
        assert row["clip_eps"] == pytest.approx(clip)
        assert row["ent_coef"] == pytest.approx(ent)
        assert [
            row["occluded_prob"],
            row["off_axis_prob"],
            row["low_ammo_prob"],
            row["long_range_prob"],
            row["pitch_stop_prob"],
        ] == pytest.approx([occ, off_axis, low_ammo, long_range, pitch_stop])
    assert curriculum[1]["randomize_initial_state"] is True
    for row in curriculum:
        assert row["train_num_agents"] is None
        assert (
            row["enable_doors"],
            row["enable_pickups"],
            row["enable_objectives"],
            row["enable_explosives"],
        ) == (True, True, True, True)

    # Disabling the curriculum and overriding obs_min_std, use_bf16, and staged_bptt_chunks works cleanly.
    rc_off, plan_off, stderr_off = _run_cli(
        "train_l0.py",
        [
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l0_flat"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--no-use-curriculum",
            "--no-use-bf16",
            "--staged-bptt-chunks",
            "none",
            "--obs-min-std",
            "0.05",
            "--dry-run",
        ],
    )
    assert rc_off == 0, stderr_off
    assert plan_off["use_curriculum"] is False
    assert plan_off["curriculum"] == []
    assert plan_off["hyperparams"]["use_bf16"] is False
    assert plan_off["staged_bptt_chunk_schedule"] == [None, None, None, None, None]
    assert plan_off["hyperparams"]["obs_min_std"] == pytest.approx(0.05)


def test_train_l1_dry_run_defaults_and_nav_schedule(tmp_path: Path) -> None:
    l0_ckpt = tmp_path / "l0" / "checkpoints" / "best"
    rc, plan, stderr = _run_cli(
        "train_l1.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l1"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--passes",
            "4",
            "--nav-progress-schedule",
            "0.0010,0.0005,0.0",
            "--no-counterattack-disable",
            "--dry-run",
        ],
    )
    assert rc == 0, stderr
    assert plan["level"] == "level1"
    assert plan["l0_checkpoint"] == str(l0_ckpt)
    assert plan["nav_progress_schedule"] == [0.001, 0.0005, 0.0, 0.0]
    hp = plan["hyperparams"]
    assert hp["batch_size"] == 512
    assert hp["use_bf16"] is True
    assert hp["staged_bptt_chunks"] == "32:1.0"
    assert plan["staged_bptt_chunk_schedule"] == [32, 32, 32, 32]
    assert hp["num_minibatches"] == 4
    assert hp["randomize_stage"] is True
    assert hp["cache_stage_prob"] == pytest.approx(0.0)
    assert hp["cache_near_spawn_prob"] == pytest.approx(0.0)
    assert hp["attacker_frag_stock_max"] == 0
    assert hp["lower_ent_coef"] == pytest.approx(0.0012)
    assert hp["capture_progress_scale"] == pytest.approx(1.5)
    assert hp["cache_damage_scale"] == pytest.approx(0.005)
    assert hp["counterattack_disable"] is False
    assert hp["include_l2_order"] is True
    assert hp["obs_min_std"] is None

    rc_no_ord, plan_no_ord, stderr_no_ord = _run_cli(
        "train_l1.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l1_no_ord"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--no-include-l2-order",
            "--dry-run",
        ],
    )
    assert rc_no_ord == 0, stderr_no_ord
    assert plan_no_ord["hyperparams"]["include_l2_order"] is False

    rc_std, plan_std, stderr_std = _run_cli(
        "train_l1.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l1_std"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--obs-min-std",
            "0.05",
            "--cache-near-spawn-prob",
            "0.35",
            "--dry-run",
        ],
    )
    assert rc_std == 0, stderr_std
    assert plan_std["hyperparams"]["cache_near_spawn_prob"] == pytest.approx(0.35)
    assert plan_std["hyperparams"]["obs_min_std"] == pytest.approx(0.05)

    rc_ord, plan_ord, stderr_ord = _run_cli(
        "train_l1.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l1_ord"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--include-l2-order",
            "--l2-order-dropout-prob",
            "0.3",
            "--dry-run",
        ],
    )
    assert rc_ord == 0, stderr_ord
    assert plan_ord["hyperparams"]["include_l2_order"] is True
    assert plan_ord["hyperparams"]["l2_order_dropout_prob"] == pytest.approx(0.3)


def test_train_l2_dry_run_defaults_and_defender_ratio(tmp_path: Path) -> None:
    l0_ckpt = tmp_path / "l0" / "checkpoints" / "best"
    l1_ckpt = tmp_path / "l1" / "checkpoints" / "best"
    rc, plan, stderr = _run_cli(
        "train_l2.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--l1-checkpoint",
            str(l1_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l2"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--dry-run",
        ],
    )
    assert rc == 0, stderr
    assert plan["level"] == "level2"
    assert plan["l0_checkpoint"] == str(l0_ckpt)
    assert plan["l1_checkpoint"] == str(l1_ckpt)
    hp = plan["hyperparams"]
    assert hp["batch_size"] == 512
    assert hp["use_bf16"] is True
    assert hp["staged_bptt_chunks"] == "32:1.0"
    assert plan["staged_bptt_chunk_schedule"] == [32, 32, 32]
    assert hp["max_ticks"] == 6000
    assert plan["exam"]["max_ticks"] == 9000
    assert hp["randomize_stage"] is True
    assert hp["counterattack_disable"] is False
    assert hp["defender_ratio"] == pytest.approx(2.0)
    assert hp["reinforcement_waves"] is True
    assert hp["min_defenders"] is not None
    assert hp["max_defenders"] is not None
    assert hp["min_defenders"] <= hp["max_defenders"]
    assert hp["attacker_frag_stock_max"] == 0
    assert hp["cache_damage_scale"] == pytest.approx(0.015)
    assert hp["obs_min_std"] is None

    rc_std, plan_std, stderr_std = _run_cli(
        "train_l2.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--l1-checkpoint",
            str(l1_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l2_std"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--obs-min-std",
            "0.05",
            "--dry-run",
        ],
    )
    assert rc_std == 0, stderr_std
    assert plan_std["hyperparams"]["obs_min_std"] == pytest.approx(0.05)

    # Omitting --l1-checkpoint is allowed for direct L2 -> L0 execution.
    rc_direct, plan_direct, stderr_direct = _run_cli(
        "train_l2.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l2_direct"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--dry-run",
        ],
    )
    assert rc_direct == 0, stderr_direct
    assert plan_direct["l0_checkpoint"] == str(l0_ckpt)
    assert plan_direct["l1_checkpoint"] is None


def test_train_pipeline_dry_run_wires_best_checkpoints(tmp_path: Path) -> None:
    out_dir = tmp_path / "pipeline_run"
    rc, plan, stderr = _run_cli(
        "train_pipeline.py",
        [
            "--levels",
            "l0,l1,l2",
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--batch-size",
            "128",
            "--passes",
            "2",
            "--export-replays",
            "--dry-run",
        ],
    )
    assert rc == 0, stderr
    assert plan["levels"] == ["l0", "l1", "l2"]
    l0_best = str(out_dir / "l0" / "checkpoints" / "best")
    l1_best = str(out_dir / "l1" / "checkpoints" / "best")
    assert plan["wired_checkpoints"]["l0_best"] == l0_best
    assert plan["wired_checkpoints"]["l1_best"] == l1_best
    assert len(plan["stages"]) == 3

    stage_l0, stage_l1, stage_l2 = plan["stages"]
    assert "--export-replays" in stage_l0["argv"]
    assert "--l0-checkpoint" in stage_l1["argv"]
    assert l0_best in stage_l1["argv"]
    assert "--export-replays" in stage_l1["argv"]
    assert "--l0-checkpoint" in stage_l2["argv"]
    assert l0_best in stage_l2["argv"]
    assert "--l1-checkpoint" in stage_l2["argv"]
    assert l1_best in stage_l2["argv"]
    assert "--export-replays" in stage_l2["argv"]


def test_train_pipeline_requires_external_checkpoint_when_skipping_earlier_level(tmp_path: Path) -> None:
    pipeline = _load_script_module("train_pipeline")
    parser = pipeline.build_parser()
    args = parser.parse_args(
        [
            "--levels",
            "l1,l2",
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="--l0-checkpoint is required"):
        pipeline.build_pipeline_plan(args)

    args_ok = parser.parse_args(
        [
            "--levels",
            "l1,l2",
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "out"),
            "--l0-checkpoint",
            str(tmp_path / "ext_l0"),
        ]
    )
    plan = pipeline.build_pipeline_plan(args_ok)
    assert plan["wired_checkpoints"]["l0_best"] == str(tmp_path / "ext_l0")
    assert plan["wired_checkpoints"]["l1_best"] == str(tmp_path / "out" / "l1" / "checkpoints" / "best")


def test_snapshot_best_creates_immutable_snapshots_and_updates_best_symlink(tmp_path: Path) -> None:
    common = _load_script_module("_common")
    ckpt_dir = tmp_path / "checkpoints"
    latest_dir = ckpt_dir / "latest"
    latest_dir.mkdir(parents=True)
    (latest_dir / "meta.json").write_text(json.dumps({"step": 100}), encoding="utf-8")

    # First pass improves over -inf -> creates snap_step_000100 and best -> snap_step_000100.
    improved, best_score, snap1 = common._snapshot_best(
        ckpt_dir,
        latest_dir,
        step=100,
        score=2.5,
        best_score=float("-inf"),
    )
    assert improved is True
    assert best_score == pytest.approx(2.5)
    assert snap1 == ckpt_dir / "snap_step_000100"
    assert snap1.is_dir()
    best_link = ckpt_dir / "best"
    assert best_link.is_symlink()
    assert best_link.readlink() == Path("snap_step_000100")

    # Mutate latest and re-call with same step -> existing snapshot must stay immutable.
    (latest_dir / "meta.json").write_text(json.dumps({"step": 100, "mutated": True}), encoding="utf-8")
    improved_same, best_same, snap_same = common._snapshot_best(
        ckpt_dir,
        latest_dir,
        step=100,
        score=3.0,
        best_score=best_score,
    )
    assert improved_same is True
    assert best_same == pytest.approx(3.0)
    assert snap_same == snap1
    assert json.loads((snap1 / "meta.json").read_text(encoding="utf-8")) == {"step": 100}

    # Lower score on step 200 with always_snapshot=True creates snapshot but keeps best pointing at step 100.
    (latest_dir / "meta.json").write_text(json.dumps({"step": 200}), encoding="utf-8")
    improved2, best2, snap2 = common._snapshot_best(
        ckpt_dir,
        latest_dir,
        step=200,
        score=1.0,
        best_score=best_same,
        always_snapshot=True,
    )
    assert improved2 is False
    assert best2 == pytest.approx(3.0)
    assert snap2 == ckpt_dir / "snap_step_000200"
    assert snap2.is_dir()
    assert best_link.readlink() == Path("snap_step_000100")

    # Higher score on step 300 atomically updates best -> snap_step_000300.
    (latest_dir / "meta.json").write_text(json.dumps({"step": 300}), encoding="utf-8")
    improved3, best3, snap3 = common._snapshot_best(
        ckpt_dir,
        latest_dir,
        step=300,
        score=5.0,
        best_score=best2,
    )
    assert improved3 is True
    assert best3 == pytest.approx(5.0)
    assert snap3 == ckpt_dir / "snap_step_000300"
    assert best_link.readlink() == Path("snap_step_000300")


def test_sync_dashboard_exams_appends_deduplicates_and_mirrors(tmp_path: Path) -> None:
    common = _load_script_module("_common")
    run_dir = tmp_path / "run"
    mirror_dir = tmp_path / "dashboard"
    run_dir.mkdir()

    # Seed legacy single-dict exams.json to verify migration into {"exams": [...]}.
    legacy_entry = {
        "checkpoint": "snap_step_000050",
        "stage": "level0-8v8",
        "step": 50,
        "passed": False,
        "scores": {"win_rate": 0.1, "mean_reward": 0.2},
    }
    (run_dir / "exams.json").write_text(json.dumps(legacy_entry), encoding="utf-8")

    entry_100 = {
        "checkpoint": "snap_step_000100",
        "stage": "level0-8v8",
        "step": 100,
        "passed": True,
        "elo": 1045.0,
        "scores": {"win_rate": 0.6, "mean_reward": 1.4},
    }
    out = common._sync_dashboard_exams(run_dir, entry_100, extra_dashboard_dirs=[mirror_dir])
    assert out == run_dir / "exams.json"

    doc = json.loads(out.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    assert [row["step"] for row in doc["exams"]] == [50, 100]

    mirror_doc = json.loads((mirror_dir / "exams.json").read_text(encoding="utf-8"))
    assert mirror_doc == doc

    # Updating the same (checkpoint, stage, step) replaces in-place instead of duplicating.
    updated_100 = {**entry_100, "elo": 1060.0}
    common._sync_dashboard_exams(run_dir, updated_100, extra_dashboard_dirs=[mirror_dir])
    doc2 = json.loads(out.read_text(encoding="utf-8"))
    assert len(doc2["exams"]) == 2
    assert doc2["exams"][1]["elo"] == pytest.approx(1060.0)

    # Missing numeric step is rejected.
    with pytest.raises(ValueError, match="numeric 'step'"):
        common._sync_dashboard_exams(run_dir, {"checkpoint": "x", "stage": "s", "scores": {}})


def test_common_helpers_map_discovery_cache_and_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    common = _load_script_module("_common")

    # Map discovery refuses generated maps and resolves existing .simmap.json files.
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "ministry_coop.simmap.json").write_text("{}", encoding="utf-8")
    (maps_dir / "market_coop.simmap.json").write_text("{}", encoding="utf-8")
    found = common.discover_maps(maps_dir, ["ministry_coop", "market_coop", "missing_coop"])
    assert [p.name for p in found] == ["ministry_coop.simmap.json", "market_coop.simmap.json"]

    with pytest.raises(FileNotFoundError, match="Missing required maps"):
        common.discover_maps(maps_dir, ["ministry_coop", "missing_coop"], require_all=True)

    with pytest.raises(ValueError, match="Generated maps"):
        common.discover_maps(maps_dir, ["mg_generated_coop"])

    # JAX cache configuration creates directory and sets environment variables.
    cache_dir = tmp_path / "jax_cache"
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.delenv("MAPGEN_CORE_MAPSPEC_CACHE", raising=False)
    resolved = common.configure_jax_cache(cache_dir)
    assert resolved == cache_dir.resolve()
    assert cache_dir.is_dir()
    assert os.environ["JAX_COMPILATION_CACHE_DIR"] == str(cache_dir.resolve())
    assert os.environ["MAPGEN_CORE_MAPSPEC_CACHE"] == str(cache_dir.resolve() / "mapspecs")

    # Pre-existing MAPGEN_CORE_MAPSPEC_CACHE is respected rather than overwritten.
    custom_mapspec_dir = str((tmp_path / "custom_mapspecs").resolve())
    monkeypatch.setenv("MAPGEN_CORE_MAPSPEC_CACHE", custom_mapspec_dir)
    common.configure_jax_cache(tmp_path / "jax_cache_other")
    assert os.environ["MAPGEN_CORE_MAPSPEC_CACHE"] == custom_mapspec_dir

    # ExamBaselineCache round-trips persisted baselines cleanly on disk.
    baseline_file = cache_dir / "exam_baselines.json"
    cache1 = common.ExamBaselineCache(baseline_file)
    sample = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=1.2,
        kills_per_episode=3.0,
        deaths_per_episode=1.0,
        lives_ratio=0.75,
        objectives_per_round=1.5,
        damage_dealt_per_episode=250.0,
        episodes=32,
    )
    bundle = common.BaselineMetricsBundle(scripted=sample, random=sample, idle=sample)
    key = common.ExamBaselineCache.make_key({"kind": "unit_test"})
    cache1._put(key, bundle)
    cache2 = common.ExamBaselineCache(baseline_file)
    loaded = cache2._get(key)
    assert loaded == bundle

    # build_core_train_config preserves obs_min_std=None (per-channel default) and scalar overrides.
    cfg_default = common.build_core_train_config(
        iterations=5,
        batch_size=16,
        horizon=32,
        randomize_round_clock=True,
        include_l1_directive=True,
        obs_min_std=None,
    )
    assert cfg_default.iterations == 5
    assert cfg_default.randomize_round_clock is True
    assert cfg_default.include_l1_directive is True
    assert cfg_default.obs_min_std is None
    rl_cfg_default = cfg_default.to_rl_trainer_config(level="level0")
    assert isinstance(rl_cfg_default.obs_min_std, tuple)

    cfg_override = common.build_core_train_config(
        iterations=5,
        batch_size=16,
        horizon=32,
        obs_min_std=0.05,
    )
    assert cfg_override.obs_min_std == pytest.approx(0.05)
    rl_cfg_override = cfg_override.to_rl_trainer_config(level="level0")
    assert rl_cfg_override.obs_min_std == pytest.approx(0.05)

    with pytest.raises(TypeError, match="Unexpected CoreTrainConfig argument"):
        common.build_core_train_config(not_a_real_field=123)


def test_format_exam_entry_includes_combat_diagnostics() -> None:
    common = _load_script_module("_common")
    policy_m = CoreExamMetrics(
        win_rate=0.6,
        mean_reward=1.5,
        kills_per_episode=4.0,
        deaths_per_episode=1.0,
        lives_ratio=0.8,
        objectives_per_round=1.2,
        damage_dealt_per_episode=320.0,
        episodes=32,
        cache_damage_per_episode=85.0,
        frags_thrown_per_episode=2.25,
        fire_order_frac=0.14,
        no_vis_fire_frac=0.08,
        loaded_reload_frac=0.03,
        no_vis_median_pitch_deg=-4.5,
        target_route_angle_deg=27.5,
    )
    baseline = CoreExamMetrics(
        win_rate=0.2,
        mean_reward=0.1,
        kills_per_episode=1.0,
        deaths_per_episode=2.0,
        lives_ratio=0.4,
        objectives_per_round=0.2,
        damage_dealt_per_episode=80.0,
        episodes=32,
    )
    entry = common._format_exam_entry(
        checkpoint_name="snap_step_000100",
        stage="level0-8v8",
        step=100,
        policy_m=policy_m,
        baselines=common.BaselineMetricsBundle(scripted=baseline, random=baseline, idle=baseline),
        cfg=CoreExamConfig(episodes_per_map=32, max_ticks=300),
    )
    scores = entry["scores"]
    assert scores["cache_damage_per_episode"] == pytest.approx(85.0)
    assert scores["frags_thrown_per_episode"] == pytest.approx(2.25)
    assert scores["fire_order_frac"] == pytest.approx(0.14)
    assert scores["no_vis_fire_frac"] == pytest.approx(0.08)
    assert scores["loaded_reload_frac"] == pytest.approx(0.03)
    assert scores["no_vis_median_pitch_deg"] == pytest.approx(-4.5)
    assert scores["target_route_angle_deg"] == pytest.approx(27.5)


def _install_curriculum_pass_spies(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Spy on env/directive construction and stub the heavy JIT training loop."""
    combat_calls: list[dict[str, Any]] = []
    orig_make_combat = exams_l0_mod.make_l0_combat_env_from_map_spec

    def _spy_make_combat(*args: Any, **kwargs: Any) -> Any:
        combat_calls.append(dict(kwargs))
        return orig_make_combat(*args, **kwargs)

    wrapper_calls: list[dict[str, Any]] = []
    orig_wrap = hierarchy_mod.wrap_level0_env_with_synthetic_directives

    def _spy_wrap(*args: Any, **kwargs: Any) -> Any:
        wrapper_calls.append(dict(kwargs))
        return orig_wrap(*args, **kwargs)

    saved_ckpt: dict[str, Any] = {}

    def _stub_training_loop(
        train_state: Any,
        *_args: Any,
        loop_key: Any,
        **_kwargs: Any,
    ) -> tuple[Any, Any, dict[str, float]]:
        return train_state, loop_key, {"mean_reward": 0.5}

    def _stub_save_ckpt(path: Path, *_args: Any, **kwargs: Any) -> Path:
        saved_ckpt.update(kwargs)
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(exams_l0_mod, "make_l0_combat_env_from_map_spec", _spy_make_combat)
    monkeypatch.setattr(hierarchy_mod, "wrap_level0_env_with_synthetic_directives", _spy_wrap)
    monkeypatch.setattr(rl_core_mod, "init_train_state", lambda *_a, **_kw: object())
    monkeypatch.setattr(runner_mod, "_compile_map_train_steps", lambda *_a, **_kw: [object()])
    monkeypatch.setattr(runner_mod, "_run_training_loop", _stub_training_loop)
    monkeypatch.setattr(ckpt_mod, "save_core_checkpoint", _stub_save_ckpt)
    return combat_calls, wrapper_calls, saved_ckpt


@pytest.mark.parametrize("include_l1_directive", [True, False])
@pytest.mark.parametrize("pickup_order_prob", [0.0, 0.15])
def test_train_l0_curriculum_pass_wires_directives_and_spawn_probabilities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_l1_directive: bool,
    pickup_order_prob: float,
) -> None:
    train_l0 = _load_script_module("train_l0")
    common = _load_script_module("_common")

    map_spec = runner_mod.default_training_map_spec(num_agents=16, num_rays=32)
    stage = train_l0.curriculum_pass_for_index(1)
    combat_calls, wrapper_calls, saved_ckpt = _install_curriculum_pass_spies(monkeypatch)

    cfg = common.build_core_train_config(
        iterations=1,
        batch_size=4,
        horizon=stage.horizon,
        hidden_dim=16,
        num_minibatches=1,
        num_epochs=1,
        learning_rate=stage.learning_rate,
        clip_eps=stage.clip_eps,
        ent_coef=stage.ent_coef,
        num_agents=16,
        num_rays=32,
        max_ticks=stage.max_ticks,
        seed=7,
        pickup_order_prob=pickup_order_prob,
        include_l1_directive=include_l1_directive,
        directive_renew_ticks=60 if include_l1_directive else 0,
    )

    out_dir = tmp_path / f"run_dir_{include_l1_directive}_{pickup_order_prob}"
    train_l0._train_l0_curriculum_pass([map_spec], out_dir, cfg, stage)

    assert len(combat_calls) == 1
    call = combat_calls[0]
    assert call["auto_reset"] is (not include_l1_directive)
    assert call["pickup_order_prob"] == pytest.approx(pickup_order_prob)
    assert call["pickup_grenade_prob"] == pytest.approx(cfg.pickup_grenade_prob)
    assert call["pickup_spawn_radius"] == pytest.approx(cfg.pickup_spawn_radius)
    assert call["pickup_reward"] == pytest.approx(cfg.pickup_reward)
    assert [
        call["off_axis_prob"],
        call["occluded_prob"],
        call["low_ammo_prob"],
        call["long_range_prob"],
        call["pitch_stop_prob"],
    ] == pytest.approx(
        [
            stage.off_axis_prob,
            stage.occluded_prob,
            stage.low_ammo_prob,
            stage.long_range_prob,
            stage.pitch_stop_prob,
        ]
    )

    expected_obs_dim = (
        l0_obs_dim(map_spec.config.caps)
        + (adapters_mod.PICKUP_ORDER_OBS_DIM if pickup_order_prob > 0.0 else 0)
        + (hierarchy_mod.L1_DIRECTIVE_DIM if include_l1_directive else 0)
    )
    expected_act_dim = adapters_mod.PICKUP_ACTION_DIM if pickup_order_prob > 0.0 else adapters_mod.FLAT_ACTION_DIM
    assert saved_ckpt["obs_dim"] == expected_obs_dim
    assert saved_ckpt["action_dim"] == expected_act_dim
    extra_meta = saved_ckpt["extra_meta"]
    assert extra_meta["include_l1_directive"] is include_l1_directive

    if include_l1_directive:
        assert len(wrapper_calls) == 1
        assert wrapper_calls[0]["controlled_agent"] == cfg.controlled_agent
        assert wrapper_calls[0]["auto_reset"] is True
        assert wrapper_calls[0]["directive_renew_ticks"] == 60
    else:
        assert wrapper_calls == []


@pytest.mark.parametrize(
    ("script_name", "extra_args"),
    [
        ("train_l0.py", []),
        ("train_l1.py", ["--l0-checkpoint", "l0_ckpt"]),
        ("train_l2.py", ["--l0-checkpoint", "l0_ckpt", "--l1-checkpoint", "l1_ckpt"]),
    ],
)
def test_export_replays_defaults_true_and_no_export_replays_disables_it(
    tmp_path: Path,
    script_name: str,
    extra_args: list[str],
) -> None:
    resolved_extra = [str(tmp_path / arg) if arg.endswith("_ckpt") else arg for arg in extra_args]
    base_args = [
        "--maps-dir",
        str(tmp_path / "maps"),
        "--out-dir",
        str(tmp_path / "run"),
        "--cache-dir",
        str(tmp_path / "cache"),
        *resolved_extra,
        "--dry-run",
    ]
    rc_default, plan_default, stderr_default = _run_cli(script_name, base_args)
    assert rc_default == 0, stderr_default
    assert plan_default["export_replays"] is True

    rc_disabled, plan_disabled, stderr_disabled = _run_cli(script_name, [*base_args, "--no-export-replays"])
    assert rc_disabled == 0, stderr_disabled
    assert plan_disabled["export_replays"] is False


def test_train_pipeline_no_export_replays_propagates_to_all_stages(tmp_path: Path) -> None:
    rc, plan, stderr = _run_cli(
        "train_pipeline.py",
        [
            "--levels",
            "l0,l1,l2",
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "pipeline_no_replays"),
            "--no-export-replays",
            "--dry-run",
        ],
    )
    assert rc == 0, stderr
    for stage in plan["stages"]:
        assert "--no-export-replays" in stage["argv"]
        assert "--export-replays" not in stage["argv"]


def test_spawn_pass_replay_export_runs_in_process_and_writes_log_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common = _load_script_module("_common")
    run_dir = tmp_path / "run_l1"
    maps_dir = tmp_path / "maps"
    l0_ckpt = tmp_path / "l0" / "checkpoints" / "best"
    expected_out = run_dir / "replays" / "step-00000100.json"

    captured: dict[str, Any] = {}

    def _fake_export_level(
        folder: Path,
        maps: Path,
        *,
        checkpoint: str = "latest",
        l0: Path | None = None,
        l1: Path | None = None,
        held_out: Any = (),
        episodes: int = 32,
        keep: int = 2,
        max_ticks: int = 600,
        seed: int = 42,
        max_frames: int | None = None,
    ) -> Path:
        del max_frames
        captured["folder"] = folder
        captured["maps"] = maps
        captured["checkpoint"] = checkpoint
        captured["l0"] = l0
        captured["l1"] = l1
        captured["held_out"] = tuple(held_out)
        captured["episodes"] = episodes
        captured["keep"] = keep
        captured["max_ticks"] = max_ticks
        captured["seed"] = seed
        expected_out.parent.mkdir(parents=True, exist_ok=True)
        expected_out.write_text("{}", encoding="utf-8")
        return expected_out

    def _fail_popen(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("subprocess.Popen must not be called for in-process replay export")

    monkeypatch.setattr(core_replays_mod, "export_level", _fake_export_level)
    monkeypatch.setattr(subprocess, "Popen", _fail_popen)

    handle = common.spawn_pass_replay_export(
        run_dir,
        maps_dir,
        checkpoint="snap_step_000100",
        l0_checkpoint=l0_ckpt,
        held_out=("heights_coop", "revolt_coop"),
        episodes=16,
        keep=2,
        max_ticks=1800,
        seed=42,
    )
    assert isinstance(handle, common.ReplayExportHandle)
    assert handle.checkpoint == "snap_step_000100"
    assert handle.returncode == 0
    assert handle.wait() == 0
    assert handle.output_path == expected_out
    assert handle.log_path == run_dir / "replays_export_snap_step_000100.log"
    assert handle.log_path.is_file()
    assert str(expected_out) in handle.log_path.read_text(encoding="utf-8")
    assert captured == {
        "folder": run_dir,
        "maps": maps_dir,
        "checkpoint": "snap_step_000100",
        "l0": l0_ckpt,
        "l1": None,
        "held_out": ("heights_coop", "revolt_coop"),
        "episodes": 16,
        "keep": 2,
        "max_ticks": 1800,
        "seed": 42,
    }

    exit_codes = common.wait_for_replay_exports([("snap_step_000100", handle)])
    assert exit_codes == {"snap_step_000100": 0}
    assert common.summarize_replay_exit_code(exit_codes) == 0


def test_spawn_pass_replay_export_logs_traceback_without_crashing_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common = _load_script_module("_common")
    run_dir = tmp_path / "run_l0"

    def _failing_export_level(*_args: Any, **_kwargs: Any) -> Path:
        raise RuntimeError("boom replay export")

    monkeypatch.setattr(core_replays_mod, "export_level", _failing_export_level)

    handle = common.spawn_pass_replay_export(
        run_dir,
        tmp_path / "maps",
        checkpoint="snap_step_000200",
    )
    assert isinstance(handle, common.ReplayExportHandle)
    assert handle.returncode == 1
    assert handle.wait() == 1
    assert handle.output_path is None
    assert handle.log_path == run_dir / "replays_export_snap_step_000200.log"
    log_text = handle.log_path.read_text(encoding="utf-8")
    assert "Traceback" in log_text
    assert "RuntimeError: boom replay export" in log_text

    exit_codes = common.wait_for_replay_exports([("snap_step_000200", handle)])
    assert exit_codes == {"snap_step_000200": 1}
    assert common.summarize_replay_exit_code(exit_codes) == 1


def test_spawn_pass_replay_export_supports_level2_and_skips_unknown_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common = _load_script_module("_common")
    assert "level2" in common._REPLAY_SUPPORTED_LEVELS

    run_dir = tmp_path / "run_l2"
    ckpt_dir = run_dir / "checkpoints" / "snap_step_000100"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "meta.json").write_text(json.dumps({"level": "level2", "step": 100}), encoding="utf-8")
    l1_ckpt = tmp_path / "l1" / "checkpoints" / "best"
    l0_ckpt = tmp_path / "l0" / "checkpoints" / "best"
    expected_out = run_dir / "replays" / "step-00000100.json"

    captured: dict[str, Any] = {}

    def _fake_export(
        folder: Path,
        maps: Path,
        *,
        checkpoint: str = "latest",
        l0: Path | None = None,
        l1: Path | None = None,
        **_kwargs: Any,
    ) -> Path:
        captured.update({"folder": folder, "maps": maps, "checkpoint": checkpoint, "l0": l0, "l1": l1})
        expected_out.parent.mkdir(parents=True, exist_ok=True)
        expected_out.write_text("{}", encoding="utf-8")
        return expected_out

    monkeypatch.setattr(core_replays_mod, "export_level", _fake_export)
    handle = common.spawn_pass_replay_export(
        run_dir,
        tmp_path / "maps",
        checkpoint="snap_step_000100",
        l1_checkpoint=l1_ckpt,
        l0_checkpoint=l0_ckpt,
    )
    assert isinstance(handle, common.ReplayExportHandle)
    assert handle.returncode == 0
    assert captured["l1"] == l1_ckpt
    assert captured["l0"] == l0_ckpt

    cmd = common.build_replay_export_cmd(
        run_dir,
        tmp_path / "maps",
        checkpoint="snap_step_000100",
        l1_checkpoint=l1_ckpt,
        l0_checkpoint=l0_ckpt,
    )
    assert "--l1" in cmd
    assert str(l1_ckpt) in cmd
    assert "--l0" in cmd
    assert str(l0_ckpt) in cmd

    # Unknown / unsupported levels are still skipped without calling export_level.
    bad_dir = tmp_path / "run_unknown"
    bad_ckpt = bad_dir / "checkpoints" / "snap_step_000100"
    bad_ckpt.mkdir(parents=True)
    (bad_ckpt / "meta.json").write_text(json.dumps({"level": "level99", "step": 100}), encoding="utf-8")

    def _fail_export(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("export_level must not be called for unsupported levels")

    monkeypatch.setattr(core_replays_mod, "export_level", _fail_export)
    assert common.spawn_pass_replay_export(bad_dir, tmp_path / "maps", checkpoint="snap_step_000100") is None
    assert not (bad_dir / "replays_export_snap_step_000100.log").exists()


def test_spawn_pass_replay_export_forwards_map_specs_and_async_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common = _load_script_module("_common")
    run_dir = tmp_path / "run_l0"
    maps_dir = tmp_path / "maps"
    cache_dir = tmp_path / "mapspecs"
    expected_out = run_dir / "replays" / "step-00000100.json"
    captured: dict[str, Any] = {}
    pending_future: Future[Path] = Future()

    def _fake_export_level(
        folder: Path,
        maps: Path,
        *,
        checkpoint: str = "latest",
        map_specs: Any = None,
        map_cache_dir: Path | None = None,
        async_write: bool = False,
        **_kwargs: Any,
    ) -> Path:
        captured["folder"] = folder
        captured["maps"] = maps
        captured["checkpoint"] = checkpoint
        captured["map_specs"] = map_specs
        captured["map_cache_dir"] = map_cache_dir
        captured["async_write"] = async_write
        return expected_out

    monkeypatch.setattr(core_replays_mod, "export_level", _fake_export_level)
    monkeypatch.setattr(core_replays_mod, "pop_last_replay_write_future", lambda: pending_future)

    sentinel_specs = {"heights_coop": object()}
    handle = common.spawn_pass_replay_export(
        run_dir,
        maps_dir,
        checkpoint="snap_step_000100",
        map_specs=sentinel_specs,
        map_cache_dir=cache_dir,
        async_write=True,
    )
    assert isinstance(handle, common.ReplayExportHandle)
    assert handle.write_future is pending_future
    assert captured == {
        "folder": run_dir,
        "maps": maps_dir,
        "checkpoint": "snap_step_000100",
        "map_specs": sentinel_specs,
        "map_cache_dir": cache_dir,
        "async_write": True,
    }

    expected_out.parent.mkdir(parents=True, exist_ok=True)
    expected_out.write_text('{"ok":true}', encoding="utf-8")
    pending_future.set_result(expected_out)

    exit_codes = common.wait_for_replay_exports([("snap_step_000100", handle)])
    assert exit_codes == {"snap_step_000100": 0}
    assert str(expected_out) in handle.log_path.read_text(encoding="utf-8")

    # Background write failures are caught and logged without crashing wait_for_replay_exports.
    failing_future: Future[Path] = Future()
    failing_future.set_exception(OSError("disk full"))
    monkeypatch.setattr(core_replays_mod, "pop_last_replay_write_future", lambda: failing_future)
    bad_handle = common.spawn_pass_replay_export(
        run_dir,
        maps_dir,
        checkpoint="snap_step_000200",
        async_write=True,
    )
    assert isinstance(bad_handle, common.ReplayExportHandle)
    bad_codes = common.wait_for_replay_exports([("snap_step_000200", bad_handle)])
    assert bad_codes == {"snap_step_000200": 1}
    assert "OSError: disk full" in bad_handle.log_path.read_text(encoding="utf-8")


def test_spawn_pass_replay_export_forwards_preloaded_policy_and_pad_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common = _load_script_module("_common")
    run_dir = tmp_path / "run_l2"
    maps_dir = tmp_path / "maps"
    expected_out = run_dir / "replays" / "step-00000100.json"
    captured: dict[str, Any] = {}

    def _fake_export_level(
        folder: Path,
        maps: Path,
        *,
        checkpoint: str = "latest",
        policy: Any = None,
        lower_policy: Any = None,
        l1_policy: Any = None,
        l0_policy: Any = None,
        pad_target: Any = None,
        **_kwargs: Any,
    ) -> Path:
        captured.update(
            {
                "folder": folder,
                "maps": maps,
                "checkpoint": checkpoint,
                "policy": policy,
                "lower_policy": lower_policy,
                "l1_policy": l1_policy,
                "l0_policy": l0_policy,
                "pad_target": pad_target,
            }
        )
        expected_out.parent.mkdir(parents=True, exist_ok=True)
        expected_out.write_text("{}", encoding="utf-8")
        return expected_out

    def _fail_popen(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("subprocess.Popen must not be called")

    monkeypatch.setattr(core_replays_mod, "export_level", _fake_export_level)
    monkeypatch.setattr(subprocess, "Popen", _fail_popen)

    s_pol, s_low, s_l1, s_l0, s_pad = object(), object(), object(), object(), object()
    handle = common.spawn_pass_replay_export(
        run_dir,
        maps_dir,
        checkpoint="snap_step_000100",
        policy=s_pol,
        lower_policy=s_low,
        l1_policy=s_l1,
        l0_policy=s_l0,
        pad_target=s_pad,
    )
    assert isinstance(handle, common.ReplayExportHandle)
    assert handle.returncode == 0
    assert captured == {
        "folder": run_dir,
        "maps": maps_dir,
        "checkpoint": "snap_step_000100",
        "policy": s_pol,
        "lower_policy": s_low,
        "l1_policy": s_l1,
        "l0_policy": s_l0,
        "pad_target": s_pad,
    }


def test_train_l0_flushes_background_replay_writes_on_mid_run_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_l0 = _load_script_module("train_l0")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    for name in ("ministry_coop", "heights_coop"):
        (maps_dir / f"{name}.simmap.json").write_text("{}", encoding="utf-8")
    out_dir = tmp_path / "run_l0"
    flush_calls = 0

    def _counting_flush() -> None:
        nonlocal flush_calls
        flush_calls += 1

    def _boom_train(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated mid-run failure")

    monkeypatch.setattr(train_l0, "flush_background_replay_writes", _counting_flush)
    monkeypatch.setattr(train_l0, "load_map_specs_with_rules", lambda paths, **_kw: [object() for _ in paths])
    monkeypatch.setattr(train_l0, "_resize_map_specs_agents", lambda specs, _n: specs)
    monkeypatch.setattr(train_l0, "_configure_map_specs_for_stage", lambda specs, _st, n: (specs, n))
    monkeypatch.setattr(train_l0, "_build_l0_curriculum_session", lambda *_a, **_kw: object())
    monkeypatch.setattr(train_l0, "_train_l0_curriculum_pass_with_state", _boom_train)

    parser = train_l0.build_parser()
    args = parser.parse_args(
        [
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(out_dir),
            "--passes",
            "1",
            "--iterations-per-pass",
            "1",
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "heights_coop",
        ]
    )
    with pytest.raises(RuntimeError, match="simulated mid-run failure"):
        train_l0.run_training(args)
    assert flush_calls == 1


def test_resolve_pass_checkpoint_name_prefers_snapshot_then_step_then_latest(tmp_path: Path) -> None:
    common = _load_script_module("_common")
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()

    assert common.resolve_pass_checkpoint_name(ckpt_dir, step=100) == "latest"

    step_dir = ckpt_dir / "step_000100"
    step_dir.mkdir()
    assert common.resolve_pass_checkpoint_name(ckpt_dir, step=100) == "step_000100"

    snap_dir = ckpt_dir / "snap_step_000100"
    snap_dir.mkdir()
    assert common.resolve_pass_checkpoint_name(ckpt_dir, step=100) == "snap_step_000100"
    assert common.resolve_pass_checkpoint_name(ckpt_dir, step=100, snap_dir=snap_dir) == "snap_step_000100"


def test_exam_gate_score_ranks_partial_progress_when_win_rate_is_zero() -> None:
    common = _load_script_module("_common")

    assert common.exam_gate_score({}) == float("-inf")

    base_scores = {
        "win_rate": 0.0,
        "mean_reward": -1.0,
        "objectives_per_round": 0.0,
        "kills_per_episode": 0.0,
        "team_kills_per_episode": 0.0,
        "directive_progress_u": 0.0,
    }
    base = common.exam_gate_score({"scores": base_scores})
    assert base == pytest.approx(-1.0)

    higher_obj = common.exam_gate_score({"scores": {**base_scores, "objectives_per_round": 0.5}})
    higher_progress = common.exam_gate_score({"scores": {**base_scores, "directive_progress_u": 400.0}})
    higher_kills = common.exam_gate_score({"scores": {**base_scores, "kills_per_episode": 2.0}})
    more_team_kills = common.exam_gate_score({"scores": {**base_scores, "team_kills_per_episode": 1.0}})
    full_win = common.exam_gate_score({"scores": {**base_scores, "win_rate": 0.5}})

    assert higher_obj > base
    assert higher_progress > base
    assert higher_kills > base
    assert more_team_kills < base
    assert full_win > higher_obj
    assert full_win > higher_kills
    assert full_win > higher_progress


def test_train_l0_reload_log_std_flag_and_override(tmp_path: Path) -> None:
    """--reload-log-std parses into build_plan and overrides pi_log_std[10] on init and checkpoint resume."""
    train_l0 = _load_script_module("train_l0")
    args = train_l0.build_parser().parse_args(
        [
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "out"),
            "--reload-log-std",
            "-1.9",
            "--dry-run",
        ]
    )
    assert args.reload_log_std == pytest.approx(-1.9)
    plan = train_l0.build_plan(args)
    assert plan["hyperparams"]["reload_log_std"] == pytest.approx(-1.9)

    with pytest.raises(ValueError, match="finite"):
        runner_mod.CoreTrainConfig(reload_log_std=float("nan"))

    # End-to-end init + resume override via train_level0_core (0 iterations isolates init/resume state).
    map_spec = runner_mod.default_training_map_spec()
    init_dir = tmp_path / "init_run"
    init_res = runner_mod.train_level0_core(
        [map_spec],
        init_dir,
        runner_mod.CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            action_dist="tanh_gaussian",
            reload_log_std=-1.9,
            seed=11,
        ),
    )
    assert init_res.checkpoint_path is not None

    env_spec, reset_fn, _ = adapters_mod.make_level0_env_from_map_spec(map_spec, batch_size=2)
    template = rl_core_mod.init_train_state(
        jax.random.PRNGKey(0),
        env_spec,
        reset_fn,
        map_spec.tables,
        runner_mod.CoreTrainConfig(
            batch_size=2, horizon=4, hidden_dim=16, num_minibatches=2, action_dist="tanh_gaussian"
        ).to_rl_trainer_config(level="level0"),
    )
    loaded_init = ckpt_mod.load_core_checkpoint(init_res.checkpoint_path, template)
    assert loaded_init.train_state.params.pi_log_std is not None
    log_std_init = np.asarray(jax.device_get(loaded_init.train_state.params.pi_log_std), dtype=np.float32)
    assert float(log_std_init[runner_mod.ACTION_RELOAD_INDEX]) == pytest.approx(-1.9, abs=1e-5)
    # Other channels remain at their initial 0.0 value.
    other_mask = np.arange(log_std_init.shape[0]) != runner_mod.ACTION_RELOAD_INDEX
    np.testing.assert_allclose(log_std_init[other_mask], 0.0, atol=1e-6)

    # Save a checkpoint with a different reload log_std (-0.89), then resume with reload_log_std=-2.1.
    seeded_state = runner_mod.apply_reload_log_std_override(loaded_init.train_state, -0.89)
    seeded_ckpt = tmp_path / "seeded_ckpt"
    ckpt_mod.save_core_checkpoint(
        seeded_ckpt,
        seeded_state,
        level="level0",
        obs_dim=int(np.prod(env_spec.obs_spec.shape)),
        action_dim=int(np.prod(env_spec.action_spec.shape)),
        config=runner_mod.CoreTrainConfig(
            batch_size=2, horizon=4, hidden_dim=16, num_minibatches=2, action_dist="tanh_gaussian"
        ),
        step=5,
        prng_key=jax.random.PRNGKey(3),
    )
    resume_dir = tmp_path / "resume_run"
    resume_res = runner_mod.train_level0_core(
        [map_spec],
        resume_dir,
        runner_mod.CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            action_dist="tanh_gaussian",
            resume_from=seeded_ckpt,
            reload_log_std=-2.1,
            seed=12,
        ),
    )
    assert resume_res.checkpoint_path is not None
    loaded_resume = ckpt_mod.load_core_checkpoint(resume_res.checkpoint_path, template)
    assert loaded_resume.train_state.params.pi_log_std is not None
    log_std_resume = np.asarray(jax.device_get(loaded_resume.train_state.params.pi_log_std), dtype=np.float32)
    assert float(log_std_resume[runner_mod.ACTION_RELOAD_INDEX]) == pytest.approx(-2.1, abs=1e-5)
    assert jnp.isfinite(loaded_resume.train_state.params.pi_log_std).all()


def test_train_l0_curriculum_reuses_single_compiled_step_across_all_stages(tmp_path: Path) -> None:
    """All 5 L0 curriculum stages share one compiled XLA executable on compact 10-agent training specs."""
    train_l0 = _load_script_module("train_l0")
    common = _load_script_module("_common")

    map_spec_16 = runner_mod.default_training_map_spec(num_agents=16, num_rays=32)
    fit_specs_10 = train_l0._resize_map_specs_agents([map_spec_16], 10)
    assert fit_specs_10[0].config.caps.agents == 10
    assert l0_obs_dim(fit_specs_10[0].config.caps) == l0_obs_dim(map_spec_16.config.caps)

    # Verify compact 10-agent spec accommodates 1 controlled + 3 allies + 6 enemies via spare-slot promotion.
    _, dyn_reset, _ = exams_l0_mod.make_l0_combat_env_from_map_spec(
        fit_specs_10[0],
        batch_size=4,
        dynamic_stage_params=True,
    )
    full_stage_params = exams_l0_mod.make_l0_combat_stage_params(
        num_allies=3,
        num_enemies=6,
        randomize_team_sizes=False,
        scatter_enemies=False,
        randomize_initial_state=False,
        max_ticks=600,
    )
    st_full, _ = dyn_reset(
        jax.random.PRNGKey(0), exams_l0_mod.L0CombatEnvParams(fit_specs_10[0].tables, full_stage_params)
    )
    active_counts = np.asarray(jax.device_get(jnp.sum(st_full.agents.active_mask, axis=1)))
    assert np.all(active_counts == 10)
    ctrl_team = st_full.agents.team[:, 0:1]
    enemy_counts = np.asarray(
        jax.device_get(jnp.sum(st_full.agents.active_mask & (st_full.agents.team != ctrl_team), axis=1))
    )
    assert np.all(enemy_counts == 6)

    # Build one compiled curriculum session and run all 5 stages with uniform horizon=4.
    horizon = 4
    stage0 = dataclasses.replace(train_l0.curriculum_pass_for_index(0), horizon=horizon)
    base_cfg = common.build_core_train_config(
        iterations=1,
        batch_size=2,
        horizon=horizon,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        learning_rate=stage0.learning_rate,
        clip_eps=stage0.clip_eps,
        ent_coef=stage0.ent_coef,
        num_agents=10,
        num_rays=32,
        max_ticks=stage0.max_ticks,
        seed=11,
        pickup_order_prob=0.15,
        include_l1_directive=True,
        directive_renew_ticks=60,
    )
    session = train_l0._build_l0_curriculum_session(fit_specs_10, base_cfg, stage0)
    compiled_step = session.train_steps[0]
    jit_fn = compiled_step.func
    cache_before = jit_fn._cache_size()

    out_dir = tmp_path / "l0_zero_recompile"
    resume_from: Path | None = None
    cache_after_pass0: int | None = None
    for pass_idx in range(len(train_l0.DEFAULT_L0_CURRICULUM)):
        stage = dataclasses.replace(train_l0.curriculum_pass_for_index(pass_idx), horizon=horizon)
        cfg = dataclasses.replace(
            base_cfg,
            learning_rate=stage.learning_rate,
            clip_eps=stage.clip_eps,
            ent_coef=stage.ent_coef,
            max_ticks=stage.max_ticks,
            seed=11 + pass_idx,
            resume_from=resume_from,
        )
        res = train_l0._train_l0_curriculum_pass(fit_specs_10, out_dir, cfg, stage, compiled_session=session)
        resume_from = res.checkpoint_path
        cur_cache = jit_fn._cache_size()
        if pass_idx == 0:
            assert cur_cache == cache_before + 1
            cache_after_pass0 = cur_cache
        else:
            assert cur_cache == cache_after_pass0, (
                f"Stage {stage.name} (pass {pass_idx + 1}) triggered an XLA recompile "
                f"(cache_size={cur_cache}, expected {cache_after_pass0})"
            )


def test_dynamic_ppo_hparams_matches_static_train_step() -> None:
    """make_train_step_with_dynamic_hparams produces matching updates to make_train_step_with_params."""
    map_spec = runner_mod.default_training_map_spec(num_agents=10, num_rays=32)
    env_spec, reset_fn, step_fn = adapters_mod.make_level0_env_from_map_spec(
        map_spec, batch_size=2, max_ticks=32, auto_reset=True
    )
    rl_cfg = runner_mod.CoreTrainConfig(
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        learning_rate=2e-4,
        clip_eps=0.15,
        ent_coef=0.002,
    ).to_rl_trainer_config(level="level0")

    state_static = rl_core_mod.init_train_state(jax.random.PRNGKey(0), env_spec, reset_fn, map_spec.tables, rl_cfg)
    state_dyn = rl_core_mod.init_train_state(jax.random.PRNGKey(0), env_spec, reset_fn, map_spec.tables, rl_cfg)

    static_step = rl_core_mod.make_train_step_with_params(env_spec, step_fn, reset_fn, rl_cfg)
    dyn_step = rl_core_mod.make_train_step_with_dynamic_hparams(env_spec, step_fn, reset_fn, rl_cfg)
    dyn_hp = rl_core_mod.make_dynamic_ppo_hparams(
        learning_rate=rl_cfg.learning_rate,
        clip_eps=rl_cfg.clip_eps,
        ent_coef=rl_cfg.ent_coef,
    )

    next_static, m_static = static_step(jax.random.PRNGKey(7), state_static, map_spec.tables)
    next_dyn, m_dyn = dyn_step(jax.random.PRNGKey(7), state_dyn, map_spec.tables, dyn_hp)

    for a, b in zip(jax.tree.leaves(next_static.params), jax.tree.leaves(next_dyn.params), strict=True):
        np.testing.assert_allclose(np.asarray(jax.device_get(a)), np.asarray(jax.device_get(b)), atol=1e-6, rtol=1e-6)
    for k in m_static:
        assert float(jax.device_get(m_dyn[k])) == pytest.approx(float(jax.device_get(m_static[k])), abs=1e-6)


def test_pad_map_specs_to_common_shape_unifies_multi_map_compile_signature() -> None:
    """Padding maps with different nav/grid/stage shapes yields one shared XLA compile signature."""
    spec_small = runner_mod.default_training_map_spec(num_agents=10, num_rays=32)
    # Build a second spec with larger area/edge/grid/stage shapes and different rules.
    bigger_caps = dataclasses.replace(spec_small.config.caps, areas=128, edges=512)
    t = spec_small.tables
    spec_big = spec_small._replace(
        map_name="synthetic_big",
        config=dataclasses.replace(spec_small.config, caps=bigger_caps),
        rules=dataclasses.replace(spec_small.rules, num_stages=3, stage_is_cache=(False, True, False)),
        tables=t._replace(
            area_centers=jnp.pad(t.area_centers, [(0, 64), (0, 0)]),
            area_rects=jnp.pad(t.area_rects, [(0, 64), (0, 0)]),
            area_heights=jnp.pad(t.area_heights, [(0, 64), (0, 0)]),
            edge_src=jnp.pad(t.edge_src, [(0, 256)], constant_values=-1),
            edge_dst=jnp.pad(t.edge_dst, [(0, 256)], constant_values=-1),
            edge_flags=jnp.pad(t.edge_flags, [(0, 256)]),
            walk_next=jnp.pad(t.walk_next, [(0, 64), (0, 64)], constant_values=-1),
            walk_dist=jnp.pad(t.walk_dist, [(0, 64), (0, 64)], constant_values=float("inf")),
            hull_sdf_stand=(
                None
                if t.hull_sdf_stand is None
                else jnp.pad(t.hull_sdf_stand, [(0, 8), (0, 12)], constant_values=-16.0)
            ),
            hull_sdf_crouch=(
                None
                if t.hull_sdf_crouch is None
                else jnp.pad(t.hull_sdf_crouch, [(0, 8), (0, 12)], constant_values=-16.0)
            ),
            sight_table=None if t.sight_table is None else jnp.pad(t.sight_table, [(0, 64), (0, 64)]),
            area_light=None if t.area_light is None else jnp.pad(t.area_light, [(0, 64)], constant_values=300.0),
        ),
    )

    assert _tables_cache_signature(spec_small) != _tables_cache_signature(spec_big)
    orig_small_digest = _compute_single_map_digest(spec_small)
    orig_big_digest = _compute_single_map_digest(spec_big)
    padded_small, padded_big = pad_map_specs_to_common_shape([spec_small, spec_big], unify_rules=True)
    assert _tables_cache_signature(padded_small) == _tables_cache_signature(padded_big)
    assert _compute_single_map_digest(padded_small) == orig_small_digest
    assert _compute_single_map_digest(padded_big) == orig_big_digest

    # Verify simulation reset and step on padded_small match spec_small bit-identically.
    _, reset_orig, step_orig = adapters_mod.make_level0_env_from_map_spec(spec_small, batch_size=2, max_ticks=32)
    _, reset_pad, step_pad = adapters_mod.make_level0_env_from_map_spec(padded_small, batch_size=2, max_ticks=32)
    st_o, obs_o = reset_orig(jax.random.PRNGKey(3), spec_small.tables)
    st_p, obs_p = reset_pad(jax.random.PRNGKey(3), padded_small.tables)
    np.testing.assert_array_equal(np.asarray(jax.device_get(obs_o)), np.asarray(jax.device_get(obs_p)))
    act = jnp.zeros((2, adapters_mod.FLAT_ACTION_DIM), dtype=jnp.float32)
    _, out_o = step_orig(jax.random.PRNGKey(4), st_o, act, spec_small.tables)
    _, out_p = step_pad(jax.random.PRNGKey(4), st_p, act, padded_small.tables)
    np.testing.assert_array_equal(np.asarray(jax.device_get(out_o.obs)), np.asarray(jax.device_get(out_p.obs)))
    np.testing.assert_array_equal(np.asarray(jax.device_get(out_o.reward)), np.asarray(jax.device_get(out_p.reward)))


def _make_resized_synthetic_map_spec(base: Any, *, name: str, target_areas: int, target_edges: int) -> Any:
    """Build a synthetic MapSpec with larger area/edge buckets and table shapes for padding tests."""
    t = base.tables
    cur_areas = int(t.area_centers.shape[0])
    cur_edges = int(t.edge_src.shape[0])
    da = target_areas - cur_areas
    de = target_edges - cur_edges
    new_caps = dataclasses.replace(base.config.caps, areas=target_areas, edges=target_edges)
    return base._replace(
        map_name=name,
        config=dataclasses.replace(base.config, caps=new_caps),
        rules=dataclasses.replace(base.rules, num_stages=3, stage_is_cache=(False, True, False)),
        tables=t._replace(
            area_centers=jnp.pad(t.area_centers, [(0, da), (0, 0)]),
            area_rects=jnp.pad(t.area_rects, [(0, da), (0, 0)]),
            area_heights=jnp.pad(t.area_heights, [(0, da), (0, 0)]),
            edge_src=jnp.pad(t.edge_src, [(0, de)], constant_values=-1),
            edge_dst=jnp.pad(t.edge_dst, [(0, de)], constant_values=-1),
            edge_flags=jnp.pad(t.edge_flags, [(0, de)]),
            walk_next=jnp.pad(t.walk_next, [(0, da), (0, da)], constant_values=-1),
            walk_dist=jnp.pad(t.walk_dist, [(0, da), (0, da)], constant_values=float("inf")),
            hull_sdf_stand=(
                None
                if t.hull_sdf_stand is None
                else jnp.pad(t.hull_sdf_stand, [(0, 8), (0, 12)], constant_values=-16.0)
            ),
            hull_sdf_crouch=(
                None
                if t.hull_sdf_crouch is None
                else jnp.pad(t.hull_sdf_crouch, [(0, 8), (0, 12)], constant_values=-16.0)
            ),
            sight_table=None if t.sight_table is None else jnp.pad(t.sight_table, [(0, da), (0, da)]),
            area_light=None if t.area_light is None else jnp.pad(t.area_light, [(0, da)], constant_values=300.0),
        ),
    )


def _map_spec_table_nbytes(spec: Any) -> int:
    """Return total resident array bytes held by a MapSpec's static tables."""
    total = 0
    for leaf in jax.tree_util.tree_leaves(spec.tables):
        if isinstance(leaf, (jax.Array, np.ndarray)):
            total += int(leaf.size * leaf.dtype.itemsize)
    return total


def test_lazy_common_map_padding_matches_eager_bit_exact_with_zero_extra_recompiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lazy on-demand map padding matches eager padding bit-identically with one shared XLA compile."""
    spec_small = runner_mod.default_training_map_spec(num_agents=4, num_rays=8)
    spec_big = _make_resized_synthetic_map_spec(spec_small, name="synthetic_big", target_areas=128, target_edges=512)
    unpadded_specs = [spec_small, spec_big]

    target = compute_common_map_pad_target(unpadded_specs, unify_rules=True)
    eager_specs = pad_map_specs_to_common_shape(unpadded_specs, unify_rules=True)

    # Signatures and single-map padded arrays must match eager padding bit-for-bit.
    assert _tables_cache_signature(spec_small, pad_target=target) == _tables_cache_signature(eager_specs[0])
    assert _tables_cache_signature(spec_big, pad_target=target) == _tables_cache_signature(eager_specs[1])
    assert _tables_cache_signature(spec_small, pad_target=target) == _tables_cache_signature(
        spec_big, pad_target=target
    )

    for raw_spec, eager_spec in zip(unpadded_specs, eager_specs, strict=True):
        lazy_spec = pad_single_map_spec(raw_spec, target)
        assert lazy_spec.config == eager_spec.config
        assert lazy_spec.rules == eager_spec.rules
        assert lazy_spec.source_digest == eager_spec.source_digest
        for a, b in zip(
            jax.tree_util.tree_leaves(lazy_spec.tables),
            jax.tree_util.tree_leaves(eager_spec.tables),
            strict=True,
        ):
            if isinstance(a, (jax.Array, np.ndarray)):
                np.testing.assert_array_equal(np.asarray(jax.device_get(a)), np.asarray(jax.device_get(b)))

    # End-to-end rotating training via train_level0_core: lazy vs eager produce identical metrics and zero cache clears.
    clear_calls = 0
    orig_clear = jax.clear_caches

    def _counting_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1
        orig_clear()

    monkeypatch.setattr(jax, "clear_caches", _counting_clear)
    cfg = runner_mod.CoreTrainConfig(
        iterations=2,
        batch_size=1,
        horizon=2,
        hidden_dim=16,
        num_minibatches=1,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        max_ticks=8,
        map_rotate_every=1,
        seed=7,
    )
    # Run bit-exact eager-vs-lazy parity under disable_jit so the test exercises
    # map rotation, lazy padding, and cache-clear guards without 200s+ of CPU XLA compiles.
    with jax.disable_jit():
        res_eager = runner_mod.train_level0_core(eager_specs, tmp_path / "run_eager", cfg)
        res_lazy = runner_mod.train_level0_core(
            unpadded_specs,
            tmp_path / "run_lazy",
            cfg,
            pad_to_common_shape=True,
            unify_rules=True,
        )
    assert clear_calls == 0
    assert set(res_lazy.final_metrics.keys()) == set(res_eager.final_metrics.keys())
    for k in res_eager.final_metrics:
        assert res_lazy.final_metrics[k] == pytest.approx(res_eager.final_metrics[k], abs=0.0, rel=0.0)

    # Curriculum session in train_l0.py shares one compiled step across differing unpadded maps and matches eager.
    train_l0 = _load_script_module("train_l0")
    stage = train_l0.DEFAULT_L0_CURRICULUM[0]
    stage_small = dataclasses.replace(stage, horizon=2, max_ticks=8, num_allies=0, num_enemies=1)
    session_lazy = train_l0._build_l0_curriculum_session(unpadded_specs, cfg, stage_small)
    assert session_lazy.train_steps[0] is session_lazy.train_steps[1]
    assert session_lazy.pad_target == target

    with jax.disable_jit():
        curr_eager = train_l0._train_l0_curriculum_pass(eager_specs, tmp_path / "curr_eager", cfg, stage_small)
        curr_lazy = train_l0._train_l0_curriculum_pass(
            unpadded_specs, tmp_path / "curr_lazy", cfg, stage_small, compiled_session=session_lazy
        )
    for k in curr_eager.final_metrics:
        assert curr_lazy.final_metrics[k] == pytest.approx(curr_eager.final_metrics[k], abs=0.0, rel=0.0)
    run_eager_info = json.loads(curr_eager.run_info_path.read_text(encoding="utf-8"))
    run_lazy_info = json.loads(curr_lazy.run_info_path.read_text(encoding="utf-8"))
    assert run_lazy_info["map_digest"] == run_eager_info["map_digest"]
    assert run_lazy_info["map_digests"] == run_eager_info["map_digests"]


def test_lazy_map_padding_host_memory_scales_as_sum_not_n_times_max() -> None:
    """Holding N maps with 1 large + (N-1) small maps in unpadded form avoids N*max host RAM blowup."""
    base_small = runner_mod.default_training_map_spec(num_agents=4, num_rays=8)
    big_map = _make_resized_synthetic_map_spec(base_small, name="large_map", target_areas=1024, target_edges=2048)
    small_maps = [base_small._replace(map_name=f"small_map_{i}") for i in range(7)]
    all_specs = [big_map, *small_maps]

    big_bytes = _map_spec_table_nbytes(big_map)
    unpadded_total_bytes = sum(_map_spec_table_nbytes(s) for s in all_specs)
    # 1 large map (~8.5 MB) + 7 tiny maps (~32 KB each) must stay far below N * big_bytes.
    assert unpadded_total_bytes < int(1.25 * big_bytes)

    target = compute_common_map_pad_target(all_specs, unify_rules=True)
    # Computing the pad target does not mutate or bloat the stored specs.
    assert sum(_map_spec_table_nbytes(s) for s in all_specs) == unpadded_total_bytes

    # Staging a single small map pads only that active map on demand and leaves the stored spec compact.
    staged = _stage_active_env_params(
        all_specs,
        None,
        map_idx=1,
        prev_map_idx=0,
        map_rotate_every=1,
        default_dev=jax.devices()[0],
        pad_target=target,
    )
    assert staged.walk_next.shape == (1024, 1024)
    assert staged.walk_dist.shape == (1024, 1024)
    assert all_specs[1].tables.walk_next.shape == (64, 64)
    assert sum(_map_spec_table_nbytes(s) for s in all_specs) == unpadded_total_bytes


def test_exam_eval_stages_cpu_placed_map_spec_onto_default_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU-placed MapSpecs are staged onto jax.devices()[0] before JITted exam rollouts execute."""
    cpu_dev = jax.devices("cpu")[0]
    default_dev = jax.devices()[0]
    base_spec = runner_mod.default_training_map_spec(num_agents=4, num_rays=8)
    cpu_spec = base_spec._replace(
        tables=jax.tree.map(lambda x: jax.device_put(x, cpu_dev) if isinstance(x, jax.Array) else x, base_spec.tables)
    )

    staged_targets: list[Any] = []
    orig_device_put = jax.device_put

    def _spy_device_put(x: Any, device: Any = None, *args: Any, **kwargs: Any) -> Any:
        if x is cpu_spec.tables:
            staged_targets.append(device)
        return orig_device_put(x, device, *args, **kwargs)

    monkeypatch.setattr(jax, "device_put", _spy_device_put)
    cfg = CoreExamConfig(episodes_per_map=1, max_ticks=8, seed=11)
    team_metrics = exams_eval_mod.evaluate_policy_on_map(cpu_spec, None, cfg=cfg, mode="scripted")
    combat_metrics = exams_l0_mod.evaluate_l0_combat_on_map(cpu_spec, None, cfg=cfg, mode="scripted", max_ticks=8)

    assert team_metrics.episodes == 1
    assert combat_metrics.episodes == 1
    assert staged_targets == [default_dev, default_dev]


def test_train_l1_and_l2_dry_run_pfsp_self_play_and_counterattack_after_pass(tmp_path: Path) -> None:
    """Dry-run plans expose PFSP self-play flags, counterattack schedules, and variable nav schedules."""
    l0_ckpt = tmp_path / "l0" / "checkpoints" / "best"
    l1_ckpt = tmp_path / "l1" / "checkpoints" / "best"
    seed_opp_a = tmp_path / "opp_a"
    seed_opp_b = tmp_path / "opp_b"

    rc1, plan1, stderr1 = _run_cli(
        "train_l1.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l1_pfsp"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--passes",
            "5",
            "--nav-progress-schedule",
            "0.002,0.001,0.0005,0.0002,0.0",
            "--pfsp-self-play",
            "--pfsp-scripted-weight",
            "0.4",
            "--pfsp-mode",
            "variance",
            "--pfsp-pool-size",
            "6",
            "--opponent-checkpoints",
            f"{seed_opp_a},{seed_opp_b}",
            "--counterattack-after-pass",
            "1",
            "--dry-run",
        ],
    )
    assert rc1 == 0, stderr1
    assert plan1["nav_progress_schedule"] == pytest.approx([0.002, 0.001, 0.0005, 0.0002, 0.0])
    assert plan1["counterattack_disable_schedule"] == [True, False, False, False, False]
    hp1 = plan1["hyperparams"]
    assert hp1["pfsp_self_play"] is True
    assert hp1["pfsp_scripted_weight"] == pytest.approx(0.4)
    assert hp1["pfsp_mode"] == "variance"
    assert hp1["pfsp_pool_size"] == 6
    assert hp1["opponent_checkpoints"] == [str(seed_opp_a), str(seed_opp_b)]
    assert hp1["counterattack_after_pass"] == 1

    # Single-entry nav schedule clamps across all passes cleanly.
    rc1_single, plan1_single, stderr1_single = _run_cli(
        "train_l1.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l1_single"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--passes",
            "3",
            "--nav-progress-schedule",
            "0.0008",
            "--dry-run",
        ],
    )
    assert rc1_single == 0, stderr1_single
    assert plan1_single["nav_progress_schedule"] == pytest.approx([0.0008, 0.0008, 0.0008])
    assert plan1_single["counterattack_disable_schedule"] == [True, True, True]
    assert plan1_single["hyperparams"]["pfsp_self_play"] is False

    rc2, plan2, stderr2 = _run_cli(
        "train_l2.py",
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--l1-checkpoint",
            str(l1_ckpt),
            "--maps-dir",
            str(tmp_path / "maps"),
            "--out-dir",
            str(tmp_path / "run_l2_pfsp"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--passes",
            "4",
            "--pfsp-self-play",
            "--pfsp-scripted-weight",
            "0.5",
            "--opponent-checkpoints",
            str(seed_opp_a),
            "--counterattack-after-pass",
            "2",
            "--dry-run",
        ],
    )
    assert rc2 == 0, stderr2
    assert plan2["counterattack_disable_schedule"] == [True, True, False, False]
    hp2 = plan2["hyperparams"]
    assert hp2["pfsp_self_play"] is True
    assert hp2["pfsp_scripted_weight"] == pytest.approx(0.5)
    assert hp2["opponent_checkpoints"] == [str(seed_opp_a)]
    assert hp2["counterattack_after_pass"] == 2


def test_train_l1_run_training_wires_pfsp_pool_and_counterattack_after_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train_l1.run_training toggles counterattacks per pass and updates the PFSP defender pool."""
    train_l1 = _load_script_module("train_l1")

    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "ministry_coop.simmap.json").write_text("{}", encoding="utf-8")
    (maps_dir / "heights_coop.simmap.json").write_text("{}", encoding="utf-8")
    l0_ckpt = tmp_path / "l0_best"
    l0_ckpt.mkdir()
    (l0_ckpt / "meta.json").write_text(json.dumps({"level": "level0", "step": 1}), encoding="utf-8")

    base_spec = runner_mod.default_training_map_spec(num_agents=8, num_rays=8)
    out_dir = tmp_path / "run_l1"

    recorded_train_calls: list[dict[str, Any]] = []
    recorded_exam_ca: list[bool] = []
    built_opponents: list[dict[str, Any]] = []
    step_counter = {"step": 0}

    def _stub_load_specs(paths: Any, **kwargs: Any) -> list[Any]:
        ca = bool(kwargs.get("counterattack_disable", False))
        return [
            base_spec._replace(
                map_name=Path(p).stem.replace(".simmap", ""),
                rules=dataclasses.replace(base_spec.rules, counterattack_disable=ca),
            )
            for p in paths
        ]

    def _stub_build_pfsp_npc(opp_ckpt: Path, **kwargs: Any) -> Any:
        sentinel = object()
        built_opponents.append({"opp_ckpt": opp_ckpt, **kwargs, "sentinel": sentinel})
        return sentinel

    def _stub_train_l1(
        fit_specs: Any,
        run_dir: Path,
        cfg: Any,
        *,
        npc_policy: Any = None,
        pad_to_common_shape: bool = False,
        unify_rules: bool = False,
        **_kwargs: Any,
    ) -> Any:
        assert pad_to_common_shape is True
        assert unify_rules is True
        step_counter["step"] += int(cfg.iterations)
        latest = run_dir / "checkpoints" / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        (latest / "meta.json").write_text(
            json.dumps({"level": "level1", "step": step_counter["step"]}), encoding="utf-8"
        )
        recorded_train_calls.append(
            {
                "counterattack_disable": [bool(s.rules.counterattack_disable) for s in fit_specs],
                "npc_policy": npc_policy,
            }
        )
        return runner_mod.CoreTrainResult(
            level="level1",
            run_dir=run_dir,
            steps_completed=step_counter["step"],
            final_metrics={"mean_reward": 1.0},
            run_info_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            elapsed_seconds=0.1,
            checkpoint_path=latest,
        )

    def _stub_team_exam(_ckpt: Path, exam_specs: Any, *, step: int, **_kw: Any) -> dict[str, Any]:
        recorded_exam_ca.append(bool(exam_specs[0].rules.counterattack_disable))
        return {
            "checkpoint": f"snap_step_{step:06d}",
            "stage": "level1-8v8",
            "step": step,
            "passed": True,
            "scores": {"win_rate": 0.6, "mean_reward": 1.0},
        }

    monkeypatch.setattr(train_l1, "load_map_specs_with_rules", _stub_load_specs)
    monkeypatch.setattr(train_l1, "evaluate_cached_team_exam", _stub_team_exam)
    monkeypatch.setattr(runner_mod, "train_level1_core", _stub_train_l1)
    monkeypatch.setattr(runner_mod, "build_pfsp_defender_npc_policy_from_checkpoint", _stub_build_pfsp_npc)

    parser = train_l1.build_parser()
    args = parser.parse_args(
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "heights_coop",
            "--passes",
            "3",
            "--iterations-per-pass",
            "10",
            "--no-include-l2-order",
            "--no-export-replays",
            "--no-check-lower-gates",
            "--pfsp-self-play",
            "--pfsp-scripted-weight",
            "0.5",
            "--counterattack-after-pass",
            "1",
        ]
    )
    summary = train_l1.run_training(args)

    # Pass 1 has counterattacks disabled; Passes 2 and 3 have counterattacks enabled.
    assert [c["counterattack_disable"] for c in recorded_train_calls] == [[True], [False], [False]]
    assert recorded_exam_ca == [True, False, False]

    # Pass 1 has empty pool -> default scripted defender (npc_policy=None).
    # Passes 2 & 3 select saved snapshots from the PFSP pool and pass the built npc_policy.
    assert recorded_train_calls[0]["npc_policy"] is None
    assert len(built_opponents) == 2
    assert recorded_train_calls[1]["npc_policy"] is built_opponents[0]["sentinel"]
    assert recorded_train_calls[2]["npc_policy"] is built_opponents[1]["sentinel"]
    assert built_opponents[0]["scripted_weight"] == pytest.approx(0.5)
    assert built_opponents[0]["default_l0_checkpoint"] == l0_ckpt.resolve()
    assert [p["pfsp_pool_size"] for p in summary["passes"]] == [1, 2, 3]
    assert summary["passes"][0]["pfsp_opponent"] is None
    assert summary["passes"][1]["pfsp_opponent"] is not None
    assert [p["counterattack_disable"] for p in summary["passes"]] == [True, False, False]


def _make_dummy_ckpt(path: Path, level: str, step: int = 1) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "meta.json").write_text(json.dumps({"level": level, "step": step}), encoding="utf-8")
    return path


def test_train_l2_run_training_wires_pfsp_pool_and_counterattack_after_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train_l2.run_training toggles counterattacks per pass and updates the PFSP defender pool."""
    train_l2 = _load_script_module("train_l2")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    for name in ("ministry_coop", "heights_coop"):
        (maps_dir / f"{name}.simmap.json").write_text("{}", encoding="utf-8")
    l0_ckpt = _make_dummy_ckpt(tmp_path / "l0_best", "level0")
    l1_ckpt = _make_dummy_ckpt(tmp_path / "l1_best", "level1")
    seed_opp = _make_dummy_ckpt(tmp_path / "seed_opp", "level1", step=5)

    base_spec = runner_mod.default_training_map_spec(num_agents=8, num_rays=8)
    out_dir = tmp_path / "run_l2"
    recorded_train_calls: list[dict[str, Any]] = []
    built_opponents: list[dict[str, Any]] = []
    step_counter = {"step": 0}

    def _stub_load_specs(paths: Any, **kwargs: Any) -> list[Any]:
        ca = bool(kwargs.get("counterattack_disable", False))
        return [
            base_spec._replace(
                map_name=Path(p).stem.replace(".simmap", ""),
                rules=dataclasses.replace(base_spec.rules, counterattack_disable=ca),
            )
            for p in paths
        ]

    def _stub_build_pfsp_npc(opp_ckpt: Path, **kwargs: Any) -> Any:
        sentinel = object()
        built_opponents.append({"opp_ckpt": opp_ckpt, **kwargs, "sentinel": sentinel})
        return sentinel

    def _stub_train_l2(
        fit_specs: Any,
        run_dir: Path,
        cfg: Any,
        *,
        npc_policy: Any = None,
        pad_to_common_shape: bool = False,
        unify_rules: bool = False,
        **_kwargs: Any,
    ) -> Any:
        assert pad_to_common_shape is True
        assert unify_rules is True
        step_counter["step"] += int(cfg.iterations)
        latest = _make_dummy_ckpt(run_dir / "checkpoints" / "latest", "level2", step_counter["step"])
        recorded_train_calls.append(
            {
                "counterattack_disable": [bool(s.rules.counterattack_disable) for s in fit_specs],
                "npc_policy": npc_policy,
            }
        )
        return runner_mod.CoreTrainResult(
            level="level2",
            run_dir=run_dir,
            steps_completed=step_counter["step"],
            final_metrics={"mean_reward": 1.0},
            run_info_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            elapsed_seconds=0.1,
            checkpoint_path=latest,
        )

    sample_metrics = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=1.0,
        kills_per_episode=2.0,
        deaths_per_episode=1.0,
        lives_ratio=0.6,
        objectives_per_round=1.0,
        damage_dealt_per_episode=150.0,
        episodes=4,
    )
    common = _load_script_module("_common")
    bundle = common.BaselineMetricsBundle(scripted=sample_metrics, random=sample_metrics, idle=sample_metrics)

    monkeypatch.setattr(train_l2, "load_map_specs_with_rules", _stub_load_specs)
    monkeypatch.setattr(exams_eval_mod, "evaluate_level2_commander_exam", lambda *_a, **_kw: sample_metrics)
    monkeypatch.setattr(train_l2.ExamBaselineCache, "get_or_compute_team_baselines", lambda *_a, **_kw: bundle)
    monkeypatch.setattr(runner_mod, "train_level2_core", _stub_train_l2)
    monkeypatch.setattr(runner_mod, "build_pfsp_defender_npc_policy_from_checkpoint", _stub_build_pfsp_npc)

    args = train_l2.build_parser().parse_args(
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--l1-checkpoint",
            str(l1_ckpt),
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "heights_coop",
            "--passes",
            "2",
            "--iterations-per-pass",
            "10",
            "--no-export-replays",
            "--no-check-lower-gates",
            "--pfsp-self-play",
            "--pfsp-scripted-weight",
            "0.5",
            "--opponent-checkpoints",
            str(seed_opp),
            "--counterattack-after-pass",
            "1",
        ]
    )
    summary = train_l2.run_training(args)

    assert [c["counterattack_disable"] for c in recorded_train_calls] == [[True], [False]]
    assert len(built_opponents) == 2
    assert built_opponents[0]["opp_ckpt"] == seed_opp.resolve()
    assert built_opponents[0]["default_l1_checkpoint"] == l1_ckpt.resolve()
    assert built_opponents[0]["default_l0_checkpoint"] == l0_ckpt.resolve()
    assert recorded_train_calls[0]["npc_policy"] is built_opponents[0]["sentinel"]
    assert recorded_train_calls[1]["npc_policy"] is built_opponents[1]["sentinel"]
    assert [p["pfsp_pool_size"] for p in summary["passes"]] == [2, 3]
    assert [p["counterattack_disable"] for p in summary["passes"]] == [True, False]


def test_pfsp_defender_npc_policy_mixes_l1_and_scripted_branchlessly(tmp_path: Path) -> None:
    """make_pfsp_defender_npc_policy evaluates L1+L0 hearing/utility defenders and mixes with scripted lanes."""
    map_spec = runner_mod.default_training_map_spec(num_agents=4, num_rays=8)
    l0_dir = tmp_path / "l0_run"
    l0_res = runner_mod.train_level0_core(
        map_spec,
        l0_dir,
        runner_mod.CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=1,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            include_l1_directive=True,
            checkpoint_every=0,
            seed=1,
        ),
    )
    assert l0_res.checkpoint_path is not None

    l1_dir = tmp_path / "l1_run"
    l1_res = runner_mod.train_level1_core(
        map_spec,
        l1_dir,
        runner_mod.CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=1,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            lower_checkpoint=l0_res.checkpoint_path,
            include_l2_order=True,
            control_full_team=True,
            checkpoint_every=0,
            seed=2,
        ),
    )
    assert l1_res.checkpoint_path is not None

    # Build a 50/50 scripted + PFSP L1+L0 defender NPC policy and run a real L1 step against it.
    pfsp_npc = runner_mod.build_pfsp_defender_npc_policy_from_checkpoint(
        l1_res.checkpoint_path,
        default_l0_checkpoint=l0_res.checkpoint_path,
        scripted_weight=0.5,
        max_ticks=64,
    )
    pfsp_l1_run = runner_mod.train_level1_core(
        map_spec,
        tmp_path / "l1_vs_pfsp",
        runner_mod.CoreTrainConfig(
            iterations=1,
            batch_size=4,
            horizon=4,
            hidden_dim=16,
            num_minibatches=1,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            lower_checkpoint=l0_res.checkpoint_path,
            include_l2_order=True,
            control_full_team=True,
            checkpoint_every=0,
            seed=3,
        ),
        npc_policy=pfsp_npc,
    )
    assert pfsp_l1_run.steps_completed == 1

    # Also verify PfspDefenderPool selection, EMA win-rate update, and ring-buffer eviction.
    pool = runner_mod.PfspDefenderPool.create([l0_res.checkpoint_path], pool_size=2, mode="hard", scripted_weight=0.5)
    assert len(pool) == 1
    idx0, path0 = pool.select_opponent(jax.random.key(0))
    assert idx0 == 0
    assert path0 == l0_res.checkpoint_path.resolve()
    updated = pool.update_win_rate(0, 1.0)
    assert updated > 0.5
    pool.add_checkpoint(l1_res.checkpoint_path)
    assert len(pool) == 2
    # Adding a 3rd checkpoint evicts slot 0 and keeps pool_size=2.
    extra = tmp_path / "extra_ckpt"
    extra.mkdir()
    pool.add_checkpoint(extra)
    assert len(pool) == 2
    assert pool.entries[0] == extra.resolve()


def test_lower_checkpoint_motor_gates_in_train_l1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lower-gate check rejects missing exams.json and v13-like broken L0/L1, and passes v6-like metrics."""
    common = _load_script_module("_common")
    train_l1 = _load_script_module("train_l1")

    l0_run = tmp_path / "l0_run"
    snap = l0_run / "checkpoints" / "snap_step_000500"
    snap.mkdir(parents=True)
    (snap / "meta.json").write_text(json.dumps({"level": "level0", "step": 500}), encoding="utf-8")
    best_link = l0_run / "checkpoints" / "best"
    best_link.symlink_to("snap_step_000500")

    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()

    # 1. Missing exams.json FAILS when check_lower_gates=True and PASSES with --no-check-lower-gates.
    with pytest.raises(ValueError, match=r"has no sibling exams\.json"):
        common.check_lower_checkpoint_motor_gates(best_link)

    args_missing = train_l1.build_parser().parse_args(
        [
            "--l0-checkpoint",
            str(best_link),
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "l1_out_missing"),
            "--passes",
            "1",
            "--iterations-per-pass",
            "1",
        ]
    )
    assert args_missing.check_lower_gates is True
    with pytest.raises(ValueError, match=r"has no sibling exams\.json"):
        train_l1.run_training(args_missing)

    args_missing_bypass = train_l1.build_parser().parse_args(
        [
            "--l0-checkpoint",
            str(best_link),
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "l1_out_missing_bypass"),
            "--passes",
            "1",
            "--iterations-per-pass",
            "1",
            "--no-check-lower-gates",
        ]
    )
    assert args_missing_bypass.check_lower_gates is False
    monkeypatch.setattr(
        train_l1,
        "discover_maps",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("reached_discover_maps")),
    )
    with pytest.raises(RuntimeError, match="reached_discover_maps"):
        train_l1.run_training(args_missing_bypass)

    # Empty exams.json also fails when check_lower_gates=True.
    (l0_run / "exams.json").write_text(json.dumps({"exams": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no matching motor-metric exam entry"):
        common.check_lower_checkpoint_motor_gates(best_link)

    # 2. v6-like L0 metrics (crouch=0.58, speed=58, stuck=0.15, utility_compliance=0.60) PASS.
    v6_doc = {
        "exams": [
            {
                "checkpoint": "snap_step_000500",
                "stage": "level0-8v8",
                "step": 500,
                "scores": {
                    "no_vis_crouch_frac": 0.58,
                    "no_vis_median_speed_u_s": 58.0,
                    "stuck_walk_frac": 0.15,
                },
            },
            {
                "checkpoint": "snap_step_000500",
                "stage": "level0-obedience",
                "step": 500,
                "scores": {
                    "utility_exact_compliance_rate": 0.60,
                },
            },
        ]
    }
    (l0_run / "exams.json").write_text(json.dumps(v6_doc), encoding="utf-8")
    checked = common.check_lower_checkpoint_motor_gates(best_link)
    assert checked["step"] == 500

    # High stuck_walk_frac (> 0.40) FAILS even when crouch/speed/utility are healthy.
    stuck_doc = {
        "exams": [
            {
                "checkpoint": "snap_step_000500",
                "stage": "level0-8v8",
                "step": 500,
                "scores": {
                    "no_vis_crouch_frac": 0.50,
                    "no_vis_median_speed_u_s": 80.0,
                    "stuck_walk_frac": 0.64,
                },
            },
            {
                "checkpoint": "snap_step_000500",
                "stage": "level0-obedience",
                "step": 500,
                "scores": {
                    "utility_exact_compliance_rate": 0.60,
                },
            },
        ]
    }
    (l0_run / "exams.json").write_text(json.dumps(stuck_doc), encoding="utf-8")
    with pytest.raises(ValueError, match=r"stuck_walk_frac=0\.640 > 0\.40"):
        common.check_lower_checkpoint_motor_gates(best_link)

    # 3. v13-like L0 metrics (crouch=0.92, speed=53, utility_compliance=0.0) FAIL.
    v13_doc = {
        "exams": [
            {
                "checkpoint": "snap_step_000500",
                "stage": "level0-8v8",
                "step": 500,
                "scores": {
                    "no_vis_crouch_frac": 0.92,
                    "no_vis_median_speed_u_s": 53.0,
                },
            },
            {
                "checkpoint": "snap_step_000500",
                "stage": "level0-obedience",
                "step": 500,
                "scores": {
                    "utility_exact_compliance_rate": 0.0,
                },
            },
        ]
    }
    (l0_run / "exams.json").write_text(json.dumps(v13_doc), encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=(
            r"no_vis_crouch_frac=0\.920 > 0\.65.*"
            r"no_vis_median_speed_u_s=53\.0 < 55\.0.*"
            r"utility_exact_compliance_rate=0\.000 < 0\.25"
        ),
    ):
        common.check_lower_checkpoint_motor_gates(best_link)

    args_default = train_l1.build_parser().parse_args(
        [
            "--l0-checkpoint",
            str(best_link),
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "l1_out"),
            "--passes",
            "1",
            "--iterations-per-pass",
            "1",
        ]
    )
    assert args_default.check_lower_gates is True
    with pytest.raises(ValueError, match=r"no_vis_crouch_frac=0\.920 > 0\.65"):
        train_l1.run_training(args_default)

    # 4. --no-check-lower-gates bypasses the stop-gate cleanly on broken L0 too.
    args_bypass = train_l1.build_parser().parse_args(
        [
            "--l0-checkpoint",
            str(best_link),
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "l1_out_bypass"),
            "--passes",
            "1",
            "--iterations-per-pass",
            "1",
            "--no-check-lower-gates",
        ]
    )
    assert args_bypass.check_lower_gates is False
    with pytest.raises(RuntimeError, match="reached_discover_maps"):
        train_l1.run_training(args_bypass)


def test_lower_checkpoint_motor_gates_l1_speed_floor(tmp_path: Path) -> None:
    """L1 checkpoints use the 70.0 u/s speed floor and do not require level0-obedience."""
    common = _load_script_module("_common")
    l1_run = tmp_path / "l1_run"
    l1_snap = l1_run / "checkpoints" / "snap_step_000300"
    l1_snap.mkdir(parents=True)
    (l1_snap / "meta.json").write_text(json.dumps({"level": "level1", "step": 300}), encoding="utf-8")
    (l1_run / "exams.json").write_text(
        json.dumps(
            {
                "exams": [
                    {
                        "checkpoint": "snap_step_000300",
                        "stage": "level1-8v8",
                        "step": 300,
                        "scores": {
                            "no_vis_crouch_frac": 0.55,
                            "no_vis_median_speed_u_s": 85.0,
                            "stuck_walk_frac": 0.20,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert common.check_lower_checkpoint_motor_gates(l1_snap, label="--l1-checkpoint")["step"] == 300

    (l1_run / "exams.json").write_text(
        json.dumps(
            {
                "exams": [
                    {
                        "checkpoint": "snap_step_000300",
                        "stage": "level1-8v8",
                        "step": 300,
                        "scores": {
                            "no_vis_crouch_frac": 0.55,
                            "no_vis_median_speed_u_s": 66.0,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"no_vis_median_speed_u_s=66\.0 < 70\.0"):
        common.check_lower_checkpoint_motor_gates(l1_snap, label="--l1-checkpoint")


def test_l0_curriculum_all_passes_share_unified_xla_compile_keys(tmp_path: Path) -> None:
    """All 5 default L0 curriculum passes share 1 static XLA compile key while preserving Pass 1 semantics."""
    train_l0 = _load_script_module("train_l0")
    base_specs = [
        runner_mod.default_training_map_spec(num_agents=10, num_rays=32),
        runner_mod.default_training_map_spec(num_agents=10, num_rays=32),
    ]

    args = train_l0.build_parser().parse_args(
        ["--maps-dir", str(tmp_path / "maps"), "--out-dir", str(tmp_path / "out")]
    )
    chunk_schedule = train_l0.build_plan(args)["staged_bptt_chunk_schedule"]
    default_num_agents = train_l0._resolve_train_num_agents(args)
    assert default_num_agents == 10

    session_keys: list[tuple[Any, ...]] = []
    compile_sigs: list[tuple[tuple[Any, ...], ...]] = []
    for pass_idx in range(len(train_l0.DEFAULT_L0_CURRICULUM)):
        stage = train_l0._resolve_curriculum_stage(pass_idx, horizon_override=args.horizon)
        stage_specs, stage_num_agents = train_l0._configure_map_specs_for_stage(base_specs, stage, default_num_agents)
        assert stage_num_agents == default_num_agents
        for spec in stage_specs:
            cfg = spec.config
            assert cfg.caps.agents == default_num_agents
            assert (cfg.enable_doors, cfg.enable_pickups, cfg.enable_objectives, cfg.enable_explosives) == (
                True,
                True,
                True,
                True,
            )
        pad_target = compute_common_map_pad_target(stage_specs, unify_rules=True)
        sigs = tuple(runner_mod._tables_cache_signature(spec, pad_target=pad_target) for spec in stage_specs)
        assert len(set(sigs)) == 1
        compile_sigs.append(sigs)
        session_keys.append(
            train_l0._curriculum_session_key(
                stage,
                stage_num_agents=stage_num_agents,
                chunk_len=chunk_schedule[pass_idx],
            )
        )

    assert len(set(session_keys)) == 1
    assert len(set(compile_sigs)) == 1

    # Pass 1 preserves 1v1 active-agent semantics and zero directive/pickup behavior dynamically.
    stage0 = train_l0.curriculum_pass_for_index(0)
    assert (stage0.name, stage0.num_allies, stage0.num_enemies, stage0.randomize_team_sizes) == (
        "sight_in",
        0,
        1,
        False,
    )
    p1_params = train_l0._stage_to_combat_params(stage0, pickup_order_prob=0.15)
    assert (int(p1_params.num_allies), int(p1_params.num_enemies), bool(p1_params.randomize_team_sizes)) == (
        0,
        1,
        False,
    )
    assert float(p1_params.directive_dropout_prob) == pytest.approx(1.0)
    assert float(p1_params.pickup_order_prob) == pytest.approx(0.0)

    p2_params = train_l0._stage_to_combat_params(train_l0.curriculum_pass_for_index(1), pickup_order_prob=0.15)
    assert float(p2_params.directive_dropout_prob) == pytest.approx(0.20)
    assert float(p2_params.pickup_order_prob) == pytest.approx(0.15)

    # Custom per-stage overrides remain supported by _configure_map_specs_for_stage.
    custom_stage = dataclasses.replace(
        stage0,
        train_num_agents=2,
        enable_doors=False,
        enable_pickups=False,
        enable_objectives=False,
        enable_explosives=False,
    )
    custom_specs, custom_n = train_l0._configure_map_specs_for_stage([base_specs[0]], custom_stage, 10)
    assert custom_n == 2
    assert custom_specs[0].config.caps.agents == 2
    assert (
        custom_specs[0].config.enable_doors,
        custom_specs[0].config.enable_pickups,
        custom_specs[0].config.enable_objectives,
        custom_specs[0].config.enable_explosives,
    ) == (False, False, False, False)


def test_l0_curriculum_run_training_builds_single_session_across_all_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full 5-pass run_training builds the compiled curriculum session exactly once."""
    train_l0 = _load_script_module("train_l0")
    base_spec = runner_mod.default_training_map_spec(num_agents=10, num_rays=32)

    maps_dir = tmp_path / "maps_5pass"
    maps_dir.mkdir()
    for name in ("ministry_coop", "heights_coop"):
        (maps_dir / f"{name}.simmap.json").write_text("{}", encoding="utf-8")
    out_dir = tmp_path / "run_l0_5pass"
    build_calls = 0

    def _counting_build(*_a: Any, **_kw: Any) -> Any:
        nonlocal build_calls
        build_calls += 1
        return object()

    def _fake_pass(
        _specs: Any,
        pass_out_dir: Path,
        cfg: Any,
        _stage: Any,
        *,
        compiled_session: Any = None,
        initial_state: Any = None,
        **_kwargs: Any,
    ) -> tuple[Any, Any]:
        assert compiled_session is not None
        step = (0 if initial_state is None else int(initial_state.step)) + int(cfg.iterations)
        ckpt_dir = pass_out_dir / "checkpoints" / "latest"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "meta.json").write_text("{}", encoding="utf-8")
        res = runner_mod.CoreTrainResult(
            level="level0",
            run_dir=pass_out_dir,
            steps_completed=step,
            final_metrics={},
            run_info_path=pass_out_dir / "run_info.json",
            metrics_path=pass_out_dir / "metrics.jsonl",
            elapsed_seconds=0.01,
            checkpoint_path=ckpt_dir,
        )
        return res, train_l0._L0InMemoryState(None, None, None, None, None, step)

    monkeypatch.setattr(train_l0, "load_map_specs_with_rules", lambda paths, **_kw: [base_spec for _ in paths])
    monkeypatch.setattr(train_l0, "_build_l0_curriculum_session", _counting_build)
    monkeypatch.setattr(train_l0, "_train_l0_curriculum_pass_with_state", _fake_pass)
    monkeypatch.setattr(train_l0, "evaluate_cached_team_exam", lambda *_a, **_kw: {"scores": {"win_rate": 0.5}})
    monkeypatch.setattr(train_l0, "evaluate_cached_l0_combat_exam", lambda *_a, **_kw: {"scores": {"win_rate": 0.5}})
    monkeypatch.setattr(train_l0, "evaluate_l0_obedience_exam_entry", lambda *_a, **_kw: {"scores": {"obedience": 0.5}})
    monkeypatch.setattr(
        train_l0, "evaluate_l0_multi_threat_exam_entry", lambda *_a, **_kw: {"scores": {"win_rate": 0.5}}
    )
    monkeypatch.setattr(train_l0, "_sync_dashboard_exams", lambda *_a, **_kw: None)
    monkeypatch.setattr(train_l0, "_snapshot_best", lambda *_a, **_kw: (False, 0.5, None))
    monkeypatch.setattr(train_l0, "flush_background_replay_writes", lambda: None)

    run_args = train_l0.build_parser().parse_args(
        [
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(out_dir),
            "--passes",
            "5",
            "--iterations-per-pass",
            "1",
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "heights_coop",
            "--no-export-replays",
        ]
    )
    summary = train_l0.run_training(run_args)
    assert len(summary["passes"]) == 5
    assert build_calls == 1


def test_train_l0_pass1_fast_1v1_mode_and_pass2_checkpoint_handoff(tmp_path: Path) -> None:
    """Pass 1 and Pass 2 share unified static SimConfig (num_agents=10, full subsystems) and hand off cleanly."""
    train_l0 = _load_script_module("train_l0")
    common = _load_script_module("_common")

    base_spec = runner_mod.default_training_map_spec(num_agents=16, num_rays=32)
    stage0 = dataclasses.replace(train_l0.curriculum_pass_for_index(0), horizon=4)
    stage1 = dataclasses.replace(train_l0.curriculum_pass_for_index(1), horizon=4)

    specs_p1, n_p1 = train_l0._configure_map_specs_for_stage([base_spec], stage0, 10)
    specs_p2, n_p2 = train_l0._configure_map_specs_for_stage([base_spec], stage1, 10)
    assert n_p1 == 10
    assert n_p2 == 10
    assert specs_p1[0].config == specs_p2[0].config
    assert specs_p1[0].config.caps.agents == 10
    assert (
        specs_p1[0].config.enable_doors,
        specs_p1[0].config.enable_pickups,
        specs_p1[0].config.enable_objectives,
        specs_p1[0].config.enable_explosives,
    ) == (True, True, True, True)
    assert l0_obs_dim(specs_p1[0].config.caps) == l0_obs_dim(specs_p2[0].config.caps)

    out_dir = tmp_path / "l0_p1_to_p2_handoff"
    cfg_p1 = common.build_core_train_config(
        iterations=1,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        learning_rate=stage0.learning_rate,
        clip_eps=stage0.clip_eps,
        ent_coef=stage0.ent_coef,
        use_bf16=True,
        num_agents=n_p1,
        num_rays=32,
        max_ticks=stage0.max_ticks,
        seed=21,
        pickup_order_prob=0.15,
        include_l1_directive=True,
        directive_renew_ticks=60,
    )
    res_p1 = train_l0._train_l0_curriculum_pass(specs_p1, out_dir, cfg_p1, stage0)
    assert res_p1.steps_completed == 1
    assert res_p1.checkpoint_path is not None

    cfg_p2 = dataclasses.replace(
        cfg_p1,
        learning_rate=stage1.learning_rate,
        clip_eps=stage1.clip_eps,
        ent_coef=stage1.ent_coef,
        num_agents=n_p2,
        max_ticks=stage1.max_ticks,
        seed=22,
        resume_from=res_p1.checkpoint_path,
    )
    res_p2 = train_l0._train_l0_curriculum_pass(specs_p2, out_dir, cfg_p2, stage1)
    assert res_p2.steps_completed == 2
    assert all(bool(np.isfinite(float(v))) for v in res_p2.final_metrics.values())


def test_l0_reset_fn_jit_compiled_once_across_multi_map_carries_and_matches_eager() -> None:
    """Bucket-deduplicated JIT reset_fn traces once across padded maps and matches eager reset bit-for-bit."""
    train_l0 = _load_script_module("train_l0")
    common = _load_script_module("_common")

    spec_a = runner_mod.default_training_map_spec(num_agents=10, num_rays=32)
    spec_b = runner_mod.default_training_map_spec(num_agents=10, num_rays=32)
    pad_target = compute_common_map_pad_target([spec_a, spec_b], unify_rules=True)

    stage = dataclasses.replace(train_l0.curriculum_pass_for_index(1), horizon=4)
    cfg = common.build_core_train_config(
        iterations=1,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        learning_rate=stage.learning_rate,
        clip_eps=stage.clip_eps,
        ent_coef=stage.ent_coef,
        num_agents=10,
        num_rays=32,
        max_ticks=stage.max_ticks,
        seed=31,
        pickup_order_prob=0.15,
        include_l1_directive=True,
        directive_renew_ticks=60,
    )
    session = train_l0._build_l0_curriculum_session([spec_a, spec_b], cfg, stage)
    assert len(session.reset_fns) == 2
    assert session.reset_fns[0] is session.reset_fns[1]

    # Verify tracing occurs only once across multiple distinct maps sharing pad_target,
    # and outputs match eager execution bit-for-bit.
    _, raw_reset_a, _ = exams_l0_mod.make_l0_combat_env_from_map_spec(
        spec_a,
        batch_size=2,
        max_ticks=stage.max_ticks,
        dynamic_stage_params=True,
    )
    trace_count = [0]

    def _counting_reset(key: jax.Array, env_params: Any) -> tuple[Any, jax.Array]:
        trace_count[0] += 1
        return raw_reset_a(key, env_params)

    compiled_resets = _compile_map_reset_fns(
        [_counting_reset, _counting_reset], [spec_a, spec_b], pad_target=pad_target
    )
    assert compiled_resets[0] is compiled_resets[1]

    stage_params = train_l0._stage_to_combat_params(stage, pickup_order_prob=cfg.pickup_order_prob)
    env_params_list = [
        exams_l0_mod.L0CombatEnvParams(tables=spec_a.tables, stage=stage_params),
        exams_l0_mod.L0CombatEnvParams(tables=spec_b.tables, stage=stage_params),
    ]
    default_dev = jax.devices()[0]
    staged_0 = _stage_active_env_params(
        [spec_a, spec_b],
        env_params_list,
        map_idx=0,
        prev_map_idx=None,
        map_rotate_every=0,
        default_dev=default_dev,
        pad_target=pad_target,
    )
    staged_1 = _stage_active_env_params(
        [spec_a, spec_b],
        env_params_list,
        map_idx=1,
        prev_map_idx=None,
        map_rotate_every=0,
        default_dev=default_dev,
        pad_target=pad_target,
    )
    k0, k1 = jax.random.split(jax.random.key(99), 2)
    jit_state_0, jit_obs_0 = compiled_resets[0](k0, staged_0)
    jit_state_1, jit_obs_1 = compiled_resets[1](k1, staged_1)
    assert trace_count[0] == 1

    eager_state_0, eager_obs_0 = raw_reset_a(k0, staged_0)
    eager_state_1, eager_obs_1 = raw_reset_a(k1, staged_1)
    np.testing.assert_allclose(np.asarray(jit_obs_0), np.asarray(eager_obs_0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(jit_obs_1), np.asarray(eager_obs_1), rtol=1e-6, atol=1e-6)
    for jit_state, eager_state in ((jit_state_0, eager_state_0), (jit_state_1, eager_state_1)):
        for jit_leaf, eager_leaf in zip(
            jax.tree_util.tree_leaves(jit_state), jax.tree_util.tree_leaves(eager_state), strict=True
        ):
            if isinstance(jit_leaf, jax.Array) and jnp.issubdtype(jit_leaf.dtype, jax.dtypes.prng_key):
                jit_arr = np.asarray(jax.random.key_data(jit_leaf))
                eager_arr = np.asarray(jax.random.key_data(eager_leaf))
            else:
                jit_arr = np.asarray(jit_leaf)
                eager_arr = np.asarray(eager_leaf)
            if np.issubdtype(jit_arr.dtype, np.floating):
                np.testing.assert_allclose(jit_arr, eager_arr, rtol=1e-6, atol=1e-6)
            else:
                np.testing.assert_array_equal(jit_arr, eager_arr)


def test_l0_in_memory_pass_threading_bit_exact_with_disk_checkpoint_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-memory pass threading skips load_core_checkpoint and matches disk reload bit-for-bit."""
    train_l0 = _load_script_module("train_l0")
    common = _load_script_module("_common")

    base_spec_a = runner_mod.default_training_map_spec(num_agents=16, num_rays=32)
    base_spec_b = runner_mod.default_training_map_spec(num_agents=16, num_rays=32)
    stage0 = dataclasses.replace(train_l0.curriculum_pass_for_index(0), horizon=4)
    stage1 = dataclasses.replace(train_l0.curriculum_pass_for_index(1), horizon=4)
    stage2 = dataclasses.replace(train_l0.curriculum_pass_for_index(2), horizon=4)

    specs_p1, n_p1 = train_l0._configure_map_specs_for_stage([base_spec_a, base_spec_b], stage0, 10)
    specs_p2, n_p2 = train_l0._configure_map_specs_for_stage([base_spec_a, base_spec_b], stage1, 10)

    def _pass_cfg(
        stage: Any,
        *,
        num_agents: int,
        seed: int,
        resume_from: Path | None,
    ) -> Any:
        return common.build_core_train_config(
            iterations=2,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            learning_rate=stage.learning_rate,
            clip_eps=stage.clip_eps,
            ent_coef=stage.ent_coef,
            use_bf16=False,
            num_agents=num_agents,
            num_rays=32,
            max_ticks=stage.max_ticks,
            seed=seed,
            checkpoint_every=2,
            map_rotate_every=1,
            pickup_order_prob=0.15,
            include_l1_directive=True,
            directive_renew_ticks=60,
            resume_from=resume_from,
        )

    # Reference run: reload latest from disk between passes.
    disk_dir = tmp_path / "disk_reload"
    cfg_d1 = _pass_cfg(stage0, num_agents=n_p1, seed=50, resume_from=None)
    session_p1 = train_l0._build_l0_curriculum_session(specs_p1, cfg_d1, stage0)
    res_d1, _ = train_l0._train_l0_curriculum_pass_with_state(
        specs_p1, disk_dir, cfg_d1, stage0, compiled_session=session_p1
    )
    cfg_d2 = _pass_cfg(stage1, num_agents=n_p2, seed=51, resume_from=res_d1.checkpoint_path)
    session_p2 = train_l0._build_l0_curriculum_session(specs_p2, cfg_d2, stage1)
    res_d2, _ = train_l0._train_l0_curriculum_pass_with_state(
        specs_p2, disk_dir, cfg_d2, stage1, compiled_session=session_p2
    )
    cfg_d3 = _pass_cfg(stage2, num_agents=n_p2, seed=52, resume_from=res_d2.checkpoint_path)
    res_d3, state_d3 = train_l0._train_l0_curriculum_pass_with_state(
        specs_p2, disk_dir, cfg_d3, stage2, compiled_session=session_p2
    )

    # Threaded run: pass live in-memory state from pass 1 -> 2 -> 3 without disk checkpoint reload.
    mem_dir = tmp_path / "in_memory"
    cfg_m1 = _pass_cfg(stage0, num_agents=n_p1, seed=50, resume_from=None)
    res_m1, state_m1 = train_l0._train_l0_curriculum_pass_with_state(
        specs_p1, mem_dir, cfg_m1, stage0, compiled_session=session_p1
    )

    # Verify end-of-pass deduplication: end_step (2) % checkpoint_every (2) == 0 clones step_000002 -> latest.
    step2_weights = mem_dir / "checkpoints" / "step_000002" / "weights.npz"
    latest_weights = mem_dir / "checkpoints" / "latest" / "weights.npz"
    assert step2_weights.is_file()
    assert latest_weights.is_file()
    assert step2_weights.stat().st_ino == latest_weights.stat().st_ino

    # Fail if load_core_checkpoint is called on passes 2 or 3 when initial_state is provided.
    def _forbid_load(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("load_core_checkpoint must not be called when threading in-memory state")

    monkeypatch.setattr(ckpt_mod, "load_core_checkpoint", _forbid_load)

    cfg_m2 = _pass_cfg(stage1, num_agents=n_p2, seed=51, resume_from=res_m1.checkpoint_path)
    res_m2, state_m2 = train_l0._train_l0_curriculum_pass_with_state(
        specs_p2, mem_dir, cfg_m2, stage1, compiled_session=session_p2, initial_state=state_m1
    )
    cfg_m3 = _pass_cfg(stage2, num_agents=n_p2, seed=52, resume_from=res_m2.checkpoint_path)
    res_m3, state_m3 = train_l0._train_l0_curriculum_pass_with_state(
        specs_p2, mem_dir, cfg_m3, stage2, compiled_session=session_p2, initial_state=state_m2
    )

    assert res_m2.steps_completed == res_d2.steps_completed == 4
    assert res_m3.steps_completed == res_d3.steps_completed == 6
    assert res_m2.final_metrics == res_d2.final_metrics
    assert res_m3.final_metrics == res_d3.final_metrics

    for field in ("params", "opt_state", "obs_stats", "popart_state"):
        for d_leaf, m_leaf in zip(
            jax.tree_util.tree_leaves(getattr(state_d3, field)),
            jax.tree_util.tree_leaves(getattr(state_m3, field)),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(d_leaf), np.asarray(m_leaf))
    np.testing.assert_array_equal(
        np.asarray(jax.random.key_data(state_d3.loop_key)),
        np.asarray(jax.random.key_data(state_m3.loop_key)),
    )


def test_load_map_specs_with_rules_parallel_preserves_order_and_rules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """load_map_specs_with_rules loads multiple maps concurrently while preserving exact order and rules."""
    common = _load_script_module("_common")

    assert (
        common.load_map_specs_with_rules(
            [],
            num_agents=4,
            num_rays=8,
            enable_rays=True,
        )
        == []
    )

    paths = [tmp_path / f"map_{i}.simmap.json" for i in range(4)]
    barrier = threading.Barrier(len(paths), timeout=5.0)
    seen_devices: list[Any] = []
    lock = threading.Lock()

    def _stub_load_or_build(path: Path, **kwargs: Any) -> Any:
        with lock:
            seen_devices.append(kwargs.get("device"))
        if kwargs.get("device") is not None:
            # All 4 worker threads must reach the barrier concurrently; serial execution would time out.
            barrier.wait()
        spec = runner_mod.default_training_map_spec(num_agents=4, num_rays=8)
        return spec._replace(map_name=path.stem)

    monkeypatch.setattr(map_cache_mod, "load_or_build_map_spec", _stub_load_or_build)

    single = common.load_map_specs_with_rules(
        [paths[0]],
        num_agents=4,
        num_rays=8,
        enable_rays=True,
        counterattack_disable=True,
        capture_respawns=False,
        attacker_frag_stock_max=3,
        initial_cache_health=150.0,
    )
    assert len(single) == 1
    assert single[0].map_name == "map_0.simmap"
    assert seen_devices == [None]
    assert single[0].rules.counterattack_disable is True
    assert single[0].rules.capture_respawns is False
    assert single[0].rules.attacker_frag_stock_max == 3
    assert single[0].rules.initial_cache_health == 150.0

    seen_devices.clear()
    loaded = common.load_map_specs_with_rules(
        paths,
        num_agents=4,
        num_rays=8,
        enable_rays=True,
        counterattack_disable=True,
        capture_respawns=False,
        attacker_frag_stock_max=2,
        initial_cache_health=125.0,
    )
    assert [spec.map_name for spec in loaded] == [p.stem for p in paths]
    assert len(seen_devices) == len(paths)
    assert all(dev == jax.devices("cpu")[0] for dev in seen_devices)
    for spec in loaded:
        assert spec.rules.counterattack_disable is True
        assert spec.rules.capture_respawns is False
        assert spec.rules.attacker_frag_stock_max == 2
        assert spec.rules.initial_cache_health == 125.0

    def _failing_load(path: Path, **_kwargs: Any) -> Any:
        if path == paths[2]:
            raise RuntimeError("corrupt mapspec")
        return runner_mod.default_training_map_spec(num_agents=4, num_rays=8)

    monkeypatch.setattr(map_cache_mod, "load_or_build_map_spec", _failing_load)
    with pytest.raises(RuntimeError, match="corrupt mapspec"):
        common.load_map_specs_with_rules(paths, num_agents=4, num_rays=8, enable_rays=True)


def test_l0_curriculum_pass_lazy_map_carries_skips_unvisited_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L0 curriculum pass defers per-map carry init until first rotation without staging unvisited maps."""
    train_l0 = _load_script_module("train_l0")
    common = _load_script_module("_common")

    spec_0 = runner_mod.default_training_map_spec(num_agents=10, num_rays=32)
    spec_1 = runner_mod.default_training_map_spec(num_agents=10, num_rays=32)
    spec_2 = runner_mod.default_training_map_spec(num_agents=10, num_rays=32)
    specs = [spec_0, spec_1, spec_2]
    tables_to_idx = {id(s.tables): idx for idx, s in enumerate(specs)}

    padded_indices: list[int] = []
    orig_pad = map_bridge_mod.pad_sim_static_tables

    def _spy_pad(tables: Any, pad_target: Any, *, device: Any = None) -> Any:
        idx = tables_to_idx.get(id(tables))
        if idx is not None:
            padded_indices.append(idx)
        return orig_pad(tables, pad_target, device=device)

    monkeypatch.setattr(loop_mod, "pad_sim_static_tables", _spy_pad)

    stage = dataclasses.replace(train_l0.curriculum_pass_for_index(1), horizon=4)
    cfg = common.build_core_train_config(
        iterations=1,
        batch_size=2,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        learning_rate=stage.learning_rate,
        clip_eps=stage.clip_eps,
        ent_coef=stage.ent_coef,
        num_agents=10,
        num_rays=32,
        max_ticks=stage.max_ticks,
        seed=41,
        checkpoint_every=0,
        map_rotate_every=1,
        pickup_order_prob=0.15,
        include_l1_directive=True,
        directive_renew_ticks=60,
    )
    res, _ = train_l0._train_l0_curriculum_pass_with_state(specs, tmp_path / "l0_lazy", cfg, stage)
    assert res.steps_completed == 1
    assert 1 not in padded_indices
    assert 2 not in padded_indices
