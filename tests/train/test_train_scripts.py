"""CPU-only unit tests for the parameterized training scripts under ``scripts/train/``."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from mapgen.sim.core.exams_metrics import CoreExamMetrics

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPTS_DIR = REPO_ROOT / "scripts" / "train"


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
    assert hp["batch_size"] == 256
    assert hp["num_minibatches"] == 8
    assert hp["hidden_dim"] == 128
    assert hp["include_l1_directive"] is True
    assert hp["randomize_round_clock"] is True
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

    curriculum = plan["curriculum"]
    assert len(curriculum) == 5
    assert [row["name"] for row in curriculum] == ["sight_in", "ramp", "combat_mid", "combat_full", "polish"]

    p1, p2, p3, p4, p5 = curriculum
    assert p1["num_allies"] == 0
    assert p1["num_enemies"] == 1
    assert p1["aim_jitter_deg"] == pytest.approx(3.0)
    assert p1["engagement_range"] == [150.0, 600.0]
    assert p1["max_contact_delay_ticks"] == 0
    assert p1["horizon"] == 64
    assert p1["learning_rate"] == pytest.approx(3e-4)
    assert p1["clip_eps"] == pytest.approx(0.20)
    assert p1["ent_coef"] == pytest.approx(0.001)
    assert p1["occluded_prob"] == pytest.approx(0.15)

    assert p2["num_allies"] == 1
    assert p2["num_enemies"] == 3
    assert p2["randomize_initial_state"] is True
    assert p2["aim_jitter_deg"] == pytest.approx(12.0)
    assert p2["engagement_range"] == [150.0, 1400.0]
    assert p2["max_contact_delay_ticks"] == 20
    assert p2["horizon"] == 96
    assert p2["learning_rate"] == pytest.approx(1.5e-4)
    assert p2["clip_eps"] == pytest.approx(0.15)
    assert p2["ent_coef"] == pytest.approx(0.0012)
    assert p2["occluded_prob"] == pytest.approx(0.25)

    assert p3["num_allies"] == 2
    assert p3["num_enemies"] == 5
    assert p3["max_contact_delay_ticks"] == 40
    assert p3["horizon"] == 128
    assert p3["learning_rate"] == pytest.approx(8e-5)

    assert p4["num_allies"] == 3
    assert p4["num_enemies"] == 6
    assert p4["max_contact_delay_ticks"] == 60
    assert p4["horizon"] == 128
    assert p4["learning_rate"] == pytest.approx(5e-5)

    assert p5["num_allies"] == 3
    assert p5["num_enemies"] == 6
    assert p5["max_contact_delay_ticks"] == 80
    assert p5["horizon"] == 160
    assert p5["learning_rate"] == pytest.approx(2.5e-5)

    # Disabling the curriculum and overriding obs_min_std works cleanly.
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
            "--obs-min-std",
            "0.05",
            "--dry-run",
        ],
    )
    assert rc_off == 0, stderr_off
    assert plan_off["use_curriculum"] is False
    assert plan_off["curriculum"] == []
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
    assert hp["batch_size"] == 256
    assert hp["num_minibatches"] == 8
    assert hp["randomize_stage"] is True
    assert hp["capture_progress_scale"] == pytest.approx(1.5)
    assert hp["counterattack_disable"] is False
    assert hp["obs_min_std"] is None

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
            "--dry-run",
        ],
    )
    assert rc_std == 0, stderr_std
    assert plan_std["hyperparams"]["obs_min_std"] == pytest.approx(0.05)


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
    assert hp["batch_size"] == 256
    assert hp["max_ticks"] == 6000
    assert plan["exam"]["max_ticks"] == 9000
    assert hp["randomize_stage"] is True
    assert hp["counterattack_disable"] is False
    assert hp["defender_ratio"] == pytest.approx(2.0)
    assert hp["reinforcement_waves"] is True
    assert hp["min_defenders"] is not None
    assert hp["max_defenders"] is not None
    assert hp["min_defenders"] <= hp["max_defenders"]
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
    assert "--export-replays" not in stage_l2["argv"]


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

    # JAX cache configuration creates directory and sets environment variable.
    cache_dir = tmp_path / "jax_cache"
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    resolved = common.configure_jax_cache(cache_dir)
    assert resolved == cache_dir.resolve()
    assert cache_dir.is_dir()
    assert os.environ["JAX_COMPILATION_CACHE_DIR"] == str(cache_dir.resolve())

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
