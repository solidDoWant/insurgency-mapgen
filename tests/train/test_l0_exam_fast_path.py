"""Fast, lightweight unit tests for the L0 intermediate exam fast-path optimizations.

Covers:
1. ``stage_map_spec_for_device`` already-staged zero-copy no-op detection (including 2-agent views).
2. ``policy=`` and ``pad_target=`` forwarding plus async multi-map enqueue + single batched
   ``jax.device_get`` in ``evaluate_cached_team_exam``, ``evaluate_cached_l0_combat_exam``,
   and ``evaluate_l0_obedience_exam_entry`` / ``evaluate_l0_obedience_exam``.
3. ``train_l0.run_training`` 2-agent combat exam sizing, pre-staged exam spec reuse, and
   in-memory ``LoadedCorePolicy`` construction from ``carried_state`` without disk weight reloads.
4. ``_EXAM_WHILE_CHUNK_SIZE == 128``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import jax
import numpy as np
import pytest

import mapgen.sim.core.checkpoint as ckpt_mod
import mapgen.sim.core.exams_eval as exams_eval_mod
import mapgen.sim.core.exams_l0 as exams_l0_mod
import mapgen.sim.core.map_bridge as map_bridge_mod
from mapgen.sim.core.exams_metrics import CoreExamConfig, CoreExamMetrics, _ExamBatchOut
from mapgen.sim.core.map_bridge import (
    MapSpec,
    compute_common_map_pad_target,
    stage_map_spec_for_device,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import BucketCaps, SimConfig, SimStaticTables

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPTS_DIR = REPO_ROOT / "scripts" / "train"


def _load_script_module(name: str) -> ModuleType:
    """Load a Python module directly from ``scripts/train/<name>.py``."""
    path = TRAIN_SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_l0_fast_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_tiny_map_spec(name: str, *, num_areas: int, num_edges: int, num_agents: int = 16) -> MapSpec:
    """Build a minimal synthetic ``MapSpec`` on host numpy arrays (no BSP or JIT compilation)."""
    tables_fields: dict[str, Any] = {
        "area_centers": np.zeros((num_areas, 3), dtype=np.float32),
        "area_rects": np.zeros((num_areas, 4), dtype=np.float32),
        "area_heights": np.zeros((num_areas, 2), dtype=np.float32),
        "edge_src": np.zeros((num_edges,), dtype=np.int32),
        "edge_dst": np.zeros((num_edges,), dtype=np.int32),
        "edge_flags": np.zeros((num_edges,), dtype=np.int16),
        "walk_next": np.full((num_areas, num_areas), -1, dtype=np.int32),
        "walk_dist": np.full((num_areas, num_areas), np.inf, dtype=np.float32),
        "num_areas": np.int32(num_areas),
        "num_edges": np.int32(num_edges),
        "num_doors": np.int32(0),
        "num_breakables": np.int32(0),
    }
    tables = SimStaticTables(**tables_fields)
    caps = BucketCaps(areas=num_areas, edges=num_edges, agents=num_agents, rays=4)
    return MapSpec(
        tables=tables,
        config=SimConfig(caps=caps, enable_rays=True),
        rules=ObjectiveRules(num_stages=2),
        map_name=name,
        origin_xy=cast(jax.Array, np.zeros((2,), dtype=np.float32)),
        cell_size=32.0,
        wall_flags=cast(jax.Array, np.zeros((2, 2), dtype=np.uint8)),
        cover_flags=cast(jax.Array, np.zeros((2, 2), dtype=np.uint8)),
        valid_area_count=num_areas,
        valid_edge_count=num_edges,
        valid_door_count=0,
        valid_breakable_count=0,
        source_digest=f"digest_{name}",
    )


def _dummy_exam_batch_out(episodes: int = 2) -> _ExamBatchOut:
    """Return a minimal host ``_ExamBatchOut`` suitable for ``_metrics_from_batch_out``."""
    z = cast(jax.Array, np.zeros((episodes,), dtype=np.float32))
    ones = cast(jax.Array, np.ones((episodes,), dtype=np.float32))
    return _ExamBatchOut(
        won=ones,
        total_reward=ones,
        kills=z,
        team_kills=z,
        deaths=z,
        objectives=z,
        damage_dealt=z,
        extreme_pitch_ticks=z,
        alive_ticks=ones,
        no_vis_extreme_pitch_ticks=z,
        no_vis_alive_ticks=ones,
        aim_yaw_error_sum=z,
        aim_pitch_error_sum=z,
        aim_visible_ticks=z,
        empty_mag_reload_ticks=z,
        empty_mag_ticks=z,
    )


def _dummy_obedience_batch_out(episodes: int = 2) -> exams_l0_mod._L0ObedienceBatchOut:
    """Return a minimal host ``_L0ObedienceBatchOut``."""
    z = cast(jax.Array, np.zeros((episodes,), dtype=np.float32))
    ones = cast(jax.Array, np.ones((episodes,), dtype=np.float32))
    hist_np = np.zeros((episodes, 181), dtype=np.int32)
    hist_np[:, 10] = 1
    hist = cast(jax.Array, hist_np)
    return exams_l0_mod._L0ObedienceBatchOut(
        move_progress_u=cast(jax.Array, np.full((episodes,), 10.0, dtype=np.float32)),
        move_angle_hist=hist,
        watch_yaw_hist=hist,
        active_windows=ones,
        util_order_windows=z,
        util_exact_windows=z,
        util_wrong_windows=z,
        no_util_order_windows=z,
        util_uncommanded_windows=z,
        pickup_ordered=z,
        pickup_completed=z,
    )


def test_exam_while_chunk_size_is_128() -> None:
    """``_EXAM_WHILE_CHUNK_SIZE`` is raised to 128 to reduce device-to-host loop syncs."""
    assert exams_eval_mod._EXAM_WHILE_CHUNK_SIZE == 128


def test_stage_map_spec_for_device_reuses_already_staged_spec_and_2agent_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``stage_map_spec_for_device`` is a zero-copy no-op for already-staged specs and resized views."""
    train_l0 = _load_script_module("train_l0")
    spec_a = _make_tiny_map_spec("map_a", num_areas=3, num_edges=4, num_agents=16)
    spec_b = _make_tiny_map_spec("map_b", num_areas=5, num_edges=6, num_agents=16)
    pad_target = compute_common_map_pad_target([spec_a, spec_b], unify_rules=True)

    staged_a = stage_map_spec_for_device(spec_a, pad_target)
    staged_b = stage_map_spec_for_device(spec_b, pad_target)
    assert staged_a.config.caps.areas == 5
    assert staged_a.config.caps.edges == 6

    combat_specs = train_l0._resize_map_specs_agents([staged_a, staged_b], 2)
    combat_pad_target = compute_common_map_pad_target(combat_specs, unify_rules=True)
    assert combat_specs[0].tables is staged_a.tables
    assert combat_specs[0].config.caps.agents == 2

    def _fail_pad(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("pad_single_map_spec must not run on already-staged specs")

    def _fail_put(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("jax.device_put must not run on already-staged specs")

    monkeypatch.setattr(map_bridge_mod, "pad_single_map_spec", _fail_pad)
    monkeypatch.setattr(jax, "device_put", _fail_put)

    assert stage_map_spec_for_device(staged_a, pad_target) is staged_a
    assert stage_map_spec_for_device(staged_b, pad_target) is staged_b
    assert stage_map_spec_for_device(combat_specs[0], combat_pad_target) is combat_specs[0]
    assert stage_map_spec_for_device(combat_specs[1], combat_pad_target) is combat_specs[1]


def test_cached_exams_forward_policy_and_batch_device_get_across_maps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """All 3 L0 exam wrappers forward ``policy=``/``pad_target=`` and enqueue all maps before one ``device_get``."""
    common = _load_script_module("_common")
    spec_a = _make_tiny_map_spec("map_a", num_areas=3, num_edges=4, num_agents=16)
    spec_b = _make_tiny_map_spec("map_b", num_areas=4, num_edges=5, num_agents=16)
    pad_target = compute_common_map_pad_target([spec_a, spec_b], unify_rules=True)
    fake_policy = SimpleNamespace(params="P", obs_norm="N", popart_state="S", meta={}, act_fn=lambda *a: a)

    sample_metrics = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=0.1,
        lives_ratio=1.0,
        kills_per_episode=1.0,
        deaths_per_episode=1.0,
        objectives_per_round=0.5,
        damage_dealt_per_episode=50.0,
        episodes=2,
    )
    bundle = common.BaselineMetricsBundle(scripted=sample_metrics, random=sample_metrics, idle=sample_metrics)
    cache = common.ExamBaselineCache(None)
    monkeypatch.setattr(cache, "get_or_compute_team_baselines", lambda *_a, **_kw: bundle)
    monkeypatch.setattr(cache, "get_or_compute_l0_combat_baselines", lambda *_a, **_kw: bundle)

    def _fail_load(_path: Path) -> Any:
        raise AssertionError("load_core_policy must not be called when policy= is provided")

    monkeypatch.setattr(ckpt_mod, "load_core_policy", _fail_load)
    monkeypatch.setattr(exams_l0_mod, "load_core_policy", _fail_load)

    events: list[str] = []
    seen_policies: list[Any] = []
    seen_pad_targets: list[Any] = []

    def _stub_dispatch_team(map_spec: MapSpec, policy: Any, **kwargs: Any) -> _ExamBatchOut:
        events.append(f"team_dispatch:{map_spec.map_name}")
        seen_policies.append(policy)
        seen_pad_targets.append(kwargs.get("pad_target"))
        return _dummy_exam_batch_out(2)

    def _stub_dispatch_combat(map_spec: MapSpec, policy: Any, **kwargs: Any) -> _ExamBatchOut:
        events.append(f"combat_dispatch:{map_spec.map_name}")
        seen_policies.append(policy)
        seen_pad_targets.append(kwargs.get("pad_target"))
        return _dummy_exam_batch_out(2)

    def _stub_dispatch_obed(map_spec: MapSpec, policy: Any, **kwargs: Any) -> tuple[Any, int, bool]:
        events.append(f"obed_dispatch:{map_spec.map_name}")
        seen_policies.append(policy)
        seen_pad_targets.append(kwargs.get("pad_target"))
        return _dummy_obedience_batch_out(2), 2, False

    real_device_get = jax.device_get

    def _spy_device_get(tree: Any) -> Any:
        if isinstance(tree, list):
            events.append(f"batch_device_get:{len(tree)}")
        return real_device_get(tree)

    monkeypatch.setattr(exams_eval_mod, "_dispatch_policy_on_map", _stub_dispatch_team)
    monkeypatch.setattr(exams_l0_mod, "_dispatch_l0_combat_on_map", _stub_dispatch_combat)
    monkeypatch.setattr(exams_l0_mod, "_dispatch_l0_obedience_on_map", _stub_dispatch_obed)
    monkeypatch.setattr(jax, "device_get", _spy_device_get)

    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=16, seed=42)
    common.evaluate_cached_team_exam(
        tmp_path / "unused_ckpt",
        [spec_a, spec_b],
        stage="level0-8v8",
        step=10,
        cfg=cfg,
        baseline_cache=cache,
        policy=fake_policy,
        pad_target=pad_target,
    )
    common.evaluate_cached_l0_combat_exam(
        tmp_path / "unused_ckpt",
        [spec_a, spec_b],
        stage="level0-combat",
        step=10,
        cfg=cfg,
        baseline_cache=cache,
        max_ticks=16,
        policy=fake_policy,
        pad_target=pad_target,
    )
    common.evaluate_l0_obedience_exam_entry(
        tmp_path / "unused_ckpt",
        [spec_a, spec_b],
        stage="level0-obedience",
        step=10,
        episodes_per_map=2,
        max_ticks=16,
        policy=fake_policy,
        pad_target=pad_target,
    )

    assert events == [
        "team_dispatch:map_a",
        "team_dispatch:map_b",
        "batch_device_get:2",
        "combat_dispatch:map_a",
        "combat_dispatch:map_b",
        "batch_device_get:2",
        "obed_dispatch:map_a",
        "obed_dispatch:map_b",
        "batch_device_get:2",
    ]
    assert all(p is fake_policy for p in seen_policies)
    assert all(pt is pad_target for pt in seen_pad_targets)


def _write_stub_latest_checkpoint(out_dir: Path, step: int = 5) -> Path:
    """Write a valid ``meta.json`` and placeholder ``weights.npz`` under ``out_dir/checkpoints/latest``."""
    latest_dir = out_dir / "checkpoints" / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    (latest_dir / ckpt_mod.META_NAME).write_text(
        json.dumps(
            {
                "schema_version": ckpt_mod.CHECKPOINT_SCHEMA_VERSION,
                "policy_version": ckpt_mod.POLICY_VERSION,
                "level": "level0",
                "step": step,
            }
        ),
        encoding="utf-8",
    )
    (latest_dir / ckpt_mod.WEIGHTS_NAME).write_bytes(b"placeholder")
    return latest_dir


def test_train_l0_run_training_sizes_combat_exam_to_2_agents_and_reuses_in_memory_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """``train_l0.run_training`` stages exam specs once, sizes combat to 2 agents, and reuses ``carried_state``."""
    train_l0 = _load_script_module("train_l0")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    specs_by_name = {
        "ministry_coop": _make_tiny_map_spec("ministry_coop", num_areas=3, num_edges=4, num_agents=16),
        "heights_coop": _make_tiny_map_spec("heights_coop", num_areas=3, num_edges=4, num_agents=16),
        "market_coop": _make_tiny_map_spec("market_coop", num_areas=5, num_edges=6, num_agents=16),
    }
    for name in specs_by_name:
        (maps_dir / f"{name}.simmap.json").write_text("{}", encoding="utf-8")

    sentinel_params = {"w": np.ones((2,), dtype=np.float32)}
    sentinel_obs = {"mean": np.zeros((2,), dtype=np.float32)}
    sentinel_popart = {"scale": np.ones((1,), dtype=np.float32)}

    def _stub_train_pass(_fit: Any, out_dir: Path, _cfg: Any, _stage: Any, **_kw: Any) -> tuple[Any, Any]:
        latest_dir = _write_stub_latest_checkpoint(out_dir, step=5)
        res = SimpleNamespace(steps_completed=5, final_metrics={"reward_mean": 0.0}, checkpoint_path=latest_dir)
        state = train_l0._L0InMemoryState(
            params=sentinel_params,
            opt_state=None,
            obs_stats=sentinel_obs,
            popart_state=sentinel_popart,
            loop_key=None,
            step=5,
        )
        return res, state

    captured: dict[str, dict[str, Any]] = {}

    def _make_exam_stub(key: str, stage: str) -> Any:
        def _stub(_ckpt: Path, specs: list[MapSpec], **kwargs: Any) -> dict[str, Any]:
            captured[key] = {"specs": specs, **kwargs}
            return {"stage": stage, "step": 5, "scores": {"win_rate": 0.5, "mean_reward": 0.0}, "passed": True}

        return _stub

    monkeypatch.setattr(
        train_l0,
        "load_map_specs_with_rules",
        lambda paths, **_kw: [specs_by_name[p.name.removesuffix(".simmap.json")] for p in paths],
    )
    monkeypatch.setattr(train_l0, "_build_l0_curriculum_session", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(train_l0, "_train_l0_curriculum_pass_with_state", _stub_train_pass)
    monkeypatch.setattr(train_l0, "evaluate_cached_team_exam", _make_exam_stub("team", "level0-8v8"))
    monkeypatch.setattr(train_l0, "evaluate_cached_l0_combat_exam", _make_exam_stub("combat", "level0-combat"))
    monkeypatch.setattr(train_l0, "evaluate_l0_obedience_exam_entry", _make_exam_stub("obedience", "level0-obedience"))
    monkeypatch.setattr(
        train_l0, "evaluate_l0_multi_threat_exam_entry", _make_exam_stub("multi_threat", "level0-multi-threat")
    )
    monkeypatch.setattr(train_l0, "_snapshot_best", lambda *_a, **_kw: (True, 0.5, None))
    monkeypatch.setattr(ckpt_mod, "_make_policy_act_fn", lambda *_a, **_kw: lambda *x: x)
    monkeypatch.setattr(
        ckpt_mod,
        "load_core_policy",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("disk weights must not be reloaded")),
    )

    args = train_l0.build_parser().parse_args(
        [
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "run_l0"),
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "heights_coop,market_coop",
            "--passes",
            "1",
            "--iterations-per-pass",
            "5",
            "--num-agents",
            "16",
            "--no-export-replays",
        ]
    )
    train_l0.run_training(args)

    team_specs, combat_specs, obed_specs, mt_specs = (
        captured["team"]["specs"],
        captured["combat"]["specs"],
        captured["obedience"]["specs"],
        captured["multi_threat"]["specs"],
    )
    assert [s.config.caps.agents for s in team_specs] == [16, 16]
    assert [s.config.caps.agents for s in obed_specs] == [16, 16]
    assert [s.config.caps.agents for s in combat_specs] == [2, 2]
    assert [s.config.caps.agents for s in mt_specs] == [6, 6]
    assert all(cs.tables is ts.tables for cs, ts in zip(combat_specs, team_specs, strict=True))
    assert all(ms.tables is ts.tables for ms, ts in zip(mt_specs, team_specs, strict=True))
    assert all(s.config.caps.areas == 5 and s.config.caps.edges == 6 for s in team_specs)
    assert all(isinstance(s.tables.area_centers, jax.Array) for s in team_specs)

    team_pol = captured["team"]["policy"]
    assert (
        team_pol
        is captured["combat"]["policy"]
        is captured["obedience"]["policy"]
        is captured["multi_threat"]["policy"]
    )
    assert team_pol.params is sentinel_params
    assert team_pol.obs_norm is sentinel_obs
    assert team_pol.popart_state is sentinel_popart
    assert captured["team"]["pad_target"].caps.agents == 16
    assert captured["combat"]["pad_target"].caps.agents == 2
    assert captured["multi_threat"]["pad_target"].caps.agents == 6
    assert captured["obedience"]["pad_target"] is captured["team"]["pad_target"]
