"""Fast targeted unit tests for P1 L1/L2 exam and replay speedups."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import core_replays
from mapgen.sim.core import exams_eval as exams_eval_mod
from mapgen.sim.core import train_runner as runner_mod
from mapgen.sim.core.exams_eval import (
    L2NoOrderBaselineCache,
    _eval_l1_obedience_rollout_jit,
    _eval_l2_exam_rollout_jit,
)
from mapgen.sim.core.exams_metrics import CoreExamConfig, CoreExamMetrics
from mapgen.sim.core.train_runner import default_training_map_spec

_TRAIN_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "train"

_JAX_CACHE_ENV_KEYS = (
    "JAX_COMPILATION_CACHE_DIR",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
    "MAPGEN_CORE_MAPSPEC_CACHE",
)


@pytest.fixture(autouse=True)
def _restore_jax_cache_env() -> Iterator[None]:
    """Ensure train_l2.run_training / configure_jax_cache never leak cache env vars across tests."""
    saved = {key: os.environ.get(key) for key in _JAX_CACHE_ENV_KEYS}
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _load_train_script(name: str) -> Any:
    if str(_TRAIN_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_TRAIN_SCRIPTS_DIR))
    return importlib.import_module(name)


def test_l2_no_order_baseline_cache_persists_to_disk(tmp_path: Path) -> None:
    """L2NoOrderBaselineCache persists metrics to disk and reloads them in a fresh instance."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=12, seed=42)
    cache_path = tmp_path / "l2_no_order_baselines.json"
    expected = CoreExamMetrics(
        win_rate=0.75,
        mean_reward=1.25,
        kills_per_episode=2.5,
        deaths_per_episode=0.5,
        lives_ratio=5.0,
        objectives_per_round=1.5,
        damage_dealt_per_episode=250.0,
        episodes=2,
    )

    calls = 0

    def _compute() -> CoreExamMetrics:
        nonlocal calls
        calls += 1
        return expected

    cache1 = L2NoOrderBaselineCache(cache_path)
    m1 = cache1.get_or_compute([spec], cfg=cfg, l1_policy=None, l0_policy=None, compute_fn=_compute)
    assert calls == 1
    assert m1 == expected
    assert cache_path.is_file()

    # Fresh cache instance loads directly from disk without recomputing.
    cache2 = L2NoOrderBaselineCache(cache_path)
    m2 = cache2.get_or_compute([spec], cfg=cfg, l1_policy=None, l0_policy=None, compute_fn=_compute)
    assert calls == 1
    assert m2 == expected

    # Different max_ticks misses the disk cache and recomputes.
    cfg_other = CoreExamConfig(episodes_per_map=2, max_ticks=24, seed=42)
    cache2.get_or_compute([spec], cfg=cfg_other, l1_policy=None, l0_policy=None, compute_fn=_compute)
    assert calls == 2


def test_eval_l2_and_l1_obedience_jit_dynamic_signatures() -> None:
    """disable_l2_orders and obedience max_ticks are traced (not static) to avoid extra XLA compiles."""
    l2_src = inspect.getsource(cast(Any, _eval_l2_exam_rollout_jit).__wrapped__)
    assert "disable_l2_orders: jax.Array" in l2_src

    obed_src = inspect.getsource(cast(Any, _eval_l1_obedience_rollout_jit).__wrapped__)
    assert "max_ticks: jax.Array" in obed_src
    assert "_chunked_while_loop(" in obed_src


def test_core_replays_rollout_passes_scripted_mask_and_slices_before_device_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_rollout/_rollout_level2 pass scripted_viewer_mask to sim_step and _run_map_rollout slices before device_get."""
    r1_src = inspect.getsource(cast(Any, core_replays._rollout).__wrapped__)
    assert "scripted_viewer_mask=replay_scripted_mask" in r1_src
    assert "_chunked_while_loop(" in r1_src

    r2_src = inspect.getsource(cast(Any, core_replays._rollout_level2).__wrapped__)
    assert "scripted_viewer_mask=~ctrl_mask" in r2_src
    assert "_chunked_while_loop(" in r2_src

    # Verify _run_map_rollout transfers only [:ticks_run] over device_get.
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    fake_first = {"pos": jnp.zeros((2, 4, 3), dtype=jnp.float32)}
    fake_frames = {"pos": jnp.zeros((100, 2, 4, 3), dtype=jnp.float32)}
    fake_ticks_run = jnp.int32(7)

    monkeypatch.setattr(
        core_replays,
        "_rollout",
        lambda *_args, **_kwargs: (fake_first, fake_frames, fake_ticks_run),
    )
    transferred_shapes: list[tuple[int, ...]] = []
    real_device_get = jax.device_get

    def _spy_device_get(tree: Any) -> Any:
        if isinstance(tree, tuple) and len(tree) == 2 and isinstance(tree[1], dict) and "pos" in tree[1]:
            transferred_shapes.append(tuple(tree[1]["pos"].shape))
        return real_device_get(tree)

    monkeypatch.setattr(jax, "device_get", _spy_device_get)

    dummy_policy: Any = SimpleNamespace(params=None, obs_norm=None, meta={"level": "level0", "step": 1})
    first_host, frames_host = core_replays._run_map_rollout(
        Path(),
        "level0",
        spec,
        seed=1,
        episodes=2,
        keep=2,
        max_ticks=100,
        policy=dummy_policy,
        policy_meta=None,
        lower=None,
        lower_meta=None,
        l1_policy=None,
        l1_meta=None,
        l0_policy=None,
        l0_meta=None,
        min_defenders=None,
        max_defenders=None,
        min_order_hold_ticks=0,
    )
    assert transferred_shapes == [(7, 2, 4, 3)]
    assert frames_host["pos"].shape == (7, 2, 4, 3)
    assert first_host["pos"].shape == (2, 4, 3)


def test_train_l2_wires_disk_cache_and_preloaded_policies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train_l2.run_training persists L2NoOrderBaselineCache to cache_dir and forwards preloaded policies to replays."""
    common = _load_train_script("_common")
    train_l2 = _load_train_script("train_l2")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "ministry_coop.simmap.json").write_text("{}", encoding="utf-8")
    (maps_dir / "heights_coop.simmap.json").write_text("{}", encoding="utf-8")

    base_spec = default_training_map_spec(num_agents=8, num_rays=8)
    seen_caches: list[Any] = []
    seen_replay_kwargs: list[dict[str, Any]] = []
    fake_l2_pol = object()

    def _stub_load_specs(paths: Any, **kwargs: Any) -> list[Any]:
        ca = bool(kwargs.get("counterattack_disable", False))
        return [
            base_spec._replace(
                map_name=Path(p).stem.replace(".simmap", ""),
                rules=dataclasses.replace(base_spec.rules, counterattack_disable=ca),
            )
            for p in paths
        ]

    def _stub_train_l2(_fit_specs: Any, run_dir: Path, cfg: Any, **_kwargs: Any) -> Any:
        latest = run_dir / "checkpoints" / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        (latest / "meta.json").write_text(
            json.dumps({"level": "level2", "step": int(cfg.iterations)}), encoding="utf-8"
        )
        return runner_mod.CoreTrainResult(
            level="level2",
            run_dir=run_dir,
            steps_completed=int(cfg.iterations),
            final_metrics={"mean_reward": 1.0},
            run_info_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            elapsed_seconds=0.1,
            checkpoint_path=latest,
        )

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

    def _stub_eval_l2(*_args: Any, **kwargs: Any) -> CoreExamMetrics:
        seen_caches.append(kwargs.get("no_order_baseline_cache"))
        return sample_metrics

    def _stub_spawn_replay(*_args: Any, **kwargs: Any) -> Any:
        seen_replay_kwargs.append(kwargs)
        return None

    monkeypatch.setattr(train_l2, "load_map_specs_with_rules", _stub_load_specs)
    monkeypatch.setattr(train_l2, "try_load_core_policy", lambda p: fake_l2_pol if p is not None else None)
    monkeypatch.setattr(exams_eval_mod, "evaluate_level2_commander_exam", _stub_eval_l2)
    monkeypatch.setattr(train_l2, "spawn_pass_replay_export", _stub_spawn_replay)
    monkeypatch.setattr(
        train_l2.ExamBaselineCache,
        "get_or_compute_team_baselines",
        lambda *_a, **_kw: common.BaselineMetricsBundle(
            scripted=sample_metrics, random=sample_metrics, idle=sample_metrics
        ),
    )
    monkeypatch.setattr(runner_mod, "train_level2_core", _stub_train_l2)

    cache_dir = tmp_path / "cache"
    args = train_l2.build_parser().parse_args(
        [
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "run_l2"),
            "--cache-dir",
            str(cache_dir),
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "heights_coop",
            "--passes",
            "1",
            "--iterations-per-pass",
            "5",
            "--export-replays",
            "--no-check-lower-gates",
        ]
    )
    train_l2.run_training(args)

    assert len(seen_caches) == 1
    assert isinstance(seen_caches[0], L2NoOrderBaselineCache)
    assert seen_caches[0]._cache_path == cache_dir.resolve() / common.L2_NO_ORDER_BASELINE_CACHE_FILENAME
    assert len(seen_replay_kwargs) == 1
    assert seen_replay_kwargs[0]["policy"] is fake_l2_pol
