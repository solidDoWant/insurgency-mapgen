"""CPU unit tests for dynamic nav_progress_scale shaping and L2 no-order exam baseline caching."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import exams_eval as exams_eval_mod
from mapgen.sim.core import train_runner as runner_mod
from mapgen.sim.core.adapters import (
    DenseRewardShaping,
    compute_dense_step_shaping,
    compute_dense_step_shaping_per_agent,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy, load_core_policy
from mapgen.sim.core.exams_eval import (
    L2_NO_ORDER_BASELINE_CACHE_FILENAME,
    L2NoOrderBaselineCache,
    evaluate_level2_commander_exam,
)
from mapgen.sim.core.exams_metrics import CoreExamConfig, CoreExamMetrics
from mapgen.sim.core.hierarchy_l1 import make_level1_hierarchical_env
from mapgen.sim.core.state import TEAM_SECURITY, SimState, SimStaticTables
from mapgen.sim.core.step import sim_reset
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    default_training_map_spec,
    train_level0_core,
    train_level1_core,
    train_level2_core,
)

_SCRIPTS_TRAIN_DIR = Path(__file__).resolve().parents[2] / "scripts" / "train"


def _load_train_script(name: str) -> Any:
    if str(_SCRIPTS_TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_TRAIN_DIR))
    script_path = _SCRIPTS_TRAIN_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_dyn_{name}", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _zero_step_info(batch_size: int, num_agents: int) -> dict[str, jax.Array]:
    return {
        "damage_dealt": jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        "kills": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "deaths": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "team_damage": jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        "team_kills": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "stage_captured": jnp.zeros((batch_size,), dtype=jnp.bool_),
    }


_BASE_SHAPING = DenseRewardShaping(
    capture_progress_scale=1.5,
    cache_damage_scale=0.005,
    stage_complete_reward=2.0,
    nav_progress_scale=0.0,
)


@jax.jit
def _jit_dense_shaping_single(
    prev_state: SimState,
    next_state: SimState,
    step_info: dict[str, jax.Array],
    tables: SimStaticTables,
) -> jax.Array:
    return compute_dense_step_shaping(
        prev_state,
        next_state,
        step_info,
        controlled_agent=0,
        attacking_team=TEAM_SECURITY,
        shaping=_BASE_SHAPING,
        tables=tables,
    )


@jax.jit
def _jit_dense_shaping_per_agent(
    prev_state: SimState,
    next_state: SimState,
    step_info: dict[str, jax.Array],
    tables: SimStaticTables,
) -> jax.Array:
    return compute_dense_step_shaping_per_agent(
        prev_state,
        next_state,
        step_info,
        attacking_team=TEAM_SECURITY,
        shaping=_BASE_SHAPING,
        tables=tables,
    )


def _jit_clear_cache(fn: Any) -> None:
    fn.clear_cache()


def _jit_cache_size(fn: Any) -> int:
    return int(fn._cache_size())


@jax.jit(static_argnums=(0,))
def _jit_invoke_step(
    step_fn: Any,
    key: jax.Array,
    state: Any,
    action: jax.Array,
    params: SimStaticTables,
) -> tuple[Any, Any]:
    return step_fn(key, state, action, params)


def test_dynamic_nav_progress_scale_zero_recompile_and_bit_exact_shaping() -> None:
    """Changing tables.nav_progress_scale triggers 0 extra XLA compiles and matches static shaping bit-for-bit."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    prev_state, _ = sim_reset(jax.random.PRNGKey(11), spec.tables, spec.config, batch_size=2, rules=spec.rules)
    # Move attacker agent 0 one area closer to objective to produce a non-zero nav_progress delta.
    n_areas = int(spec.tables.num_areas)
    prev_area = jnp.zeros_like(prev_state.agents.area_idx)
    next_area = prev_area.at[:, 0].set(jnp.int32(max(0, n_areas - 1)))
    prev_s = prev_state._replace(agents=prev_state.agents._replace(area_idx=prev_area))
    next_s = prev_state._replace(agents=prev_state.agents._replace(area_idx=next_area))
    info = _zero_step_info(2, 4)

    _jit_clear_cache(_jit_dense_shaping_single)
    _jit_clear_cache(_jit_dense_shaping_per_agent)

    scales = (0.0010, 0.0005, 0.0)
    dyn_single_results: list[np.ndarray] = []
    dyn_per_agent_results: list[np.ndarray] = []
    for scale in scales:
        dyn_tables = spec.tables._replace(nav_progress_scale=jnp.asarray(scale, dtype=jnp.float32))
        dyn_single = np.asarray(_jit_dense_shaping_single(prev_s, next_s, info, dyn_tables))
        dyn_per_agent = np.asarray(_jit_dense_shaping_per_agent(prev_s, next_s, info, dyn_tables))
        dyn_single_results.append(dyn_single)
        dyn_per_agent_results.append(dyn_per_agent)

        static_shaping = dataclasses.replace(_BASE_SHAPING, nav_progress_scale=scale)
        ref_single = np.asarray(
            compute_dense_step_shaping(
                prev_s,
                next_s,
                info,
                controlled_agent=0,
                attacking_team=TEAM_SECURITY,
                shaping=static_shaping,
                tables=spec.tables,
            )
        )
        ref_per_agent = np.asarray(
            compute_dense_step_shaping_per_agent(
                prev_s,
                next_s,
                info,
                attacking_team=TEAM_SECURITY,
                shaping=static_shaping,
                tables=spec.tables,
            )
        )
        np.testing.assert_array_equal(dyn_single, ref_single)
        np.testing.assert_array_equal(dyn_per_agent, ref_per_agent)

    assert _jit_cache_size(_jit_dense_shaping_single) == 1
    assert _jit_cache_size(_jit_dense_shaping_per_agent) == 1
    # Zero scale produces exact 0.0 reward with no negative-zero artifacts.
    np.testing.assert_array_equal(dyn_single_results[-1], np.zeros_like(dyn_single_results[-1]))
    np.testing.assert_array_equal(dyn_per_agent_results[-1], np.zeros_like(dyn_per_agent_results[-1]))


def test_level1_hierarchical_env_dynamic_nav_scale_single_compile(tmp_path: Path) -> None:
    """make_level1_hierarchical_env reuses a single JIT executable when tables.nav_progress_scale changes."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    l0_res = train_level0_core(
        spec,
        tmp_path / "l0",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            include_l1_directive=True,
            seed=71,
        ),
    )
    assert l0_res.checkpoint_path is not None
    lower_policy = load_core_policy(l0_res.checkpoint_path)

    env_spec, reset_fn, step_fn = make_level1_hierarchical_env(
        spec.tables,
        spec.config,
        lower_policy=lower_policy,
        decision_stride=2,
        batch_size=2,
        rules=spec.rules,
        max_ticks=20,
        auto_reset=False,
        reward_shaping=_BASE_SHAPING,
        control_full_team=True,
    )
    init_tables = spec.tables._replace(nav_progress_scale=jnp.asarray(0.0010, dtype=jnp.float32))
    init_state, _ = reset_fn(jax.random.PRNGKey(1), init_tables)
    action = jnp.zeros((env_spec.batch_size, env_spec.action_spec.shape[0]), dtype=jnp.float32)

    _jit_clear_cache(_jit_invoke_step)
    for scale in (0.0010, 0.0005, 0.0):
        dyn_tables = spec.tables._replace(nav_progress_scale=jnp.asarray(scale, dtype=jnp.float32))
        _, out_dyn = _jit_invoke_step(step_fn, jax.random.PRNGKey(2), init_state, action, dyn_tables)

        _, _, static_step_fn = make_level1_hierarchical_env(
            spec.tables,
            spec.config,
            lower_policy=lower_policy,
            decision_stride=2,
            batch_size=2,
            rules=spec.rules,
            max_ticks=20,
            auto_reset=False,
            reward_shaping=dataclasses.replace(_BASE_SHAPING, nav_progress_scale=scale),
            control_full_team=True,
        )
        _, out_ref = static_step_fn(jax.random.PRNGKey(2), init_state, action, spec.tables)
        np.testing.assert_allclose(np.asarray(out_dyn.reward), np.asarray(out_ref.reward), rtol=0.0, atol=1e-6)

    assert _jit_cache_size(_jit_invoke_step) == 1


def test_train_l1_passes_dynamic_nav_scale_on_tables_with_constant_shaping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train_l1.run_training keeps cfg.dense_shaping static and passes nav_progress_scale via tables."""
    train_l1 = _load_train_script("train_l1")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "ministry_coop.simmap.json").write_text("{}", encoding="utf-8")
    (maps_dir / "heights_coop.simmap.json").write_text("{}", encoding="utf-8")
    l0_ckpt = tmp_path / "l0_best"
    l0_ckpt.mkdir()
    (l0_ckpt / "meta.json").write_text(json.dumps({"level": "level0", "step": 1}), encoding="utf-8")

    base_spec = default_training_map_spec(num_agents=8, num_rays=8)
    recorded_static_nav: list[float] = []
    recorded_table_nav: list[float] = []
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

    def _stub_train_l1(fit_specs: Any, run_dir: Path, cfg: Any, *, npc_policy: Any = None) -> Any:
        del npc_policy
        step_counter["step"] += int(cfg.iterations)
        latest = run_dir / "checkpoints" / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        (latest / "meta.json").write_text(
            json.dumps({"level": "level1", "step": step_counter["step"]}), encoding="utf-8"
        )
        recorded_static_nav.append(float(cfg.dense_shaping.nav_progress_scale))
        assert fit_specs[0].tables.nav_progress_scale is not None
        recorded_table_nav.append(float(fit_specs[0].tables.nav_progress_scale))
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

    def _stub_team_exam(_ckpt: Path, _exam_specs: Any, *, step: int, **_kw: Any) -> dict[str, Any]:
        return {
            "checkpoint": f"snap_step_{step:06d}",
            "stage": "level1-8v8",
            "step": step,
            "passed": True,
            "scores": {"win_rate": 0.5, "mean_reward": 1.0},
        }

    monkeypatch.setattr(train_l1, "load_map_specs_with_rules", _stub_load_specs)
    monkeypatch.setattr(train_l1, "evaluate_cached_team_exam", _stub_team_exam)
    monkeypatch.setattr(runner_mod, "train_level1_core", _stub_train_l1)

    args = train_l1.build_parser().parse_args(
        [
            "--l0-checkpoint",
            str(l0_ckpt),
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "run_l1"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "heights_coop",
            "--passes",
            "3",
            "--iterations-per-pass",
            "5",
            "--nav-progress-schedule",
            "0.0010,0.0005,0.0",
            "--no-include-l2-order",
            "--no-export-replays",
            "--no-check-lower-gates",
        ]
    )
    train_l1.run_training(args)

    assert recorded_static_nav == [0.0, 0.0, 0.0]
    assert recorded_table_nav == pytest.approx([0.0010, 0.0005, 0.0])


def _perturb_first_leaf(policy: LoadedCorePolicy, delta: float) -> LoadedCorePolicy:
    leaves, treedef = jax.tree_util.tree_flatten(policy.params)
    new_leaves = list(leaves)
    new_leaves[0] = new_leaves[0] + jnp.asarray(delta, dtype=new_leaves[0].dtype)
    return policy._replace(params=jax.tree_util.tree_unflatten(treedef, new_leaves))


def test_l2_exam_no_order_baseline_cache_hit_disk_reload_and_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """evaluate_level2_commander_exam caches disable_l2_orders=True rollouts and invalidates on L1/L0 change."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    l0_res = train_level0_core(
        spec,
        tmp_path / "l0",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            include_l1_directive=True,
            seed=81,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l1_res = train_level1_core(
        spec,
        tmp_path / "l1",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l0_res.checkpoint_path,
            include_l2_order=True,
            seed=82,
        ),
    )
    assert l1_res.checkpoint_path is not None
    l2_res = train_level2_core(
        spec,
        tmp_path / "l2",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=4,
            lower_checkpoint=l1_res.checkpoint_path,
            l0_checkpoint=l0_res.checkpoint_path,
            seed=83,
        ),
    )
    assert l2_res.checkpoint_path is not None

    l0_pol = load_core_policy(l0_res.checkpoint_path)
    l1_pol = load_core_policy(l1_res.checkpoint_path)
    l2_pol = load_core_policy(l2_res.checkpoint_path)
    l2_pol_pass2 = _perturb_first_leaf(l2_pol, 0.25)

    real_eval_on_map = exams_eval_mod.evaluate_level2_commander_on_map
    no_order_calls = 0
    order_calls = 0

    def _counting_eval_on_map(*args: Any, **kwargs: Any) -> CoreExamMetrics:
        nonlocal no_order_calls, order_calls
        if kwargs.get("disable_l2_orders", False):
            no_order_calls += 1
        else:
            order_calls += 1
        return real_eval_on_map(*args, **kwargs)

    monkeypatch.setattr(exams_eval_mod, "evaluate_level2_commander_on_map", _counting_eval_on_map)

    exam_cfg = CoreExamConfig(episodes_per_map=2, max_ticks=8, seed=42)
    cache_path = tmp_path / L2_NO_ORDER_BASELINE_CACHE_FILENAME
    cache = L2NoOrderBaselineCache(cache_path)

    # 1. Cold cache: computes both ordered and no-order rollouts once.
    m1 = evaluate_level2_commander_exam(
        l2_pol,
        [spec],
        cfg=exam_cfg,
        l1_policy=l1_pol,
        l0_policy=l0_pol,
        no_order_baseline_cache=cache,
    )
    assert order_calls == 1
    assert no_order_calls == 1
    assert cache_path.is_file()

    # 2. Warm in-memory cache with a different L2 policy: skips no-order rollout, exact same baseline metrics.
    m2 = evaluate_level2_commander_exam(
        l2_pol_pass2,
        [spec],
        cfg=exam_cfg,
        l1_policy=l1_pol,
        l0_policy=l0_pol,
        no_order_baseline_cache=cache,
    )
    assert order_calls == 2
    assert no_order_calls == 1
    assert m2.no_order_win_rate == m1.no_order_win_rate
    assert m2.no_order_objectives_per_round == m1.no_order_objectives_per_round

    # 3. Fresh cache instance loading from disk: still hits disk cache with 0 no-order calls.
    reloaded_cache = L2NoOrderBaselineCache(cache_path)
    m3 = evaluate_level2_commander_exam(
        l2_pol,
        [spec],
        cfg=exam_cfg,
        l1_policy=l1_pol,
        l0_policy=l0_pol,
        no_order_baseline_cache=reloaded_cache,
    )
    assert order_calls == 3
    assert no_order_calls == 1
    assert m3 == m1

    # 4. Mutating L1 policy invalidates cache and recomputes no-order baseline.
    l1_mut = _perturb_first_leaf(l1_pol, 0.1)
    evaluate_level2_commander_exam(
        l2_pol,
        [spec],
        cfg=exam_cfg,
        l1_policy=l1_mut,
        l0_policy=l0_pol,
        no_order_baseline_cache=reloaded_cache,
    )
    assert no_order_calls == 2

    # 5. Mutating L0 policy invalidates cache and recomputes no-order baseline.
    l0_mut = _perturb_first_leaf(l0_pol, 0.1)
    evaluate_level2_commander_exam(
        l2_pol,
        [spec],
        cfg=exam_cfg,
        l1_policy=l1_pol,
        l0_policy=l0_mut,
        no_order_baseline_cache=reloaded_cache,
    )
    assert no_order_calls == 3


def test_train_l2_wires_no_order_baseline_cache_into_exam(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train_l2.run_training passes one disk-backed L2NoOrderBaselineCache across all passes."""
    train_l2 = _load_train_script("train_l2")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "ministry_coop.simmap.json").write_text("{}", encoding="utf-8")
    (maps_dir / "heights_coop.simmap.json").write_text("{}", encoding="utf-8")

    base_spec = default_training_map_spec(num_agents=8, num_rays=8)
    step_counter = {"step": 0}
    seen_caches: list[Any] = []

    def _stub_load_specs(paths: Any, **kwargs: Any) -> list[Any]:
        ca = bool(kwargs.get("counterattack_disable", False))
        return [
            base_spec._replace(
                map_name=Path(p).stem.replace(".simmap", ""),
                rules=dataclasses.replace(base_spec.rules, counterattack_disable=ca),
            )
            for p in paths
        ]

    def _stub_train_l2(_fit_specs: Any, run_dir: Path, cfg: Any, *, npc_policy: Any = None) -> Any:
        del npc_policy
        step_counter["step"] += int(cfg.iterations)
        latest = run_dir / "checkpoints" / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        (latest / "meta.json").write_text(
            json.dumps({"level": "level2", "step": step_counter["step"]}), encoding="utf-8"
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
        kills_per_episode=1.0,
        deaths_per_episode=1.0,
        lives_ratio=1.0,
        objectives_per_round=1.0,
        damage_dealt_per_episode=100.0,
        episodes=2,
    )
    bundle = train_l2.ExamBaselineCache.__module__  # keep reference clean
    del bundle

    def _stub_eval_l2(*_args: Any, **kwargs: Any) -> CoreExamMetrics:
        seen_caches.append(kwargs.get("no_order_baseline_cache"))
        return sample_metrics

    monkeypatch.setattr(train_l2, "load_map_specs_with_rules", _stub_load_specs)
    monkeypatch.setattr(exams_eval_mod, "evaluate_level2_commander_exam", _stub_eval_l2)
    monkeypatch.setattr(
        train_l2.ExamBaselineCache,
        "get_or_compute_team_baselines",
        lambda *_a, **_kw: importlib.import_module("_common").BaselineMetricsBundle(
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
            "2",
            "--iterations-per-pass",
            "5",
            "--no-export-replays",
            "--no-check-lower-gates",
        ]
    )
    train_l2.run_training(args)

    assert len(seen_caches) == 2
    assert isinstance(seen_caches[0], L2NoOrderBaselineCache)
    assert seen_caches[0] is seen_caches[1]
    assert seen_caches[0]._cache_path == cache_dir.resolve() / L2_NO_ORDER_BASELINE_CACHE_FILENAME
