"""Unit tests for L1/L2 exam BF16 forward pass, pre-staged maps, batched device_get, and cache memoization."""

from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import exams_eval as exams_eval_mod
from mapgen.sim.core import map_bridge as map_bridge_mod
from mapgen.sim.core import train_runner as runner_mod
from mapgen.sim.core.checkpoint import LoadedCorePolicy, load_core_policy
from mapgen.sim.core.exams_eval import (
    L2NoOrderBaselineCache,
    _aggregate_l1_obedience_metrics,
    _eval_l1_obedience_rollout_jit,
    _eval_policy_step,
    _hash_policy_for_cache,
    _L1ObedienceBatchOut,
    _PolicyStaticMeta,
    evaluate_l1_obedience_exam,
    evaluate_l1_obedience_on_map,
    evaluate_level2_commander_exam,
    evaluate_level2_commander_on_map,
)
from mapgen.sim.core.exams_metrics import (
    CoreExamConfig,
    CoreExamMetrics,
    _aggregate_exam_metrics,
    _ExamBatchOut,
)
from mapgen.sim.core.map_bridge import compute_common_map_pad_target
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    default_training_map_spec,
    train_level0_core,
    train_level1_core,
    train_level2_core,
)
from mapgen.sim.rl_norm import init_running_stats
from mapgen.sim.rl_trainer_core import ActionDistMode, RecurrentActorCritic, TrainerConfig

_TRAIN_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "train"


def _load_train_script(name: str) -> ModuleType:
    if str(_TRAIN_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_TRAIN_SCRIPTS_DIR))
    path = _TRAIN_SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_bf16_batch_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _perturb_first_leaf(policy: LoadedCorePolicy, delta: float = 0.25) -> LoadedCorePolicy:
    leaves, treedef = jax.tree_util.tree_flatten(policy.params)
    leaves[0] = leaves[0] + jnp.asarray(delta, dtype=leaves[0].dtype)
    return policy._replace(params=jax.tree_util.tree_unflatten(treedef, leaves))


@pytest.mark.parametrize("action_dist", ["tanh_gaussian", "hybrid_bernoulli", "beta"])
@pytest.mark.parametrize("deterministic", [True, False])
def test_eval_policy_step_bf16_parity_and_dtypes(action_dist: ActionDistMode, deterministic: bool) -> None:
    """``_eval_policy_step`` supports BF16 encoder/GRU forward pass with fp32 readout and CPU default fp32."""
    obs_dim = 24
    hidden_dim = 32
    action_dim = 8
    binary_indices = (1, 3) if action_dist == "hybrid_bernoulli" else ()
    cat_slices = ((4, 8),) if action_dist == "hybrid_bernoulli" else ()

    net = RecurrentActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        is_discrete=False,
        obs_shape=(obs_dim,),
        action_shape=(action_dim,),
        action_dtype=jnp.float32,
        cont_action_dim=2 if action_dist == "hybrid_bernoulli" else action_dim,
        config=TrainerConfig(
            hidden_dim=hidden_dim,
            action_dist=action_dist,
            binary_action_indices=binary_indices,
            categorical_action_slices=cat_slices,
        ),
    )
    params = net.init_params(jax.random.PRNGKey(7))
    obs_norm = init_running_stats((obs_dim,))
    p_meta = _PolicyStaticMeta(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        use_obs_norm=True,
        obs_clip=10.0,
        action_dist=action_dist,
        level="level0",
        decision_stride=1,
        binary_action_indices=binary_indices,
        categorical_action_slices=cat_slices,
    )
    obs_b = jax.random.normal(jax.random.PRNGKey(13), (4, obs_dim), dtype=jnp.float32)
    hidden_b = jax.random.normal(jax.random.PRNGKey(17), (4, hidden_dim), dtype=jnp.float32) * 0.2
    done_b = jnp.array([False, True, False, False], dtype=jnp.bool_)
    sample_key = jax.random.PRNGKey(23)

    act_default, h_default = _eval_policy_step(
        params,
        obs_norm,
        obs_b,
        hidden_b,
        done_b=done_b,
        p_meta=p_meta,
        clip_to_flat=False,
        deterministic=deterministic,
        key=sample_key,
    )
    act_fp32, h_fp32 = _eval_policy_step(
        params,
        obs_norm,
        obs_b,
        hidden_b,
        done_b=done_b,
        p_meta=p_meta,
        clip_to_flat=False,
        deterministic=deterministic,
        key=sample_key,
        use_bf16=False,
    )
    act_bf16, h_bf16 = _eval_policy_step(
        params,
        obs_norm,
        obs_b,
        hidden_b,
        done_b=done_b,
        p_meta=p_meta,
        clip_to_flat=False,
        deterministic=deterministic,
        key=sample_key,
        use_bf16=True,
    )

    assert act_bf16.dtype == jnp.float32
    assert h_bf16.dtype == jnp.float32
    assert act_bf16.shape == act_fp32.shape
    assert h_bf16.shape == h_fp32.shape
    assert np.all(np.isfinite(np.asarray(act_bf16)))
    assert np.all(np.isfinite(np.asarray(h_bf16)))

    # On CPU, default use_bf16=None resolves to False (bit-exact with fp32).
    if jax.default_backend() == "cpu":
        np.testing.assert_array_equal(np.asarray(act_default), np.asarray(act_fp32))
        np.testing.assert_array_equal(np.asarray(h_default), np.asarray(h_fp32))

    # Hidden states and deterministic actions stay within BF16 tolerance.
    np.testing.assert_allclose(np.asarray(h_bf16), np.asarray(h_fp32), atol=5e-2, rtol=5e-2)
    if deterministic:
        if action_dist == "hybrid_bernoulli":
            # Continuous dims stay close; discrete binary/categorical modes may only flip near 0 logit.
            np.testing.assert_allclose(
                np.asarray(act_bf16[:, (0, 2)]),
                np.asarray(act_fp32[:, (0, 2)]),
                atol=5e-2,
                rtol=5e-2,
            )
        else:
            np.testing.assert_allclose(np.asarray(act_bf16), np.asarray(act_fp32), atol=5e-2, rtol=5e-2)


def test_l1_obedience_lax_cond_and_batched_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``evaluate_l1_obedience_exam`` uses ``lax.cond`` renewal, one ``device_get``, and matches sequential."""
    obed_src = inspect.getsource(cast(Any, _eval_l1_obedience_rollout_jit).__wrapped__)
    assert "jax.lax.cond(jnp.any(renew)" in obed_src

    spec_a = default_training_map_spec(num_agents=4, num_rays=8)
    spec_b = spec_a._replace(map_name="map_b")
    l0_res = train_level0_core(
        spec_a,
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
            max_ticks=8,
            seed=101,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l1_res = train_level1_core(
        spec_a,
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
            max_ticks=8,
            lower_checkpoint=l0_res.checkpoint_path,
            include_l2_order=True,
            seed=102,
        ),
    )
    assert l1_res.checkpoint_path is not None
    l0_pol = load_core_policy(l0_res.checkpoint_path)
    l1_pol = load_core_policy(l1_res.checkpoint_path)

    pad_target = compute_common_map_pad_target([spec_a, spec_b], unify_rules=True)
    staged_specs = [map_bridge_mod.stage_map_spec_for_device(sp, pad_target) for sp in (spec_a, spec_b)]
    seq_per_map = [
        evaluate_l1_obedience_on_map(
            sp,
            l1_pol,
            l0_policy=l0_pol,
            episodes_per_map=2,
            max_ticks=10,
            order_renew_ticks=4,
            seed=42 + idx,
            pad_target=pad_target,
        )
        for idx, sp in enumerate(staged_specs)
    ]
    expected = _aggregate_l1_obedience_metrics(seq_per_map)

    events: list[str] = []
    real_dispatch = exams_eval_mod._dispatch_l1_obedience_on_map
    real_device_get = jax.device_get

    def _spy_dispatch(*args: Any, **kwargs: Any) -> Any:
        events.append("dispatch")
        return real_dispatch(*args, **kwargs)

    def _spy_device_get(tree: Any) -> Any:
        events.append("device_get")
        return real_device_get(tree)

    monkeypatch.setattr(exams_eval_mod, "_dispatch_l1_obedience_on_map", _spy_dispatch)
    monkeypatch.setattr(jax, "device_get", _spy_device_get)

    batched = evaluate_l1_obedience_exam(
        l1_pol,
        staged_specs,
        l0_policy=l0_pol,
        episodes_per_map=2,
        max_ticks=10,
        order_renew_ticks=4,
        seed=42,
        pad_target=pad_target,
    )
    assert events == ["dispatch", "dispatch", "device_get"]
    assert batched == expected

    # Also verify order_renew_ticks=0 (always takes _skip_renew branch) runs cleanly.
    no_renew = evaluate_l1_obedience_on_map(
        spec_a,
        l1_pol,
        l0_policy=l0_pol,
        episodes_per_map=2,
        max_ticks=8,
        order_renew_ticks=0,
        seed=42,
    )
    assert no_renew.episodes == 2


def test_l2_commander_exam_batched_parity_and_single_device_get(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``evaluate_level2_commander_exam`` batches all maps (and cold no-order baseline) into one ``device_get``."""
    spec_a = default_training_map_spec(num_agents=4, num_rays=8)
    spec_b = spec_a._replace(map_name="map_b")
    l0_res = train_level0_core(
        spec_a,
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
            max_ticks=8,
            seed=201,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l1_res = train_level1_core(
        spec_a,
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
            max_ticks=8,
            lower_checkpoint=l0_res.checkpoint_path,
            include_l2_order=True,
            seed=202,
        ),
    )
    assert l1_res.checkpoint_path is not None
    l2_res = train_level2_core(
        spec_a,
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
            max_ticks=8,
            lower_checkpoint=l1_res.checkpoint_path,
            l0_checkpoint=l0_res.checkpoint_path,
            seed=203,
        ),
    )
    assert l2_res.checkpoint_path is not None
    l0_pol = load_core_policy(l0_res.checkpoint_path)
    l1_pol = load_core_policy(l1_res.checkpoint_path)
    l2_pol = load_core_policy(l2_res.checkpoint_path)

    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=6, seed=42)
    pad_target = compute_common_map_pad_target([spec_a, spec_b], unify_rules=True)

    # Sequential reference.
    seq_order = _aggregate_exam_metrics(
        [
            evaluate_level2_commander_on_map(
                sp,
                l2_pol,
                cfg=CoreExamConfig(episodes_per_map=cfg.episodes_per_map, max_ticks=cfg.max_ticks, seed=cfg.seed + idx),
                l1_policy=l1_pol,
                l0_policy=l0_pol,
                disable_l2_orders=False,
                pad_target=pad_target,
            )
            for idx, sp in enumerate([spec_a, spec_b])
        ]
    )
    seq_no_order = _aggregate_exam_metrics(
        [
            evaluate_level2_commander_on_map(
                sp,
                l2_pol,
                cfg=CoreExamConfig(episodes_per_map=cfg.episodes_per_map, max_ticks=cfg.max_ticks, seed=cfg.seed + idx),
                l1_policy=l1_pol,
                l0_policy=l0_pol,
                disable_l2_orders=True,
                pad_target=pad_target,
            )
            for idx, sp in enumerate([spec_a, spec_b])
        ]
    )

    # Pre-warm policy digest cache so device_get spy only counts rollout transfers.
    _hash_policy_for_cache(l0_pol)
    _hash_policy_for_cache(l1_pol)

    events: list[str] = []
    real_dispatch = exams_eval_mod._dispatch_l2_commander_on_map
    real_device_get = jax.device_get

    def _spy_dispatch(*args: Any, **kwargs: Any) -> Any:
        events.append("no_order" if kwargs.get("disable_l2_orders") else "order")
        return real_dispatch(*args, **kwargs)

    def _spy_device_get(tree: Any) -> Any:
        if type(tree) in (list, tuple):
            events.append("batched_device_get")
        return real_device_get(tree)

    monkeypatch.setattr(exams_eval_mod, "_dispatch_l2_commander_on_map", _spy_dispatch)
    monkeypatch.setattr(jax, "device_get", _spy_device_get)

    # 1. Cold cache with include_no_order_comparison=True: 2 order + 2 no_order dispatches before 1 batched device_get.
    cache = L2NoOrderBaselineCache()
    batched_cold = evaluate_level2_commander_exam(
        l2_pol,
        [spec_a, spec_b],
        cfg=cfg,
        l1_policy=l1_pol,
        l0_policy=l0_pol,
        include_no_order_comparison=True,
        no_order_baseline_cache=cache,
        pad_target=pad_target,
    )
    assert events == ["order", "order", "no_order", "no_order", "batched_device_get"]
    assert batched_cold.win_rate == seq_order.win_rate
    assert batched_cold.mean_reward == seq_order.mean_reward
    assert batched_cold.no_order_win_rate == seq_no_order.win_rate
    assert batched_cold.no_order_objectives_per_round == seq_no_order.objectives_per_round

    # 2. Warm cache: only 2 order dispatches before 1 batched device_get.
    events.clear()
    batched_warm = evaluate_level2_commander_exam(
        l2_pol,
        [spec_a, spec_b],
        cfg=cfg,
        l1_policy=l1_pol,
        l0_policy=l0_pol,
        include_no_order_comparison=True,
        no_order_baseline_cache=cache,
        pad_target=pad_target,
    )
    assert events == ["order", "order", "batched_device_get"]
    assert batched_warm == batched_cold


def test_hash_policy_for_cache_memoization_and_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_hash_policy_for_cache`` memoizes frozen policies so repeated ``make_key`` calls do zero D2H transfers."""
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
            max_ticks=8,
            seed=301,
        ),
    )
    assert l0_res.checkpoint_path is not None
    pol = load_core_policy(l0_res.checkpoint_path)

    exams_eval_mod._POLICY_DIGEST_CACHE.clear()
    device_get_calls = 0
    real_device_get = jax.device_get

    def _counting_device_get(tree: Any) -> Any:
        nonlocal device_get_calls
        device_get_calls += 1
        return real_device_get(tree)

    monkeypatch.setattr(jax, "device_get", _counting_device_get)

    # First call: single batched device_get (not per-leaf).
    d1 = _hash_policy_for_cache(pol)
    assert d1 is not None
    assert device_get_calls == 1

    # Repeated calls on the same object: 0 device_get calls.
    d2 = _hash_policy_for_cache(pol)
    assert d2 == d1
    assert device_get_calls == 1

    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=8, seed=42)
    digest_spec = spec._replace(source_digest="synthetic_map_digest")
    k1 = L2NoOrderBaselineCache.make_key([digest_spec], cfg=cfg, l1_policy=pol, l0_policy=pol)
    k2 = L2NoOrderBaselineCache.make_key([digest_spec], cfg=cfg, l1_policy=pol, l0_policy=pol)
    assert k1 == k2
    assert device_get_calls == 1

    # Perturbed copy (new object): cache miss, 1 batched device_get, different digest.
    pol_perturbed = _perturb_first_leaf(pol, 0.5)
    d3 = _hash_policy_for_cache(pol_perturbed)
    assert d3 != d1
    assert device_get_calls == 2

    # In-place meta mutation invalidates the cached digest.
    pol.meta["extra_tag"] = "mutated"
    d4 = _hash_policy_for_cache(pol)
    assert d4 != d1
    assert device_get_calls == 3


def test_pipelined_l1_team_and_obedience_exams_single_device_get(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``evaluate_cached_l1_team_and_obedience_exams`` enqueues all team + obedience maps before one ``device_get``."""
    common = _load_train_script("_common")
    spec_a = default_training_map_spec(num_agents=4, num_rays=8)
    spec_b = spec_a._replace(map_name="map_b")
    pad_target = compute_common_map_pad_target([spec_a, spec_b], unify_rules=True)
    fake_policy = cast(Any, SimpleNamespace(params="P", obs_norm="N", popart_state="S", meta={}, act_fn=lambda *a: a))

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

    z = cast(jax.Array, np.zeros((2,), dtype=np.float32))
    ones = cast(jax.Array, np.ones((2,), dtype=np.float32))
    dummy_team_out = _ExamBatchOut(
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
    hist_np = np.zeros((2, 181), dtype=np.int32)
    hist_np[:, 15] = 1
    dummy_obed_out = _L1ObedienceBatchOut(
        target_angle_hist=cast(jax.Array, hist_np),
        hold_within_ticks=ones,
        hold_alive_ticks=ones,
        leave_progress_u=ones,
        leave_windows=ones,
    )

    events: list[str] = []

    def _stub_dispatch_team(*_args: Any, **_kwargs: Any) -> _ExamBatchOut:
        events.append("team_dispatch")
        return dummy_team_out

    def _stub_dispatch_obed(*_args: Any, **_kwargs: Any) -> tuple[_L1ObedienceBatchOut, int]:
        events.append("obed_dispatch")
        return dummy_obed_out, 2

    real_device_get = jax.device_get

    def _spy_device_get(tree: Any) -> Any:
        if isinstance(tree, tuple) and len(tree) == 2:
            events.append("batched_device_get")
        return real_device_get(tree)

    monkeypatch.setattr(exams_eval_mod, "_dispatch_policy_on_map", _stub_dispatch_team)
    monkeypatch.setattr(exams_eval_mod, "_dispatch_l1_obedience_on_map", _stub_dispatch_obed)
    monkeypatch.setattr(jax, "device_get", _spy_device_get)

    team_entry, obed_entry = common.evaluate_cached_l1_team_and_obedience_exams(
        tmp_path,
        [spec_a, spec_b],
        step=10,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=8, seed=42),
        baseline_cache=cache,
        policy=fake_policy,
        lower_policy=fake_policy,
        pad_target=pad_target,
    )
    assert events == ["team_dispatch", "team_dispatch", "obed_dispatch", "obed_dispatch", "batched_device_get"]
    assert team_entry["stage"] == "level1-8v8"
    assert obed_entry["stage"] == "level1-obedience"
    assert obed_entry["scores"]["l2_order_hold_within_200u_frac"] == pytest.approx(1.0)


def test_train_l2_prestages_exam_specs_and_passes_pad_target_to_baselines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``train_l2.run_training`` pre-stages exam maps once and forwards ``pad_target`` to team baselines."""
    common = _load_train_script("_common")
    train_l2 = _load_train_script("train_l2")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "ministry_coop.simmap.json").write_text("{}", encoding="utf-8")
    (maps_dir / "heights_coop.simmap.json").write_text("{}", encoding="utf-8")

    base_spec = default_training_map_spec(num_agents=8, num_rays=8)
    stage_calls = 0
    real_stage = map_bridge_mod.stage_map_spec_for_device

    def _counting_stage(spec: Any, pad_target: Any = None, **kwargs: Any) -> Any:
        nonlocal stage_calls
        stage_calls += 1
        return real_stage(spec, pad_target, **kwargs)

    seen_baseline_pad_targets: list[Any] = []
    seen_l2_exam_pad_targets: list[Any] = []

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
        (latest / "meta.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(steps_completed=int(cfg.iterations), final_metrics={"reward": 0.0})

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

    def _stub_l2_exam(*_args: Any, **kwargs: Any) -> CoreExamMetrics:
        seen_l2_exam_pad_targets.append(kwargs.get("pad_target"))
        return sample_metrics

    def _stub_team_baselines(_self: Any, *_args: Any, **kwargs: Any) -> Any:
        seen_baseline_pad_targets.append(kwargs.get("pad_target"))
        return bundle

    monkeypatch.setattr(map_bridge_mod, "stage_map_spec_for_device", _counting_stage)
    monkeypatch.setattr(train_l2, "load_map_specs_with_rules", _stub_load_specs)
    monkeypatch.setattr(train_l2, "try_load_core_policy", lambda _p: None)
    monkeypatch.setattr(runner_mod, "train_level2_core", _stub_train_l2)
    monkeypatch.setattr(exams_eval_mod, "evaluate_level2_commander_exam", _stub_l2_exam)
    monkeypatch.setattr(train_l2.ExamBaselineCache, "get_or_compute_team_baselines", _stub_team_baselines)

    l0_dir = tmp_path / "l0_ckpt"
    l1_dir = tmp_path / "l1_ckpt"
    l0_dir.mkdir()
    l1_dir.mkdir()
    (l0_dir / "meta.json").write_text("{}", encoding="utf-8")
    (l1_dir / "meta.json").write_text("{}", encoding="utf-8")

    parser = train_l2.build_parser()
    args = parser.parse_args(
        [
            "--maps-dir",
            str(maps_dir),
            "--out-dir",
            str(tmp_path / "run"),
            "--l0-checkpoint",
            str(l0_dir),
            "--l1-checkpoint",
            str(l1_dir),
            "--fit-maps",
            "ministry_coop",
            "--exam-maps",
            "ministry_coop,heights_coop",
            "--passes",
            "3",
            "--iterations-per-pass",
            "1",
            "--counterattack-after-pass",
            "1",
            "--no-check-lower-gates",
            "--no-export-replays",
        ]
    )
    train_l2.run_training(args)

    # 2 exam maps staged exactly once across all 3 passes (even though counterattack_disable flips).
    assert stage_calls == 2
    assert len(seen_l2_exam_pad_targets) == 3
    assert all(pt is not None for pt in seen_l2_exam_pad_targets)
    assert len(seen_baseline_pad_targets) == 3
    assert all(pt is not None for pt in seen_baseline_pad_targets)
