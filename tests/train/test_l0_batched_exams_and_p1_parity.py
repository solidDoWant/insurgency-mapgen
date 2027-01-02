"""Unit tests for L0 unified Pass-1 padded parity and batched cross-exam pipelining.

Covers:
1. ``_curriculum_session_key`` produces 1 unique session across all 5 default L0 curriculum passes.
2. Pass 1 (``1v1`` padded to 10/16 agent slots) produces identical active agent count (2 active:
   1 controlled ally + 1 enemy), ``active_mask`` False on all inactive slots, and finite step
   behavior matching unpadded 2-slot ``1v1``.
3. ``evaluate_l0_pass_exams`` enqueues all 3 L0 exam suites (team + combat + obedience) back-to-back
   before a single ``jax.device_get`` and emits all expected metric keys matching individual calls.
4. ``_l0_obedience_renew_window`` gates ``sample_synthetic_l1_directives`` with ``jax.lax.cond``
   while remaining bit-exact across non-renewal and renewal ticks.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core.checkpoint as ckpt_mod
import mapgen.sim.core.exams_eval as exams_eval_mod
import mapgen.sim.core.exams_l0 as exams_l0_mod
from mapgen.sim.core.exams_l0 import (
    L0CombatEnvParams,
    _l0_obedience_renew_window,
    _L0ObedienceCarry,
    make_l0_combat_env_from_map_spec,
    make_l0_combat_stage_params,
)
from mapgen.sim.core.exams_metrics import CoreExamConfig, CoreExamMetrics, _ExamBatchOut
from mapgen.sim.core.hierarchy import empty_l1_directive
from mapgen.sim.core.map_bridge import MapSpec, compute_common_map_pad_target
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import BucketCaps, SimConfig, SimStaticTables
from mapgen.sim.core.step import sim_reset
from mapgen.sim.core.train_runner import default_training_map_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPTS_DIR = REPO_ROOT / "scripts" / "train"


def _load_script_module(name: str) -> ModuleType:
    """Load a Python module directly from ``scripts/train/<name>.py``."""
    path = TRAIN_SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_l0_batched_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_tiny_map_spec(name: str, *, num_areas: int, num_edges: int, num_agents: int = 16) -> MapSpec:
    """Build a minimal synthetic ``MapSpec`` on host numpy arrays."""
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


def test_curriculum_session_key_is_unique_across_all_five_default_passes(tmp_path: Path) -> None:
    """All 5 default L0 curriculum passes share exactly 1 ``_curriculum_session_key``."""
    train_l0 = _load_script_module("train_l0")
    args = train_l0.build_parser().parse_args(
        ["--maps-dir", str(tmp_path / "maps"), "--out-dir", str(tmp_path / "out")]
    )
    chunk_schedule = train_l0.build_plan(args)["staged_bptt_chunk_schedule"]
    default_num_agents = train_l0._resolve_train_num_agents(args)
    base_spec = _make_tiny_map_spec("ministry_coop", num_areas=4, num_edges=6, num_agents=default_num_agents)

    keys = []
    for pass_idx in range(len(train_l0.DEFAULT_L0_CURRICULUM)):
        stage = train_l0._resolve_curriculum_stage(pass_idx, horizon_override=args.horizon)
        _, stage_num_agents = train_l0._configure_map_specs_for_stage([base_spec], stage, default_num_agents)
        keys.append(
            train_l0._curriculum_session_key(
                stage,
                stage_num_agents=stage_num_agents,
                chunk_len=chunk_schedule[pass_idx],
            )
        )

    assert len(keys) == 5
    assert len(set(keys)) == 1


@pytest.mark.parametrize("padded_agents", [10, 16])
def test_pass1_padded_1v1_has_exact_two_active_agents_and_finite_step_parity(padded_agents: int) -> None:
    """Pass 1 (``1v1``) padded to 10/16 slots keeps exactly 2 active agents (1 ally + 1 enemy) and steps cleanly."""
    train_l0 = _load_script_module("train_l0")
    stage0 = train_l0.curriculum_pass_for_index(0)
    assert stage0.num_allies == 0
    assert stage0.num_enemies == 1
    assert stage0.randomize_team_sizes is False

    batch_size = 2
    base_spec = default_training_map_spec(num_agents=16, num_rays=8)
    spec_unpadded = train_l0._resize_map_specs_agents([base_spec], 2)[0]
    spec_padded = train_l0._resize_map_specs_agents([base_spec], padded_agents)[0]

    env_spec_2, reset_2, step_2 = make_l0_combat_env_from_map_spec(
        spec_unpadded,
        batch_size=batch_size,
        num_allies=stage0.num_allies,
        num_enemies=stage0.num_enemies,
        randomize_team_sizes=stage0.randomize_team_sizes,
        scatter_enemies=stage0.scatter_enemies,
        randomize_initial_state=stage0.randomize_initial_state,
        aim_jitter_deg=stage0.aim_jitter_deg,
        engagement_range=stage0.engagement_range,
        max_ticks=stage0.max_ticks,
        dynamic_stage_params=True,
    )
    env_spec_pad, reset_pad, step_pad = make_l0_combat_env_from_map_spec(
        spec_padded,
        batch_size=batch_size,
        num_allies=stage0.num_allies,
        num_enemies=stage0.num_enemies,
        randomize_team_sizes=stage0.randomize_team_sizes,
        scatter_enemies=stage0.scatter_enemies,
        randomize_initial_state=stage0.randomize_initial_state,
        aim_jitter_deg=stage0.aim_jitter_deg,
        engagement_range=stage0.engagement_range,
        max_ticks=stage0.max_ticks,
        dynamic_stage_params=True,
    )

    stage_params = make_l0_combat_stage_params(
        num_allies=stage0.num_allies,
        num_enemies=stage0.num_enemies,
        randomize_team_sizes=stage0.randomize_team_sizes,
        scatter_enemies=stage0.scatter_enemies,
        randomize_initial_state=stage0.randomize_initial_state,
        aim_jitter_deg=stage0.aim_jitter_deg,
        engagement_range=stage0.engagement_range,
        max_contact_delay_ticks=stage0.max_contact_delay_ticks,
        max_ticks=stage0.max_ticks,
        occluded_prob=stage0.occluded_prob,
        off_axis_prob=stage0.off_axis_prob,
        low_ammo_prob=stage0.low_ammo_prob,
        long_range_prob=stage0.long_range_prob,
        pitch_stop_prob=stage0.pitch_stop_prob,
        directive_dropout_prob=stage0.directive_dropout_prob,
        pickup_order_prob=0.0,
    )
    params_2 = L0CombatEnvParams(tables=spec_unpadded.tables, stage=stage_params)
    params_pad = L0CombatEnvParams(tables=spec_padded.tables, stage=stage_params)

    key = jax.random.PRNGKey(7)
    st_2, obs_2 = reset_2(key, params_2)
    st_pad, obs_pad = reset_pad(key, params_pad)

    # Exact active agent count == 2 (1 controlled ally + 1 enemy), inactive slots all dead/masked out.
    active_2 = np.asarray(st_2.agents.active_mask)
    active_pad = np.asarray(st_pad.agents.active_mask)
    alive_pad = np.asarray(st_pad.agents.alive)
    team_pad = np.asarray(st_pad.agents.team)
    assert active_2.shape == (batch_size, 2)
    assert active_pad.shape == (batch_size, padded_agents)
    np.testing.assert_array_equal(active_2.sum(axis=-1), np.full((batch_size,), 2))
    np.testing.assert_array_equal(active_pad.sum(axis=-1), np.full((batch_size,), 2))
    np.testing.assert_array_equal(alive_pad.sum(axis=-1), np.full((batch_size,), 2))
    assert np.all(active_pad[:, 0])
    for b in range(batch_size):
        ctrl_team = team_pad[b, 0]
        active_teams = team_pad[b, active_pad[b]]
        assert int(np.sum(active_teams == ctrl_team)) == 1
        assert int(np.sum(active_teams != ctrl_team)) == 1
        assert not np.any(alive_pad[b, ~active_pad[b]])
        assert np.all(np.asarray(st_pad.agents.health)[b, ~active_pad[b]] == 0.0)

    # Step both envs with identical zero action and confirm finite obs/rewards and identical active counts.
    assert env_spec_2.obs_spec.shape == env_spec_pad.obs_spec.shape
    assert env_spec_2.action_spec.shape == env_spec_pad.action_spec.shape
    zero_act = jnp.zeros((batch_size, *env_spec_pad.action_spec.shape), dtype=jnp.float32)
    st_2_next, out_2 = step_2(jax.random.PRNGKey(8), st_2, zero_act, params_2)
    st_pad_next, out_pad = step_pad(jax.random.PRNGKey(8), st_pad, zero_act, params_pad)

    assert np.all(np.isfinite(np.asarray(obs_2)))
    assert np.all(np.isfinite(np.asarray(obs_pad)))
    assert np.all(np.isfinite(np.asarray(out_2.obs)))
    assert np.all(np.isfinite(np.asarray(out_pad.obs)))
    assert np.all(np.isfinite(np.asarray(out_2.reward)))
    assert np.all(np.isfinite(np.asarray(out_pad.reward)))
    np.testing.assert_array_equal(
        np.asarray(st_2_next.agents.active_mask).sum(axis=-1),
        np.asarray(st_pad_next.agents.active_mask).sum(axis=-1),
    )


def test_evaluate_l0_pass_exams_enqueues_all_suites_before_single_device_get(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """``evaluate_l0_pass_exams`` dispatches team+combat+obedience back-to-back with 1 ``device_get``."""
    common = _load_script_module("_common")
    spec_a = _make_tiny_map_spec("map_a", num_areas=3, num_edges=4, num_agents=16)
    spec_b = _make_tiny_map_spec("map_b", num_areas=4, num_edges=5, num_agents=16)
    combat_a = _make_tiny_map_spec("map_a", num_areas=3, num_edges=4, num_agents=2)
    combat_b = _make_tiny_map_spec("map_b", num_areas=4, num_edges=5, num_agents=2)
    team_pad = compute_common_map_pad_target([spec_a, spec_b], unify_rules=True)
    combat_pad = compute_common_map_pad_target([combat_a, combat_b], unify_rules=True)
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
    monkeypatch.setattr(
        ckpt_mod,
        "load_core_policy",
        lambda _p: (_ for _ in ()).throw(AssertionError("load_core_policy must not run when policy= is passed")),
    )

    events: list[str] = []

    def _stub_dispatch_team(map_spec: MapSpec, _policy: Any, **_kwargs: Any) -> _ExamBatchOut:
        events.append(f"team:{map_spec.map_name}")
        return _dummy_exam_batch_out(2)

    def _stub_dispatch_combat(map_spec: MapSpec, _policy: Any, **_kwargs: Any) -> _ExamBatchOut:
        events.append(f"combat:{map_spec.map_name}")
        return _dummy_exam_batch_out(2)

    def _stub_dispatch_obed(map_spec: MapSpec, _policy: Any, **_kwargs: Any) -> tuple[Any, int, bool]:
        events.append(f"obed:{map_spec.map_name}")
        return _dummy_obedience_batch_out(2), 2, False

    real_device_get = jax.device_get

    def _spy_device_get(tree: Any) -> Any:
        if type(tree) is tuple:
            events.append("single_device_get")
        return real_device_get(tree)

    monkeypatch.setattr(exams_eval_mod, "_dispatch_policy_on_map", _stub_dispatch_team)
    monkeypatch.setattr(exams_l0_mod, "_dispatch_l0_combat_on_map", _stub_dispatch_combat)
    monkeypatch.setattr(exams_l0_mod, "_dispatch_l0_obedience_on_map", _stub_dispatch_obed)
    monkeypatch.setattr(jax, "device_get", _spy_device_get)

    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=16, seed=42)
    team_entry, combat_entry, obed_entry = common.evaluate_l0_pass_exams(
        tmp_path / "unused_ckpt",
        [spec_a, spec_b],
        step=25,
        cfg=cfg,
        baseline_cache=cache,
        fixed_objective_directive=True,
        combat_map_specs=[combat_a, combat_b],
        combat_max_ticks=16,
        run_combat_exam=True,
        run_obedience_exam=True,
        policy=fake_policy,
        team_pad_target=team_pad,
        combat_pad_target=combat_pad,
    )

    assert events == [
        "team:map_a",
        "team:map_b",
        "combat:map_a",
        "combat:map_b",
        "obed:map_a",
        "obed:map_b",
        "single_device_get",
    ]
    assert team_entry["stage"] == "level0-8v8"
    assert team_entry["step"] == 25
    assert {"win_rate", "mean_reward", "kills_per_episode", "target_route_angle_deg"}.issubset(team_entry["scores"])
    assert combat_entry is not None
    assert combat_entry["stage"] == "level0-combat"
    assert {"win_rate", "mean_reward", "kills_per_episode"}.issubset(combat_entry["scores"])
    assert obed_entry is not None
    assert obed_entry["stage"] == "level0-obedience"
    assert {
        "directive_move_progress_u",
        "directive_route_progress_u",
        "directive_move_angle_deg",
        "directive_watch_yaw_error_deg",
        "utility_exact_compliance_rate",
        "utility_wrong_kind_rate",
        "utility_uncommanded_rate",
        "pickup_completion_rate",
    }.issubset(obed_entry["scores"])


def test_l0_obedience_renew_window_cond_preserves_non_renew_and_renew_semantics() -> None:
    """``_l0_obedience_renew_window`` preserves carry on non-renewal ticks and renews on multiples of renew_ticks."""
    spec = default_training_map_spec(num_agents=4, num_rays=4)
    batch_size = 2
    state, _ = sim_reset(jax.random.PRNGKey(0), spec.tables, spec.config, batch_size=batch_size, rules=spec.rules)
    zero_f = jnp.zeros((batch_size,), dtype=jnp.float32)
    zero_b = jnp.zeros((batch_size,), dtype=jnp.bool_)
    init_dir = empty_l1_directive(batch_size, spec.config.caps.agents)
    carry = _L0ObedienceCarry(
        state=state,
        policy_hidden=jnp.zeros((batch_size, 4), dtype=jnp.float32),
        active_directive=init_dir,
        move_progress_u=zero_f,
        route_progress_u=zero_f,
        move_angle_hist=jnp.zeros((batch_size, 181), dtype=jnp.int32),
        watch_yaw_hist=jnp.zeros((batch_size, 181), dtype=jnp.int32),
        active_windows=zero_f,
        window_has_util_order=jnp.ones((batch_size,), dtype=jnp.bool_),
        window_no_util_order=zero_b,
        window_exact_hit=zero_b,
        window_wrong_hit=zero_b,
        window_uncommanded_hit=zero_b,
        util_order_windows=zero_f,
        util_exact_windows=zero_f,
        util_wrong_windows=zero_f,
        no_util_order_windows=zero_f,
        util_uncommanded_windows=zero_f,
        pickup_completed=zero_b,
    )

    # Non-renewal tick (tick == 15, renew_ticks == 60): flushed counts must be 0 and cur_exact preserved.
    non_renew_state = state._replace(tick=jnp.full((batch_size,), 15, dtype=jnp.int32))
    cur_exact = jnp.array([True, False], dtype=jnp.bool_)
    out_skip = _l0_obedience_renew_window(
        carry,
        non_renew_state,
        jax.random.PRNGKey(1),
        spec.tables,
        cur_exact=cur_exact,
        cur_wrong=zero_b,
        cur_uncommanded=zero_b,
        directive_renew_ticks=60,
        controlled_agent=0,
    )
    assert np.all(np.asarray(out_skip[1]) == 0.0)
    np.testing.assert_array_equal(np.asarray(out_skip[4]), np.asarray(cur_exact))
    assert np.all(np.asarray(out_skip[7]) == 0.0)
    assert np.all(np.asarray(out_skip[8]) == 0.0)

    # Renewal tick (tick == 60, renew_ticks == 60): flushes window_has_util_order and resets cur_exact.
    renew_state = state._replace(tick=jnp.full((batch_size,), 60, dtype=jnp.int32))
    out_renew = _l0_obedience_renew_window(
        carry,
        renew_state,
        jax.random.PRNGKey(1),
        spec.tables,
        cur_exact=cur_exact,
        cur_wrong=zero_b,
        cur_uncommanded=zero_b,
        directive_renew_ticks=60,
        controlled_agent=0,
    )
    np.testing.assert_array_equal(np.asarray(out_renew[4]), np.array([False, False]))
    np.testing.assert_array_equal(np.asarray(out_renew[7]), np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(out_renew[8]), np.array([1.0, 0.0], dtype=np.float32))
