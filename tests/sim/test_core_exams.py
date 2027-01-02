"""Tests for the pure-JAX hold-out exam evaluator and engagement-distance combat env."""

from __future__ import annotations

import ast
import inspect
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import (
    FLAT_ACTION_DIM,
    CoreTrainConfig,
    MapSpec,
    ObjectiveRules,
    SimConfig,
    SimStaticTables,
    bucket_caps_for,
    default_training_map_spec,
    evaluate_l0_combat_on_map,
    idle_sim_action,
    load_core_policy,
    train_level0_core,
    train_level1_core,
)
from mapgen.sim.core.ballistics import RELOAD_DRY, RELOAD_NONE, RELOAD_TACTICAL
from mapgen.sim.core.exams import (
    _DRY_FIRE_PENALTY,
    _EMPTY_GRENADE_ORDER_COST,
    _EMPTY_GUN_IDLE_COST,
    _SHOT_FIRED_COST,
    _TACTICAL_RELOAD_START_COST,
    DEFAULT_EXAM_MAX_TICKS,
    CoreExamConfig,
    CoreExamMetrics,
    EarlyStopConfig,
    EarlyStopTracker,
    _aggregate_exam_metrics,
    _compute_duel_step_outcome,
    _empty_reload_and_dry_fire_shaping,
    _evaluate_exam_pass,
    _ExamBatchOut,
    _loaded_reload_flags,
    _median_pitch_from_hist,
    _metrics_from_batch_out,
    _no_vis_pitch_hist_increment,
    evaluate_policy_on_map,
    make_l0_combat_env_from_map_spec,
    run_core_exam,
)
from mapgen.sim.core.map_bridge import _build_ballistics_from_weapon_stats, resolve_weapon_stats_doc
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    WEAPON_SLOT_PRIMARY,
    WEAPON_SLOT_SECONDARY,
    BucketCaps,
    init_empty_state,
)
from mapgen.sim.core.step import sim_reset
from mapgen.sim.env_contract import make_step_out

_EXPECTED_SCORE_KEYS: frozenset[str] = frozenset(
    {
        "win_rate",
        "mean_reward",
        "lives_ratio",
        "kills_per_episode",
        "team_kills_per_episode",
        "deaths_per_episode",
        "objectives_per_round",
        "damage_dealt_per_episode",
        "cache_damage_per_episode",
        "frags_thrown_per_episode",
        "baseline.scripted.win_rate",
        "baseline.scripted.mean_reward",
        "baseline.random.win_rate",
        "baseline.random.mean_reward",
        "baseline.idle.win_rate",
        "baseline.idle.mean_reward",
        "pass.beats_random",
        "pass.beats_scripted",
        "pass.beats_idle",
        "pass.has_combat_skill",
    }
)
_FORBIDDEN_PRIMITIVES: frozenset[str] = frozenset({"while"})


def _assert_no_64bit_leaves(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if isinstance(leaf, jax.Array):
            assert leaf.dtype not in (jnp.float64, jnp.int64, jnp.uint64), f"Found 64-bit leaf {leaf.dtype}"


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    names: set[str] = set()
    for eqn in closed_jaxpr.jaxpr.eqns:
        names.add(eqn.primitive.name)
        for val in eqn.params.values():
            if hasattr(val, "jaxpr"):
                names |= _collect_primitive_names(val)
            elif isinstance(val, tuple):
                for item in val:
                    if hasattr(item, "jaxpr"):
                        names |= _collect_primitive_names(item)
    return names


def _build_distant_spawn_map_spec(*, num_agents: int = 4, num_rays: int = 8) -> MapSpec:
    """Build a 4-area map whose default spawns are 2400u apart with an in-range visible pair."""
    caps = bucket_caps_for(areas=4, edges=6, agents=num_agents, rays=num_rays)
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([350.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[2].set(jnp.asarray([1200.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[3].set(jnp.asarray([2400.0, 0.0, 0.0], dtype=jnp.float32))

    rects = jnp.zeros((caps.areas, 4), dtype=jnp.float32)
    rects = rects.at[0].set(jnp.asarray([-80.0, -80.0, 80.0, 80.0], dtype=jnp.float32))
    rects = rects.at[1].set(jnp.asarray([270.0, -80.0, 430.0, 80.0], dtype=jnp.float32))
    rects = rects.at[2].set(jnp.asarray([1120.0, -80.0, 1280.0, 80.0], dtype=jnp.float32))
    rects = rects.at[3].set(jnp.asarray([2320.0, -80.0, 2480.0, 80.0], dtype=jnp.float32))

    walk_dist = jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32)
    walk_next = jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32)
    xs = [0.0, 350.0, 1200.0, 2400.0]
    for i in range(4):
        for j in range(4):
            walk_dist = walk_dist.at[i, j].set(abs(xs[j] - xs[i]))
            walk_next = walk_next.at[i, j].set(i if i == j else (i + 1 if j > i else i - 1))

    # Mark only (0, 1) and (2, 3) as mutually visible; (0, 1) is 350u (in [200, 700]),
    # while (2, 3) is 1200u (outside [200, 700]).
    sight_table = jnp.zeros((caps.areas, caps.areas), dtype=jnp.bool_)
    sight_table = sight_table.at[0, 0].set(True).at[1, 1].set(True).at[2, 2].set(True).at[3, 3].set(True)
    sight_table = sight_table.at[0, 1].set(True).at[1, 0].set(True)
    sight_table = sight_table.at[2, 3].set(True).at[3, 2].set(True)

    edges = [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)]
    edge_src = jnp.zeros((caps.edges,), dtype=jnp.int32)
    edge_dst = jnp.zeros((caps.edges,), dtype=jnp.int32)
    edge_flags = jnp.zeros((caps.edges,), dtype=jnp.int16)
    for k, (u, v) in enumerate(edges):
        edge_src = edge_src.at[k].set(u)
        edge_dst = edge_dst.at[k].set(v)
        edge_flags = edge_flags.at[k].set(1)

    weapon_tables = _build_ballistics_from_weapon_stats(resolve_weapon_stats_doc(None))
    tables = SimStaticTables(
        area_centers=centers,
        area_rects=rects,
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_flags=edge_flags,
        walk_next=walk_next,
        walk_dist=walk_dist,
        num_areas=jnp.asarray(4, dtype=jnp.int32),
        num_edges=jnp.asarray(len(edges), dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        sight_table=sight_table,
        weapon_tables=weapon_tables,
        objective_zones=jnp.asarray([[2400.0, 0.0, 0.0, 96.0, 0.0]], dtype=jnp.float32),
        spawn_zones=jnp.asarray([[[0.0, 0.0, 0.0], [2400.0, 0.0, 0.0]]], dtype=jnp.float32),
    )
    config = SimConfig(caps=caps, enable_rays=True)
    rules = ObjectiveRules(num_stages=1, stage_is_cache=(False,), attacking_team=TEAM_SECURITY)
    return MapSpec(
        map_name="distant_corridor",
        tables=tables,
        config=config,
        rules=rules,
        origin_xy=jnp.zeros((2,), dtype=jnp.float32),
        cell_size=16.0,
        wall_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        cover_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        valid_area_count=4,
        valid_edge_count=len(edges),
        valid_door_count=0,
        valid_breakable_count=0,
    )


@pytest.fixture(scope="module")
def default_map_4() -> MapSpec:
    return default_training_map_spec(num_agents=4, num_rays=8)


@pytest.fixture(scope="module")
def distant_map_4() -> MapSpec:
    return _build_distant_spawn_map_spec(num_agents=4, num_rays=8)


@pytest.fixture(scope="module")
def tiny_l0_and_l1_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp_path = tmp_path_factory.mktemp("core_exams_ckpts")
    l0_dir = tmp_path / "l0_run"
    l0_cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        seed=5,
    )
    l0_res = train_level0_core(None, l0_dir, l0_cfg)
    assert l0_res.checkpoint_path is not None

    l1_dir = tmp_path / "l1_run"
    l1_cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        lower_checkpoint=l0_res.checkpoint_path,
        seed=6,
    )
    l1_res = train_level1_core(None, l1_dir, l1_cfg)
    assert l1_res.checkpoint_path is not None
    return l0_res.checkpoint_path, l1_res.checkpoint_path


def _assert_metrics_close(a: CoreExamMetrics, b: CoreExamMetrics) -> None:
    assert a.episodes == b.episodes
    assert np.isclose(a.win_rate, b.win_rate, atol=1e-5)
    assert np.isclose(a.mean_reward, b.mean_reward, atol=1e-5)
    assert np.isclose(a.kills_per_episode, b.kills_per_episode, atol=1e-5)
    assert np.isclose(a.deaths_per_episode, b.deaths_per_episode, atol=1e-5)
    assert np.isclose(a.lives_ratio, b.lives_ratio, atol=1e-4)
    assert np.isclose(a.objectives_per_round, b.objectives_per_round, atol=1e-5)
    assert np.isclose(a.damage_dealt_per_episode, b.damage_dealt_per_episode, atol=1e-3)
    assert np.isclose(a.extreme_pitch_frac, b.extreme_pitch_frac, atol=1e-5)
    assert np.isclose(a.no_vis_extreme_pitch_frac, b.no_vis_extreme_pitch_frac, atol=1e-5)
    assert np.isclose(a.fire_order_frac, b.fire_order_frac, atol=1e-5)
    assert np.isclose(a.no_vis_fire_frac, b.no_vis_fire_frac, atol=1e-5)
    assert np.isclose(a.loaded_reload_frac, b.loaded_reload_frac, atol=1e-5)
    assert np.isclose(a.no_vis_median_pitch_deg, b.no_vis_median_pitch_deg, atol=1e-5)


def test_evaluate_policy_on_map_modes_jit_and_eager_parity(
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
    default_map_4: MapSpec,
) -> None:
    """evaluate_policy_on_map works for scripted, random, and saved L0/L1 checkpoints under jit and eager."""
    l0_ckpt, l1_ckpt = tiny_l0_and_l1_checkpoints
    l0_policy = load_core_policy(l0_ckpt)
    l1_policy = load_core_policy(l1_ckpt)
    map_spec = default_map_4
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=1, seed=11)

    for mode, pol, low in (
        ("scripted", None, None),
        ("random", None, None),
        ("idle", None, None),
        ("policy", l0_policy, None),
        ("policy", l1_policy, l0_policy),
    ):
        jit_metrics = evaluate_policy_on_map(map_spec, pol, cfg=cfg, lower_policy=low, mode=mode)
        with jax.disable_jit():
            eager_metrics = evaluate_policy_on_map(map_spec, pol, cfg=cfg, lower_policy=low, mode=mode)
        _assert_metrics_close(jit_metrics, eager_metrics)
        assert jit_metrics.episodes == 2
        assert 0.0 <= jit_metrics.win_rate <= 1.0
        assert jit_metrics.lives_ratio >= 0.0
        assert jit_metrics.damage_dealt_per_episode >= 0.0
        assert jit_metrics.kills_per_episode >= 0.0
        assert jit_metrics.deaths_per_episode >= 0.0
        if mode == "idle":
            assert jit_metrics.objectives_per_round == 0.0
            assert jit_metrics.kills_per_episode == 0.0
            assert jit_metrics.damage_dealt_per_episode == 0.0
            assert jit_metrics.lives_ratio == 0.0


def test_evaluate_policy_on_map_validation(default_map_4: MapSpec) -> None:
    map_spec = default_map_4
    with pytest.raises(ValueError, match="policy must be provided"):
        evaluate_policy_on_map(map_spec, None, mode="policy")
    with pytest.raises(ValueError, match="Unsupported exam mode"):
        evaluate_policy_on_map(map_spec, None, mode="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="controlled_agent"):
        evaluate_policy_on_map(map_spec, None, mode="scripted", controlled_agent=99)


def test_run_core_exam_writes_and_appends_dashboard_json(
    tmp_path: Path,
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
    default_map_4: MapSpec,
    distant_map_4: MapSpec,
) -> None:
    """run_core_exam emits exact dashboard keys and preserves entries when appending."""
    l0_ckpt, l1_ckpt = tiny_l0_and_l1_checkpoints
    map_a = default_map_4
    map_b = distant_map_4
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=1, seed=7)
    out_path = tmp_path / "exams.json"

    entry = run_core_exam(l0_ckpt, [map_a, map_b], stage="core-level0", cfg=cfg, out_path=out_path)
    assert out_path.is_file()
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc == entry
    assert set(doc.keys()) == {"checkpoint", "stage", "summary", "scores", "elo", "passed"}
    assert doc["checkpoint"] == l0_ckpt.name
    assert doc["stage"] == "core-level0"
    assert isinstance(doc["passed"], bool)
    assert isinstance(doc["elo"], float)
    assert "win_rate=" in doc["summary"]
    assert "lives_ratio=" in doc["summary"]
    assert set(doc["scores"].keys()) == _EXPECTED_SCORE_KEYS
    assert all(isinstance(v, float) and np.isfinite(v) for v in doc["scores"].values())

    # Appending a second exam wraps prior entry into {"exams": [first, second]}.
    entry2 = run_core_exam(
        l1_ckpt,
        [map_a],
        stage="core-level1",
        cfg=cfg,
        lower_checkpoint=l0_ckpt,
        out_path=out_path,
    )
    appended = json.loads(out_path.read_text(encoding="utf-8"))
    assert isinstance(appended, dict)
    assert "exams" in appended
    assert len(appended["exams"]) == 2
    assert appended["exams"][0] == entry
    assert appended["exams"][1] == entry2

    # Appending to a JSON list format preserves all items.
    list_path = tmp_path / "exams_list.json"
    list_path.write_text(json.dumps([entry]), encoding="utf-8")
    run_core_exam(l0_ckpt, [map_a], stage="core-level0", cfg=cfg, out_path=list_path)
    list_doc = json.loads(list_path.read_text(encoding="utf-8"))
    assert isinstance(list_doc, list)
    assert len(list_doc) == 2


def _aim_and_fire_action(state: Any, *, target_idx: int = 2, target_z: float = 55.0) -> jax.Array:
    """Build a flat combat action steering agent 0 toward ``target_idx`` chest height with sights up and fire held."""
    shooter_pos = state.agents.pos[:, 0]
    target_pos = state.agents.pos[:, target_idx]
    eye_z = shooter_pos[:, 2] + state.agents.motor.eye_height[:, 0]
    dx = target_pos[:, 0] - shooter_pos[:, 0]
    dy = target_pos[:, 1] - shooter_pos[:, 1]
    dz = (target_pos[:, 2] + jnp.float32(target_z)) - eye_z
    horiz = jnp.maximum(jnp.hypot(dx, dy), jnp.float32(1e-3))
    want_yaw = jnp.rad2deg(jnp.arctan2(dy, dx))
    want_pitch = jnp.rad2deg(jnp.arctan2(dz, horiz))
    yaw_err = ((want_yaw - state.agents.yaw[:, 0] + jnp.float32(180.0)) % jnp.float32(360.0)) - jnp.float32(180.0)
    pitch_err = want_pitch - state.agents.pitch[:, 0]
    batch_size = int(shooter_pos.shape[0])
    return (
        jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
        .at[:, 2]
        .set(jnp.clip(yaw_err / jnp.float32(15.0), -1.0, 1.0))
        .at[:, 3]
        .set(jnp.clip(pitch_err / jnp.float32(10.0), -1.0, 1.0))
        .at[:, 9]
        .set(1.0)
        .at[:, 11]
        .set(1.0)
    )


def test_combat_env_spawns_within_engagement_range_and_gives_dense_reward(distant_map_4: MapSpec) -> None:
    """Combat reset spawns mutually visible enemies in [200, 700]u and yields damage/reward within 64 ticks."""
    map_spec = distant_map_4
    batch_size = 2
    spec, reset_fn, step_fn = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        max_ticks=128,
        batch_size=batch_size,
        aim_jitter_deg=1.5,
        enemy_spawn_jitter=8.0,
        damage_reward_scale=0.005,
        kill_reward=1.0,
        death_penalty=-1.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
    )
    assert spec.action_spec.shape == (FLAT_ACTION_DIM,)
    assert spec.batch_size == batch_size

    key = jax.random.PRNGKey(123)
    state, obs = jax.jit(reset_fn)(key, map_spec.tables)
    _assert_no_64bit_leaves(state)
    _assert_no_64bit_leaves(obs)

    # Every lane must place controlled agent and enemies in areas (0, 1), NOT 2400u apart.
    ctrl_areas = np.asarray(jax.device_get(state.agents.area_idx[:, 0]))
    enemy_areas = np.asarray(jax.device_get(state.agents.area_idx[:, 2]))
    walk_dist_np = np.asarray(jax.device_get(map_spec.tables.walk_dist))
    for b in range(batch_size):
        dist = float(walk_dist_np[ctrl_areas[b], enemy_areas[b]])
        assert 200.0 <= dist <= 700.0, f"Lane {b} walk_dist={dist} outside [200, 700]"
        assert {int(ctrl_areas[b]), int(enemy_areas[b])} == {0, 1}

    # Verify controlled agent is roughly oriented toward enemy sector and already has tick-0 sight.
    ctrl_pos = np.asarray(jax.device_get(state.agents.pos[:, 0, :2]))
    enemy_pos = np.asarray(jax.device_get(state.agents.pos[:, 2, :2]))
    ctrl_yaw = np.asarray(jax.device_get(state.agents.yaw[:, 0]))
    target_yaw = np.rad2deg(np.arctan2(enemy_pos[:, 1] - ctrl_pos[:, 1], enemy_pos[:, 0] - ctrl_pos[:, 0]))
    yaw_err = ((ctrl_yaw - target_yaw + 180.0) % 360.0) - 180.0
    assert np.all(np.abs(yaw_err) <= 15.0)
    assert bool(np.all(np.asarray(jax.device_get(state.perception.sight_matrix[:, 0, 2]))))

    # Aim at the enemy chest (compensating for recoil) and fire for 64 ticks to confirm non-zero damage and reward.
    jitted_step = jax.jit(step_fn)

    total_dmg = np.zeros((batch_size,), dtype=np.float32)
    total_rew = np.zeros((batch_size,), dtype=np.float32)
    total_kills = np.zeros((batch_size,), dtype=np.float32)
    total_deaths = np.zeros((batch_size,), dtype=np.float32)
    cur_state = state
    for t in range(64):
        prev_state = cur_state
        fire_act = _aim_and_fire_action(cur_state)
        cur_state, out = jitted_step(jax.random.PRNGKey(1000 + t), cur_state, fire_act, map_spec.tables)
        step_dmg = np.asarray(jax.device_get(out.info["damage_dealt"][:, 0]), dtype=np.float32)
        step_kills = np.asarray(jax.device_get(out.info["kills"][:, 0]), dtype=np.float32)
        step_deaths = np.asarray(jax.device_get(out.info["deaths"][:, 0]), dtype=np.float32)
        step_outcome = np.asarray(jax.device_get(out.info["outcome_reward"]), dtype=np.float32)
        step_rew = np.asarray(jax.device_get(out.reward), dtype=np.float32)
        step_done = np.asarray(jax.device_get(out.terminated | out.truncated))
        step_shaping = np.where(
            step_done,
            np.float32(0.0),
            np.asarray(
                jax.device_get(_empty_reload_and_dry_fire_shaping(prev_state, cur_state, fire_act, controlled_agent=0)),
                dtype=np.float32,
            ),
        )
        expected_rew = step_outcome + 0.005 * step_dmg + 1.0 * step_kills - 1.0 * step_deaths + step_shaping
        assert np.allclose(step_rew, expected_rew, atol=1e-5)
        total_dmg += step_dmg
        total_rew += step_rew
        total_kills += step_kills
        total_deaths += step_deaths

    assert float(np.sum(total_dmg)) > 0.0, "Expected non-zero damage within 64 combat ticks"
    assert float(np.sum(np.abs(total_rew))) > 0.0, "Expected non-zero combat reward within 64 ticks"


def test_combat_env_jit_parity_and_no_forbidden_primitives(distant_map_4: MapSpec) -> None:
    """Combat env reset/step match between jit and eager and emit no cond/while primitives."""
    map_spec = distant_map_4
    batch_size = 2
    _, reset_fn, step_fn = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        max_ticks=128,
        batch_size=batch_size,
    )
    key = jax.random.PRNGKey(123)
    fire_act = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, 9].set(1.0).at[:, 11].set(1.0)
    with jax.disable_jit():
        eager_state, eager_obs = reset_fn(key, map_spec.tables)
        _, eager_out = step_fn(jax.random.PRNGKey(2000), eager_state, fire_act, map_spec.tables)
    jit_state, jit_obs = jax.jit(reset_fn)(key, map_spec.tables)
    _, jit_out = jax.jit(step_fn)(jax.random.PRNGKey(2000), jit_state, fire_act, map_spec.tables)
    assert np.allclose(np.asarray(eager_obs), np.asarray(jit_obs), atol=1e-5)
    assert np.allclose(np.asarray(eager_out.reward), np.asarray(jit_out.reward), atol=1e-5)

    reset_prims = _collect_primitive_names(jax.make_jaxpr(reset_fn)(key, map_spec.tables))
    step_prims = _collect_primitive_names(
        jax.make_jaxpr(step_fn)(jax.random.PRNGKey(2000), jit_state, fire_act, map_spec.tables)
    )
    assert reset_prims.isdisjoint(_FORBIDDEN_PRIMITIVES)
    assert step_prims.isdisjoint(_FORBIDDEN_PRIMITIVES)


def test_combat_env_validation(default_map_4: MapSpec) -> None:
    map_spec = default_map_4
    with pytest.raises(ValueError, match="engagement_range"):
        make_l0_combat_env_from_map_spec(map_spec, engagement_range=(700.0, 200.0))
    with pytest.raises(ValueError, match="max_ticks"):
        make_l0_combat_env_from_map_spec(map_spec, max_ticks=0)
    no_rays = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=False)
    with pytest.raises(ValueError, match="enable_rays"):
        make_l0_combat_env_from_map_spec(no_rays)


def test_exams_module_ast_hygiene() -> None:
    """exams.py contains zero nested jax.jit, zero while_loop/cond calls, zero x64, and zero legacy imports."""
    path = Path(__file__).resolve().parents[2] / "src" / "mapgen" / "sim" / "core" / "exams.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if child is node:
                    continue
                if isinstance(child, ast.Call):
                    func = child.func
                    if (
                        isinstance(func, ast.Attribute)
                        and func.attr == "jit"
                        and isinstance(func.value, ast.Name)
                        and func.value.id == "jax"
                    ):
                        raise AssertionError(f"Nested jax.jit inside {node.name} at line {child.lineno}")
    forbidden_attrs = frozenset({"while_loop", "cond", "float64", "int64", "uint64"})
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            raise AssertionError(f"Forbidden attribute {node.attr!r} at line {node.lineno}")
        if isinstance(node, ast.Name) and node.id in forbidden_attrs:
            raise AssertionError(f"Forbidden name {node.id!r} at line {node.lineno}")
        if isinstance(node, ast.Constant) and node.value == "jax_enable_x64":
            raise AssertionError(f"Forbidden jax_enable_x64 constant at line {node.lineno}")


def test_exam_default_max_ticks_and_kill_death_aggregation() -> None:
    """Default exam horizon is 1800 ticks and evaluate_policy_on_map accurately aggregates kills and deaths."""
    assert DEFAULT_EXAM_MAX_TICKS == 1800
    assert CoreExamConfig().max_ticks == 1800

    # Build a tight open-sight arena where attackers and defenders spawn 160u apart with full sight.
    caps = bucket_caps_for(areas=2, edges=2, agents=4, rays=8)
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([-80.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([80.0, 0.0, 0.0], dtype=jnp.float32))
    rects = jnp.zeros((caps.areas, 4), dtype=jnp.float32)
    rects = rects.at[0].set(jnp.asarray([-160.0, -80.0, 0.0, 80.0], dtype=jnp.float32))
    rects = rects.at[1].set(jnp.asarray([0.0, -80.0, 160.0, 80.0], dtype=jnp.float32))
    edge_src = jnp.zeros((caps.edges,), dtype=jnp.int32).at[0].set(0).at[1].set(1)
    edge_dst = jnp.zeros((caps.edges,), dtype=jnp.int32).at[0].set(1).at[1].set(0)
    edge_flags = jnp.zeros((caps.edges,), dtype=jnp.int16).at[0].set(1).at[1].set(1)
    walk_next = jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32)
    walk_next = walk_next.at[0, 0].set(0).at[0, 1].set(1).at[1, 0].set(0).at[1, 1].set(1)
    walk_dist = jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32)
    walk_dist = walk_dist.at[0, 0].set(0.0).at[0, 1].set(160.0).at[1, 0].set(160.0).at[1, 1].set(0.0)
    sight_table = jnp.zeros((caps.areas, caps.areas), dtype=jnp.bool_)
    sight_table = sight_table.at[0, 0].set(True).at[0, 1].set(True).at[1, 0].set(True).at[1, 1].set(True)
    wt = _build_ballistics_from_weapon_stats(resolve_weapon_stats_doc(None))
    tables = SimStaticTables(
        area_centers=centers,
        area_rects=rects,
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_flags=edge_flags,
        walk_next=walk_next,
        walk_dist=walk_dist,
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(2, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        sight_table=sight_table,
        weapon_tables=wt,
        objective_zones=jnp.asarray([[80.0, 0.0, 0.0, 96.0, 0.0]], dtype=jnp.float32),
        spawn_zones=jnp.asarray([[[-80.0, 0.0, 0.0], [80.0, 0.0, 0.0]]], dtype=jnp.float32),
    )
    arena = MapSpec(
        map_name="close_duel",
        tables=tables,
        config=SimConfig(caps=caps, enable_rays=True),
        rules=ObjectiveRules(num_stages=1, stage_is_cache=(False,), attacking_team=TEAM_SECURITY),
        origin_xy=jnp.zeros((2,), dtype=jnp.float32),
        cell_size=16.0,
        wall_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        cover_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        valid_area_count=2,
        valid_edge_count=2,
        valid_door_count=0,
        valid_breakable_count=0,
    )

    cfg = CoreExamConfig(episodes_per_map=4, max_ticks=80, seed=19)
    scripted_m = evaluate_policy_on_map(arena, None, cfg=cfg, mode="scripted")
    assert scripted_m.damage_dealt_per_episode > 0.0
    assert scripted_m.kills_per_episode > 0.0
    assert scripted_m.deaths_per_episode >= 0.0

    # Random controlled agent facing scripted defenders at 160u dies reliably and reports deaths_per_episode > 0.
    random_m = evaluate_policy_on_map(arena, None, cfg=cfg, mode="random")
    assert random_m.deaths_per_episode > 0.0


def test_strict_pass_rule_rejects_idle_and_hiding_policies_and_accepts_active_skill() -> None:
    """Idle and passive hiding bots fail even with high survival reward; active skilled bots pass."""
    cfg = CoreExamConfig()
    assert cfg.min_kill_margin == 0.25
    assert cfg.min_objective_margin == 0.05

    with pytest.raises(ValueError, match="min_kill_margin"):
        CoreExamConfig(min_kill_margin=-0.1)
    with pytest.raises(ValueError, match="min_objective_margin"):
        CoreExamConfig(min_objective_margin=-0.1)

    scripted = CoreExamMetrics(
        win_rate=0.40,
        mean_reward=0.80,
        kills_per_episode=1.20,
        deaths_per_episode=0.80,
        lives_ratio=1.50,
        objectives_per_round=0.30,
        damage_dealt_per_episode=150.0,
        episodes=32,
    )
    random_m = CoreExamMetrics(
        win_rate=0.05,
        mean_reward=-0.60,
        kills_per_episode=0.05,
        deaths_per_episode=1.00,
        lives_ratio=0.05,
        objectives_per_round=0.00,
        damage_dealt_per_episode=10.0,
        episodes=32,
    )
    idle_m = CoreExamMetrics(
        win_rate=0.00,
        mean_reward=-0.20,
        kills_per_episode=0.00,
        deaths_per_episode=0.90,
        lives_ratio=0.00,
        objectives_per_round=0.00,
        damage_dealt_per_episode=0.0,
        episodes=32,
    )

    # Standing-still (idle) policy ALWAYS fails, even if all margins are set to zero.
    for test_cfg in (
        cfg,
        CoreExamConfig(pass_win_margin=0.0, pass_reward_margin=0.0, min_kill_margin=0.0, min_objective_margin=0.0),
    ):
        passed, _, beats_idle, _, has_skill = _evaluate_exam_pass(idle_m, scripted, random_m, idle_m, test_cfg)
        assert passed is False
        assert beats_idle is False
        assert has_skill is False

    # Passive hiding bot with 0.02 kills/ep, 0.00 win_rate, 0.00 objectives, and inflated survival reward fails.
    hiding_bot = CoreExamMetrics(
        win_rate=0.00,
        mean_reward=5.00,
        kills_per_episode=0.02,
        deaths_per_episode=0.01,
        lives_ratio=2.00,
        objectives_per_round=0.00,
        damage_dealt_per_episode=2.0,
        episodes=32,
    )
    passed, beats_rand, beats_idle, beats_scr, has_skill = _evaluate_exam_pass(
        hiding_bot, scripted, random_m, idle_m, cfg
    )
    assert beats_rand is True
    assert beats_idle is True
    assert beats_scr is False
    assert has_skill is False
    assert passed is False

    # Even if scripted had 0.0 win_rate and 0.0 margin, a hiding bot with 0 kills / 0 objectives still fails.
    weak_scripted = CoreExamMetrics(
        win_rate=0.00,
        mean_reward=0.00,
        kills_per_episode=0.00,
        deaths_per_episode=1.00,
        lives_ratio=0.00,
        objectives_per_round=0.00,
        damage_dealt_per_episode=0.0,
        episodes=32,
    )
    passed_w, _, _, beats_scr_w, has_skill_w = _evaluate_exam_pass(
        hiding_bot,
        weak_scripted,
        random_m,
        idle_m,
        CoreExamConfig(pass_win_margin=0.0),
    )
    assert beats_scr_w is True
    assert has_skill_w is False
    assert passed_w is False

    # Active skilled policy beating all three baselines with kills and objectives passes.
    skilled = CoreExamMetrics(
        win_rate=0.60,
        mean_reward=2.50,
        kills_per_episode=1.50,
        deaths_per_episode=0.50,
        lives_ratio=3.00,
        objectives_per_round=0.40,
        damage_dealt_per_episode=220.0,
        episodes=32,
    )
    passed_ok, beats_rand_ok, beats_idle_ok, beats_scr_ok, has_skill_ok = _evaluate_exam_pass(
        skilled, scripted, random_m, idle_m, cfg
    )
    assert beats_rand_ok is True
    assert beats_idle_ok is True
    assert beats_scr_ok is True
    assert has_skill_ok is True
    assert passed_ok is True


def test_run_core_exam_rejects_zero_action_policy_and_blocks_early_stop(
    monkeypatch: pytest.MonkeyPatch,
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
    default_map_4: MapSpec,
) -> None:
    """run_core_exam marks an idle-equivalent policy as failed and EarlyStopTracker refuses to stop."""
    l0_ckpt, _ = tiny_l0_and_l1_checkpoints
    map_spec = default_map_4
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=1, seed=31)

    real_eval = evaluate_policy_on_map

    def _eval_with_idle_policy(
        ms: MapSpec,
        pol: Any,
        *,
        cfg: CoreExamConfig = cfg,
        lower_policy: Any = None,
        mode: Any = "policy",
        controlled_agent: int = 0,
        control_full_team: bool = True,
    ) -> CoreExamMetrics:
        effective_mode = "idle" if mode == "policy" else mode
        return real_eval(
            ms,
            None,
            cfg=cfg,
            lower_policy=None,
            mode=effective_mode,
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
        )

    monkeypatch.setattr("mapgen.sim.core.exams.evaluate_policy_on_map", _eval_with_idle_policy)
    entry = run_core_exam(l0_ckpt, [map_spec], stage="core-level0", cfg=cfg)
    assert entry["passed"] is False
    assert entry["scores"]["pass.beats_idle"] == 0.0
    assert entry["scores"]["pass.has_combat_skill"] == 0.0

    tracker = EarlyStopTracker(EarlyStopConfig(patience_exams=1, stop_on_pass_and_plateau=True))
    d1 = tracker.record_exam(entry, step=100)
    d2 = tracker.record_exam(entry, step=200)
    assert d1.should_stop is False
    assert d2.should_stop is False
    assert d2.reason == "not_passed"


def test_idle_attacker_timeout_scores_minus_one_in_evaluate_policy_on_map(distant_map_4: MapSpec) -> None:
    """An idle attacker that hides until max_ticks loses (-1.0) while the defender wins (+1.0)."""
    map_spec = distant_map_4
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=20, seed=53)

    att_idle = evaluate_policy_on_map(map_spec, None, cfg=cfg, mode="idle", controlled_agent=0)
    assert att_idle.win_rate == 0.0
    assert att_idle.deaths_per_episode == 0.0
    assert np.isclose(att_idle.mean_reward, -1.0, atol=1e-5)

    def_idle = evaluate_policy_on_map(map_spec, None, cfg=cfg, mode="idle", controlled_agent=2)
    assert def_idle.win_rate == 1.0
    assert np.isclose(def_idle.mean_reward, 1.0, atol=1e-5)


def test_l0_combat_env_defaults_and_timeout_vs_engagement_balance(distant_map_4: MapSpec) -> None:
    """Default combat shaping avoids double death penalty and strictly prefers fighting over hiding."""
    sig = inspect.signature(make_l0_combat_env_from_map_spec)
    dmg_scale = float(sig.parameters["damage_reward_scale"].default)
    kill_rew = float(sig.parameters["kill_reward"].default)
    death_pen = float(sig.parameters["death_penalty"].default)
    assert dmg_scale == 0.01
    assert kill_rew == 1.0
    assert death_pen == -0.25

    # Engaging, dealing 50 damage, and dying (-0.75) strictly beats hiding until timeout (-1.0).
    engage_and_die = -1.0 + dmg_scale * 50.0 + death_pen
    assert np.isclose(engage_and_die, -0.75, atol=1e-6)
    assert engage_and_die > -1.0
    # Dealing 100 damage and scoring a kill earns +2.0 combat shaping.
    assert np.isclose(dmg_scale * 100.0 + kill_rew * 1.0, 2.0, atol=1e-6)

    # Verify hiding until max_ticks in the L0 combat env actually scores -1.0 (timeout loss).
    map_spec = distant_map_4
    batch_size = 2

    def _idle_npc(
        key: jax.Array,
        state: Any,
        tables: SimStaticTables,
        config: SimConfig,
        *,
        rules: ObjectiveRules | None = None,
    ) -> Any:
        del key, tables, rules
        return idle_sim_action(int(state.tick.shape[0]), config.caps.agents)

    _, reset_fn, step_fn = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        max_ticks=4,
        batch_size=batch_size,
        auto_reset=False,
        npc_policy=_idle_npc,
    )
    state, _ = jax.jit(reset_fn)(jax.random.PRNGKey(71), map_spec.tables)
    zero_act = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    jitted_step = jax.jit(step_fn)

    total_rew = np.zeros((batch_size,), dtype=np.float32)
    total_shaping = np.zeros((batch_size,), dtype=np.float32)
    last_out: Any = None
    for t in range(4):
        prev_state = state
        state, last_out = jitted_step(jax.random.PRNGKey(80 + t), state, zero_act, map_spec.tables)
        total_rew += np.asarray(jax.device_get(last_out.reward), dtype=np.float32)
        step_done = np.asarray(jax.device_get(last_out.terminated | last_out.truncated))
        step_shaping = np.where(
            step_done,
            np.float32(0.0),
            np.asarray(
                jax.device_get(_empty_reload_and_dry_fire_shaping(prev_state, state, zero_act, controlled_agent=0)),
                dtype=np.float32,
            ),
        )
        total_shaping += step_shaping

    assert last_out is not None
    assert bool(np.all(np.asarray(jax.device_get(last_out.truncated))))
    assert not bool(np.any(np.asarray(jax.device_get(last_out.terminated))))
    np.testing.assert_allclose(
        np.asarray(jax.device_get(last_out.info["outcome_reward"]), dtype=np.float32),
        np.full((batch_size,), -1.0, dtype=np.float32),
        atol=1e-5,
    )
    assert bool(np.all(total_shaping <= 0.0))
    np.testing.assert_allclose(total_rew, np.full((batch_size,), -1.0, dtype=np.float32) + total_shaping, atol=1e-5)


def test_combat_env_solo_1v1_defaults_and_no_teammate_free_riding(distant_map_4: MapSpec) -> None:
    """Default combat env spawns 1v1 (0 allies, 1 enemy) and idle attacker never earns positive reward."""
    map_spec = distant_map_4
    batch_size = 2
    _, reset_fn, step_fn = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        max_ticks=40,
        batch_size=batch_size,
        auto_reset=False,
    )
    state, _ = jax.jit(reset_fn)(jax.random.PRNGKey(91), map_spec.tables)
    active = np.asarray(jax.device_get(state.agents.active_mask))
    alive = np.asarray(jax.device_get(state.agents.alive))
    health = np.asarray(jax.device_get(state.agents.health))
    sight = np.asarray(jax.device_get(state.perception.sight_matrix))

    # Agent 0 (controlled attacker) and Agent 2 (first defender) are active & alive;
    # Agent 1 (ally) and Agent 3 (second defender) are deactivated with 0 health.
    expected_mask = np.broadcast_to(np.asarray([[True, False, True, False]]), (batch_size, 4))
    np.testing.assert_array_equal(active, expected_mask)
    np.testing.assert_array_equal(alive, expected_mask)
    np.testing.assert_allclose(health[:, 1], 0.0)
    np.testing.assert_allclose(health[:, 3], 0.0)
    assert not bool(np.any(sight[:, 0, 1]))
    assert not bool(np.any(sight[:, 0, 3]))

    # Keeping num_allies=1 and num_enemies=None preserves all 4 agents (backwards compatible).
    _, reset_all, _ = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        max_ticks=40,
        batch_size=batch_size,
        num_allies=1,
        num_enemies=None,
    )
    state_all, _ = jax.jit(reset_all)(jax.random.PRNGKey(91), map_spec.tables)
    assert bool(np.all(np.asarray(jax.device_get(state_all.agents.active_mask))))
    assert bool(np.all(np.asarray(jax.device_get(state_all.agents.alive))))

    # Idle controlled agent against live scripted defender NEVER wins or earns positive reward.
    zero_act = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    jitted_step = jax.jit(step_fn)
    total_rew = np.zeros((batch_size,), dtype=np.float32)
    total_kills = np.zeros((batch_size,), dtype=np.float32)
    total_dmg = np.zeros((batch_size,), dtype=np.float32)
    cur_state = state
    for t in range(40):
        cur_state, out = jitted_step(jax.random.PRNGKey(200 + t), cur_state, zero_act, map_spec.tables)
        total_rew += np.asarray(jax.device_get(out.reward), dtype=np.float32)
        total_kills += np.asarray(jax.device_get(out.info["kills"][:, 0]), dtype=np.float32)
        total_dmg += np.asarray(jax.device_get(out.info["damage_dealt"][:, 0]), dtype=np.float32)

    assert bool(np.all(total_rew <= 0.0)), f"Idle attacker earned positive reward: {total_rew}"
    np.testing.assert_allclose(total_kills, 0.0)
    np.testing.assert_allclose(total_dmg, 0.0)


def _idle_npc_policy(
    key: jax.Array,
    state: Any,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    rules: ObjectiveRules | None = None,
) -> Any:
    del key, tables, rules
    return idle_sim_action(int(state.tick.shape[0]), config.caps.agents)


def test_combat_env_eliminating_defender_terminates_duel_with_win_reward(distant_map_4: MapSpec) -> None:
    """Eliminating the lone defender immediately terminates the duel with +1.0 + kill + dmg reward."""
    map_spec = distant_map_4
    batch_size = 2

    _, reset_fn, step_fn = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        max_ticks=120,
        batch_size=batch_size,
        auto_reset=False,
        npc_policy=_idle_npc_policy,
        aim_jitter_deg=0.0,
        enemy_spawn_jitter=0.0,
        damage_reward_scale=0.01,
        kill_reward=1.0,
        death_penalty=-0.25,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
    )
    state, _ = jax.jit(reset_fn)(jax.random.PRNGKey(303), map_spec.tables)
    jitted_step = jax.jit(step_fn)

    won_tick = np.full((batch_size,), -1, dtype=np.int32)
    win_outcome_rew = np.zeros((batch_size,), dtype=np.float32)
    total_rew = np.zeros((batch_size,), dtype=np.float32)
    total_kills = np.zeros((batch_size,), dtype=np.float32)
    total_dmg = np.zeros((batch_size,), dtype=np.float32)
    total_shaping = np.zeros((batch_size,), dtype=np.float32)

    cur_state = state
    for t in range(120):
        prev_state = cur_state
        fire_act = _aim_and_fire_action(cur_state)
        cur_state, out = jitted_step(jax.random.PRNGKey(400 + t), cur_state, fire_act, map_spec.tables)
        term = np.asarray(jax.device_get(out.terminated))
        trunc = np.asarray(jax.device_get(out.truncated))
        rew = np.asarray(jax.device_get(out.reward), dtype=np.float32)
        out_rew = np.asarray(jax.device_get(out.info["outcome_reward"]), dtype=np.float32)
        kills = np.asarray(jax.device_get(out.info["kills"][:, 0]), dtype=np.float32)
        dmg = np.asarray(jax.device_get(out.info["damage_dealt"][:, 0]), dtype=np.float32)
        shaping = np.asarray(
            jax.device_get(_empty_reload_and_dry_fire_shaping(prev_state, cur_state, fire_act, controlled_agent=0)),
            dtype=np.float32,
        )
        for b in range(batch_size):
            if won_tick[b] < 0:
                total_rew[b] += rew[b]
                total_kills[b] += kills[b]
                total_dmg[b] += dmg[b]
                if not (term[b] or trunc[b]):
                    total_shaping[b] += shaping[b]
                if term[b]:
                    won_tick[b] = t
                    win_outcome_rew[b] = out_rew[b]
                    assert not trunc[b]
        if np.all(won_tick >= 0):
            # Step one more tick to ensure no double-counting of +1.0 after termination.
            _, post_out = jitted_step(jax.random.PRNGKey(999), cur_state, fire_act, map_spec.tables)
            np.testing.assert_allclose(np.asarray(jax.device_get(post_out.info["outcome_reward"])), 0.0, atol=1e-6)
            break

    assert bool(np.all(won_tick >= 0)), "Expected defender elimination before max_ticks"
    assert bool(np.all(won_tick < 119)), f"Expected early termination on kill, got won_tick={won_tick}"
    np.testing.assert_allclose(win_outcome_rew, 1.0, atol=1e-5)
    np.testing.assert_allclose(total_kills, 1.0, atol=1e-5)
    assert bool(np.all(total_dmg >= 100.0))
    assert bool(np.all(total_shaping <= 0.0))
    expected_total = 1.0 + 1.0 * total_kills + 0.01 * total_dmg + total_shaping
    np.testing.assert_allclose(total_rew, expected_total, atol=1e-4)


def test_combat_env_auto_resets_lane_on_defender_elimination(distant_map_4: MapSpec) -> None:
    """With auto_reset=True, eliminating the defender resets that lane cleanly on the same step."""
    map_spec = distant_map_4
    batch_size = 2
    _, reset_auto, step_auto = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        max_ticks=120,
        batch_size=batch_size,
        auto_reset=True,
        npc_policy=_idle_npc_policy,
        aim_jitter_deg=0.0,
        enemy_spawn_jitter=0.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
    )
    auto_state, _ = jax.jit(reset_auto)(jax.random.PRNGKey(303), map_spec.tables)
    jitted_auto_step = jax.jit(step_auto)
    saw_reset = False
    for t in range(120):
        fire_act = _aim_and_fire_action(auto_state)
        auto_state, out = jitted_auto_step(jax.random.PRNGKey(400 + t), auto_state, fire_act, map_spec.tables)
        term = np.asarray(jax.device_get(out.terminated))
        if np.any(term):
            ticks = np.asarray(jax.device_get(auto_state.tick))
            alive = np.asarray(jax.device_get(auto_state.agents.alive))
            for b in range(batch_size):
                if term[b]:
                    assert int(ticks[b]) == 0
                    assert bool(alive[b, 0])
                    assert bool(alive[b, 2])
            saw_reset = True
            break
    assert saw_reset


def test_evaluate_l0_combat_on_map_modes_jit_and_eager_parity(
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
    distant_map_4: MapSpec,
) -> None:
    """evaluate_l0_combat_on_map works in jit and eager across all modes with idle scoring 0 wins and 0 kills."""
    l0_ckpt, l1_ckpt = tiny_l0_and_l1_checkpoints
    l0_policy = load_core_policy(l0_ckpt)
    l1_policy = load_core_policy(l1_ckpt)
    map_spec = distant_map_4
    cfg = CoreExamConfig(episodes_per_map=2, seed=17)

    for mode, pol, low in (
        ("policy", l0_policy, None),
        ("policy", l1_policy, l0_policy),
        ("scripted", None, None),
        ("random", None, None),
        ("idle", None, None),
    ):
        jit_metrics = evaluate_l0_combat_on_map(
            map_spec,
            pol,
            cfg=cfg,
            lower_policy=low,
            mode=mode,
            num_enemies=1,
            max_ticks=1,
        )
        with jax.disable_jit():
            eager_metrics = evaluate_l0_combat_on_map(
                map_spec,
                pol,
                cfg=cfg,
                lower_policy=low,
                mode=mode,
                num_enemies=1,
                max_ticks=1,
            )
        _assert_metrics_close(jit_metrics, eager_metrics)
        assert jit_metrics.episodes == 2
        assert 0.0 <= jit_metrics.win_rate <= 1.0
        assert jit_metrics.kills_per_episode >= 0.0
        assert jit_metrics.deaths_per_episode >= 0.0
        assert jit_metrics.damage_dealt_per_episode >= 0.0
        if mode == "idle":
            assert jit_metrics.win_rate == 0.0
            assert jit_metrics.kills_per_episode == 0.0
            assert jit_metrics.damage_dealt_per_episode == 0.0
            assert jit_metrics.mean_reward <= -1.0

    # Validation checks on combat duel parameters.
    with pytest.raises(ValueError, match="num_allies"):
        make_l0_combat_env_from_map_spec(map_spec, num_allies=-1)
    with pytest.raises(ValueError, match="num_enemies"):
        make_l0_combat_env_from_map_spec(map_spec, num_enemies=0)
    with pytest.raises(ValueError, match="policy must be provided"):
        evaluate_l0_combat_on_map(map_spec, None, mode="policy")
    with pytest.raises(ValueError, match="Unsupported exam mode"):
        evaluate_l0_combat_on_map(map_spec, None, mode="invalid")  # ty: ignore[invalid-argument-type]


def test_idle_full_team_yields_zero_objectives_kills_and_damage(default_map_4: MapSpec) -> None:
    """With control_full_team=True, idle steers every attacker so objectives, kills, and damage are all 0."""
    map_spec = default_map_4
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=30, seed=101)

    idle_full = evaluate_policy_on_map(map_spec, None, cfg=cfg, mode="idle", control_full_team=True)
    assert idle_full.objectives_per_round == 0.0
    assert idle_full.kills_per_episode == 0.0
    assert idle_full.damage_dealt_per_episode == 0.0
    assert idle_full.lives_ratio == 0.0

    # Backwards-compatible single-agent mode remains supported when control_full_team=False.
    idle_single = evaluate_policy_on_map(
        map_spec, None, cfg=cfg, mode="idle", controlled_agent=0, control_full_team=False
    )
    assert idle_single.kills_per_episode == 0.0
    assert idle_single.damage_dealt_per_episode == 0.0


def test_policy_full_team_steers_all_attackers_flat_and_hierarchical_parity(
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
    default_map_4: MapSpec,
) -> None:
    """Full-team policy mode steers all attacking slots for flat L0 and hierarchical L1+L0 with parity."""
    l0_ckpt, l1_ckpt = tiny_l0_and_l1_checkpoints
    l0_policy = load_core_policy(l0_ckpt)
    l1_policy = load_core_policy(l1_ckpt)
    map_spec = default_map_4
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=1, seed=202)

    for pol, low in ((l0_policy, None), (l1_policy, l0_policy)):
        jit_full = evaluate_policy_on_map(
            map_spec, pol, cfg=cfg, lower_policy=low, mode="policy", control_full_team=True
        )
        with jax.disable_jit():
            eager_full = evaluate_policy_on_map(
                map_spec, pol, cfg=cfg, lower_policy=low, mode="policy", control_full_team=True
            )
        _assert_metrics_close(jit_full, eager_full)
        assert jit_full.episodes == 2
        assert 0.0 <= jit_full.win_rate <= 1.0
        assert jit_full.lives_ratio >= 0.0

        # Backwards-compatible single-agent evaluation also preserves jit/eager parity.
        jit_single = evaluate_policy_on_map(
            map_spec, pol, cfg=cfg, lower_policy=low, mode="policy", controlled_agent=0, control_full_team=False
        )
        with jax.disable_jit():
            eager_single = evaluate_policy_on_map(
                map_spec, pol, cfg=cfg, lower_policy=low, mode="policy", controlled_agent=0, control_full_team=False
            )
        _assert_metrics_close(jit_single, eager_single)


def test_evaluate_exam_pass_zero_win_rate_regime() -> None:
    """When all baselines and policy have 0.0 win_rate and -1.0 reward, pass compares objectives and combat."""
    cfg = CoreExamConfig()
    idle_m = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=-1.0,
        kills_per_episode=0.0,
        deaths_per_episode=0.5,
        lives_ratio=0.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=0.0,
        episodes=32,
    )
    random_m = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=-1.0,
        kills_per_episode=0.05,
        deaths_per_episode=0.8,
        lives_ratio=0.0625,
        objectives_per_round=0.0,
        damage_dealt_per_episode=8.0,
        episodes=32,
    )
    scripted_m = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=-1.0,
        kills_per_episode=0.80,
        deaths_per_episode=0.90,
        lives_ratio=0.80 / 0.90,
        objectives_per_round=0.30,
        damage_dealt_per_episode=120.0,
        episodes=32,
    )

    # Strong policy beating idle, random, and scripted on objectives, kills, and lives_ratio passes.
    strong = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=-1.0,
        kills_per_episode=1.20,
        deaths_per_episode=0.60,
        lives_ratio=2.0,
        objectives_per_round=0.45,
        damage_dealt_per_episode=180.0,
        episodes=32,
    )
    passed, beats_rand, beats_idle, beats_scr, has_skill = _evaluate_exam_pass(
        strong, scripted_m, random_m, idle_m, cfg
    )
    assert beats_idle is True
    assert beats_rand is True
    assert beats_scr is True
    assert has_skill is True
    assert passed is True

    # Idle policy always fails even with zero margins.
    zero_cfg = CoreExamConfig(
        pass_win_margin=0.0, pass_reward_margin=0.0, min_kill_margin=0.0, min_objective_margin=0.0
    )
    for test_cfg in (cfg, zero_cfg):
        p_idle, _, bi_idle, _, hs_idle = _evaluate_exam_pass(idle_m, scripted_m, random_m, idle_m, test_cfg)
        assert p_idle is False
        assert bi_idle is False
        assert hs_idle is False

    # Passive policy with zero kills and zero objectives fails.
    passive = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=-1.0,
        kills_per_episode=0.0,
        deaths_per_episode=0.0,
        lives_ratio=0.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=0.0,
        episodes=32,
    )
    p_pas, _, bi_pas, bs_pas, hs_pas = _evaluate_exam_pass(passive, scripted_m, random_m, idle_m, cfg)
    assert p_pas is False
    assert bi_pas is False
    assert bs_pas is False
    assert hs_pas is False

    # Policy beating idle and random but not scripted on objectives fails beats_scripted.
    below_scripted = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=-1.0,
        kills_per_episode=1.0,
        deaths_per_episode=0.5,
        lives_ratio=2.0,
        objectives_per_round=0.30,
        damage_dealt_per_episode=140.0,
        episodes=32,
    )
    p_sub, br_sub, bi_sub, bs_sub, hs_sub = _evaluate_exam_pass(below_scripted, scripted_m, random_m, idle_m, cfg)
    assert bi_sub is True
    assert br_sub is True
    assert hs_sub is True
    assert bs_sub is False
    assert p_sub is False


def test_combat_env_off_axis_prob_produces_wide_yaw_and_extreme_pitch(distant_map_4: MapSpec) -> None:
    """off_axis_prob=1.0 draws wide initial yaw across [-180, 180] and pitch across [-85, 85]."""
    map_spec = distant_map_4
    batch_size = 16
    _, reset_fn, _ = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        max_ticks=32,
        batch_size=batch_size,
        off_axis_prob=1.0,
        occluded_prob=0.0,
    )
    jitted_reset = jax.jit(reset_fn)
    ctrl_pos_list: list[np.ndarray] = []
    enemy_pos_list: list[np.ndarray] = []
    ctrl_yaw_list: list[np.ndarray] = []
    ctrl_pitch_list: list[np.ndarray] = []
    for seed in (404, 405, 406, 407):
        state, _ = jitted_reset(jax.random.PRNGKey(seed), map_spec.tables)
        ctrl_pos_list.append(np.asarray(jax.device_get(state.agents.pos[:, 0, :2])))
        enemy_pos_list.append(np.asarray(jax.device_get(state.agents.pos[:, 2, :2])))
        ctrl_yaw_list.append(np.asarray(jax.device_get(state.agents.yaw[:, 0])))
        ctrl_pitch_list.append(np.asarray(jax.device_get(state.agents.pitch[:, 0])))
    ctrl_pos = np.concatenate(ctrl_pos_list, axis=0)
    enemy_pos = np.concatenate(enemy_pos_list, axis=0)
    ctrl_yaw = np.concatenate(ctrl_yaw_list, axis=0)
    ctrl_pitch = np.concatenate(ctrl_pitch_list, axis=0)

    target_yaw = np.rad2deg(np.arctan2(enemy_pos[:, 1] - ctrl_pos[:, 1], enemy_pos[:, 0] - ctrl_pos[:, 0]))
    yaw_err = ((ctrl_yaw - target_yaw + 180.0) % 360.0) - 180.0

    assert float(np.max(np.abs(yaw_err))) > 90.0
    assert float(np.std(ctrl_yaw)) > 50.0
    assert bool(np.any(np.abs(ctrl_pitch) > 60.0))
    assert bool(np.all(np.abs(ctrl_pitch) <= 85.0 + 1e-4))

    with pytest.raises(ValueError, match="off_axis_prob"):
        make_l0_combat_env_from_map_spec(map_spec, off_axis_prob=-0.1)
    with pytest.raises(ValueError, match="occluded_prob"):
        make_l0_combat_env_from_map_spec(map_spec, occluded_prob=1.5)


def test_combat_env_occluded_prob_selects_non_los_engagement_pairs(distant_map_4: MapSpec) -> None:
    """occluded_prob=1.0 prefers non-LOS pairs in engagement_range while occluded_prob=0.0 prefers LOS."""
    base = distant_map_4
    # Add an occluded in-range partner: area 2 at 400u from area 0 with sight_table[0, 2] == False.
    centers = base.tables.area_centers.at[2].set(jnp.asarray([0.0, 400.0, 0.0], dtype=jnp.float32))
    rects = base.tables.area_rects.at[2].set(jnp.asarray([-80.0, 320.0, 80.0, 480.0], dtype=jnp.float32))
    walk_dist = base.tables.walk_dist.at[0, 2].set(400.0).at[2, 0].set(400.0)
    assert base.tables.sight_table is not None
    sight_table = base.tables.sight_table.at[0, 2].set(False).at[2, 0].set(False)
    # Ensure (1, 2) is also out of range or occluded; set dist(1, 2) = 900 so only (0,1) vis and (0,2) occ are in range.
    walk_dist = walk_dist.at[1, 2].set(900.0).at[2, 1].set(900.0)
    tables = base.tables._replace(
        area_centers=centers,
        area_rects=rects,
        walk_dist=walk_dist,
        sight_table=sight_table,
    )
    map_spec = MapSpec(
        map_name="mixed_los_occ",
        tables=tables,
        config=base.config,
        rules=base.rules,
        origin_xy=base.origin_xy,
        cell_size=base.cell_size,
        wall_flags=base.wall_flags,
        cover_flags=base.cover_flags,
        valid_area_count=base.valid_area_count,
        valid_edge_count=base.valid_edge_count,
        valid_door_count=base.valid_door_count,
        valid_breakable_count=base.valid_breakable_count,
    )

    batch_size = 16
    _, reset_occ, _ = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        batch_size=batch_size,
        off_axis_prob=0.0,
        occluded_prob=1.0,
    )
    state_occ, _ = jax.jit(reset_occ)(jax.random.PRNGKey(505), map_spec.tables)
    ctrl_occ = np.asarray(jax.device_get(state_occ.agents.area_idx[:, 0]))
    enemy_occ = np.asarray(jax.device_get(state_occ.agents.area_idx[:, 2]))
    sight_np = np.asarray(jax.device_get(sight_table))
    dist_np = np.asarray(jax.device_get(walk_dist))
    for b in range(batch_size):
        assert not bool(sight_np[ctrl_occ[b], enemy_occ[b]])
        assert 200.0 <= float(dist_np[ctrl_occ[b], enemy_occ[b]]) <= 700.0

    _, reset_vis, _ = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        batch_size=batch_size,
        off_axis_prob=0.0,
        occluded_prob=0.0,
    )
    state_vis, _ = jax.jit(reset_vis)(jax.random.PRNGKey(505), map_spec.tables)
    ctrl_vis = np.asarray(jax.device_get(state_vis.agents.area_idx[:, 0]))
    enemy_vis = np.asarray(jax.device_get(state_vis.agents.area_idx[:, 2]))
    for b in range(batch_size):
        assert bool(sight_np[ctrl_vis[b], enemy_vis[b]])


def test_extreme_pitch_frac_diagnostic_level_vs_floor_or_sky(
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
    distant_map_4: MapSpec,
) -> None:
    """extreme_pitch_frac is ~0.0 for level viewing and >0.5 when staring at the sky or floor."""
    l0_ckpt, _ = tiny_l0_and_l1_checkpoints
    base_pol = load_core_policy(l0_ckpt)
    map_spec = distant_map_4
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=30, seed=606)

    # Idle level agents stay at pitch ~0 deg.
    idle_exam = evaluate_policy_on_map(map_spec, None, cfg=cfg, mode="idle")
    assert idle_exam.extreme_pitch_frac == 0.0

    idle_combat = evaluate_l0_combat_on_map(
        map_spec, None, cfg=cfg, mode="idle", max_ticks=30, off_axis_prob=0.0, occluded_prob=0.0
    )
    assert idle_combat.extreme_pitch_frac == 0.0

    # Construct a deterministic policy that pitches steeply upward (+10 deg/tick) into the sky stop.
    zero_pi_w = jnp.zeros_like(base_pol.params.pi_w)
    sky_pi_b = jnp.zeros_like(base_pol.params.pi_b).at[3].set(jnp.float32(10.0))
    sky_params = base_pol.params._replace(pi_w=zero_pi_w, pi_b=sky_pi_b)
    sky_pol = base_pol.__class__(
        params=sky_params,
        obs_norm=base_pol.obs_norm,
        popart_state=base_pol.popart_state,
        meta=base_pol.meta,
        act_fn=base_pol.act_fn,
    )

    sky_exam = evaluate_policy_on_map(map_spec, sky_pol, cfg=cfg, mode="policy")
    assert sky_exam.extreme_pitch_frac > 0.5

    sky_combat = evaluate_l0_combat_on_map(
        map_spec,
        sky_pol,
        cfg=cfg,
        mode="policy",
        engagement_range=(1000.0, 2500.0),
        max_ticks=30,
        off_axis_prob=0.0,
        occluded_prob=0.0,
    )
    assert sky_combat.extreme_pitch_frac > 0.5


def test_l0_combat_low_ammo_prob_and_long_range_diversity(distant_map_4: MapSpec) -> None:
    """low_ammo_prob sets attacker clip to [0, 4] preserving spare mags; long-range LOS pairs are sampled."""
    base = distant_map_4

    with pytest.raises(ValueError, match="low_ammo_prob"):
        make_l0_combat_env_from_map_spec(base, low_ammo_prob=-0.1)
    with pytest.raises(ValueError, match="low_ammo_prob"):
        make_l0_combat_env_from_map_spec(base, low_ammo_prob=1.5)
    with pytest.raises(ValueError, match="long_range_prob"):
        make_l0_combat_env_from_map_spec(base, long_range_prob=1.2)

    batch_size = 16
    _, reset_low, _ = make_l0_combat_env_from_map_spec(
        base,
        engagement_range=(200.0, 700.0),
        batch_size=batch_size,
        low_ammo_prob=1.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
    )
    _, reset_full, _ = make_l0_combat_env_from_map_spec(
        base,
        engagement_range=(200.0, 700.0),
        batch_size=batch_size,
        low_ammo_prob=0.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
    )
    state_low, _ = jax.jit(reset_low)(jax.random.PRNGKey(701), base.tables)
    state_full, _ = jax.jit(reset_full)(jax.random.PRNGKey(701), base.tables)
    _assert_no_64bit_leaves(state_low)

    ctrl_clip_low = np.asarray(jax.device_get(state_low.agents.weapon.ammo_in_clip[:, 0]))
    ctrl_clip_full = np.asarray(jax.device_get(state_full.agents.weapon.ammo_in_clip[:, 0]))
    enemy_clip_low = np.asarray(jax.device_get(state_low.agents.weapon.ammo_in_clip[:, 2]))
    assert np.all((ctrl_clip_low >= 0) & (ctrl_clip_low <= 4))
    assert len(set(ctrl_clip_low.tolist())) >= 2
    assert np.all(ctrl_clip_full > 4)
    assert np.all(enemy_clip_low == ctrl_clip_full)
    # Spare magazines and reserve remain untouched.
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(state_low.agents.weapon.spare_mags[:, 0])),
        np.asarray(jax.device_get(state_full.agents.weapon.spare_mags[:, 0])),
    )
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(state_low.agents.weapon.ammo_reserve[:, 0])),
        np.asarray(jax.device_get(state_full.agents.weapon.ammo_reserve[:, 0])),
    )

    # Map with both a close (400u) and a long-range (1200u) mutually visible pair.
    area_cap = int(base.tables.area_centers.shape[0])
    walk_dist = jnp.full((area_cap, area_cap), jnp.inf, dtype=jnp.float32)
    walk_dist = walk_dist.at[jnp.arange(area_cap), jnp.arange(area_cap)].set(0.0)
    walk_dist = walk_dist.at[0, 1].set(400.0).at[1, 0].set(400.0)
    walk_dist = walk_dist.at[0, 2].set(1200.0).at[2, 0].set(1200.0)
    walk_dist = walk_dist.at[1, 2].set(800.0).at[2, 1].set(800.0)
    sight_table = jnp.zeros((area_cap, area_cap), dtype=jnp.bool_)
    for i in range(3):
        for j in range(3):
            sight_table = sight_table.at[i, j].set(True)
    long_spec = base._replace(
        tables=base.tables._replace(walk_dist=walk_dist, sight_table=sight_table),
        valid_area_count=3,
    )
    _, reset_long, _ = make_l0_combat_env_from_map_spec(
        long_spec,
        batch_size=16,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        long_range_prob=1.0,
    )
    state_long, _ = jax.jit(reset_long)(jax.random.PRNGKey(702), long_spec.tables)
    ctrl_a = np.asarray(jax.device_get(state_long.agents.area_idx[:, 0]))
    enemy_a = np.asarray(jax.device_get(state_long.agents.area_idx[:, 2]))
    dist_np = np.asarray(jax.device_get(walk_dist))
    for b in range(16):
        assert 900.0 <= float(dist_np[ctrl_a[b], enemy_a[b]]) <= 1600.0

    # Tiny map with only 400u pairs falls back gracefully even with long_range_prob=1.0.
    short_dist = jnp.full((area_cap, area_cap), jnp.inf, dtype=jnp.float32)
    short_dist = short_dist.at[jnp.arange(area_cap), jnp.arange(area_cap)].set(0.0)
    short_dist = short_dist.at[0, 1].set(400.0).at[1, 0].set(400.0)
    tiny_spec = base._replace(
        tables=base.tables._replace(walk_dist=short_dist, sight_table=sight_table),
        valid_area_count=2,
    )
    _, reset_tiny, _ = make_l0_combat_env_from_map_spec(
        tiny_spec,
        batch_size=16,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        long_range_prob=1.0,
    )
    state_tiny, _ = jax.jit(reset_tiny)(jax.random.PRNGKey(703), tiny_spec.tables)
    assert np.all(np.asarray(jax.device_get(state_tiny.agents.alive[:, 0])))


def test_l0_combat_elevated_ledge_tier_and_flat_fallback(distant_map_4: MapSpec) -> None:
    """elevated_prob selects |dz| >= 32u visible pairs when present and falls back cleanly on flat maps."""
    base = distant_map_4

    with pytest.raises(ValueError, match="elevated_prob"):
        make_l0_combat_env_from_map_spec(base, elevated_prob=-0.1)
    with pytest.raises(ValueError, match="elevated_prob"):
        make_l0_combat_env_from_map_spec(base, elevated_prob=1.2)

    area_cap = int(base.tables.area_centers.shape[0])
    # Areas 0 & 1 at z=0 (flat), area 2 at z=+48u (elevated ledge >= 32u), all mutually visible in range.
    centers = base.tables.area_centers.at[0, 2].set(0.0).at[1, 2].set(0.0).at[2, 2].set(48.0)
    walk_dist = jnp.full((area_cap, area_cap), jnp.inf, dtype=jnp.float32)
    walk_dist = walk_dist.at[jnp.arange(area_cap), jnp.arange(area_cap)].set(0.0)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        walk_dist = walk_dist.at[i, j].set(400.0).at[j, i].set(400.0)
    sight_table = jnp.zeros((area_cap, area_cap), dtype=jnp.bool_).at[:3, :3].set(True)
    ledge_spec = base._replace(
        tables=base.tables._replace(area_centers=centers, walk_dist=walk_dist, sight_table=sight_table),
        valid_area_count=3,
    )

    for scatter in (False, True):
        _, reset_elev, _ = make_l0_combat_env_from_map_spec(
            ledge_spec,
            batch_size=16,
            off_axis_prob=0.0,
            occluded_prob=0.0,
            long_range_prob=0.0,
            elevated_prob=1.0,
            scatter_enemies=scatter,
        )
        state_elev, _ = jax.jit(reset_elev)(jax.random.PRNGKey(704 + int(scatter)), ledge_spec.tables)
        ctrl_z = np.asarray(jax.device_get(state_elev.agents.pos[:, 0, 2]))
        enemy_z = np.asarray(jax.device_get(state_elev.agents.pos[:, 2, 2]))
        assert np.all(np.abs(ctrl_z - enemy_z) >= 32.0 - 1e-3)

    # Flat map (all z=0) falls back cleanly to standard visible pairs even with elevated_prob=1.0.
    flat_centers = centers.at[:, 2].set(0.0)
    flat_spec = ledge_spec._replace(tables=ledge_spec.tables._replace(area_centers=flat_centers))
    _, reset_flat, _ = make_l0_combat_env_from_map_spec(
        flat_spec,
        batch_size=16,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        long_range_prob=0.0,
        elevated_prob=1.0,
    )
    state_flat, _ = jax.jit(reset_flat)(jax.random.PRNGKey(706), flat_spec.tables)
    assert np.all(np.asarray(jax.device_get(state_flat.agents.alive[:, 0])))
    assert np.all(np.asarray(jax.device_get(state_flat.agents.alive[:, 2])))


def test_core_exam_metrics_aim_error_and_empty_mag_reload_diagnostics(distant_map_4: MapSpec) -> None:
    """CoreExamMetrics serializes/aggregates aim error and empty-mag reload diagnostics cleanly."""
    m1 = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=0.2,
        kills_per_episode=1.0,
        deaths_per_episode=0.5,
        lives_ratio=2.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=50.0,
        episodes=10,
        aim_yaw_error_deg=10.0,
        aim_pitch_error_deg=4.0,
        empty_mag_reload_frac=0.8,
    )
    m2 = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=0.2,
        kills_per_episode=1.0,
        deaths_per_episode=0.5,
        lives_ratio=2.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=50.0,
        episodes=30,
        aim_yaw_error_deg=30.0,
        aim_pitch_error_deg=12.0,
        empty_mag_reload_frac=0.4,
    )
    d1 = asdict(m1)
    assert d1["aim_yaw_error_deg"] == 10.0
    assert d1["aim_pitch_error_deg"] == 4.0
    assert d1["empty_mag_reload_frac"] == 0.8

    agg = _aggregate_exam_metrics([m1, m2])
    assert np.isclose(agg.aim_yaw_error_deg, 25.0)
    assert np.isclose(agg.aim_pitch_error_deg, 10.0)
    assert np.isclose(agg.empty_mag_reload_frac, 0.5)

    # Evaluate scripted vs idle in L0 combat with low_ammo_prob=1.0.
    map_spec = distant_map_4
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=40, seed=808)
    scripted_m = evaluate_l0_combat_on_map(
        map_spec,
        None,
        cfg=cfg,
        mode="scripted",
        engagement_range=(200.0, 700.0),
        max_ticks=40,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=1.0,
    )
    idle_m = evaluate_l0_combat_on_map(
        map_spec,
        None,
        cfg=cfg,
        mode="idle",
        engagement_range=(200.0, 700.0),
        max_ticks=40,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=1.0,
    )
    assert scripted_m.empty_mag_reload_frac > 0.5
    assert idle_m.empty_mag_reload_frac == 0.0
    assert 0.0 <= scripted_m.aim_yaw_error_deg <= 180.0
    assert 0.0 <= scripted_m.aim_pitch_error_deg <= 180.0
    assert idle_m.aim_yaw_error_deg >= 0.0
    assert idle_m.aim_pitch_error_deg >= 0.0

    # Also verify evaluate_policy_on_map populates finite diagnostics without 64-bit issues.
    exam_m = evaluate_policy_on_map(
        map_spec, None, cfg=CoreExamConfig(episodes_per_map=2, max_ticks=25, seed=809), mode="scripted"
    )
    assert np.isfinite(exam_m.aim_yaw_error_deg)
    assert np.isfinite(exam_m.aim_pitch_error_deg)
    assert 0.0 <= exam_m.empty_mag_reload_frac <= 1.0


def test_combat_env_pitch_stop_prob_initializes_extreme_pitch_and_preserves_default(distant_map_4: MapSpec) -> None:
    """pitch_stop_prob=1.0 initializes controlled pitch to +/-85 deg facing the visible enemy; 0.0 is unchanged."""
    map_spec = distant_map_4

    with pytest.raises(ValueError, match="pitch_stop_prob"):
        make_l0_combat_env_from_map_spec(map_spec, pitch_stop_prob=-0.1)
    with pytest.raises(ValueError, match="pitch_stop_prob"):
        make_l0_combat_env_from_map_spec(map_spec, pitch_stop_prob=1.5)
    with pytest.raises(ValueError, match="pitch_stop_prob"):
        make_l0_combat_env_from_map_spec(map_spec, pitch_stop_prob=float("nan"))

    batch_size = 16
    _, reset_default, _ = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        batch_size=batch_size,
        aim_jitter_deg=1.5,
        enemy_spawn_jitter=8.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
    )
    _, reset_zero, _ = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        batch_size=batch_size,
        aim_jitter_deg=1.5,
        enemy_spawn_jitter=8.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
        pitch_stop_prob=0.0,
    )
    _, reset_stop, _ = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(200.0, 700.0),
        batch_size=batch_size,
        aim_jitter_deg=1.5,
        enemy_spawn_jitter=8.0,
        off_axis_prob=0.5,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
        pitch_stop_prob=1.0,
    )

    key = jax.random.PRNGKey(909)
    state_default, _ = jax.jit(reset_default)(key, map_spec.tables)
    state_zero, _ = jax.jit(reset_zero)(key, map_spec.tables)
    state_stop, _ = jax.jit(reset_stop)(key, map_spec.tables)
    _assert_no_64bit_leaves(state_stop)

    # pitch_stop_prob=0.0 is bit-identical to default behavior (near-level pitch and tick-0 sight).
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(state_default.agents.pitch)),
        np.asarray(jax.device_get(state_zero.agents.pitch)),
    )
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(state_default.agents.yaw)),
        np.asarray(jax.device_get(state_zero.agents.yaw)),
    )
    assert bool(np.all(np.abs(np.asarray(jax.device_get(state_zero.agents.pitch[:, 0]))) < 10.0))
    assert bool(np.all(np.asarray(jax.device_get(state_zero.perception.sight_matrix[:, 0, 2]))))

    # pitch_stop_prob=1.0 places controlled agent at +/-85 deg (both signs), yaw facing enemy, enemy in LOS.
    ctrl_pitch = np.asarray(jax.device_get(state_stop.agents.pitch[:, 0]))
    enemy_pitch = np.asarray(jax.device_get(state_stop.agents.pitch[:, 2]))
    np.testing.assert_allclose(np.abs(ctrl_pitch), 85.0, atol=1e-4)
    assert bool(np.any(ctrl_pitch > 0.0))
    assert bool(np.any(ctrl_pitch < 0.0))
    assert bool(np.all(np.abs(enemy_pitch) < 10.0))

    ctrl_pos = np.asarray(jax.device_get(state_stop.agents.pos[:, 0, :2]))
    enemy_pos = np.asarray(jax.device_get(state_stop.agents.pos[:, 2, :2]))
    ctrl_yaw = np.asarray(jax.device_get(state_stop.agents.yaw[:, 0]))
    target_yaw = np.rad2deg(np.arctan2(enemy_pos[:, 1] - ctrl_pos[:, 1], enemy_pos[:, 0] - ctrl_pos[:, 0]))
    yaw_err = ((ctrl_yaw - target_yaw + 180.0) % 360.0) - 180.0
    assert bool(np.all(np.abs(yaw_err) <= 15.0))

    assert map_spec.tables.sight_table is not None
    sight_np = np.asarray(jax.device_get(map_spec.tables.sight_table))
    ctrl_areas = np.asarray(jax.device_get(state_stop.agents.area_idx[:, 0]))
    enemy_areas = np.asarray(jax.device_get(state_stop.agents.area_idx[:, 2]))
    for b in range(batch_size):
        assert bool(sight_np[ctrl_areas[b], enemy_areas[b]])
    assert bool(np.all(np.asarray(jax.device_get(state_stop.perception.sight_matrix[:, 2, 0]))))


def test_no_vis_extreme_pitch_frac_diagnostic_and_aggregation(
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
    distant_map_4: MapSpec,
) -> None:
    """CoreExamMetrics.no_vis_extreme_pitch_frac is computed in [0, 1] and aggregated by episode count."""
    m1 = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=0.1,
        kills_per_episode=1.0,
        deaths_per_episode=0.5,
        lives_ratio=2.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=50.0,
        episodes=10,
        extreme_pitch_frac=0.4,
        no_vis_extreme_pitch_frac=0.2,
    )
    m2 = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=0.1,
        kills_per_episode=1.0,
        deaths_per_episode=0.5,
        lives_ratio=2.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=50.0,
        episodes=30,
        extreme_pitch_frac=0.8,
        no_vis_extreme_pitch_frac=0.6,
    )
    assert asdict(m1)["no_vis_extreme_pitch_frac"] == 0.2
    agg = _aggregate_exam_metrics([m1, m2])
    assert np.isclose(agg.no_vis_extreme_pitch_frac, 0.5)
    assert np.isclose(agg.extreme_pitch_frac, 0.7)

    l0_ckpt, _ = tiny_l0_and_l1_checkpoints
    base_pol = load_core_policy(l0_ckpt)
    zero_pi_w = jnp.zeros_like(base_pol.params.pi_w)
    sky_pi_b = jnp.zeros_like(base_pol.params.pi_b).at[3].set(jnp.float32(10.0))
    sky_pol = base_pol.__class__(
        params=base_pol.params._replace(pi_w=zero_pi_w, pi_b=sky_pi_b),
        obs_norm=base_pol.obs_norm,
        popart_state=base_pol.popart_state,
        meta=base_pol.meta,
        act_fn=base_pol.act_fn,
    )

    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=30, seed=606)
    idle_exam = evaluate_policy_on_map(distant_map_4, None, cfg=cfg, mode="idle")
    assert idle_exam.no_vis_extreme_pitch_frac == 0.0

    sky_exam = evaluate_policy_on_map(distant_map_4, sky_pol, cfg=cfg, mode="policy")
    assert 0.5 < sky_exam.no_vis_extreme_pitch_frac <= 1.0

    with jax.disable_jit():
        idle_stop_combat = evaluate_l0_combat_on_map(
            distant_map_4,
            None,
            cfg=CoreExamConfig(episodes_per_map=2, max_ticks=4, seed=606),
            mode="idle",
            engagement_range=(200.0, 700.0),
            max_ticks=4,
            off_axis_prob=0.0,
            occluded_prob=0.0,
            pitch_stop_prob=1.0,
        )
    assert 0.0 <= idle_stop_combat.no_vis_extreme_pitch_frac <= 1.0
    assert np.isclose(idle_stop_combat.no_vis_extreme_pitch_frac, 1.0, atol=1e-5)
    assert np.isclose(idle_stop_combat.extreme_pitch_frac, 1.0, atol=1e-5)


def test_fire_reload_and_no_vis_pitch_helpers_and_aggregation(distant_map_4: MapSpec) -> None:
    """Verify serialization, episode-weighted aggregation, pitch median, and loaded-reload flags."""
    m1 = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=0.0,
        kills_per_episode=1.0,
        deaths_per_episode=0.5,
        lives_ratio=2.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=50.0,
        episodes=10,
        fire_order_frac=0.2,
        no_vis_fire_frac=0.8,
        loaded_reload_frac=0.1,
        no_vis_median_pitch_deg=-20.0,
    )
    m2 = CoreExamMetrics(
        win_rate=0.5,
        mean_reward=0.0,
        kills_per_episode=1.0,
        deaths_per_episode=0.5,
        lives_ratio=2.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=50.0,
        episodes=30,
        fire_order_frac=0.6,
        no_vis_fire_frac=0.4,
        loaded_reload_frac=0.5,
        no_vis_median_pitch_deg=20.0,
    )
    d1 = asdict(m1)
    assert d1["fire_order_frac"] == 0.2
    assert d1["no_vis_fire_frac"] == 0.8
    assert d1["loaded_reload_frac"] == 0.1
    assert d1["no_vis_median_pitch_deg"] == -20.0
    agg = _aggregate_exam_metrics([m1, m2])
    assert np.isclose(agg.fire_order_frac, 0.5)
    assert np.isclose(agg.no_vis_fire_frac, 0.5)
    assert np.isclose(agg.loaded_reload_frac, 0.4)
    assert np.isclose(agg.no_vis_median_pitch_deg, 10.0)

    empty_hist = np.zeros((2, 181), dtype=np.int32)
    assert _median_pitch_from_hist(empty_hist) == 0.0
    odd_hist = np.asarray(
        jax.device_get(
            _no_vis_pitch_hist_increment(
                jnp.asarray([[-25.0, -25.0, 40.0]], dtype=jnp.float32),
                jnp.asarray([[True, True, True]], dtype=jnp.bool_),
            )
        )
    )
    assert np.isclose(_median_pitch_from_hist(odd_hist), -25.0)
    even_hist = np.asarray(
        jax.device_get(
            _no_vis_pitch_hist_increment(
                jnp.asarray([[-30.0, 50.0]], dtype=jnp.float32),
                jnp.asarray([[True, True]], dtype=jnp.bool_),
            )
        )
    )
    assert np.isclose(_median_pitch_from_hist(even_hist), 10.0)

    state0, _ = sim_reset(jax.random.PRNGKey(123), distant_map_4.tables, distant_map_4.config, batch_size=2)
    base_act = idle_sim_action(2, distant_map_4.config.caps.agents)
    reload_act = base_act._replace(combat=base_act.combat._replace(reload=jnp.ones_like(base_act.combat.reload)))
    loaded_state = state0._replace(
        agents=state0.agents._replace(
            weapon=state0.agents.weapon._replace(
                ammo_in_clip=jnp.full_like(state0.agents.weapon.ammo_in_clip, jnp.int16(15)),
                reload_kind=jnp.full_like(state0.agents.weapon.reload_kind, jnp.int8(RELOAD_NONE)),
            )
        )
    )
    empty_state = loaded_state._replace(
        agents=loaded_state.agents._replace(
            weapon=loaded_state.agents.weapon._replace(
                ammo_in_clip=jnp.zeros_like(loaded_state.agents.weapon.ammo_in_clip),
            )
        )
    )
    reloading_state = loaded_state._replace(
        agents=loaded_state.agents._replace(
            weapon=loaded_state.agents.weapon._replace(
                reload_kind=jnp.full_like(loaded_state.agents.weapon.reload_kind, jnp.int8(RELOAD_TACTICAL)),
            )
        )
    )
    assert bool(np.all(np.asarray(jax.device_get(_loaded_reload_flags(loaded_state, reload_act)))[:, 0]))
    assert not bool(np.any(np.asarray(jax.device_get(_loaded_reload_flags(empty_state, reload_act)))))
    assert not bool(np.any(np.asarray(jax.device_get(_loaded_reload_flags(reloading_state, reload_act)))))
    assert not bool(np.any(np.asarray(jax.device_get(_loaded_reload_flags(loaded_state, base_act)))))


def test_fire_reload_and_no_vis_pitch_rollout_diagnostics(
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
    distant_map_4: MapSpec,
) -> None:
    """Verify blind vs visible fire, loaded reload, and signed no-vis pitch median in team and L0 combat exams."""
    l0_ckpt, _ = tiny_l0_and_l1_checkpoints
    base_pol = load_core_policy(l0_ckpt)
    zero_pi_w = jnp.zeros_like(base_pol.params.pi_w)

    def _const_action_policy(action_idx: int, bias: float) -> Any:
        pi_b = jnp.zeros_like(base_pol.params.pi_b).at[action_idx].set(jnp.float32(bias))
        return base_pol.__class__(
            params=base_pol.params._replace(pi_w=zero_pi_w, pi_b=pi_b),
            obs_norm=base_pol.obs_norm,
            popart_state=base_pol.popart_state,
            meta=base_pol.meta,
            act_fn=base_pol.act_fn,
        )

    fire_pol = _const_action_policy(9, 10.0)
    reload_pol = _const_action_policy(10, 10.0)
    pitch_up_pol = _const_action_policy(3, 10.0)
    pitch_down_pol = _const_action_policy(3, -10.0)

    # Team exam on distant_map_4 (no enemy visible at spawn):
    cfg_short = CoreExamConfig(episodes_per_map=2, max_ticks=15, seed=707)
    idle_team = evaluate_policy_on_map(distant_map_4, None, cfg=cfg_short, mode="idle")
    assert idle_team.fire_order_frac == 0.0
    assert idle_team.no_vis_fire_frac == 0.0
    assert idle_team.loaded_reload_frac == 0.0
    assert abs(idle_team.no_vis_median_pitch_deg) <= 1.0

    fire_team = evaluate_policy_on_map(distant_map_4, fire_pol, cfg=cfg_short, mode="policy")
    assert np.isclose(fire_team.fire_order_frac, 1.0, atol=1e-5)
    assert np.isclose(fire_team.no_vis_fire_frac, 1.0, atol=1e-5)

    reload_team = evaluate_policy_on_map(
        distant_map_4,
        reload_pol,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=1, seed=707),
        mode="policy",
    )
    assert np.isclose(reload_team.loaded_reload_frac, 1.0, atol=1e-5)

    up_team = evaluate_policy_on_map(distant_map_4, pitch_up_pol, cfg=cfg_short, mode="policy")
    down_team = evaluate_policy_on_map(distant_map_4, pitch_down_pol, cfg=cfg_short, mode="policy")
    assert up_team.no_vis_median_pitch_deg > 20.0
    assert down_team.no_vis_median_pitch_deg < -20.0

    # L0 1v1 combat exam: visible fire has no_vis_fire_frac == 0.0; occluded pitch-up/down have +/- median pitch.
    fire_vis_combat = evaluate_l0_combat_on_map(
        distant_map_4,
        fire_pol,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=2, seed=708),
        mode="policy",
        engagement_range=(200.0, 700.0),
        max_ticks=2,
        aim_jitter_deg=0.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
    )
    assert np.isclose(fire_vis_combat.fire_order_frac, 1.0, atol=1e-5)
    assert np.isclose(fire_vis_combat.no_vis_fire_frac, 0.0, atol=1e-5)

    reload_combat = evaluate_l0_combat_on_map(
        distant_map_4,
        reload_pol,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=1, seed=708),
        mode="policy",
        engagement_range=(200.0, 700.0),
        max_ticks=1,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
    )
    assert np.isclose(reload_combat.loaded_reload_frac, 1.0, atol=1e-5)

    up_combat = evaluate_l0_combat_on_map(
        distant_map_4,
        pitch_up_pol,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=10, seed=709),
        mode="policy",
        engagement_range=(200.0, 1000.0),
        max_ticks=10,
        off_axis_prob=0.0,
        occluded_prob=1.0,
        low_ammo_prob=0.0,
    )
    down_combat = evaluate_l0_combat_on_map(
        distant_map_4,
        pitch_down_pol,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=10, seed=709),
        mode="policy",
        engagement_range=(200.0, 1000.0),
        max_ticks=10,
        off_axis_prob=0.0,
        occluded_prob=1.0,
        low_ammo_prob=0.0,
    )
    assert up_combat.no_vis_median_pitch_deg > 10.0
    assert down_combat.no_vis_median_pitch_deg < -10.0


def test_l0_ammo_tactical_reload_and_dry_fire_shaping(distant_map_4: MapSpec) -> None:
    """Verify per-round cost, tactical reload start cost, dry-fire penalty, and removed empty-reload bonus."""
    # 1. Direct helper checks across 8 synthetic lanes covering every transition case.
    base, _ = sim_reset(jax.random.PRNGKey(11), distant_map_4.tables, distant_map_4.config, batch_size=8)
    alive_all = jnp.ones_like(base.agents.alive)
    base_w = base.agents.weapon._replace(
        ammo_in_clip=jnp.full_like(base.agents.weapon.ammo_in_clip, jnp.int16(30)),
        ammo_reserve=jnp.full_like(base.agents.weapon.ammo_reserve, jnp.int16(60)),
        slot=jnp.zeros_like(base.agents.weapon.slot),
        reload_kind=jnp.full_like(base.agents.weapon.reload_kind, jnp.int8(RELOAD_NONE)),
    )
    # Lane 0: fires 1 round (30 -> 29, RELOAD_NONE -> RELOAD_NONE) => _SHOT_FIRED_COST
    # Lane 1: tactical reload starts with rounds left (20 -> 20, NONE -> TACTICAL) => _TACTICAL_RELOAD_START_COST
    # Lane 2: tactical reload continues (20 -> 20, TACTICAL -> TACTICAL) => 0.0
    # Lane 3: dry reload starts (0 -> 0, NONE -> DRY) => 0.0
    # Lane 4: empty reload completes (0 -> 30, DRY -> NONE) => 0.0 (bonus removed)
    # Lane 5: dry-fire empty clip with spare mags => _DRY_FIRE_PENALTY
    # Lane 6: tactical mag-swap completion to smaller spare mag (15 -> 10, TACTICAL -> NONE) => 0.0 (not fired)
    # Lane 7: slot switch with smaller clip in new slot (30 -> 15, slot 0 -> 1) => 0.0 (not fired)
    prev_clip = base_w.ammo_in_clip.at[:, 0].set(jnp.asarray([30, 20, 20, 0, 0, 0, 15, 30], dtype=jnp.int16))
    next_clip = base_w.ammo_in_clip.at[:, 0].set(jnp.asarray([29, 20, 20, 0, 30, 0, 10, 15], dtype=jnp.int16))
    prev_rk = base_w.reload_kind.at[:, 0].set(
        jnp.asarray(
            [
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_TACTICAL,
                RELOAD_NONE,
                RELOAD_DRY,
                RELOAD_NONE,
                RELOAD_TACTICAL,
                RELOAD_NONE,
            ],
            dtype=jnp.int8,
        )
    )
    next_rk = base_w.reload_kind.at[:, 0].set(
        jnp.asarray(
            [
                RELOAD_NONE,
                RELOAD_TACTICAL,
                RELOAD_TACTICAL,
                RELOAD_DRY,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
            ],
            dtype=jnp.int8,
        )
    )
    next_slot = base_w.slot.at[7, 0].set(jnp.int8(1))
    prev_state = base._replace(
        agents=base.agents._replace(
            alive=alive_all, weapon=base_w._replace(ammo_in_clip=prev_clip, reload_kind=prev_rk)
        )
    )
    next_state = base._replace(
        agents=base.agents._replace(
            alive=alive_all,
            weapon=base_w._replace(ammo_in_clip=next_clip, reload_kind=next_rk, slot=next_slot),
        )
    )
    act = jnp.zeros((8, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, 9].set(1.0).at[5, 9].set(1.0)
    rew = np.asarray(
        jax.device_get(_empty_reload_and_dry_fire_shaping(prev_state, next_state, act, controlled_agent=0)),
        dtype=np.float32,
    )
    expected = np.asarray(
        [
            _SHOT_FIRED_COST,
            _TACTICAL_RELOAD_START_COST,
            0.0,
            0.0,
            0.0,
            _DRY_FIRE_PENALTY + _EMPTY_GUN_IDLE_COST,
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(rew, expected, atol=1e-6)

    # 2. End-to-end L0 combat env checks:
    #    - Per-round fired cost is identical with enemy visible vs not visible.
    #    - Full-mag no-op reload order incurs 0.0 cost.
    #    - Tactical reload after firing 1 round incurs _TACTICAL_RELOAD_START_COST only on the start tick.
    #    - Dry reload from empty incurs 0.0 cost on start and 0.0 bonus on completion.
    _, reset_env, step_env = make_l0_combat_env_from_map_spec(
        distant_map_4,
        engagement_range=(200.0, 700.0),
        max_ticks=120,
        batch_size=2,
        auto_reset=False,
        npc_policy=_idle_npc_policy,
        aim_jitter_deg=0.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
    )
    state0, _ = jax.jit(reset_env)(jax.random.PRNGKey(21), distant_map_4.tables)
    # Turn lane 0 90 deg away (enemy still in sight_matrix but shot misses -> 0 damage)
    # and clear sight_matrix on lane 1 (no enemy visible) so we compare visible vs non-visible fire cleanly.
    miss_yaw = state0.agents.yaw.at[:, 0].add(jnp.float32(90.0))
    sight_no_vis = state0.perception.sight_matrix.at[1, 0, :].set(False)
    state_vis_split = state0._replace(
        agents=state0.agents._replace(yaw=miss_yaw),
        perception=state0.perception._replace(sight_matrix=sight_no_vis),
    )
    fire_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, 9].set(1.0)
    reload_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, 10].set(1.0)
    jitted_step = jax.jit(step_env)

    # Full-mag reload order does nothing on a closed-bolt full mag? Check clip == max_capacity first:
    full_clip_cap = int(np.asarray(jax.device_get(state0.agents.weapon.ammo_in_clip[0, 0])))
    state_topped = state_vis_split._replace(
        agents=state_vis_split.agents._replace(
            weapon=state_vis_split.agents.weapon._replace(
                ammo_in_clip=jnp.full_like(state_vis_split.agents.weapon.ammo_in_clip, jnp.int16(full_clip_cap + 1))
            )
        )
    )
    after_noop_reload, out_noop = jitted_step(jax.random.PRNGKey(22), state_topped, reload_act, distant_map_4.tables)
    assert np.all(np.asarray(jax.device_get(after_noop_reload.agents.weapon.reload_kind[:, 0])) == RELOAD_NONE)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_noop.reward)), 0.0, atol=1e-6)

    # Firing 1 round costs _SHOT_FIRED_COST identically on lane 0 (enemy visible) and lane 1 (no enemy visible).
    after_fire, out_fire = jitted_step(jax.random.PRNGKey(23), state_vis_split, fire_act, distant_map_4.tables)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_fire.info["damage_dealt"][:, 0])), 0.0, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(jax.device_get(out_fire.reward)),
        np.full((2,), _SHOT_FIRED_COST, dtype=np.float32),
        atol=1e-6,
    )

    # Tactical reload start on partially spent mag costs _TACTICAL_RELOAD_START_COST on start tick, 0.0 on next tick.
    after_tac_start, out_tac_start = jitted_step(jax.random.PRNGKey(24), after_fire, reload_act, distant_map_4.tables)
    assert np.all(np.asarray(jax.device_get(after_tac_start.agents.weapon.reload_kind[:, 0])) == RELOAD_TACTICAL)
    np.testing.assert_allclose(
        np.asarray(jax.device_get(out_tac_start.reward)),
        np.full((2,), _TACTICAL_RELOAD_START_COST, dtype=np.float32),
        atol=1e-6,
    )
    after_tac_cont, out_tac_cont = jitted_step(
        jax.random.PRNGKey(25), after_tac_start, reload_act, distant_map_4.tables
    )
    assert np.all(np.asarray(jax.device_get(after_tac_cont.agents.weapon.reload_kind[:, 0])) == RELOAD_TACTICAL)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_tac_cont.reward)), 0.0, atol=1e-6)

    # Dry reload from empty clip costs 0.0 on start tick.
    state_empty = state_vis_split._replace(
        agents=state_vis_split.agents._replace(
            weapon=state_vis_split.agents.weapon._replace(
                ammo_in_clip=jnp.zeros_like(state_vis_split.agents.weapon.ammo_in_clip)
            )
        )
    )
    after_dry_start, out_dry_start = jitted_step(jax.random.PRNGKey(26), state_empty, reload_act, distant_map_4.tables)
    assert np.all(np.asarray(jax.device_get(after_dry_start.agents.weapon.reload_kind[:, 0])) == RELOAD_DRY)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_dry_start.reward)), 0.0, atol=1e-6)


def test_l0_empty_gun_idle_tactical_reload_friendly_fire_and_empty_grenade_costs(distant_map_4: MapSpec) -> None:
    """Verify neutral empty-gun idle cost, tactical reload -0.05, friendly-fire penalty, and empty grenade cost."""
    assert float(_TACTICAL_RELOAD_START_COST) == pytest.approx(-0.05)
    assert float(_EMPTY_GUN_IDLE_COST) == pytest.approx(-0.005)
    assert float(_EMPTY_GRENADE_ORDER_COST) == pytest.approx(-0.02)

    base, _ = sim_reset(jax.random.PRNGKey(31), distant_map_4.tables, distant_map_4.config, batch_size=8)
    alive_all = jnp.ones_like(base.agents.alive)
    base_w = base.agents.weapon._replace(
        ammo_in_clip=jnp.zeros_like(base.agents.weapon.ammo_in_clip),
        ammo_reserve=jnp.zeros_like(base.agents.weapon.ammo_reserve),
        spare_mags=jnp.zeros_like(base.agents.weapon.spare_mags),
        other_slot_clip=jnp.zeros_like(base.agents.weapon.other_slot_clip),
        slot=jnp.zeros_like(base.agents.weapon.slot),
        reload_kind=jnp.full_like(base.agents.weapon.reload_kind, jnp.int8(RELOAD_NONE)),
        draw_timer=jnp.zeros_like(base.agents.weapon.draw_timer),
    )
    # Lane 0: empty clip, idle, has reserve ammo -> _EMPTY_GUN_IDLE_COST
    # Lane 1: empty clip, idle, no reserve but other_slot_clip > 0 -> _EMPTY_GUN_IDLE_COST
    # Lane 2: empty clip, idle, no reserve and other_slot_clip == 0 -> 0.0 (no way to shoot)
    # Lane 3: empty clip, starts dry reload (NONE -> DRY) -> 0.0 immediately
    # Lane 4: empty clip, swaps to loaded secondary (slot 0 -> 1, draw_timer > 0) -> 0.0 immediately
    # Lane 5: empty clip, still drawing weapon (draw_timer > 0) -> 0.0
    # Lane 6: loaded clip, frag_stock == 0, orders frag throw (act[:, 12] = 1.0) -> _EMPTY_GRENADE_ORDER_COST
    # Lane 7: loaded clip, frag_stock == 1, orders frag throw (act[:, 12] = 1.0) -> 0.0
    prev_clip = base_w.ammo_in_clip.at[6:8, 0].set(jnp.int16(30))
    next_clip = prev_clip.at[4, 0].set(jnp.int16(15))
    reserve = base_w.ammo_reserve.at[0, 0].set(jnp.int16(30)).at[3, 0].set(jnp.int16(30)).at[5, 0].set(jnp.int16(30))
    other_clip = base_w.other_slot_clip.at[1, 0].set(jnp.int16(15)).at[4, 0].set(jnp.int16(15))
    next_rk = base_w.reload_kind.at[3, 0].set(jnp.int8(RELOAD_DRY))
    next_slot = base_w.slot.at[4, 0].set(jnp.int8(1))
    next_draw = base_w.draw_timer.at[4, 0].set(jnp.float32(0.5)).at[5, 0].set(jnp.float32(0.2))
    frag_stock = jnp.zeros_like(base.agents.frag_stock).at[7, 0].set(jnp.int16(1))

    prev_state = base._replace(
        agents=base.agents._replace(
            alive=alive_all,
            frag_stock=frag_stock,
            weapon=base_w._replace(ammo_in_clip=prev_clip, ammo_reserve=reserve, other_slot_clip=other_clip),
        )
    )
    next_state = base._replace(
        agents=base.agents._replace(
            alive=alive_all,
            frag_stock=frag_stock,
            weapon=base_w._replace(
                ammo_in_clip=next_clip,
                ammo_reserve=reserve,
                other_slot_clip=other_clip,
                reload_kind=next_rk,
                slot=next_slot,
                draw_timer=next_draw,
            ),
        )
    )
    act = jnp.zeros((8, FLAT_ACTION_DIM), dtype=jnp.float32).at[6:8, 12].set(1.0)
    rew = np.asarray(
        jax.device_get(_empty_reload_and_dry_fire_shaping(prev_state, next_state, act, controlled_agent=0)),
        dtype=np.float32,
    )
    expected = np.asarray(
        [
            _EMPTY_GUN_IDLE_COST,
            _EMPTY_GUN_IDLE_COST,
            0.0,
            0.0,
            0.0,
            0.0,
            _EMPTY_GRENADE_ORDER_COST,
            0.0,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(rew, expected, atol=1e-6)

    # Friendly-fire penalty in _compute_duel_step_outcome: -0.01 * team_damage - 0.5 * team_kills.
    ff_base, _ = sim_reset(jax.random.PRNGKey(32), distant_map_4.tables, distant_map_4.config, batch_size=1)
    n_agents = int(ff_base.agents.alive.shape[1])
    team_arr = jnp.full((1, n_agents), jnp.int8(TEAM_INSURGENT), dtype=jnp.int8).at[0, 0].set(jnp.int8(TEAM_SECURITY))
    ff_state = ff_base._replace(
        agents=ff_base.agents._replace(
            alive=jnp.ones((1, n_agents), dtype=jnp.bool_),
            active_mask=jnp.ones((1, n_agents), dtype=jnp.bool_),
            team=team_arr,
        )
    )
    dummy_out = make_step_out(
        obs=jnp.zeros((1, n_agents, 1), dtype=jnp.float32),
        reward=jnp.zeros((1, n_agents), dtype=jnp.float32),
        terminated=jnp.zeros((1,), dtype=jnp.bool_),
        truncated=jnp.zeros((1,), dtype=jnp.bool_),
        info={
            "damage_dealt": jnp.zeros((1, n_agents), dtype=jnp.float32),
            "kills": jnp.zeros((1, n_agents), dtype=jnp.int32),
            "deaths": jnp.zeros((1, n_agents), dtype=jnp.int32),
            "team_damage": jnp.zeros((1, n_agents), dtype=jnp.float32).at[0, 0].set(jnp.float32(40.0)),
            "team_kills": jnp.zeros((1, n_agents), dtype=jnp.int32).at[0, 0].set(jnp.int32(1)),
        },
    )
    duel_out = _compute_duel_step_outcome(
        ff_state,
        ff_state,
        dummy_out,
        controlled_agent=0,
        damage_reward_scale=0.01,
        kill_reward=1.0,
        death_penalty=-0.25,
    )
    np.testing.assert_allclose(
        np.asarray(jax.device_get(duel_out.shaped_reward)), [-0.01 * 40.0 - 0.5 * 1.0], atol=1e-6
    )

    # End-to-end L0 combat env: idling with empty clip costs -0.005, while reload and swap both immediately yield 0.0.
    _, reset_env, step_env = make_l0_combat_env_from_map_spec(
        distant_map_4,
        engagement_range=(200.0, 700.0),
        max_ticks=120,
        batch_size=2,
        auto_reset=False,
        npc_policy=_idle_npc_policy,
        aim_jitter_deg=0.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
    )
    s0, _ = jax.jit(reset_env)(jax.random.PRNGKey(33), distant_map_4.tables)
    w0 = s0.agents.weapon._replace(
        ammo_in_clip=jnp.zeros_like(s0.agents.weapon.ammo_in_clip),
        other_slot_clip=jnp.full_like(s0.agents.weapon.other_slot_clip, jnp.int16(15)),
        other_slot_weapon_id=jnp.zeros_like(s0.agents.weapon.other_slot_weapon_id),
    )
    s_empty = s0._replace(agents=s0.agents._replace(weapon=w0))
    jitted_step = jax.jit(step_env)
    # Pair 1: Lane 0 idle, Lane 1 reload (idx 10 = 1.0).
    e2e_act_reload = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[1, 10].set(1.0)
    s1_r, out1_r = jitted_step(jax.random.PRNGKey(34), s_empty, e2e_act_reload, distant_map_4.tables)
    assert int(np.asarray(jax.device_get(s1_r.agents.weapon.reload_kind[1, 0]))) == RELOAD_DRY
    np.testing.assert_allclose(
        np.asarray(jax.device_get(out1_r.reward)),
        [_EMPTY_GUN_IDLE_COST, 0.0],
        atol=1e-6,
    )
    # Pair 2: Lane 0 idle, Lane 1 switch to secondary (4-way choice 2 -> idx 16 = 1.0).
    e2e_act_swap = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[1, 16].set(1.0)
    s1_s, out1_s = jitted_step(jax.random.PRNGKey(35), s_empty, e2e_act_swap, distant_map_4.tables)
    assert int(np.asarray(jax.device_get(s1_s.agents.weapon.slot[1, 0]))) == 1
    np.testing.assert_allclose(
        np.asarray(jax.device_get(out1_s.reward)),
        [_EMPTY_GUN_IDLE_COST, 0.0],
        atol=1e-6,
    )


def test_exam_metrics_tracks_frags_thrown_per_episode(default_map_4: MapSpec) -> None:
    """CoreExamMetrics summarizes and episode-weight-averages frags_thrown_per_episode."""
    zeros = jnp.zeros((2,), dtype=jnp.float32)
    batch_out = _ExamBatchOut(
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
        frags_thrown=jnp.asarray([2.0, 1.0], dtype=jnp.float32),
    )
    m1 = _metrics_from_batch_out(batch_out, episodes=2)
    assert m1.frags_thrown_per_episode == pytest.approx(1.5)
    m2 = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=0.0,
        kills_per_episode=0.0,
        deaths_per_episode=0.0,
        lives_ratio=0.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=0.0,
        episodes=6,
        frags_thrown_per_episode=0.5,
    )
    agg = _aggregate_exam_metrics([m1, m2])
    assert agg.frags_thrown_per_episode == pytest.approx((1.5 * 2 + 0.5 * 6) / 8)

    # End-to-end idle exam throws zero frags.
    idle_m = evaluate_policy_on_map(
        default_map_4,
        None,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=20, seed=5),
        mode="idle",
    )
    assert idle_m.frags_thrown_per_episode == pytest.approx(0.0)


def test_l0_empty_gun_idle_knife_loophole_closed() -> None:
    """Empty-gun idle is charged by gun state, closing the knife loophole while keeping loaded pistol/primary free."""
    n_lanes = 10
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(37), batch_size=n_lanes, caps=caps)
    alive_all = jnp.ones((n_lanes, 2), dtype=jnp.bool_)
    base_w = base.agents.weapon._replace(
        weapon_id=jnp.zeros((n_lanes, 2), dtype=jnp.int32),
        other_slot_weapon_id=jnp.ones((n_lanes, 2), dtype=jnp.int32),
        ammo_in_clip=jnp.zeros((n_lanes, 2), dtype=jnp.int16),
        ammo_reserve=jnp.zeros((n_lanes, 2), dtype=jnp.int16),
        spare_mags=jnp.zeros_like(base.agents.weapon.spare_mags),
        other_slot_clip=jnp.zeros((n_lanes, 2), dtype=jnp.int16),
        other_slot_reserve=jnp.zeros((n_lanes, 2), dtype=jnp.int16),
        other_slot_spare_mags=jnp.zeros_like(base.agents.weapon.other_slot_spare_mags),
        slot=jnp.full((n_lanes, 2), jnp.int8(WEAPON_SLOT_PRIMARY), dtype=jnp.int8),
        reload_kind=jnp.full((n_lanes, 2), jnp.int8(RELOAD_NONE), dtype=jnp.int8),
        draw_timer=jnp.zeros((n_lanes, 2), dtype=jnp.float32),
    )
    # 0: Holding loaded primary (slot=PRIMARY, clip=30, reserve=60) -> 0.0
    # 1: Holding loaded secondary/pistol while stowed primary is empty with spare -> 0.0
    # 2: Holding empty primary with spare ammo -> _EMPTY_GUN_IDLE_COST
    # 3: Holding empty secondary with spare ammo -> _EMPTY_GUN_IDLE_COST
    # 4: Holding knife while stowed primary is empty with spare ammo -> _EMPTY_GUN_IDLE_COST
    # 5: Switching empty primary -> knife (draw_timer > 0) -> _EMPTY_GUN_IDLE_COST immediately
    # 6: Holding knife while stowed primary is empty (no spare), secondary is loaded -> _EMPTY_GUN_IDLE_COST
    # 7: Holding knife while both guns empty, secondary has spare ammo -> _EMPTY_GUN_IDLE_COST
    # 8: Holding knife while both guns empty and NO spare ammo anywhere -> 0.0
    # 9: Holding knife while stowed primary is LOADED (clip=30) -> 0.0
    prev_slot = jnp.asarray(
        [
            WEAPON_SLOT_PRIMARY,
            WEAPON_SLOT_SECONDARY,
            WEAPON_SLOT_PRIMARY,
            WEAPON_SLOT_SECONDARY,
            WEAPON_SLOT_KNIFE,
            WEAPON_SLOT_PRIMARY,
            WEAPON_SLOT_KNIFE,
            WEAPON_SLOT_KNIFE,
            WEAPON_SLOT_KNIFE,
            WEAPON_SLOT_KNIFE,
        ],
        dtype=jnp.int8,
    )
    next_slot = prev_slot.at[5].set(jnp.int8(WEAPON_SLOT_KNIFE))
    clip = jnp.asarray([30, 15, 0, 0, 0, 0, 0, 0, 0, 30], dtype=jnp.int16)
    reserve = jnp.asarray([60, 15, 30, 15, 30, 30, 0, 0, 0, 60], dtype=jnp.int16)
    other_clip = jnp.asarray([15, 0, 0, 0, 0, 0, 15, 0, 0, 15], dtype=jnp.int16)
    other_reserve = jnp.asarray([15, 60, 0, 0, 0, 0, 0, 15, 0, 15], dtype=jnp.int16)
    next_draw = jnp.zeros((n_lanes,), dtype=jnp.float32).at[5].set(jnp.float32(0.4))

    prev_state = base._replace(
        agents=base.agents._replace(
            alive=alive_all,
            weapon=base_w._replace(
                slot=base_w.slot.at[:, 0].set(prev_slot),
                ammo_in_clip=base_w.ammo_in_clip.at[:, 0].set(clip),
                ammo_reserve=base_w.ammo_reserve.at[:, 0].set(reserve),
                other_slot_clip=base_w.other_slot_clip.at[:, 0].set(other_clip),
                other_slot_reserve=base_w.other_slot_reserve.at[:, 0].set(other_reserve),
            ),
        )
    )
    next_state = prev_state._replace(
        agents=prev_state.agents._replace(
            weapon=prev_state.agents.weapon._replace(
                slot=base_w.slot.at[:, 0].set(next_slot),
                draw_timer=base_w.draw_timer.at[:, 0].set(next_draw),
            )
        )
    )
    act = jnp.zeros((n_lanes, FLAT_ACTION_DIM), dtype=jnp.float32)
    rew = np.asarray(
        jax.device_get(_empty_reload_and_dry_fire_shaping(prev_state, next_state, act, controlled_agent=0)),
        dtype=np.float32,
    )
    c = float(_EMPTY_GUN_IDLE_COST)
    expected = np.asarray([0.0, 0.0, c, c, c, c, c, c, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(rew, expected, atol=1e-6)
