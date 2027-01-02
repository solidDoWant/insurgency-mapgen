"""Focused unit tests for the outcome-based asymmetric multi-threat L0 exam."""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._movement_constants import wrap_yaw
from mapgen.sim.core.ballistics import BallisticsTables
from mapgen.sim.core.checkpoint import load_core_policy
from mapgen.sim.core.exams import (
    MULTI_THREAT_MATCHUPS,
    MULTI_THREAT_MAX_AGENTS,
    L0MultiThreatMetrics,
    evaluate_l0_multi_threat_exam,
    evaluate_l0_multi_threat_on_map,
)
from mapgen.sim.core.exams_l0_multi_threat import (
    _reset_multi_threat_scenarios,
    _weapon_class_masks,
)
from mapgen.sim.core.explosives import ORD_GL_40MM, ORD_ROCKET
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.map_bridge_weapons import (
    _build_ballistics_from_weapon_stats,
    default_game_weapon_stats_doc,
)
from mapgen.sim.core.state import TEAM_NONE, UNDERBARREL_M203_HE, SimState
from mapgen.sim.core.step_obs import agent_enemy_weapon_props
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    default_training_map_spec,
    train_level0_core,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPTS_DIR = REPO_ROOT / "scripts" / "train"


def _load_common_module() -> ModuleType:
    """Load ``scripts/train/_common.py`` directly for exams.json entry tests."""
    path = TRAIN_SCRIPTS_DIR / "_common.py"
    spec = importlib.util.spec_from_file_location("test_multi_threat_common", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_theater_multi_threat_map_spec(*, num_agents: int = MULTI_THREAT_MAX_AGENTS) -> MapSpec:
    """Build a synthetic training MapSpec equipped with real theater BallisticsTables + LauncherTables."""
    base = default_training_map_spec(num_agents=num_agents, num_rays=8)
    wt = _build_ballistics_from_weapon_stats(default_game_weapon_stats_doc())
    tables = base.tables._replace(weapon_tables=wt)
    return base._replace(tables=tables)


def _assert_valid_outcome_metrics(m: L0MultiThreatMetrics, *, max_ticks: int, dt: float) -> None:
    """Assert all outcome metrics are finite and within physically valid bounds."""
    vals = {
        "win_rate": m.win_rate,
        "survival_rate": m.survival_rate,
        "mean_remaining_hp": m.mean_remaining_hp,
        "mean_time_alive_s": m.mean_time_alive_s,
        "kills_per_episode": m.kills_per_episode,
        "deaths_per_episode": m.deaths_per_episode,
        "kd_ratio": m.kd_ratio,
        "mean_damage_taken": m.mean_damage_taken,
    }
    for name, val in vals.items():
        assert math.isfinite(val), f"{name} must be finite, got {val!r}"

    assert 0.0 <= m.win_rate <= 1.0
    assert 0.0 <= m.survival_rate <= 1.0
    assert 0.0 <= m.mean_remaining_hp <= float(FULL_HEALTH) + 1e-4
    assert 0.0 <= m.mean_time_alive_s <= float(max_ticks) * dt + 1e-4
    assert m.kills_per_episode >= 0.0
    assert 0.0 <= m.deaths_per_episode <= 1.0
    assert m.kd_ratio >= 0.0
    assert 0.0 <= m.mean_damage_taken <= float(FULL_HEALTH) + 1e-4
    assert m.episodes >= 1


def _assert_enemy_weapon_diversity(state: SimState, map_spec: MapSpec, is_enemy: np.ndarray) -> None:
    """Assert active enemies span pistols, rifles, shotguns, MGs, 40mm GLs, and RPG launchers."""
    agents = state.agents
    wid = np.asarray(jax.device_get(agents.weapon.weapon_id), dtype=np.int32)
    ub_kind = np.asarray(jax.device_get(agents.weapon.underbarrel_kind), dtype=np.int8)
    ub_ammo = np.asarray(jax.device_get(agents.weapon.underbarrel_ammo), dtype=np.int16)
    ord_stock = np.asarray(jax.device_get(agents.ordnance_stock), dtype=np.int16)

    wt = map_spec.tables.weapon_tables
    assert isinstance(wt, BallisticsTables)
    pistol_mask, rifle_mask, shotgun_mask, mg_mask = [
        np.asarray(jax.device_get(m), dtype=bool) for m in _weapon_class_masks(wt)
    ]
    enemy_wids = wid[is_enemy]
    valid_firearm = enemy_wids >= 0
    clipped_wids = np.clip(enemy_wids, 0, len(pistol_mask) - 1)
    assert np.any(valid_firearm & pistol_mask[clipped_wids]), "Expected pistol enemies"
    assert np.any(valid_firearm & rifle_mask[clipped_wids]), "Expected rifle enemies"
    assert np.any(valid_firearm & shotgun_mask[clipped_wids]), "Expected shotgun enemies"
    assert np.any(valid_firearm & mg_mask[clipped_wids]), "Expected MG enemies"
    assert np.any(
        (ub_kind[is_enemy] == UNDERBARREL_M203_HE)
        & (ub_ammo[is_enemy] > 0)
        & (ord_stock[:, :, ORD_GL_40MM][is_enemy] > 0)
    ), "Expected 40mm GL enemies"
    assert np.any(ord_stock[:, :, ORD_ROCKET][is_enemy] > 0), "Expected RPG rocket launcher enemies"

    weapon_known, weapon_props = agent_enemy_weapon_props(state, map_spec.tables)
    weapon_known_np = np.asarray(jax.device_get(weapon_known), dtype=bool)
    weapon_props_np = np.asarray(jax.device_get(weapon_props), dtype=np.float32)
    rpg_mask = is_enemy & (ord_stock[:, :, ORD_ROCKET] > 0)
    assert np.all(weapon_known_np[rpg_mask])
    assert np.all(weapon_props_np[rpg_mask, 0] > 0.9), "RPG enemies should expose high blast-damage feature"


def test_multi_threat_scenario_diversity_weapons_facing_and_counts() -> None:
    """Batch reset covers all weapon classes (incl. RPG/40mm/pistol/rifle/shotgun/MG), facings, and 1v2..2v4."""
    map_spec = _make_theater_multi_threat_map_spec(num_agents=MULTI_THREAT_MAX_AGENTS)
    state = _reset_multi_threat_scenarios(
        jax.random.PRNGKey(123),
        map_spec.tables,
        map_spec.config,
        map_spec.rules,
        batch_size=16,
        controlled_agent=0,
    )

    agents = state.agents
    active = np.asarray(jax.device_get(agents.active_mask), dtype=bool)
    alive = np.asarray(jax.device_get(agents.alive), dtype=bool)
    team = np.asarray(jax.device_get(agents.team), dtype=np.int8)
    pos = np.asarray(jax.device_get(agents.pos), dtype=np.float32)
    yaw = np.asarray(jax.device_get(agents.yaw), dtype=np.float32)

    ctrl_team = team[:, 0:1]
    is_friendly = active & alive & (team == ctrl_team) & (team != TEAM_NONE)
    is_enemy = active & alive & (team != ctrl_team) & (team != TEAM_NONE)

    # 1. Varied team matchups: 1v2, 1v3, 2v3, 2v4 via active_mask (all enemy counts >= 2).
    friendly_counts = np.sum(is_friendly, axis=1)
    enemy_counts = np.sum(is_enemy, axis=1)
    assert np.all(enemy_counts >= 2)
    observed_matchups = set(zip(friendly_counts.tolist(), enemy_counts.tolist(), strict=True))
    expected_matchups = {(1 + allies, enemies) for allies, enemies in MULTI_THREAT_MATCHUPS}
    assert observed_matchups == expected_matchups

    # 2. Varied enemy weapon classes: pistols, rifles, shotguns, MGs, 40mm GLs, and RPG launchers.
    _assert_enemy_weapon_diversity(state, map_spec, is_enemy)

    # 3. Varied enemy facing angles: direct-aim threats (<= 15 deg), flanking (40-115 deg), looking away (>= 115 deg).
    ctrl_xy = pos[:, 0:1, :2]
    to_ctrl = ctrl_xy - pos[:, :, :2]
    aim_yaw_to_ctrl = np.degrees(np.arctan2(to_ctrl[..., 1], to_ctrl[..., 0]))
    yaw_err = np.abs(np.asarray(jax.device_get(wrap_yaw(jnp.asarray(yaw - aim_yaw_to_ctrl))), dtype=np.float32))
    enemy_yaw_err = yaw_err[is_enemy]
    assert np.any(enemy_yaw_err <= 15.0), "Expected enemies aiming directly at the controlled agent"
    assert np.any((enemy_yaw_err >= 40.0) & (enemy_yaw_err <= 115.0)), "Expected flanking/off-angle enemies"
    assert np.any(enemy_yaw_err >= 115.0), "Expected enemies looking away"


def test_multi_threat_exam_outcome_metrics_finite_valid_and_deterministic() -> None:
    """Outcome metrics are finite, in valid ranges, and deterministic across repeated calls."""
    map_spec = _make_theater_multi_threat_map_spec(num_agents=MULTI_THREAT_MAX_AGENTS)
    max_ticks = 40
    m_scripted_1 = evaluate_l0_multi_threat_on_map(
        map_spec,
        None,
        episodes_per_map=8,
        max_ticks=max_ticks,
        seed=42,
        mode="scripted",
    )
    m_scripted_2 = evaluate_l0_multi_threat_on_map(
        map_spec,
        None,
        episodes_per_map=8,
        max_ticks=max_ticks,
        seed=42,
        mode="scripted",
    )
    m_idle = evaluate_l0_multi_threat_on_map(
        map_spec,
        None,
        episodes_per_map=8,
        max_ticks=max_ticks,
        seed=42,
        mode="idle",
    )
    _assert_valid_outcome_metrics(m_scripted_1, max_ticks=max_ticks, dt=float(map_spec.config.dt))
    _assert_valid_outcome_metrics(m_idle, max_ticks=max_ticks, dt=float(map_spec.config.dt))
    assert m_scripted_1 == m_scripted_2
    assert m_scripted_1.episodes == 8


def test_multi_threat_exam_with_policy_and_exams_json_entry(tmp_path: Path) -> None:
    """Multi-threat exam evaluates a trained L0 policy and formats a valid exams.json entry."""
    map_spec = _make_theater_multi_threat_map_spec(num_agents=MULTI_THREAT_MAX_AGENTS)
    cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=MULTI_THREAT_MAX_AGENTS,
        num_rays=8,
        checkpoint_every=1,
        include_l1_directive=True,
        seed=7,
    )
    res = train_level0_core([map_spec], tmp_path / "l0", cfg)
    assert res.checkpoint_path is not None
    policy = load_core_policy(res.checkpoint_path)

    max_ticks = 30
    metrics = evaluate_l0_multi_threat_exam(
        policy,
        [map_spec],
        episodes_per_map=4,
        max_ticks=max_ticks,
        seed=11,
    )
    _assert_valid_outcome_metrics(metrics, max_ticks=max_ticks, dt=float(map_spec.config.dt))
    assert metrics.episodes == 4

    common = _load_common_module()
    entry = common.evaluate_l0_multi_threat_exam_entry(
        res.checkpoint_path,
        [map_spec],
        step=1,
        episodes_per_map=4,
        max_ticks=max_ticks,
        seed=11,
        policy=policy,
    )
    assert entry["stage"] == "level0-multi-threat"
    assert entry["step"] == 1
    assert isinstance(entry["passed"], bool)
    expected_keys = {
        "win_rate",
        "survival_rate",
        "mean_remaining_hp",
        "mean_time_alive_s",
        "kills_per_episode",
        "deaths_per_episode",
        "kd_ratio",
        "mean_damage_taken",
    }
    assert set(entry["scores"].keys()) == expected_keys
    assert all(math.isfinite(float(v)) for v in entry["scores"].values())


def test_multi_threat_exam_has_zero_target_order_grading() -> None:
    """L0MultiThreatMetrics and the exam module contain strictly outcome-based fields (no target-order grading)."""
    field_names = {f.name for f in dataclasses.fields(L0MultiThreatMetrics)}
    assert field_names == {
        "win_rate",
        "survival_rate",
        "mean_remaining_hp",
        "mean_time_alive_s",
        "kills_per_episode",
        "deaths_per_episode",
        "kd_ratio",
        "mean_damage_taken",
        "episodes",
    }
    forbidden_tokens = ("first_kill", "target_order", "kill_order", "priority_target", "shot_first")
    for name in field_names:
        assert not any(tok in name for tok in forbidden_tokens)
