"""Unit tests for L0 Test 2 (directive_reward_scale, reward decomposition, crouch_frac) and Test 3 (loaded reloads)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import FLAT_ACTION_DIM, FLAT_RELOAD_IDX, make_level0_env_from_map_spec
from mapgen.sim.core.ballistics import (
    RELOAD_DRY,
    RELOAD_LOW_AMMO,
    RELOAD_NONE,
    RELOAD_ROUND_INSERT,
    RELOAD_SECOND_CLIP,
    RELOAD_TACTICAL,
)
from mapgen.sim.core.exams_eval import evaluate_policy_on_map
from mapgen.sim.core.exams_l0 import (
    _TACTICAL_RELOAD_START_COST,
    _empty_reload_and_dry_fire_shaping,
    evaluate_l0_combat_on_map,
    make_l0_combat_env_from_map_spec,
)
from mapgen.sim.core.exams_metrics import (
    CoreExamConfig,
    CoreExamMetrics,
    _aggregate_exam_metrics,
    _ExamBatchOut,
    _metrics_from_batch_out,
)
from mapgen.sim.core.hierarchy import wrap_level0_env_with_synthetic_directives
from mapgen.sim.core.state import WEAPON_SLOT_KNIFE
from mapgen.sim.core.step import SimAction, idle_sim_action, sim_reset
from mapgen.sim.core.train_runner_config import CoreTrainConfig, default_training_map_spec
from mapgen.sim.rl_trainer_core import TrainerConfig, init_train_state, make_train_step_with_params

_TRAIN_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "train"


def _load_train_module(name: str) -> ModuleType:
    if str(_TRAIN_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_TRAIN_SCRIPTS_DIR))
    script_path = _TRAIN_SCRIPTS_DIR / f"{name}.py"
    mod_name = f"test_l0_knobs_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _idle_npc_policy(
    key: jax.Array,
    state: Any,
    tables: Any,
    config: Any,
    *,
    rules: Any = None,
) -> SimAction:
    del key, tables, config, rules
    b, a = state.agents.alive.shape
    return idle_sim_action(int(b), int(a))


def test_core_train_config_and_train_l0_cli_for_tests_2_3(tmp_path: Path) -> None:
    """CoreTrainConfig, build_core_train_config, and train_l0 CLI validate and forward the new knobs."""
    cfg_default = CoreTrainConfig()
    assert cfg_default.directive_reward_scale == pytest.approx(1.0)
    assert cfg_default.penalize_all_loaded_reloads is False

    cfg_custom = CoreTrainConfig(directive_reward_scale=0.0, penalize_all_loaded_reloads=True)
    assert cfg_custom.directive_reward_scale == pytest.approx(0.0)
    assert cfg_custom.penalize_all_loaded_reloads is True

    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="directive_reward_scale"):
            CoreTrainConfig(directive_reward_scale=bad)

    common = _load_train_module("_common")
    built = common.build_core_train_config(directive_reward_scale=0.25, penalize_all_loaded_reloads=True)
    assert built.directive_reward_scale == pytest.approx(0.25)
    assert built.penalize_all_loaded_reloads is True

    train_l0 = _load_train_module("train_l0")
    args_def = train_l0.build_parser().parse_args(["--maps-dir", str(tmp_path), "--out-dir", str(tmp_path / "out")])
    plan_def = train_l0.build_plan(args_def)
    assert plan_def["hyperparams"]["directive_reward_scale"] == pytest.approx(1.0)
    assert plan_def["hyperparams"]["penalize_all_loaded_reloads"] is False

    args_on = train_l0.build_parser().parse_args(
        [
            "--maps-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out2"),
            "--directive-reward-scale",
            "0.25",
            "--penalize-all-loaded-reloads",
        ]
    )
    plan_on = train_l0.build_plan(args_on)
    assert plan_on["hyperparams"]["directive_reward_scale"] == pytest.approx(0.25)
    assert plan_on["hyperparams"]["penalize_all_loaded_reloads"] is True

    args_bad = train_l0.build_parser().parse_args(
        [
            "--maps-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out_bad"),
            "--directive-reward-scale",
            "-0.5",
        ]
    )
    with pytest.raises(ValueError, match="directive-reward-scale"):
        train_l0.build_plan(args_bad)


def test_directive_reward_scale_and_reward_decomposition_metrics() -> None:
    """directive_reward_scale scales directive_reward and rl_trainer_core logs combat/directive rewards."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)

    # 1. Verify make_level0_env_from_map_spec forwards directive_reward_scale and always emits info["directive_reward"].
    _, reset_0, step_0 = make_level0_env_from_map_spec(
        map_spec,
        batch_size=4,
        max_ticks=40,
        auto_reset=False,
        npc_policy=_idle_npc_policy,
        include_l1_directive=True,
        directive_reward_scale=0.0,
    )
    _, reset_half, step_half = make_level0_env_from_map_spec(
        map_spec,
        batch_size=4,
        max_ticks=40,
        auto_reset=False,
        npc_policy=_idle_npc_policy,
        include_l1_directive=True,
        directive_reward_scale=0.5,
    )
    _, reset_full, step_full = make_level0_env_from_map_spec(
        map_spec,
        batch_size=4,
        max_ticks=40,
        auto_reset=False,
        npc_policy=_idle_npc_policy,
        include_l1_directive=True,
        directive_reward_scale=1.0,
    )
    s0, _ = jax.jit(reset_0)(jax.random.PRNGKey(3), map_spec.tables)
    sh, _ = jax.jit(reset_half)(jax.random.PRNGKey(3), map_spec.tables)
    sf, _ = jax.jit(reset_full)(jax.random.PRNGKey(3), map_spec.tables)

    move_act = jnp.zeros((4, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, 0].set(1.0)
    _, out0 = jax.jit(step_0)(jax.random.PRNGKey(4), s0, move_act, map_spec.tables)
    _, outh = jax.jit(step_half)(jax.random.PRNGKey(4), sh, move_act, map_spec.tables)
    _, outf = jax.jit(step_full)(jax.random.PRNGKey(4), sf, move_act, map_spec.tables)

    assert "directive_reward" in out0.info
    assert "directive_reward" in outh.info
    assert "directive_reward" in outf.info
    dir_0 = np.asarray(jax.device_get(out0.info["directive_reward"]), dtype=np.float32)
    dir_h = np.asarray(jax.device_get(outh.info["directive_reward"]), dtype=np.float32)
    dir_f = np.asarray(jax.device_get(outf.info["directive_reward"]), dtype=np.float32)
    np.testing.assert_allclose(dir_0, 0.0, atol=1e-6)
    np.testing.assert_allclose(dir_h, 0.5 * dir_f, atol=1e-6)

    # 2. Verify rl_trainer_core aggregates mean_combat_reward and mean_directive_reward separately.
    for scale in (0.0, 0.5):
        base_spec, base_reset, base_step = make_l0_combat_env_from_map_spec(
            map_spec,
            engagement_range=(100.0, 500.0),
            max_ticks=40,
            batch_size=4,
            auto_reset=False,
            npc_policy=_idle_npc_policy,
        )
        env_spec, rfn, sfn = wrap_level0_env_with_synthetic_directives(
            base_spec,
            base_reset,
            base_step,
            auto_reset=True,
            directive_reward_scale=scale,
        )
        rl_cfg = TrainerConfig(
            horizon=8,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            use_obs_norm=False,
        )
        train_state = init_train_state(jax.random.PRNGKey(7), env_spec, rfn, map_spec.tables, rl_cfg)
        train_step = make_train_step_with_params(env_spec, sfn, rfn, rl_cfg, auto_reset=False)
        _, metrics = train_step(jax.random.PRNGKey(8), train_state, map_spec.tables)
        host_m = {k: float(v) for k, v in jax.device_get(metrics).items()}
        assert "mean_combat_reward" in host_m
        assert "mean_directive_reward" in host_m
        assert np.isfinite(host_m["mean_combat_reward"])
        assert np.isfinite(host_m["mean_directive_reward"])
        if scale == 0.0:
            assert host_m["mean_directive_reward"] == pytest.approx(0.0, abs=1e-6)
        assert host_m["mean_reward"] == pytest.approx(
            host_m["mean_combat_reward"] + host_m["mean_directive_reward"],
            abs=1e-5,
        )


def test_crouch_frac_metrics_aggregation_eval_and_exam_json() -> None:
    """All-ticks crouch_frac is computed, aggregated, populated in exams, and emitted in exam JSON."""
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
        alive_ticks=jnp.asarray([10.0, 10.0], dtype=jnp.float32),
        no_vis_extreme_pitch_ticks=zeros,
        no_vis_alive_ticks=jnp.asarray([5.0, 5.0], dtype=jnp.float32),
        aim_yaw_error_sum=zeros,
        aim_pitch_error_sum=zeros,
        aim_visible_ticks=zeros,
        empty_mag_reload_ticks=zeros,
        empty_mag_ticks=zeros,
        crouch_ticks=jnp.asarray([3.0, 7.0], dtype=jnp.float32),
        no_vis_crouch_ticks=jnp.asarray([2.0, 4.0], dtype=jnp.float32),
    )
    m1 = _metrics_from_batch_out(batch_out, episodes=2)
    assert m1.crouch_frac == pytest.approx(0.5)
    assert m1.no_vis_crouch_frac == pytest.approx(0.6)

    m2 = CoreExamMetrics(
        win_rate=0.0,
        mean_reward=0.0,
        kills_per_episode=0.0,
        deaths_per_episode=0.0,
        lives_ratio=0.0,
        objectives_per_round=0.0,
        damage_dealt_per_episode=0.0,
        episodes=6,
        crouch_frac=0.1,
        no_vis_crouch_frac=0.2,
    )
    agg = _aggregate_exam_metrics([m1, m2])
    assert agg.crouch_frac == pytest.approx((0.5 * 2 + 0.1 * 6) / 8)
    assert agg.no_vis_crouch_frac == pytest.approx((0.6 * 2 + 0.2 * 6) / 8)

    common = _load_train_module("_common")
    bundle = common.BaselineMetricsBundle(scripted=m2, random=m2, idle=m2)
    entry = common._format_exam_entry(
        checkpoint_name="latest",
        stage="level0-8v8",
        step=10,
        policy_m=m1,
        baselines=bundle,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=20, seed=5),
    )
    assert entry["scores"]["crouch_frac"] == pytest.approx(0.5)
    assert entry["scores"]["no_vis_crouch_frac"] == pytest.approx(0.6)

    # End-to-end team exam and 1v1 combat exam both populate finite crouch_frac in [0, 1].
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    team_m = evaluate_policy_on_map(
        map_spec,
        None,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=15, seed=5),
        mode="idle",
    )
    combat_m = evaluate_l0_combat_on_map(
        map_spec,
        None,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=15, seed=5),
        mode="idle",
        max_ticks=15,
    )
    assert 0.0 <= team_m.crouch_frac <= 1.0
    assert 0.0 <= combat_m.crouch_frac <= 1.0
    assert 0.0 <= combat_m.no_vis_crouch_frac <= 1.0


def test_penalize_all_loaded_reloads_parity_and_zero_weapon_switch_bias() -> None:
    """penalize_all_loaded_reloads catches all loaded reload kinds + refused presses with zero weapon-switch bias."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    base, _ = sim_reset(jax.random.PRNGKey(19), map_spec.tables, map_spec.config, batch_size=10)
    alive_all = jnp.ones_like(base.agents.alive)
    base_w = base.agents.weapon._replace(
        ammo_in_clip=jnp.full_like(base.agents.weapon.ammo_in_clip, jnp.int16(20)),
        ammo_reserve=jnp.full_like(base.agents.weapon.ammo_reserve, jnp.int16(60)),
        slot=jnp.zeros_like(base.agents.weapon.slot),
        reload_kind=jnp.full_like(base.agents.weapon.reload_kind, jnp.int8(RELOAD_NONE)),
    )
    # 10 lanes:
    # 0: RELOAD_TACTICAL start on loaded gun -> -0.05 (both False and True)
    # 1: RELOAD_LOW_AMMO start on loaded gun -> 0.0 (False), -0.05 (True)
    # 2: RELOAD_ROUND_INSERT start on loaded gun -> 0.0 (False), -0.05 (True)
    # 3: RELOAD_SECOND_CLIP start on loaded gun -> 0.0 (False), -0.05 (True)
    # 4: Refused/no-op reload press on full loaded gun (NONE -> NONE, act[10]=1.0) -> 0.0 (False), -0.05 (True)
    # 5: Empty dry reload start (clip=0, NONE -> DRY, act[10]=1.0) -> 0.0 (both)
    # 6: Weapon switch while loaded WITH reload pressed (slot 0 -> 1, act[10]=1.0) -> 0.0 (zero switch bias!)
    # 7: Weapon switch while empty (slot 0 -> 1, clip=0, act[10]=1.0) -> 0.0 (zero switch bias!)
    # 8: Knife equipped with reload pressed (slot=KNIFE, clip=1, act[10]=1.0) -> 0.0 (both)
    # 9: Already reloading (LOW_AMMO -> LOW_AMMO, act[10]=1.0) -> 0.0 (both)
    prev_clip = base_w.ammo_in_clip.at[:, 0].set(jnp.asarray([20, 4, 3, 2, 30, 0, 20, 0, 1, 4], dtype=jnp.int16))
    next_clip = base_w.ammo_in_clip.at[:, 0].set(jnp.asarray([20, 4, 3, 2, 30, 0, 15, 15, 1, 4], dtype=jnp.int16))
    prev_rk = base_w.reload_kind.at[:, 0].set(
        jnp.asarray(
            [
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_LOW_AMMO,
            ],
            dtype=jnp.int8,
        )
    )
    next_rk = base_w.reload_kind.at[:, 0].set(
        jnp.asarray(
            [
                RELOAD_TACTICAL,
                RELOAD_LOW_AMMO,
                RELOAD_ROUND_INSERT,
                RELOAD_SECOND_CLIP,
                RELOAD_NONE,
                RELOAD_DRY,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_NONE,
                RELOAD_LOW_AMMO,
            ],
            dtype=jnp.int8,
        )
    )
    prev_slot = base_w.slot.at[8, 0].set(jnp.int8(WEAPON_SLOT_KNIFE))
    next_slot = (
        base_w.slot.at[6, 0].set(jnp.int8(1)).at[7, 0].set(jnp.int8(1)).at[8, 0].set(jnp.int8(WEAPON_SLOT_KNIFE))
    )

    prev_state = base._replace(
        agents=base.agents._replace(
            alive=alive_all,
            weapon=base_w._replace(ammo_in_clip=prev_clip, reload_kind=prev_rk, slot=prev_slot),
        )
    )
    next_state = base._replace(
        agents=base.agents._replace(
            alive=alive_all,
            weapon=base_w._replace(ammo_in_clip=next_clip, reload_kind=next_rk, slot=next_slot),
        )
    )
    act = jnp.zeros((10, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_RELOAD_IDX].set(1.0)

    rew_default = np.asarray(
        jax.device_get(
            _empty_reload_and_dry_fire_shaping(
                prev_state, next_state, act, controlled_agent=0, penalize_all_loaded_reloads=False
            )
        ),
        dtype=np.float32,
    )
    rew_strict = np.asarray(
        jax.device_get(
            _empty_reload_and_dry_fire_shaping(
                prev_state,
                next_state,
                act,
                controlled_agent=0,
                penalize_all_loaded_reloads=True,
                tables=map_spec.tables,
            )
        ),
        dtype=np.float32,
    )
    c = float(_TACTICAL_RELOAD_START_COST)
    wt = map_spec.tables.weapon_tables
    assert wt is not None
    wids = np.asarray(jax.device_get(base_w.weapon_id[:, 0]), dtype=np.int32)
    caps_arr = np.asarray(jax.device_get(wt.clip_size), dtype=np.float32)[np.clip(wids, 0, len(wt.clip_size) - 1)]
    clips_arr = np.asarray([20, 4, 3, 2], dtype=np.float32)
    fullness = np.clip(clips_arr / np.maximum(caps_arr[:4], 1.0), 0.0, 1.0)
    expected_starts = [float(c * (f * f)) for f in fullness]
    np.testing.assert_allclose(rew_default, [c, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(rew_strict, [*expected_starts, c, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)

    # End-to-end check: full-mag refused reload press in make_l0_combat_env_from_map_spec.
    _, reset_def, step_def = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(100.0, 500.0),
        max_ticks=60,
        batch_size=2,
        auto_reset=False,
        npc_policy=_idle_npc_policy,
        aim_jitter_deg=0.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
        penalize_all_loaded_reloads=False,
    )
    _, reset_all, step_all = make_l0_combat_env_from_map_spec(
        map_spec,
        engagement_range=(100.0, 500.0),
        max_ticks=60,
        batch_size=2,
        auto_reset=False,
        npc_policy=_idle_npc_policy,
        aim_jitter_deg=0.0,
        off_axis_prob=0.0,
        occluded_prob=0.0,
        low_ammo_prob=0.0,
        penalize_all_loaded_reloads=True,
    )
    st_def, _ = jax.jit(reset_def)(jax.random.PRNGKey(29), map_spec.tables)
    st_all, _ = jax.jit(reset_all)(jax.random.PRNGKey(29), map_spec.tables)
    top_clip = st_def.agents.weapon.ammo_in_clip + jnp.int16(1)
    st_def = st_def._replace(agents=st_def.agents._replace(weapon=st_def.agents.weapon._replace(ammo_in_clip=top_clip)))
    st_all = st_all._replace(agents=st_all.agents._replace(weapon=st_all.agents.weapon._replace(ammo_in_clip=top_clip)))
    reload_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_RELOAD_IDX].set(1.0)

    next_def, out_def = jax.jit(step_def)(jax.random.PRNGKey(30), st_def, reload_act, map_spec.tables)
    next_all, out_all = jax.jit(step_all)(jax.random.PRNGKey(30), st_all, reload_act, map_spec.tables)
    assert np.all(np.asarray(jax.device_get(next_def.agents.weapon.reload_kind[:, 0])) == RELOAD_NONE)
    assert np.all(np.asarray(jax.device_get(next_all.agents.weapon.reload_kind[:, 0])) == RELOAD_NONE)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_def.reward)), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_all.reward)), c, atol=1e-6)
