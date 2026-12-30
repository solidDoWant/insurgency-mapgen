"""Regression tests for hierarchical L0 -> L1 -> L2 execution, Team Commander, and partial control."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen import cli
from mapgen.sim.core import (
    COMMANDER_ACTION_DIM,
    COMMANDER_TEAMMATE_STRIDE,
    DEFAULT_DENSE_SHAPING,
    FLAT_ACTION_DIM,
    GOAL_LEAVE,
    GOAL_TAKE,
    HIERARCHY_VERSION,
    L1_ACTION_DIM,
    PICKUP_ORDER_OBS_DIM,
    CoreTrainConfig,
    CoreTrainResult,
    DenseRewardShaping,
    commander_obs_dim,
    compute_checkpoint_digest,
    compute_dense_step_shaping,
    decode_commander_action,
    default_training_map_spec,
    extract_commander_obs,
    l0_obs_dim,
    load_core_policy,
    make_level1_env_from_map_spec,
    make_level1_hierarchical_env,
    make_level2_commander_env_from_map_spec,
    obs_dim,
    pickup_order_obs_dim,
    train_level0_core,
    train_level1_core,
    train_level2_core,
)
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.explosives import ORD_NONE, OrdnanceAction
from mapgen.sim.core.hierarchy import eval_frozen_policy_single
from mapgen.sim.core.movement import MoveAction, idle_move_action
from mapgen.sim.core.state import NO_INDEX, TEAM_SECURITY, SimConfig, SimState, SimStaticTables
from mapgen.sim.core.step import SimAction
from mapgen.sim.core.train_runner import DEFAULT_STRIDES

FORBIDDEN_ENV_PRIMITIVES = frozenset({"cond", "while"})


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


def _make_fixed_npc_policy(*, move_x: float = 0.0, move_y: float = -1.0) -> Any:
    """Return a pure-JAX NPC policy that drives every agent along a fixed XY vector."""

    def _npc(
        key: jax.Array,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
        *,
        rules: Any = None,
    ) -> SimAction:
        del key, tables, config, rules
        batch_size, num_agents = state.agents.alive.shape
        base = idle_move_action(batch_size, num_agents)
        move_xy = jnp.broadcast_to(
            jnp.asarray([[[move_x, move_y]]], dtype=jnp.float32),
            (batch_size, num_agents, 2),
        )
        move = MoveAction(
            move_xy=move_xy,
            yaw_delta=base.yaw_delta,
            pitch_delta=base.pitch_delta,
            want_stance=base.want_stance,
            want_sprint=base.want_sprint,
            want_jump=base.want_jump,
            want_slide=base.want_slide,
            want_lean=base.want_lean,
        )
        combat = CombatAction(
            fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
            sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        )
        ordnance = OrdnanceAction(
            throw_kind=jnp.full((batch_size, num_agents), ORD_NONE, dtype=jnp.int8),
            throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        )
        return SimAction(move=move, combat=combat, ordnance=ordnance)

    return _npc


def _build_commander_action(
    batch_size: int,
    *,
    keep_change: float = 1.0,
    goal_kind_scalar: float = 0.8,
    target_x_offset: float = 0.0,
    target_y_offset: float = 0.0,
    urgency: float = 1.0,
    utility_intent: float = -1.0,
) -> jax.Array:
    """Build a uniform Team Commander action vector in ``[-1, 1]`` assigning all bots to group 0."""
    act = jnp.zeros((batch_size, COMMANDER_ACTION_DIM), dtype=jnp.float32)
    act = act.at[:, 0].set(keep_change)
    # Group 0 order fields at indices [1..5].
    act = act.at[:, 1].set(goal_kind_scalar)
    act = act.at[:, 2].set(target_x_offset)
    act = act.at[:, 3].set(target_y_offset)
    act = act.at[:, 4].set(urgency)
    act = act.at[:, 5].set(utility_intent)
    # Assign all slots to group 0 (-1.0 maps to group index 0).
    act = act.at[:, 21:].set(-1.0)
    return act


@pytest.fixture(scope="module")
def default_map_4() -> Any:
    return default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)


@pytest.fixture(scope="module")
def tiny_l0_and_l1_checkpoints(
    tmp_path_factory: pytest.TempPathFactory,
    default_map_4: Any,
) -> tuple[Path, Path]:
    tmp_path = tmp_path_factory.mktemp("core_hierarchy_ckpts")
    l0_res = train_level0_core(
        default_map_4,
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
            seed=3,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l1_res = train_level1_core(
        default_map_4,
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
            seed=5,
        ),
    )
    assert l1_res.checkpoint_path is not None
    return l0_res.checkpoint_path, l1_res.checkpoint_path


def test_level1_loads_frozen_level0_and_preserves_weights(tmp_path: Path, default_map_4: Any) -> None:
    """Train tiny L0 checkpoint, load into L1 under jit and eager, mutate L0 to verify coupling, keep L0 frozen."""
    l0_dir = tmp_path / "l0"
    l0_cfg = CoreTrainConfig(
        iterations=0,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        seed=3,
    )
    l0_res = train_level0_core(default_map_4, l0_dir, l0_cfg)
    assert l0_res.checkpoint_path is not None

    l0_before = load_core_policy(l0_res.checkpoint_path)
    l0_pi_w_before = np.array(jax.device_get(l0_before.params.pi_w), copy=True)

    # Train L1 on top of the frozen L0 checkpoint.
    l1_dir = tmp_path / "l1"
    l1_cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=2,
        lower_checkpoint=l0_res.checkpoint_path,
        seed=5,
    )
    l1_res = train_level1_core(default_map_4, l1_dir, l1_cfg)
    assert l1_res.steps_completed == 1
    assert l1_res.checkpoint_path is not None

    # Frozen L0 weights on disk must remain untouched.
    l0_after = load_core_policy(l0_res.checkpoint_path)
    np.testing.assert_array_equal(l0_pi_w_before, np.asarray(jax.device_get(l0_after.params.pi_w)))

    # Verify hierarchical L1 env runs identically under jax.jit and jax.disable_jit(),
    # with zero 64-bit leaves and zero forbidden primitives.
    spec = default_map_4
    env_spec, reset_fn, step_fn = make_level1_hierarchical_env(
        spec.tables,
        spec.config,
        lower_policy=l0_before,
        decision_stride=1,
        batch_size=2,
        rules=spec.rules,
        auto_reset=True,
    )
    assert env_spec.action_spec.shape == (L1_ACTION_DIM,)
    l1_act = jnp.zeros((2, L1_ACTION_DIM), dtype=jnp.float32)
    k0, k1 = jax.random.split(jax.random.key(19))

    with jax.disable_jit():
        st0_eager, _ = reset_fn(k0, spec.tables)
        st_eager, out_eager = step_fn(k1, st0_eager, l1_act, spec.tables)
        obs_eager = out_eager.obs

    st0_jit, _ = jax.jit(reset_fn)(k0, spec.tables)
    st_jit, out_jit = jax.jit(step_fn)(k1, st0_jit, l1_act, spec.tables)
    obs_jit = out_jit.obs

    # 2-ULP float32 FMA rounding at |pos| ~ 180 (~3.05e-5) divided by dt=0.1s yields ~3.05e-4 in derived vel.
    np.testing.assert_allclose(np.asarray(obs_eager), np.asarray(obs_jit), rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(
        np.asarray(st_eager.sim_state.agents.pos),
        np.asarray(st_jit.sim_state.agents.pos),
        rtol=1e-5,
        atol=1e-4,
    )
    _assert_no_64bit_leaves(st_jit)
    _assert_no_64bit_leaves(obs_jit)

    step_jaxpr = jax.make_jaxpr(step_fn)(jax.random.key(20), st0_jit, l1_act, spec.tables)
    assert not (_collect_primitive_names(step_jaxpr) & FORBIDDEN_ENV_PRIMITIVES)

    # Mutating L0 policy weights must demonstrably change L1 rollout outputs.
    mutated_params = l0_before.params._replace(
        pi_b=l0_before.params.pi_b + jnp.float32(3.0),
    )
    mutated_l0 = l0_before._replace(params=mutated_params)
    _, _reset_mut, step_mut = make_level1_hierarchical_env(
        spec.tables,
        spec.config,
        lower_policy=mutated_l0,
        decision_stride=1,
        batch_size=2,
        rules=spec.rules,
        auto_reset=True,
    )
    st_mut, _ = jax.jit(step_mut)(k1, st0_jit, l1_act, spec.tables)
    pos_diff = float(np.max(np.abs(np.asarray(st_mut.sim_state.agents.pos) - np.asarray(st_jit.sim_state.agents.pos))))
    yaw_diff = float(np.max(np.abs(np.asarray(st_mut.sim_state.agents.yaw) - np.asarray(st_jit.sim_state.agents.yaw))))
    assert max(pos_diff, yaw_diff) > 1e-3


def test_level2_commander_drives_multiple_teammates_and_supports_lower_checkpoints(
    tmp_path: Path,
    default_map_4: Any,
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
) -> None:
    """L2 uses team commander obs/actions, default stride 10, drives multiple teammates, and loads frozen lower."""
    assert DEFAULT_STRIDES["level2"] == 10

    spec = default_map_4
    batch_size = 2
    env_spec, reset_fn, step_fn = make_level2_commander_env_from_map_spec(
        spec,
        decision_stride=10,
        batch_size=batch_size,
        auto_reset=False,
        npc_policy=None,
    )
    assert env_spec.obs_spec.shape == (commander_obs_dim(spec.config.caps),)
    assert env_spec.action_spec.shape == (COMMANDER_ACTION_DIM,)

    # Order all controlled teammates to push aggressively toward +X target offset.
    cmd_action = _build_commander_action(
        batch_size,
        keep_change=1.0,
        goal_kind_scalar=0.8,  # GOAL_TAKE
        target_x_offset=0.2,
        target_y_offset=0.0,
        urgency=1.0,
    )

    state0, obs0 = jax.jit(reset_fn)(jax.random.key(21), spec.tables)
    assert obs0.shape == (batch_size, commander_obs_dim(spec.config.caps))
    decoded = decode_commander_action(cmd_action, state0.sim_state, spec.tables)
    assert bool(jnp.all(decoded.goal_kind == jnp.int8(GOAL_TAKE)))

    # Leak check: moving an unseen enemy (sight_matrix all False) must not change commander obs.
    sim_no_sight = state0.sim_state._replace(
        perception=state0.sim_state.perception._replace(
            sight_matrix=jnp.zeros_like(state0.sim_state.perception.sight_matrix)
        )
    )
    obs_base = extract_commander_obs(
        jnp.zeros((batch_size, spec.config.caps.agents, 1), dtype=jnp.float32),
        sim_no_sight,
        controlled_agent=0,
        controlled_mask=sim_no_sight.controlled_mask,
        team_commander=True,
        max_ticks=100,
        attacking_team=TEAM_SECURITY,
        tables=spec.tables,
    )
    # Perturb enemy slots (team != TEAM_SECURITY) positions and health.
    is_enemy = sim_no_sight.agents.team != jnp.int8(TEAM_SECURITY)
    perturbed_pos = jnp.where(
        is_enemy[..., None],
        sim_no_sight.agents.pos + jnp.asarray([123.0, -77.0, 0.0], dtype=jnp.float32),
        sim_no_sight.agents.pos,
    )
    sim_perturbed = sim_no_sight._replace(
        agents=sim_no_sight.agents._replace(
            pos=perturbed_pos,
            health=jnp.where(is_enemy, jnp.float32(12.0), sim_no_sight.agents.health),
        )
    )
    obs_perturbed = extract_commander_obs(
        jnp.zeros((batch_size, spec.config.caps.agents, 1), dtype=jnp.float32),
        sim_perturbed,
        controlled_agent=0,
        controlled_mask=sim_perturbed.controlled_mask,
        team_commander=True,
        max_ticks=100,
        attacking_team=TEAM_SECURITY,
        tables=spec.tables,
    )
    np.testing.assert_array_equal(np.asarray(obs_base), np.asarray(obs_perturbed))

    # Step 10 ticks (1.0 s) and verify MULTIPLE controlled teammates moved simultaneously!
    next_state, out = jax.jit(step_fn)(jax.random.key(22), state0, cmd_action, spec.tables)
    _assert_no_64bit_leaves(next_state)
    _assert_no_64bit_leaves(out.obs)
    ctrl_mask = np.asarray(out.info["controlled_mask"])
    assert int(np.sum(ctrl_mask[0])) >= 2

    delta_xy = np.linalg.norm(
        np.asarray(next_state.sim_state.agents.pos[..., :2] - state0.sim_state.agents.pos[..., :2]),
        axis=-1,
    )
    moved_controlled = delta_xy[0, ctrl_mask[0]] > 5.0
    assert int(np.sum(moved_controlled)) >= 2, f"Expected multiple controlled teammates to move, got {delta_xy[0]}"

    # Train L2 commander with scripted lower AND with frozen L1 + L0 checkpoints.
    l0_ckpt, l1_ckpt = tiny_l0_and_l1_checkpoints

    l2_scripted = train_level2_core(
        spec,
        tmp_path / "l2_scripted",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
        ),
    )
    assert l2_scripted.steps_completed == 1
    assert l2_scripted.checkpoint_path is not None
    l2_scripted_policy = load_core_policy(l2_scripted.checkpoint_path)
    assert int(l2_scripted_policy.meta["action_dim"]) == COMMANDER_ACTION_DIM

    l2_hier = train_level2_core(
        spec,
        tmp_path / "l2_hier",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l1_ckpt,
            l0_checkpoint=l0_ckpt,
        ),
    )
    assert l2_hier.steps_completed == 1
    assert l2_hier.checkpoint_path is not None


def test_level2_partial_control_ignores_commander_orders_on_uncontrolled_teammates(
    tmp_path: Path,
    default_map_4: Any,
) -> None:
    """With partial_control_prob=1.0, uncontrolled teammates ignore commander orders and follow NPC policy."""
    spec = default_map_4
    batch_size = 2
    npc_policy = _make_fixed_npc_policy(move_x=0.0, move_y=-1.0)

    _, reset_fn, step_fn = make_level2_commander_env_from_map_spec(
        spec,
        decision_stride=6,
        batch_size=batch_size,
        auto_reset=False,
        npc_policy=npc_policy,
        partial_control_prob=1.0,
        min_controlled_bots=1,
    )
    state0, obs0 = jax.jit(reset_fn)(jax.random.key(41), spec.tables)
    assert state0.sim_state.controlled_mask is not None
    ctrl_mask = np.asarray(state0.sim_state.controlled_mask)
    team = np.asarray(state0.sim_state.agents.team)
    active = np.asarray(state0.sim_state.agents.active_mask)

    cap_agents = spec.config.caps.agents
    for b in range(batch_size):
        cmd_team = team[b, 0]
        is_tm = active[b] & (team[b] == cmd_team)
        n_tm = int(np.sum(is_tm))
        n_ctrl = int(np.sum(ctrl_mask[b]))
        assert 1 <= n_ctrl < n_tm, f"Expected partial subset in [1, {n_tm - 1}], got {n_ctrl}"
        # Verify controlled_mask is exposed in the per-teammate commander observation (offset 6 in each stride-8 block).
        for slot in range(cap_agents):
            obs_flag = float(obs0[b, slot * COMMANDER_TEAMMATE_STRIDE + 6])
            expected_flag = 1.0 if ctrl_mask[b, slot] else 0.0
            assert obs_flag == pytest.approx(expected_flag)

    # Space all agents well apart (no player-player push) with team 2 on -X side of objective (+200, 0).
    pts = [
        [-400.0, -450.0, 0.0],
        [-400.0, -150.0, 0.0],
        [-400.0, 150.0, 0.0],
        [-400.0, 450.0, 0.0],
        [600.0, -450.0, 0.0],
        [600.0, -150.0, 0.0],
        [600.0, 150.0, 0.0],
        [600.0, 450.0, 0.0],
    ]
    spaced_pos = jnp.broadcast_to(jnp.asarray([pts[:cap_agents]], dtype=jnp.float32), (batch_size, cap_agents, 3))
    state_spaced = state0._replace(
        sim_state=state0.sim_state._replace(
            agents=state0.sim_state.agents._replace(
                pos=spaced_pos,
                yaw=jnp.zeros_like(state0.sim_state.agents.yaw),
                vel=jnp.zeros_like(state0.sim_state.agents.vel),
            )
        )
    )

    # Commander orders GOAL_LEAVE (retreat away from objective at x=+200, y=0); NPC moves purely -Y.
    cmd_leave = _build_commander_action(
        batch_size,
        keep_change=1.0,
        goal_kind_scalar=-0.9,  # GOAL_LEAVE
        target_x_offset=0.0,
        target_y_offset=0.0,
        urgency=1.0,
    )
    decoded = decode_commander_action(cmd_leave, state_spaced.sim_state, spec.tables)
    assert bool(jnp.all(decoded.goal_kind == jnp.int8(GOAL_LEAVE)))

    next_state, _out = jax.jit(step_fn)(jax.random.key(42), state_spaced, cmd_leave, spec.tables)
    delta = np.asarray(next_state.sim_state.agents.pos - state_spaced.sim_state.agents.pos, dtype=np.float32)

    for b in range(batch_size):
        cmd_team = team[b, 0]
        for slot in range(cap_agents):
            if not (active[b, slot] and team[b, slot] == cmd_team):
                continue
            if ctrl_mask[b, slot]:
                # Controlled teammate followed commander GOAL_LEAVE -> moved in -X away from objective at x=+200.
                assert delta[b, slot, 0] < -10.0
            else:
                # Uncontrolled teammate ignored commander and ran NPC policy -> moved purely in -Y.
                assert delta[b, slot, 1] < -10.0
                assert abs(delta[b, slot, 0]) < 1e-3

    # Also verify train_level2_core runs cleanly with partial_control_prob=1.0.
    l2_res = train_level2_core(
        spec,
        tmp_path / "l2_partial",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            partial_control_prob=1.0,
            min_controlled_bots=1,
        ),
    )
    assert l2_res.steps_completed == 1
    assert l2_res.checkpoint_path is not None


def test_checkpoint_extra_meta_and_cli_hierarchy_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    default_map_4: Any,
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
) -> None:
    """Checkpoint extra_meta records hierarchy fields and CLI parses lower-checkpoint and partial-control-prob."""
    l0_ckpt, l1_ckpt = tiny_l0_and_l1_checkpoints
    l0_meta = json.loads((l0_ckpt / "meta.json").read_text(encoding="utf-8"))
    l0_extra = l0_meta["extra_meta"]
    assert l0_extra["hierarchy_version"] == HIERARCHY_VERSION
    assert l0_extra["commander_mode"] is False
    assert l0_extra["lower_checkpoint"] is None
    assert l0_extra["lower_checkpoint_digest"] is None
    assert l0_extra["l0_checkpoint"] is None
    assert l0_extra["l0_checkpoint_digest"] is None
    assert l0_extra["partial_control_prob"] == 0.0
    assert l0_extra["action_space"] == "flat_bot"

    l2_res = train_level2_core(
        default_map_4,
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
            lower_checkpoint=l1_ckpt,
            l0_checkpoint=l0_ckpt,
            partial_control_prob=0.5,
        ),
    )
    assert l2_res.checkpoint_path is not None
    l2_meta = json.loads((l2_res.checkpoint_path / "meta.json").read_text(encoding="utf-8"))
    l2_extra = l2_meta["extra_meta"]
    assert l2_extra["commander_mode"] is True
    assert l2_extra["lower_checkpoint"] == str(l1_ckpt)
    expected_l1_digest = compute_checkpoint_digest(l1_ckpt)
    expected_l0_digest = compute_checkpoint_digest(l0_ckpt)
    assert len(expected_l1_digest) == 64
    assert len(expected_l0_digest) == 64
    assert l2_extra["lower_checkpoint_digest"] == expected_l1_digest
    assert l2_extra["l0_checkpoint"] == str(l0_ckpt)
    assert l2_extra["l0_checkpoint_digest"] == expected_l0_digest
    assert l2_extra["partial_control_prob"] == 0.5
    assert l2_extra["action_space"] == "commander_orders"
    assert l2_extra["stride"] == 10
    l2_run = json.loads(l2_res.run_info_path.read_text(encoding="utf-8"))
    assert l2_run["lower_checkpoint_digest"] == expected_l1_digest
    assert l2_run["l0_checkpoint_digest"] == expected_l0_digest

    # Verify CLI wires --lower-checkpoint, --l0-checkpoint, and --partial-control-prob into CoreTrainConfig.
    captured: list[CoreTrainConfig] = []

    def _fake_l2(maps: Any, run_dir: Path, cfg: CoreTrainConfig) -> CoreTrainResult:
        del maps
        captured.append(cfg)
        return CoreTrainResult(
            level="level2",
            run_dir=run_dir,
            steps_completed=1,
            final_metrics={"mean_reward": 0.0},
            run_info_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            elapsed_seconds=0.01,
        )

    from mapgen.sim.core import train_runner  # noqa: PLC0415

    monkeypatch.setattr(train_runner, "train_level2_core", _fake_l2)
    monkeypatch.setattr(cli, "_require_checks", lambda run_dir, curriculum: None)

    cfg_path = tmp_path / "l2.yaml"
    cfg_path.write_text("seed: 1\ncurriculum: level2\nppo_iterations: 1\nrollout_episodes: 2\n", encoding="utf-8")
    lower_dir = tmp_path / "ckpt_l1"
    l0_dir = tmp_path / "ckpt_l0"

    rc = cli.main(
        [
            "sim",
            "train",
            "--config",
            str(cfg_path),
            "--run-dir",
            str(tmp_path / "cli_run"),
            "--lower-checkpoint",
            str(lower_dir),
            "--l0-checkpoint",
            str(l0_dir),
            "--partial-control-prob",
            "0.75",
        ]
    )
    assert rc == 0
    assert len(captured) == 1
    assert captured[0].lower_checkpoint == lower_dir
    assert captured[0].l0_checkpoint == l0_dir
    assert captured[0].partial_control_prob == 0.75
    assert captured[0].decision_stride == 10


def test_lower_checkpoint_obs_dim_mismatch_raises_and_pickup_suffix_allowed(
    tmp_path: Path,
    default_map_4: Any,
    tiny_l0_and_l1_checkpoints: tuple[Path, Path],
) -> None:
    """Mismatched ray count, obs_dim, or obs_layout_version raises ValueError; pickup suffix is zero-padded."""
    l0_ckpt, _ = tiny_l0_and_l1_checkpoints
    l0_pol = load_core_policy(l0_ckpt)
    ckpt_l0_obs_dim = int(l0_pol.meta["obs_dim"])

    # Loading a 16-ray-bucket lower policy into a 32-ray L1 env must fail with ValueError naming both widths.
    spec_32 = default_training_map_spec(num_agents=4, num_rays=32, enable_rays=True)
    expected_32_l0 = l0_obs_dim(spec_32.config.caps)
    expected_32_full = obs_dim(spec_32.config.caps)
    assert expected_32_l0 != ckpt_l0_obs_dim
    with pytest.raises(ValueError, match=rf"obs_dim={ckpt_l0_obs_dim}.*obs_dim={expected_32_l0} or {expected_32_full}"):
        make_level1_hierarchical_env(
            spec_32.tables,
            spec_32.config,
            lower_policy=l0_pol,
            decision_stride=3,
            batch_size=2,
            rules=spec_32.rules,
        )

    with pytest.raises(ValueError, match=rf"obs_dim={ckpt_l0_obs_dim}.*obs_dim={expected_32_l0} or {expected_32_full}"):
        train_level1_core(
            spec_32,
            tmp_path / "l1_mismatch",
            CoreTrainConfig(
                iterations=1,
                batch_size=2,
                horizon=4,
                hidden_dim=16,
                num_minibatches=2,
                num_epochs=1,
                num_agents=4,
                num_rays=32,
                decision_stride=3,
                lower_checkpoint=l0_ckpt,
            ),
        )

    with pytest.raises(ValueError, match=rf"obs_dim={ckpt_l0_obs_dim}.*obs_dim={expected_32_l0} or {expected_32_full}"):
        make_level2_commander_env_from_map_spec(
            spec_32,
            decision_stride=4,
            batch_size=2,
            lower_policy=l0_pol,
        )

    # Incompatible obs_layout_version in extra_meta must also raise ValueError.
    spec_8 = default_map_4
    bad_layout_pol = l0_pol._replace(
        meta={**l0_pol.meta, "extra_meta": {**l0_pol.meta["extra_meta"], "obs_layout_version": 999}}
    )
    with pytest.raises(ValueError, match="obs_layout_version"):
        make_level1_hierarchical_env(
            spec_8.tables,
            spec_8.config,
            lower_policy=bad_layout_pol,
            decision_stride=3,
            batch_size=2,
            rules=spec_8.rules,
        )

    # Direct frozen evaluation refuses incompatible observation widths instead of slicing or padding arbitrarily.
    bad_obs = jnp.zeros((2, ckpt_l0_obs_dim + 3), dtype=jnp.float32)
    h0 = jnp.zeros((2, 16), dtype=jnp.float32)
    d0 = jnp.zeros((2,), dtype=jnp.bool_)
    with pytest.raises(ValueError, match="observation width"):
        eval_frozen_policy_single(l0_pol, bad_obs, h0, d0)

    # L0 trained with pickup_order_prob > 0 has obs_dim == pickup_order_obs_dim(caps) and IS accepted under L1.
    l0_pickup_res = train_level0_core(
        spec_8,
        tmp_path / "l0_pickup",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            pickup_order_prob=0.5,
            seed=9,
        ),
    )
    assert l0_pickup_res.checkpoint_path is not None
    l0_pickup_pol = load_core_policy(l0_pickup_res.checkpoint_path)
    expected_pickup_dim = pickup_order_obs_dim(spec_8.config.caps)
    assert int(l0_pickup_pol.meta["obs_dim"]) == expected_pickup_dim
    assert expected_pickup_dim == l0_obs_dim(spec_8.config.caps) + PICKUP_ORDER_OBS_DIM

    _, rst_p, step_p = make_level1_hierarchical_env(
        spec_8.tables,
        spec_8.config,
        lower_policy=l0_pickup_pol,
        decision_stride=2,
        batch_size=2,
        rules=spec_8.rules,
    )
    st_p, _ = jax.jit(rst_p)(jax.random.key(1), spec_8.tables)
    zero_l1 = jnp.zeros((2, L1_ACTION_DIM), dtype=jnp.float32)
    st_p_next, out_p = jax.jit(step_p)(jax.random.key(2), st_p, zero_l1, spec_8.tables)
    assert bool(jnp.all(jnp.isfinite(out_p.obs)))
    assert bool(jnp.all(jnp.isfinite(st_p_next.sim_state.agents.pos)))


def test_l1_and_l2_dense_shaping_rewards_combat_and_objective_progress(default_map_4: Any) -> None:
    """L1 and L2 dense shaping produce float32 non-zero rewards on damage, kills, deaths, and capture progress."""
    assert CoreTrainConfig().use_dense_shaping is True

    spec = default_map_4
    shaping = DenseRewardShaping(
        damage_scale=0.01,
        kill_reward=0.5,
        death_penalty=-0.5,
        capture_progress_scale=0.5,
        stage_complete_reward=1.0,
    )

    # Unit check on compute_dense_step_shaping for damage, kills, deaths, capture progress, and stage completion.
    _, rst_l1, step_l1 = make_level1_env_from_map_spec(
        spec,
        decision_stride=2,
        batch_size=2,
        auto_reset=False,
        reward_shaping=shaping,
    )
    sim0, _ = jax.jit(rst_l1)(jax.random.key(31), spec.tables)
    sim1 = sim0._replace(
        objectives=sim0.objectives._replace(capture_progress=jnp.asarray([0.25, 0.0], dtype=jnp.float32))
    )
    step_info = {
        "damage_dealt": jnp.asarray([[40.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
        "kills": jnp.asarray([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=jnp.int32),
        "deaths": jnp.asarray([[0, 0, 0, 0], [1, 0, 0, 0]], dtype=jnp.int32),
        "stage_captured": jnp.asarray([False, True], dtype=jnp.bool_),
    }
    shaped_l1 = compute_dense_step_shaping(
        sim0,
        sim1,
        step_info,
        controlled_agent=0,
        attacking_team=TEAM_SECURITY,
        shaping=shaping,
        controlled_mask=None,
    )
    assert shaped_l1.dtype == jnp.float32
    # Lane 0: 0.01*40 + 0.5*1 + 0.5*(0.25 - 0.0) = 1.025
    # Lane 1: -0.5*1 + 0.5*(1.0 - 0.0) + 1.0*1 = 1.0
    np.testing.assert_allclose(np.asarray(shaped_l1), [1.025, 1.0], atol=1e-5)

    # L2 team-masked shaping averages combat across controlled teammates and preserves objective shaping.
    ctrl_mask = jnp.asarray([[True, True, False, False], [True, True, False, False]], dtype=jnp.bool_)
    shaped_l2 = compute_dense_step_shaping(
        sim0,
        sim1,
        step_info,
        controlled_agent=0,
        attacking_team=TEAM_SECURITY,
        shaping=shaping,
        controlled_mask=ctrl_mask,
    )
    assert shaped_l2.dtype == jnp.float32
    # Lane 0: (0.01*40 + 0.5*1)/2 + 0.5*0.25 = 0.575
    # Lane 1: (-0.5*1)/2 + 0.5*1.0 + 1.0 = 1.25
    np.testing.assert_allclose(np.asarray(shaped_l2), [0.575, 1.25], atol=1e-5)

    # End-to-end L1 and L2 step inside the capture zone yields positive dense reward vs 0.0 when disabled.
    assert spec.tables.objective_zones is not None
    obj_xyz = spec.tables.objective_zones[0, :3]
    is_att = sim0.agents.team == jnp.int8(TEAM_SECURITY)
    att_on_zone_pos = jnp.where(
        is_att[..., None],
        jnp.broadcast_to(obj_xyz[None, None, :], sim0.agents.pos.shape),
        jnp.broadcast_to(jnp.asarray([-200.0, 0.0, 0.0], dtype=jnp.float32), sim0.agents.pos.shape),
    )
    zone_sim = sim0._replace(agents=sim0.agents._replace(pos=att_on_zone_pos))
    zero_l1 = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32)

    _, _, step_l1_sparse = make_level1_env_from_map_spec(
        spec,
        decision_stride=2,
        batch_size=2,
        auto_reset=False,
        reward_shaping=None,
    )
    _, out_l1_dense = jax.jit(step_l1)(jax.random.key(32), zone_sim, zero_l1, spec.tables)
    _, out_l1_sparse = jax.jit(step_l1_sparse)(jax.random.key(32), zone_sim, zero_l1, spec.tables)
    assert out_l1_dense.reward.dtype == jnp.float32
    assert bool(jnp.all(out_l1_dense.reward > jnp.float32(0.0)))
    np.testing.assert_allclose(np.asarray(out_l1_sparse.reward), [0.0, 0.0], atol=1e-6)

    _, rst_l2, step_l2_dense = make_level2_commander_env_from_map_spec(
        spec,
        decision_stride=2,
        batch_size=2,
        auto_reset=False,
        reward_shaping=DEFAULT_DENSE_SHAPING,
    )
    _, _, step_l2_sparse = make_level2_commander_env_from_map_spec(
        spec,
        decision_stride=2,
        batch_size=2,
        auto_reset=False,
        reward_shaping=None,
    )
    h_state, _ = jax.jit(rst_l2)(jax.random.key(33), spec.tables)
    h_zone = h_state._replace(sim_state=h_state.sim_state._replace(agents=zone_sim.agents))
    cmd_act = _build_commander_action(2, goal_kind_scalar=0.8)
    _, out_l2_dense = jax.jit(step_l2_dense)(jax.random.key(34), h_zone, cmd_act, spec.tables)
    _, out_l2_sparse = jax.jit(step_l2_sparse)(jax.random.key(34), h_zone, cmd_act, spec.tables)
    assert out_l2_dense.reward.dtype == jnp.float32
    assert bool(jnp.all(out_l2_dense.reward > jnp.float32(0.0)))
    np.testing.assert_allclose(np.asarray(out_l2_sparse.reward), [0.0, 0.0], atol=1e-6)
