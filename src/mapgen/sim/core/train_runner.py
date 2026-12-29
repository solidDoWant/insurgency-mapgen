"""Production L0/L1/L2 RL training entry points over the unified JAX simulator core.

Bridges :class:`~mapgen.sim.map.SimMap` (or pre-converted :class:`~mapgen.sim.core.map_bridge.MapSpec`)
inputs through :func:`~mapgen.sim.core.map_bridge.map_spec_from_simmap` and the flat L0/L1/L2
adapters (with :func:`~mapgen.sim.core.scripted_policy.scripted_sim_action` driving non-controlled
NPC slots by default) into :func:`~mapgen.sim.rl_trainer_core.make_train_step`, writing standard
``run.json`` and ``metrics.jsonl`` artifacts to the run directory.

This module performs no JAX array allocation at import time and contains zero imports of legacy
simulator modules.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.atomic import write_text_atomic
from mapgen.sim.core.adapters import (
    DEFAULT_DENSE_SHAPING,
    DEFAULT_PICKUP_GRENADE_PROB,
    DEFAULT_PICKUP_REWARD,
    DEFAULT_PICKUP_SPAWN_RADIUS,
    FLAT_ACTION_DIM,
    PICKUP_ACTION_DIM,
    DenseRewardShaping,
    NpcPolicyFn,
    _apply_variable_defenders,
    _attach_pickup_reward_and_info,
    _decode_step_action,
    _extract_commander_obs,
    _finalize_step_info,
    _merge_controlled_action,
    _sample_l0_pickup_state,
    _select_lane_mask,
    _validate_defender_range,
    compute_dense_step_shaping,
    decode_flat_action,
    make_level0_env_from_map_spec,
    make_level1_env_from_map_spec,
    pickup_order_obs_dim,
)
from mapgen.sim.core.checkpoint import (
    LoadedCorePolicy,
    _read_checkpoint_meta,
    compute_checkpoint_digest,
    load_core_checkpoint,
    load_core_policy,
    save_core_checkpoint,
)
from mapgen.sim.core.hierarchy import (
    HIERARCHY_VERSION,
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    build_differential_lr_optimizer,
    decode_l1_directive,
    eval_frozen_policy_single,
    make_level1_hierarchical_env,
    make_level2_commander_env_from_map_spec,
    policy_hidden_dim,
    project_l1_directive_obs,
    validate_lower_policy_obs_dim,
)
from mapgen.sim.core.map_bridge import (
    USE_DEFAULT_WEAPON_STATS,
    MapSpec,
    _build_ballistics_from_weapon_stats,
    map_spec_from_simmap,
    resolve_weapon_stats_doc,
)
from mapgen.sim.core.map_cache import load_or_build_map_spec, release_map_spec
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import (
    ScriptedPolicyParams,
    default_l1_opponent_mix,
    make_opponent_mix_npc_policy,
    scripted_sim_action,
)
from mapgen.sim.core.state import (
    DEFAULT_AGENTS,
    DEFAULT_RAYS,
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_TIMEOUT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    bucket_caps_for,
)
from mapgen.sim.core.step import (
    L0_MACRO_OBS_INDICES,
    OBS_LAYOUT_VERSION,
    _build_obs,
    _resolve_rules_and_max_ticks,
    default_core_obs_min_std,
    mask_l0_macro_obs,
    obs_dim,
    randomize_episode_round_clock,
    randomize_episode_stage,
    sim_reset,
    sim_step,
)
from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    PRNGKey,
    ResetFn,
    RolloutCarry,
    StepFn,
    StepOut,
    make_step_out,
)
from mapgen.sim.heartbeat import FINISHED, Heartbeat
from mapgen.sim.map import SimMap, read_sim_map
from mapgen.sim.rl_dist import tanh_gaussian_mode
from mapgen.sim.rl_league import HERStrategy, PFSPMode
from mapgen.sim.rl_norm import (
    DEFAULT_OBS_MIN_STD,
    ObsMinStd,
    RunningStats,
    init_running_stats,
    obs_min_std_from_meta,
    validate_obs_min_std,
)
from mapgen.sim.rl_rnn import init_gru_carry
from mapgen.sim.rl_trainer_core import (
    ActionDistMode,
    ActorCriticParams,
    RecurrentActorCritic,
    RecurrentPolicyState,
    TrainerConfig,
    ValueMode,
    init_train_state,
    make_train_step_with_params,
    pfsp_select_opponent,
)

type CoreLevel = Literal["level0", "level1", "level2"]
type MapSource = SimMap | MapSpec | Path | Sequence[SimMap | MapSpec | Path]

RUN_INFO_NAME: Final = "run.json"
METRICS_NAME: Final = "metrics.jsonl"
STAGES_NAME: Final = "stages.json"
STAGES_SCHEMA_VERSION: Final = 1
CHECKPOINTS_DIR_NAME: Final = "checkpoints"
LATEST_CHECKPOINT_NAME: Final = "latest"
RUN_SCHEMA: Final = "core_train_run"
RUN_SCHEMA_VERSION: Final = 1
DEFAULT_PFSP_EMA_ALPHA: Final = 0.2

DEFAULT_STRIDES: Final[dict[CoreLevel, int]] = {
    "level0": 1,
    "level1": 6,
    "level2": 10,
}

# Negative pre-tanh bias on rare trigger channels (jump=7, slide=8, fire=9, reload=10,
# throw_frag=12, detonate_c4=13) so untrained policies do not spam triggers at tick 0.
_RARE_TRIGGER_CHANNELS: Final[frozenset[int]] = frozenset({7, 8, 9, 10, 12, 13})
_RARE_TRIGGER_INIT_BIAS: Final[float] = -1.5


def default_flat_action_init_bias(action_dim: int = FLAT_ACTION_DIM) -> tuple[float, ...]:
    """Return initial actor bias vector with negative bias on rare flat-action trigger channels."""
    if action_dim < 1:
        raise ValueError(f"action_dim must be >= 1, got {action_dim}")
    return tuple(_RARE_TRIGGER_INIT_BIAS if idx in _RARE_TRIGGER_CHANNELS else 0.0 for idx in range(action_dim))


_USE_DEFAULT_NPC: Final = object()


def _validate_mix_weights(weights: tuple[float, ...] | None) -> None:
    """Validate optional L1 opponent-mix weights."""
    if weights is None:
        return
    if len(weights) == 0:
        raise ValueError("l1_opponent_mix_weights must be non-empty")
    if any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
        raise ValueError(f"l1_opponent_mix_weights must be non-negative with positive sum, got {weights}")


@dataclass(frozen=True, slots=True)
class CoreTrainConfig:
    """Configuration for a unified-core L0/L1/L2 recurrent PPO training run."""

    iterations: int = 10
    batch_size: int = 8
    horizon: int = 32
    hidden_dim: int = 64
    num_minibatches: int = 4
    num_epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.015
    use_bf16: bool = False
    value_mode: ValueMode = "popart"
    action_dist: ActionDistMode = "tanh_gaussian"
    use_obs_norm: bool = True
    chunk_len: int | None = None
    popart_beta: float | None = None
    obs_clip: float = 10.0
    obs_min_std: ObsMinStd | None = None
    num_agents: int = DEFAULT_AGENTS
    num_rays: int = DEFAULT_RAYS
    max_ticks: int | None = None
    decision_stride: int | None = None
    controlled_agent: int = 0
    seed: int = 1
    use_pfsp: bool = False
    pfsp_mode: PFSPMode = "hard"
    pfsp_pool_size: int = 4
    use_her: bool = False
    her_strategy: HERStrategy = "future"
    pickup_order_prob: float = 0.0
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS
    pickup_reward: float = DEFAULT_PICKUP_REWARD
    checkpoint_every: int = 50
    resume_from: Path | None = None
    lower_checkpoint: Path | None = None
    l0_checkpoint: Path | None = None
    partial_control_prob: float = 0.0
    min_controlled_bots: int = 1
    min_defenders: int | None = None
    max_defenders: int | None = None
    l1_opponent_mix_weights: tuple[float, ...] | None = None
    use_dense_shaping: bool = True
    dense_shaping: DenseRewardShaping = DEFAULT_DENSE_SHAPING
    control_full_team: bool = False
    randomize_stage: bool = False
    randomize_round_clock: bool = True
    map_rotate_every: int = 0
    map_cache_dir: Path | None = None
    action_init_bias: tuple[float, ...] | None = None
    include_l1_directive: bool = False
    directive_renew_ticks: int = 0
    unfreeze_lower_lr_scale: float = 0.0

    def _validate_hierarchy(self) -> None:
        if not (0.0 <= self.partial_control_prob <= 1.0):
            raise ValueError(f"partial_control_prob must be in [0.0, 1.0], got {self.partial_control_prob}")
        if self.min_controlled_bots < 1:
            raise ValueError(f"min_controlled_bots must be >= 1, got {self.min_controlled_bots}")
        if self.control_full_team and self.num_agents < 2:
            raise ValueError(f"control_full_team requires num_agents >= 2, got {self.num_agents}")
        if self.map_rotate_every < 0:
            raise ValueError(f"map_rotate_every must be >= 0, got {self.map_rotate_every}")
        if self.directive_renew_ticks < 0:
            raise ValueError(f"directive_renew_ticks must be >= 0, got {self.directive_renew_ticks}")
        if self.unfreeze_lower_lr_scale < 0.0:
            raise ValueError(f"unfreeze_lower_lr_scale must be >= 0.0, got {self.unfreeze_lower_lr_scale}")
        if self.obs_min_std is not None:
            validate_obs_min_std(self.obs_min_std)

    def __post_init__(self) -> None:
        if self.iterations < 0:
            raise ValueError(f"iterations must be >= 0, got {self.iterations}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.num_agents < 1:
            raise ValueError(f"num_agents must be >= 1, got {self.num_agents}")
        if self.num_rays < 1:
            raise ValueError(f"num_rays must be >= 1, got {self.num_rays}")
        if self.decision_stride is not None and self.decision_stride < 1:
            raise ValueError(f"decision_stride must be >= 1, got {self.decision_stride}")
        if self.controlled_agent < 0 or self.controlled_agent >= self.num_agents:
            raise ValueError(f"controlled_agent must be in [0, {self.num_agents}), got {self.controlled_agent}")
        if self.pfsp_pool_size < 1:
            raise ValueError(f"pfsp_pool_size must be >= 1, got {self.pfsp_pool_size}")
        if not (0.0 <= self.pickup_order_prob <= 1.0):
            raise ValueError(f"pickup_order_prob must be in [0.0, 1.0], got {self.pickup_order_prob}")
        if not (0.0 <= self.pickup_grenade_prob <= 1.0):
            raise ValueError(f"pickup_grenade_prob must be in [0.0, 1.0], got {self.pickup_grenade_prob}")
        if self.pickup_spawn_radius < 0.0:
            raise ValueError(f"pickup_spawn_radius must be >= 0.0, got {self.pickup_spawn_radius}")
        if self.checkpoint_every < 0:
            raise ValueError(f"checkpoint_every must be >= 0, got {self.checkpoint_every}")
        self._validate_hierarchy()
        _validate_defender_range(self.min_defenders, self.max_defenders)
        _validate_mix_weights(self.l1_opponent_mix_weights)

    def to_rl_trainer_config(
        self,
        *,
        level: CoreLevel | None = None,
        action_dim: int | None = None,
        obs_width: int | None = None,
        num_rays: int | None = None,
    ) -> TrainerConfig:
        """Build the matching :class:`~mapgen.sim.rl_trainer_core.TrainerConfig`."""
        resolved_bias = self.action_init_bias
        if resolved_bias is None and level != "level2":
            dim = FLAT_ACTION_DIM if action_dim is None else action_dim
            if dim >= FLAT_ACTION_DIM:
                resolved_bias = default_flat_action_init_bias(dim)
        resolved_min_std: ObsMinStd
        if self.obs_min_std is not None:
            resolved_min_std = self.obs_min_std
        elif level == "level2":
            resolved_min_std = 0.0
        else:
            rays = self.num_rays if num_rays is None else num_rays
            width = obs_dim(BucketCaps(rays=rays)) if obs_width is None else obs_width
            resolved_min_std = default_core_obs_min_std(width, num_rays=rays)
        return TrainerConfig(
            horizon=self.horizon,
            hidden_dim=self.hidden_dim,
            value_mode=self.value_mode,
            action_dist=self.action_dist,
            use_bf16=self.use_bf16,
            num_minibatches=self.num_minibatches,
            num_epochs=self.num_epochs,
            target_kl=self.target_kl,
            clip_eps=self.clip_eps,
            vf_clip_eps=self.vf_clip_eps,
            vf_coef=self.vf_coef,
            ent_coef=self.ent_coef,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            max_grad_norm=self.max_grad_norm,
            learning_rate=self.learning_rate,
            use_obs_norm=self.use_obs_norm,
            chunk_len=self.chunk_len,
            popart_beta=self.popart_beta,
            obs_clip=self.obs_clip,
            obs_min_std=resolved_min_std,
            action_init_bias=resolved_bias,
        )


@dataclass(frozen=True, slots=True)
class CoreTrainResult:
    """Summary returned after a unified-core training run completes."""

    level: CoreLevel
    run_dir: Path
    steps_completed: int
    final_metrics: dict[str, float]
    run_info_path: Path
    metrics_path: Path
    elapsed_seconds: float
    checkpoint_path: Path | None = None


def default_training_map_spec(
    *,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    enable_rays: bool = True,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> MapSpec:
    """Build a minimal walkable two-area :class:`MapSpec` for synthetic/smoke training runs."""
    caps = bucket_caps_for(areas=2, edges=2, agents=num_agents, rays=num_rays)
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([-200.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([200.0, 0.0, 0.0], dtype=jnp.float32))
    rects = jnp.zeros((caps.areas, 4), dtype=jnp.float32)
    rects = rects.at[0].set(jnp.asarray([-300.0, -100.0, -100.0, 100.0], dtype=jnp.float32))
    rects = rects.at[1].set(jnp.asarray([100.0, -100.0, 300.0, 100.0], dtype=jnp.float32))
    edge_src = jnp.zeros((caps.edges,), dtype=jnp.int32).at[0].set(0).at[1].set(1)
    edge_dst = jnp.zeros((caps.edges,), dtype=jnp.int32).at[0].set(1).at[1].set(0)
    edge_flags = jnp.zeros((caps.edges,), dtype=jnp.int16).at[0].set(1).at[1].set(1)
    walk_next = jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32)
    walk_next = walk_next.at[0, 0].set(0).at[0, 1].set(1).at[1, 0].set(0).at[1, 1].set(1)
    walk_dist = jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32)
    walk_dist = walk_dist.at[0, 0].set(0.0).at[0, 1].set(400.0).at[1, 0].set(400.0).at[1, 1].set(0.0)
    weapon_tables = _build_ballistics_from_weapon_stats(resolve_weapon_stats_doc(weapon_stats_doc))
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
        weapon_tables=weapon_tables,
        objective_zones=jnp.asarray([[200.0, 0.0, 0.0, 96.0, 0.0]], dtype=jnp.float32),
        spawn_zones=jnp.asarray([[[-200.0, 0.0, 0.0], [200.0, 0.0, 0.0]]], dtype=jnp.float32),
    )
    config = SimConfig(caps=caps, enable_rays=enable_rays, enable_gear_toggles=True)
    rules = ObjectiveRules(
        num_stages=1,
        stage_is_cache=(False,),
        attacking_team=TEAM_SECURITY,
    )
    return MapSpec(
        map_name="synthetic_arena",
        tables=tables,
        config=config,
        rules=rules,
        origin_xy=jnp.zeros((2,), dtype=jnp.float32),
        cell_size=16.0,
        wall_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        cover_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        valid_area_count=2,
        valid_edge_count=2,
        valid_door_count=0,
        valid_breakable_count=0,
    )


def _resolve_map_specs(
    maps: MapSource | None,
    *,
    num_agents: int,
    num_rays: int,
    enable_rays: bool,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    map_cache_dir: Path | None = None,
) -> list[MapSpec]:
    """Resolve a ``SimMap``, ``MapSpec``, ``Path``, or sequence into a non-empty list of :class:`MapSpec`."""
    if maps is None:
        return [
            default_training_map_spec(
                num_agents=num_agents,
                num_rays=num_rays,
                enable_rays=enable_rays,
                weapon_stats_doc=weapon_stats_doc,
            )
        ]

    items: list[SimMap | MapSpec | Path]
    if isinstance(maps, (SimMap, MapSpec, Path)):
        items = [maps]
    else:
        if len(maps) == 0:
            raise ValueError("maps sequence must be non-empty")
        items = list(maps)

    resolved: list[MapSpec] = []
    for item in items:
        if isinstance(item, MapSpec):
            if enable_rays and (not item.config.enable_rays or item.config.caps.rays < 1):
                raise ValueError("MapSpec passed to level0 training must have enable_rays=True and caps.rays >= 1")
            spec = item
        elif isinstance(item, Path):
            spec = load_or_build_map_spec(
                item,
                cache_dir=map_cache_dir,
                num_agents=num_agents,
                num_rays=num_rays,
                enable_rays=enable_rays,
                weapon_stats_doc=weapon_stats_doc,
                read_sim_map_fn=read_sim_map,
                map_spec_from_simmap_fn=map_spec_from_simmap,
            )
        else:
            spec = map_spec_from_simmap(
                item,
                weapon_stats_doc=weapon_stats_doc,
                num_agents=num_agents,
                num_rays=num_rays,
            )
        resolved.append(spec)

    ref_caps = resolved[0].config.caps
    ref_obs = obs_dim(ref_caps)
    for spec in resolved[1:]:
        cur_caps = spec.config.caps
        if obs_dim(cur_caps) != ref_obs or cur_caps.agents != ref_caps.agents or cur_caps.rays != ref_caps.rays:
            raise ValueError(
                f"All maps in a training run must share agent/ray capacities; "
                f"expected agents={ref_caps.agents}, rays={ref_caps.rays} ({resolved[0].map_name}), "
                f"got agents={cur_caps.agents}, rays={cur_caps.rays} ({spec.map_name})"
            )
    return resolved


def core_config_from_train_config(
    train_cfg: Any,
    *,
    level: CoreLevel = "level0",
) -> CoreTrainConfig:
    """Translate a duck-typed ``TrainConfig`` into :class:`CoreTrainConfig` without legacy imports."""
    iterations = int(getattr(train_cfg, "ppo_iterations", 10))
    batch_size = max(1, int(getattr(train_cfg, "rollout_episodes", 8)))
    horizon = int(getattr(train_cfg, "auto_reset_horizon", None) or 32)
    hidden_dim = int(getattr(train_cfg, "gru_hidden", 0) or getattr(train_cfg, "hidden", 64))
    num_minibatches = max(1, int(getattr(train_cfg, "ppo_minibatches", 1)))
    if (horizon * batch_size) % num_minibatches != 0:
        num_minibatches = 1
    num_epochs = max(1, int(getattr(train_cfg, "ppo_epochs", 4)))
    raw_dist = str(getattr(train_cfg, "action_dist", "tanh_gaussian"))
    action_dist: ActionDistMode = "beta" if raw_dist == "beta" else "tanh_gaussian"
    value_mode: ValueMode = "symlog" if bool(getattr(train_cfg, "use_symlog_value", False)) else "popart"
    rays_cfg = int(getattr(train_cfg, "rays", 0))
    num_rays = rays_cfg if rays_cfg > 0 else DEFAULT_RAYS
    return CoreTrainConfig(
        iterations=iterations,
        batch_size=batch_size,
        horizon=horizon,
        hidden_dim=hidden_dim,
        num_minibatches=num_minibatches,
        num_epochs=num_epochs,
        learning_rate=float(getattr(train_cfg, "ppo_learning_rate", 3e-4)),
        gamma=float(getattr(train_cfg, "gamma", 0.99)),
        gae_lambda=float(getattr(train_cfg, "gae_lambda", 0.95)),
        clip_eps=float(getattr(train_cfg, "clip_epsilon", 0.2)),
        vf_clip_eps=float(getattr(train_cfg, "value_clip", None) or 0.2),
        vf_coef=float(getattr(train_cfg, "value_coef", 0.5)),
        ent_coef=float(getattr(train_cfg, "entropy_coef", 0.01)),
        max_grad_norm=float(getattr(train_cfg, "max_grad_norm", 0.5)),
        target_kl=getattr(train_cfg, "target_kl", 0.015),
        use_bf16=bool(getattr(train_cfg, "use_bf16", False)),
        value_mode=value_mode,
        action_dist=action_dist,
        use_obs_norm=bool(getattr(train_cfg, "use_obs_norm", True)),
        popart_beta=getattr(train_cfg, "popart_beta", None),
        obs_clip=float(getattr(train_cfg, "obs_clip", 10.0)),
        obs_min_std=getattr(train_cfg, "obs_min_std", None),
        num_rays=num_rays,
        decision_stride=DEFAULT_STRIDES[level],
        seed=int(getattr(train_cfg, "seed", 1)),
    )


def _tables_cache_signature(spec: MapSpec) -> tuple[Any, ...]:
    """Return a hashable compile-cache key capturing config, rules, and static table shapes/dtypes."""
    leaf_sigs = tuple(
        (leaf.shape, str(leaf.dtype)) if isinstance(leaf, (jax.Array, np.ndarray)) else type(leaf).__name__
        for leaf in jax.tree_util.tree_leaves(spec.tables)
    )
    return (spec.config, spec.rules, leaf_sigs)


def _clone_tree[T](tree: T) -> T:
    """Copy every JAX array leaf in ``tree`` so donated updates never alias pool snapshots."""
    return jax.tree.map(lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x, tree)


def _select_tree[T](flag: jax.Array, on_true: T, on_false: T) -> T:
    """Branchlessly select between two PyTrees based on a scalar boolean array."""
    return jax.tree.map(lambda a, b: jnp.where(flag, a, b), on_true, on_false)


def update_pfsp_win_rate(
    win_rates: jax.Array,
    opponent_idx: int,
    wins: float,
    episodes: float,
    *,
    ema_alpha: float = DEFAULT_PFSP_EMA_ALPHA,
) -> jax.Array:
    """Update one opponent's EMA win rate from observed completed rollout outcomes."""
    if episodes <= 0.0:
        return win_rates
    observed = float(np.clip(wins / episodes, 0.0, 1.0))
    prev = float(jax.device_get(win_rates[opponent_idx]))
    updated = (1.0 - ema_alpha) * prev + ema_alpha * observed
    return win_rates.at[opponent_idx].set(jnp.float32(updated))


def _score_pfsp_outcome(outcome: jax.Array, ctrl_team: jax.Array, attacking_team: int) -> jax.Array:
    """Score terminal round outcome in ``[0.0, 1.0]`` from the controlled agent's perspective."""
    is_att = ctrl_team == jnp.int8(attacking_team)
    att_win = outcome == jnp.int8(OUTCOME_ATTACK_WIN)
    def_win = outcome == jnp.int8(OUTCOME_DEFEND_WIN)
    timeout = outcome == jnp.int8(OUTCOME_TIMEOUT)
    return jnp.where(
        att_win,
        jnp.where(is_att, jnp.float32(1.0), jnp.float32(0.0)),
        jnp.where(
            def_win | timeout,
            jnp.where(is_att, jnp.float32(0.0), jnp.float32(1.0)),
            jnp.float32(0.5),
        ),
    )


class _PfspCarry(NamedTuple):
    """Per-rollout carry holding the active PFSP opponent snapshot and cumulative outcome counts."""

    env_state: SimState
    opp_params: ActorCriticParams
    opp_obs_stats: RunningStats
    use_learned_opp: jax.Array
    opp_hidden: jax.Array
    lower_hidden: jax.Array
    wins: jax.Array
    episodes: jax.Array


class _PfspStrideCarry(NamedTuple):
    """Inner stride loop carry for multi-tick PFSP rollouts."""

    state: SimState
    opp_hidden: jax.Array
    lower_hidden: jax.Array
    final_obs: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    done: jax.Array
    wins: jax.Array
    episodes: jax.Array


class _PickupMetricsCarry(NamedTuple):
    """Per-lane cumulative pickup order counters carried across rollout steps."""

    env_state: Any
    ordered: jax.Array  # float32[B]
    completed: jax.Array  # float32[B]


def _unwrap_pfsp_carry(env_state: Any) -> _PfspCarry:
    """Extract the :class:`_PfspCarry` wrapper from an outer carry (e.g. pickup metrics)."""
    if isinstance(env_state, _PfspCarry):
        return env_state
    if isinstance(env_state, _PickupMetricsCarry) and isinstance(env_state.env_state, _PfspCarry):
        return env_state.env_state
    raise TypeError(f"Expected _PfspCarry inside env_state, got {type(env_state).__name__}")


def _replace_pfsp_carry(env_state: Any, new_pfsp: _PfspCarry) -> Any:
    """Return ``env_state`` with its :class:`_PfspCarry` replaced."""
    if isinstance(env_state, _PfspCarry):
        return new_pfsp
    if isinstance(env_state, _PickupMetricsCarry) and isinstance(env_state.env_state, _PfspCarry):
        return env_state._replace(env_state=new_pfsp)
    raise TypeError(f"Expected _PfspCarry inside env_state, got {type(env_state).__name__}")


def _pad_or_slice_obs(obs: jax.Array, target_dim: int) -> jax.Array:
    """Match trailing observation width to ``target_dim`` statically via zero-padding or slicing."""
    cur_dim = int(obs.shape[-1])
    if cur_dim == target_dim:
        return obs
    if cur_dim > target_dim:
        return obs[..., :target_dim]
    pad_w = target_dim - cur_dim
    return jnp.pad(obs, [(0, 0)] * (obs.ndim - 1) + [(0, pad_w)])


def _eval_pfsp_opponent_actions(
    model: RecurrentActorCritic,
    opp_params: ActorCriticParams,
    opp_obs_stats: RunningStats,
    opp_hidden: jax.Array,
    obs_all: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute deterministic flat actions ``[-1, 1]`` for all agents in parallel via ``vmap``."""
    obs_in = _pad_or_slice_obs(obs_all, model.obs_dim)
    batch_size = int(obs_in.shape[0])
    num_agents = int(obs_in.shape[1])
    hidden_dim = int(opp_hidden.shape[-1])

    def _one_agent(obs_a: jax.Array, hidden_a: jax.Array) -> tuple[jax.Array, jax.Array]:
        normed = model._norm_obs(obs_a, opp_obs_stats)
        enc = model.encode(opp_params, normed)
        no_done = jnp.zeros((batch_size,), dtype=jnp.bool_)
        next_h, feat = model.gru_step(opp_params.gru, hidden_a, enc, no_done)
        pi_raw = (feat @ opp_params.pi_w + opp_params.pi_b).astype(jnp.float32)
        if model.config.action_dist == "beta":
            a_raw, b_raw = jnp.split(pi_raw, 2, axis=-1)
            alpha = jax.nn.softplus(a_raw) + 1.0
            beta = jax.nn.softplus(b_raw) + 1.0
            act = 2.0 * (alpha / (alpha + beta)) - 1.0
        else:
            act = tanh_gaussian_mode(pi_raw)
        return act, next_h

    obs_ab = jnp.swapaxes(obs_in, 0, 1)
    hidden_ab = jnp.swapaxes(opp_hidden, 0, 1)
    act_ab, next_h_ab = jax.vmap(_one_agent)(obs_ab, hidden_ab)
    flat_act = jnp.swapaxes(act_ab, 0, 1)[:, :, :FLAT_ACTION_DIM].reshape((batch_size, num_agents, FLAT_ACTION_DIM))
    next_hidden = jnp.swapaxes(next_h_ab, 0, 1).reshape((batch_size, num_agents, hidden_dim))
    return flat_act, next_hidden


@dataclass(frozen=True, slots=True)
class _PfspEnvCtx:
    """Immutable configuration context shared by PFSP reset/step closures."""

    config: SimConfig
    active_rules: ObjectiveRules
    resolved_max: int
    batch_size: int
    num_agents: int
    controlled_agent: int
    enable_pickups: bool
    step_obs_dim: int
    step_action_dim: int
    hidden_dim: int
    stride: int
    pickup_order_prob: float
    pickup_grenade_prob: float
    pickup_spawn_radius: float
    pickup_reward: float
    model: RecurrentActorCritic
    all_agents_mask: jax.Array
    npc_policy: NpcPolicyFn | None = None
    lower_policy: LoadedCorePolicy | None = None
    min_defenders: int | None = None
    max_defenders: int | None = None
    reward_shaping: DenseRewardShaping | None = None
    randomize_stage: bool = False
    randomize_round_clock: bool = False
    mask_l0_macro: bool = False


def _pfsp_reset_sim(ctx: _PfspEnvCtx, key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
    """Reset the underlying ``SimState`` and return ``(sim_state, controlled_obs)``."""
    k_sim, k_def, k_pickup = jax.random.split(key, 3)
    sim_state, full_obs = sim_reset(k_sim, params, ctx.config, batch_size=ctx.batch_size, rules=ctx.active_rules)
    obs_dirty = False
    if ctx.randomize_stage and ctx.active_rules.num_stages > 1:
        k_stage = jax.random.fold_in(key, 7)
        sim_state = randomize_episode_stage(k_stage, sim_state, params, ctx.active_rules, config=ctx.config)
        obs_dirty = True
    if ctx.randomize_round_clock:
        k_clock = jax.random.fold_in(key, 8)
        sim_state = randomize_episode_round_clock(k_clock, sim_state, ctx.active_rules, max_ticks=ctx.resolved_max)
        obs_dirty = True
    if ctx.min_defenders is not None or ctx.max_defenders is not None:
        sim_state = _apply_variable_defenders(
            k_def,
            sim_state,
            attacking_team=ctx.active_rules.attacking_team,
            min_defenders=ctx.min_defenders,
            max_defenders=ctx.max_defenders,
        )
        obs_dirty = True
    if obs_dirty:
        full_obs = _build_obs(sim_state, ctx.config, max_ticks=ctx.resolved_max, tables=params)
    if ctx.enable_pickups:
        pickups = _sample_l0_pickup_state(
            k_pickup,
            sim_state,
            ctx.config.caps,
            controlled_agent=ctx.controlled_agent,
            pickup_order_prob=ctx.pickup_order_prob,
            pickup_grenade_prob=ctx.pickup_grenade_prob,
            pickup_spawn_radius=ctx.pickup_spawn_radius,
        )
        sim_state = sim_state._replace(pickups=pickups)
    ctrl_obs = _extract_commander_obs(
        full_obs,
        sim_state,
        controlled_agent=ctx.controlled_agent,
        controlled_mask=None,
        include_pickup_obs=ctx.enable_pickups,
    )
    if ctx.mask_l0_macro:
        ctrl_obs = mask_l0_macro_obs(ctrl_obs)
    return sim_state, ctrl_obs


def _pfsp_compute_opp_action(
    ctx: _PfspEnvCtx,
    npc_key: PRNGKey,
    pfsp_state: _PfspCarry,
    sim_state: SimState,
    params: SimStaticTables,
    *,
    opp_hidden: jax.Array,
) -> tuple[Any, jax.Array]:
    """Compute branchlessly blended learned-vs-scripted opponent actions for all slots."""
    scripted_act = (
        scripted_sim_action(npc_key, sim_state, params, ctx.config, rules=ctx.active_rules)
        if ctx.npc_policy is None
        else ctx.npc_policy(npc_key, sim_state, params, ctx.config, rules=ctx.active_rules)
    )
    obs_all = _build_obs(sim_state, ctx.config, max_ticks=ctx.resolved_max, tables=params)
    if ctx.mask_l0_macro:
        obs_all = mask_l0_macro_obs(obs_all)
    if ctx.enable_pickups:
        pad = jnp.zeros((ctx.batch_size, ctx.num_agents, pickup_order_obs_dim(ctx.config.caps)), dtype=jnp.float32)
        obs_all = jnp.concatenate([obs_all, pad], axis=-1)
    flat_opp, next_hidden = _eval_pfsp_opponent_actions(
        ctx.model, pfsp_state.opp_params, pfsp_state.opp_obs_stats, opp_hidden, obs_all
    )
    per_agent_acts = jax.vmap(
        lambda flat_a: decode_flat_action(
            flat_a,
            batch_size=ctx.batch_size,
            num_agents=ctx.num_agents,
            controlled_agent=ctx.controlled_agent,
            controlled_mask=ctx.all_agents_mask,
        ),
        in_axes=1,
        out_axes=0,
    )(flat_opp)
    agent_idx = jnp.arange(ctx.num_agents, dtype=jnp.int32)
    learned_act = jax.tree.map(lambda leaf: jnp.swapaxes(leaf[agent_idx, :, agent_idx], 0, 1), per_agent_acts)
    if sim_state.gear is None:
        learned_act = learned_act._replace(gear_toggles=None)
    blended = _select_tree(pfsp_state.use_learned_opp, learned_act, scripted_act)
    chosen_hidden = jnp.where(pfsp_state.use_learned_opp, next_hidden, opp_hidden)
    return blended, chosen_hidden


def _pfsp_finalize_reset(
    ctx: _PfspEnvCtx,
    k_rst: PRNGKey,
    params: SimStaticTables,
    state: _PfspCarry,
    post_state: SimState,
    *,
    final_obs: jax.Array,
    done: jax.Array,
    next_opp_hidden: jax.Array,
    next_lower_hidden: jax.Array,
    delta_wins: jax.Array,
    delta_episodes: jax.Array,
) -> tuple[_PfspCarry, jax.Array]:
    """Auto-reset done lanes while preserving PFSP opponent weights and cumulative counters."""
    reset_sim_state, reset_obs = _pfsp_reset_sim(ctx, k_rst, params)
    next_sim_state = _select_lane_mask(done, reset_sim_state, post_state)
    next_obs = jnp.where(done[:, None], reset_obs, final_obs)
    next_hidden = jnp.where(done[:, None, None], jnp.float32(0.0), next_opp_hidden)
    next_lower = jnp.where(done[:, None], jnp.float32(0.0), next_lower_hidden)
    next_carry = _PfspCarry(
        env_state=next_sim_state,
        opp_params=state.opp_params,
        opp_obs_stats=state.opp_obs_stats,
        use_learned_opp=state.use_learned_opp,
        opp_hidden=next_hidden,
        lower_hidden=next_lower,
        wins=state.wins + delta_wins,
        episodes=state.episodes + delta_episodes,
    )
    return next_carry, next_obs


def _make_pfsp_single_step(ctx: _PfspEnvCtx) -> StepFn[_PfspCarry, jax.Array, SimStaticTables]:
    """Build single-tick (level-0) PFSP step function."""

    def _step(
        key: PRNGKey, state: _PfspCarry, action: jax.Array, params: SimStaticTables
    ) -> tuple[_PfspCarry, StepOut]:
        k_npc, k_sim, k_rst = jax.random.split(key, 3)
        ctrl_action = _decode_step_action(
            action,
            resolved_batch=ctx.batch_size,
            step_action_dim=ctx.step_action_dim,
            num_agents=ctx.num_agents,
            controlled_agent=ctx.controlled_agent,
            active_mask=None,
            enable_pickups=ctx.enable_pickups,
        )
        if state.env_state.gear is None:
            ctrl_action = ctrl_action._replace(gear_toggles=None)
        opp_action, next_opp_hidden = _pfsp_compute_opp_action(
            ctx, k_npc, state, state.env_state, params, opp_hidden=state.opp_hidden
        )
        merged = _merge_controlled_action(
            ctrl_action, opp_action, ctx.num_agents, ctx.controlled_agent, controlled_mask=None
        )
        post_state, out = sim_step(
            k_sim, state.env_state, merged, params, ctx.config, rules=ctx.active_rules, max_ticks=ctx.resolved_max
        )
        final_obs = _extract_commander_obs(
            out.obs,
            post_state,
            controlled_agent=ctx.controlled_agent,
            controlled_mask=None,
            include_pickup_obs=ctx.enable_pickups,
        )
        if ctx.mask_l0_macro:
            final_obs = mask_l0_macro_obs(final_obs)
        ctrl_reward = out.reward[:, ctx.controlled_agent]
        info = _finalize_step_info(out.info, final_obs, None)
        if ctx.enable_pickups:
            ctrl_reward = _attach_pickup_reward_and_info(
                ctrl_reward,
                info,
                step_info=out.info,
                pre_state=state.env_state,
                next_state=post_state,
                resolved_batch=ctx.batch_size,
                pickup_reward=ctx.pickup_reward,
            )
        term, trunc = out.terminated, out.truncated
        scores = _score_pfsp_outcome(
            post_state.objectives.outcome,
            post_state.agents.team[:, ctx.controlled_agent],
            ctx.active_rules.attacking_team,
        )
        next_carry, next_obs = _pfsp_finalize_reset(
            ctx,
            k_rst,
            params,
            state,
            post_state,
            final_obs=final_obs,
            done=term | trunc,
            next_opp_hidden=next_opp_hidden,
            next_lower_hidden=state.lower_hidden,
            delta_wins=jnp.where(term, scores, jnp.float32(0.0)),
            delta_episodes=term.astype(jnp.float32),
        )
        return next_carry, make_step_out(next_obs, ctrl_reward, term, trunc, info=info)

    return _step


def _make_pfsp_strided_step(ctx: _PfspEnvCtx) -> StepFn[_PfspCarry, jax.Array, SimStaticTables]:
    """Build multi-tick strided (level-1/level-2) PFSP step function."""

    def _step(
        key: PRNGKey, state: _PfspCarry, action: jax.Array, params: SimStaticTables
    ) -> tuple[_PfspCarry, StepOut]:
        k_scan, k_rst = jax.random.split(key)
        anchored_directive = None
        if ctx.lower_policy is not None:
            l1_act = jnp.clip(jnp.asarray(action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
            l1_full = (
                jnp.zeros((ctx.batch_size, ctx.num_agents, L1_ACTION_DIM), dtype=jnp.float32)
                .at[:, ctx.controlled_agent, :]
                .set(l1_act)
            )
            anchored_directive = decode_l1_directive(l1_full, state.env_state.agents)
            static_ctrl_action = None
        else:
            static_ctrl_action = _decode_step_action(
                action,
                resolved_batch=ctx.batch_size,
                step_action_dim=ctx.step_action_dim,
                num_agents=ctx.num_agents,
                controlled_agent=ctx.controlled_agent,
                active_mask=None,
                enable_pickups=False,
            )
            if state.env_state.gear is None:
                static_ctrl_action = static_ctrl_action._replace(gear_toggles=None)
        init_sc = _PfspStrideCarry(
            state=state.env_state,
            opp_hidden=state.opp_hidden,
            lower_hidden=state.lower_hidden,
            final_obs=jnp.zeros((ctx.batch_size, ctx.step_obs_dim), dtype=jnp.float32),
            reward=jnp.zeros((ctx.batch_size,), dtype=jnp.float32),
            terminated=jnp.zeros((ctx.batch_size,), dtype=jnp.bool_),
            truncated=jnp.zeros((ctx.batch_size,), dtype=jnp.bool_),
            done=jnp.zeros((ctx.batch_size,), dtype=jnp.bool_),
            wins=jnp.zeros((ctx.batch_size,), dtype=jnp.float32),
            episodes=jnp.zeros((ctx.batch_size,), dtype=jnp.float32),
        )

        def _body(sc: _PfspStrideCarry, tick_key: PRNGKey) -> tuple[_PfspStrideCarry, None]:
            k_npc, k_sim = jax.random.split(tick_key)
            if ctx.lower_policy is not None:
                assert anchored_directive is not None
                obs_all = _build_obs(sc.state, ctx.config, max_ticks=ctx.resolved_max, tables=params)
                dir_obs = project_l1_directive_obs(anchored_directive, sc.state.agents)[:, ctx.controlled_agent, :]
                l0_act, tick_lower_h = eval_frozen_policy_single(
                    ctx.lower_policy, obs_all[:, ctx.controlled_agent, :], sc.lower_hidden, sc.done, suffix=dir_obs
                )
                tick_ctrl_action = decode_flat_action(
                    l0_act[:, :FLAT_ACTION_DIM],
                    ctx.batch_size,
                    ctx.num_agents,
                    controlled_agent=ctx.controlled_agent,
                )
                if sc.state.gear is None:
                    tick_ctrl_action = tick_ctrl_action._replace(gear_toggles=None)
            else:
                assert static_ctrl_action is not None
                tick_ctrl_action = static_ctrl_action
                tick_lower_h = sc.lower_hidden
            opp_action, tick_hidden = _pfsp_compute_opp_action(
                ctx, k_npc, state, sc.state, params, opp_hidden=sc.opp_hidden
            )
            merged = _merge_controlled_action(
                tick_ctrl_action, opp_action, ctx.num_agents, ctx.controlled_agent, controlled_mask=None
            )
            stepped_state, out = sim_step(
                k_sim, sc.state, merged, params, ctx.config, rules=ctx.active_rules, max_ticks=ctx.resolved_max
            )
            was_done = sc.done
            step_obs = _extract_commander_obs(
                out.obs, stepped_state, controlled_agent=ctx.controlled_agent, controlled_mask=None
            )
            scores = _score_pfsp_outcome(
                stepped_state.objectives.outcome,
                stepped_state.agents.team[:, ctx.controlled_agent],
                ctx.active_rules.attacking_team,
            )
            just_term = (~was_done) & out.terminated
            tick_reward = out.reward[:, ctx.controlled_agent].astype(jnp.float32)
            if ctx.reward_shaping is not None:
                tick_reward = tick_reward + compute_dense_step_shaping(
                    sc.state,
                    stepped_state,
                    out.info,
                    controlled_agent=ctx.controlled_agent,
                    attacking_team=ctx.active_rules.attacking_team,
                    shaping=ctx.reward_shaping,
                    controlled_mask=None,
                    tables=params,
                    max_ticks=ctx.resolved_max,
                )
            next_sc = _PfspStrideCarry(
                state=_select_lane_mask(was_done, sc.state, stepped_state),
                opp_hidden=jnp.where(was_done[:, None, None], sc.opp_hidden, tick_hidden),
                lower_hidden=jnp.where(was_done[:, None], sc.lower_hidden, tick_lower_h),
                final_obs=jnp.where(was_done[:, None], sc.final_obs, step_obs),
                reward=jnp.where(was_done, sc.reward, sc.reward + tick_reward),
                terminated=jnp.where(was_done, sc.terminated, out.terminated),
                truncated=jnp.where(was_done, sc.truncated, out.truncated),
                done=was_done | out.terminated | out.truncated,
                wins=sc.wins + jnp.where(just_term, scores, jnp.float32(0.0)),
                episodes=sc.episodes + just_term.astype(jnp.float32),
            )
            return next_sc, None

        final_sc, _ = jax.lax.scan(_body, init_sc, jax.random.split(k_scan, ctx.stride))
        base_info: dict[str, Any] = {
            "outcome": final_sc.state.objectives.outcome,
            "tick": final_sc.state.tick,
            "episode_return": final_sc.state.episode_return,
        }
        info = _finalize_step_info(base_info, final_sc.final_obs, None)
        next_carry, next_obs = _pfsp_finalize_reset(
            ctx,
            k_rst,
            params,
            state,
            final_sc.state,
            final_obs=final_sc.final_obs,
            done=final_sc.done,
            next_opp_hidden=final_sc.opp_hidden,
            next_lower_hidden=final_sc.lower_hidden,
            delta_wins=final_sc.wins,
            delta_episodes=final_sc.episodes,
        )
        return next_carry, make_step_out(next_obs, final_sc.reward, final_sc.terminated, final_sc.truncated, info=info)

    return _step


def _build_pfsp_env(
    level: CoreLevel,
    map_spec: MapSpec,
    cfg: CoreTrainConfig,
    *,
    stride: int,
    rl_cfg: TrainerConfig,
    init_opp_params: ActorCriticParams,
    init_opp_obs_stats: RunningStats,
    track_pickups: bool,
    resolved_npc: NpcPolicyFn | None = None,
    lower_policy: LoadedCorePolicy | None = None,
) -> tuple[EnvSpec, ResetFn[_PfspCarry, jax.Array, SimStaticTables], StepFn[_PfspCarry, jax.Array, SimStaticTables]]:
    """Build a PFSP-capable flat core env whose opponent policy switches without recompilation."""
    caps = map_spec.config.caps
    if lower_policy is not None:
        validate_lower_policy_obs_dim(lower_policy, caps, role="lower policy")
    num_agents = int(caps.agents)
    active_rules, resolved_max = _resolve_rules_and_max_ticks(map_spec.rules, cfg.max_ticks)
    enable_pickups = level == "level0" and cfg.pickup_order_prob > 0.0
    step_obs_dim = pickup_order_obs_dim(caps) if enable_pickups else obs_dim(caps)
    if level == "level1" and lower_policy is not None:
        step_action_dim = L1_ACTION_DIM
    else:
        step_action_dim = PICKUP_ACTION_DIM if enable_pickups else FLAT_ACTION_DIM
    lower_h_dim = policy_hidden_dim(lower_policy)
    env_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(step_action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=cfg.batch_size,
        num_agents=1,
        max_episode_steps=max(1, (resolved_max + stride - 1) // stride),
    )
    ctx = _PfspEnvCtx(
        config=replace(map_spec.config, enable_gear_toggles=True),
        active_rules=active_rules,
        resolved_max=resolved_max,
        batch_size=cfg.batch_size,
        num_agents=num_agents,
        controlled_agent=cfg.controlled_agent,
        enable_pickups=enable_pickups,
        step_obs_dim=step_obs_dim,
        step_action_dim=step_action_dim,
        hidden_dim=cfg.hidden_dim,
        stride=stride,
        pickup_order_prob=cfg.pickup_order_prob,
        pickup_grenade_prob=cfg.pickup_grenade_prob,
        pickup_spawn_radius=cfg.pickup_spawn_radius,
        pickup_reward=cfg.pickup_reward,
        model=RecurrentActorCritic.from_spec(env_spec, rl_cfg),
        all_agents_mask=jnp.ones((cfg.batch_size, num_agents), dtype=jnp.bool_),
        npc_policy=resolved_npc,
        lower_policy=lower_policy,
        min_defenders=cfg.min_defenders if level == "level2" else None,
        max_defenders=cfg.max_defenders if level == "level2" else None,
        reward_shaping=cfg.dense_shaping if (level != "level0" and cfg.use_dense_shaping) else None,
        randomize_stage=cfg.randomize_stage and level != "level0",
        randomize_round_clock=cfg.randomize_round_clock,
        mask_l0_macro=(level == "level0"),
    )

    def pfsp_reset(key: PRNGKey, params: SimStaticTables) -> tuple[_PfspCarry, jax.Array]:
        sim_state, ctrl_obs = _pfsp_reset_sim(ctx, key, params)
        carry = _PfspCarry(
            env_state=sim_state,
            opp_params=_clone_tree(init_opp_params),
            opp_obs_stats=_clone_tree(init_opp_obs_stats),
            use_learned_opp=jnp.bool_(False),
            opp_hidden=jnp.zeros((cfg.batch_size, num_agents, cfg.hidden_dim), dtype=jnp.float32),
            lower_hidden=jnp.zeros((cfg.batch_size, lower_h_dim), dtype=jnp.float32),
            wins=jnp.zeros((cfg.batch_size,), dtype=jnp.float32),
            episodes=jnp.zeros((cfg.batch_size,), dtype=jnp.float32),
        )
        return carry, ctrl_obs

    pfsp_step = _make_pfsp_single_step(ctx) if stride == 1 else _make_pfsp_strided_step(ctx)
    if track_pickups:
        wrapped_reset, wrapped_step = _wrap_pickup_metrics(pfsp_reset, pfsp_step, cfg.batch_size)
        return (
            env_spec,
            cast(ResetFn[_PfspCarry, jax.Array, SimStaticTables], wrapped_reset),
            cast(StepFn[_PfspCarry, jax.Array, SimStaticTables], wrapped_step),
        )
    return env_spec, pfsp_reset, pfsp_step


def _wrap_pickup_metrics[StateT](
    reset_fn: ResetFn[StateT, jax.Array, SimStaticTables],
    step_fn: StepFn[StateT, jax.Array, SimStaticTables],
    batch_size: int,
) -> tuple[
    ResetFn[_PickupMetricsCarry, jax.Array, SimStaticTables],
    StepFn[_PickupMetricsCarry, jax.Array, SimStaticTables],
]:
    """Accumulate ``info['pickup_ordered']`` and ``info['pickup_completed']`` inside the rollout carry."""

    def tracked_reset(key: PRNGKey, params: SimStaticTables) -> tuple[_PickupMetricsCarry, jax.Array]:
        state, obs = reset_fn(key, params)
        zeros = jnp.zeros((batch_size,), dtype=jnp.float32)
        return _PickupMetricsCarry(env_state=state, ordered=zeros, completed=zeros), obs

    def tracked_step(
        key: PRNGKey,
        state: _PickupMetricsCarry,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[_PickupMetricsCarry, StepOut]:
        next_state, out = step_fn(key, state.env_state, action, params)
        ordered_raw = out.info.get("pickup_ordered")
        completed_raw = out.info.get("pickup_completed")
        delta_ord = (
            jnp.zeros((batch_size,), dtype=jnp.float32)
            if ordered_raw is None
            else jnp.asarray(ordered_raw, dtype=jnp.float32)
        )
        delta_comp = (
            jnp.zeros((batch_size,), dtype=jnp.float32)
            if completed_raw is None
            else jnp.asarray(completed_raw, dtype=jnp.float32)
        )
        next_carry = _PickupMetricsCarry(
            env_state=next_state,
            ordered=state.ordered + delta_ord,
            completed=state.completed + delta_comp,
        )
        return next_carry, out

    return tracked_reset, tracked_step


def _build_level_env(
    level: CoreLevel,
    map_spec: MapSpec,
    cfg: CoreTrainConfig,
    *,
    stride: int,
    resolved_npc: NpcPolicyFn | None,
    track_pickups: bool,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
) -> tuple[Any, Any, Any]:
    """Construct ``(env_spec, reset_fn, step_fn)`` for ``level`` with optional hierarchy and pickup tracking."""
    if cfg.control_full_team and level != "level1":
        raise ValueError(f"control_full_team is only supported for level1, got {level!r}")
    if level == "level0":
        env_spec, raw_reset_fn, raw_step_fn = make_level0_env_from_map_spec(
            map_spec,
            batch_size=cfg.batch_size,
            max_ticks=cfg.max_ticks,
            controlled_agent=cfg.controlled_agent,
            auto_reset=True,
            npc_policy=resolved_npc,
            pickup_order_prob=cfg.pickup_order_prob,
            pickup_grenade_prob=cfg.pickup_grenade_prob,
            pickup_spawn_radius=cfg.pickup_spawn_radius,
            pickup_reward=cfg.pickup_reward,
            include_l1_directive=cfg.include_l1_directive,
            directive_renew_ticks=cfg.directive_renew_ticks,
            randomize_round_clock=cfg.randomize_round_clock,
        )
    elif level == "level1":
        shaping = cfg.dense_shaping if cfg.use_dense_shaping else None
        if lower_policy is not None:
            env_spec, raw_reset_fn, raw_step_fn = make_level1_hierarchical_env(
                map_spec.tables,
                map_spec.config,
                lower_policy=lower_policy,
                decision_stride=stride,
                batch_size=cfg.batch_size,
                rules=map_spec.rules,
                max_ticks=cfg.max_ticks,
                controlled_agent=cfg.controlled_agent,
                auto_reset=True,
                npc_policy=resolved_npc,
                reward_shaping=shaping,
                control_full_team=cfg.control_full_team,
                randomize_stage=cfg.randomize_stage,
                randomize_round_clock=cfg.randomize_round_clock,
            )
        else:
            env_spec, raw_reset_fn, raw_step_fn = make_level1_env_from_map_spec(
                map_spec,
                decision_stride=stride,
                batch_size=cfg.batch_size,
                max_ticks=cfg.max_ticks,
                controlled_agent=cfg.controlled_agent,
                auto_reset=True,
                npc_policy=resolved_npc,
                reward_shaping=shaping,
                control_full_team=cfg.control_full_team,
                randomize_stage=cfg.randomize_stage,
                randomize_round_clock=cfg.randomize_round_clock,
            )
    else:
        shaping = cfg.dense_shaping if cfg.use_dense_shaping else None
        env_spec, raw_reset_fn, raw_step_fn = make_level2_commander_env_from_map_spec(
            map_spec,
            decision_stride=stride,
            batch_size=cfg.batch_size,
            max_ticks=cfg.max_ticks,
            controlled_agent=cfg.controlled_agent,
            auto_reset=True,
            npc_policy=resolved_npc,
            partial_control_prob=cfg.partial_control_prob,
            min_controlled_bots=cfg.min_controlled_bots,
            lower_policy=lower_policy,
            l0_policy=l0_policy,
            min_defenders=cfg.min_defenders,
            max_defenders=cfg.max_defenders,
            reward_shaping=shaping,
            randomize_stage=cfg.randomize_stage,
            randomize_round_clock=cfg.randomize_round_clock,
        )
    if track_pickups:
        reset_fn, step_fn = _wrap_pickup_metrics(
            cast(ResetFn[Any, jax.Array, SimStaticTables], raw_reset_fn),
            cast(StepFn[Any, jax.Array, SimStaticTables], raw_step_fn),
            cfg.batch_size,
        )
        return env_spec, reset_fn, step_fn
    return env_spec, raw_reset_fn, raw_step_fn


def _record_pickup_metrics(
    row: dict[str, float],
    env_state: Any,
    *,
    prev_ordered: list[float],
    prev_completed: list[float],
    map_idx: int,
) -> None:
    """Populate per-iteration and cumulative pickup completion fields in ``row``."""
    pickup_carry = cast(_PickupMetricsCarry, env_state)
    map_ordered = float(np.sum(jax.device_get(pickup_carry.ordered)))
    map_completed = float(np.sum(jax.device_get(pickup_carry.completed)))
    delta_ord = map_ordered - prev_ordered[map_idx]
    delta_comp = map_completed - prev_completed[map_idx]
    prev_ordered[map_idx] = map_ordered
    prev_completed[map_idx] = map_completed
    total_ordered = sum(prev_ordered)
    total_completed = sum(prev_completed)
    row["pickup_ordered"] = delta_ord
    row["pickup_completed"] = delta_comp
    row["pickup_ordered_total"] = total_ordered
    row["pickup_completed_total"] = total_completed
    row["pickup_completion_rate"] = (total_completed / total_ordered) if total_ordered > 0.0 else 0.0


@dataclass(slots=True)
class _PfspLeagueState:
    """Mutable host-side PFSP opponent snapshot pool and per-slot EMA win rates."""

    pool_size: int
    mode: PFSPMode
    snapshot_every: int
    rates: jax.Array
    # Slot 0 always represents the scripted baseline; slots 1..pool_size-1 hold learned snapshots.
    pool: list[tuple[ActorCriticParams, RunningStats] | None]
    prev_wins: list[float]
    prev_eps: list[float]
    next_write: int = 1
    active_idx: int = 0
    using_learned: bool = False
    _active_entry: tuple[ActorCriticParams, RunningStats] | None = None

    @classmethod
    def create(cls, cfg: CoreTrainConfig, *, num_maps: int = 1) -> _PfspLeagueState:
        """Create an initial PFSP league state with slot 0 reserved for the scripted baseline."""
        auto_every = max(1, cfg.iterations // max(1, cfg.pfsp_pool_size))
        snapshot_every = max(1, min(cfg.checkpoint_every, auto_every)) if cfg.checkpoint_every > 0 else auto_every
        return cls(
            pool_size=cfg.pfsp_pool_size,
            mode=cfg.pfsp_mode,
            snapshot_every=snapshot_every,
            rates=jnp.full((cfg.pfsp_pool_size,), 0.5, dtype=jnp.float32),
            pool=[None],
            prev_wins=[0.0] * num_maps,
            prev_eps=[0.0] * num_maps,
        )

    def inject_opponent(self, aux_key: PRNGKey, train_state: Any) -> Any:
        """Select an opponent via PFSP and inject its snapshot into ``train_state``."""
        prev_idx = self.active_idx
        prev_entry = self._active_entry
        opp_idx, _ = pfsp_select_opponent(aux_key, self.rates[: len(self.pool)], mode=self.mode)
        self.active_idx = int(jax.device_get(opp_idx))
        entry = self.pool[self.active_idx]
        self._active_entry = entry
        swapped = (self.active_idx != prev_idx) or (entry is not prev_entry)
        pfsp_carry = _unwrap_pfsp_carry(train_state.carry.env_state)
        next_opp_hidden = jnp.zeros_like(pfsp_carry.opp_hidden) if swapped else pfsp_carry.opp_hidden
        if entry is None:
            self.using_learned = False
            updated_pfsp = pfsp_carry._replace(
                use_learned_opp=jnp.bool_(False),
                opp_hidden=next_opp_hidden,
            )
        else:
            snap_params, snap_obs_stats = entry
            self.using_learned = True
            updated_pfsp = pfsp_carry._replace(
                opp_params=_clone_tree(snap_params),
                opp_obs_stats=_clone_tree(snap_obs_stats),
                use_learned_opp=jnp.bool_(True),
                opp_hidden=next_opp_hidden,
            )
        return train_state._replace(
            carry=train_state.carry._replace(env_state=_replace_pfsp_carry(train_state.carry.env_state, updated_pfsp))
        )

    def record_and_snapshot(self, row: dict[str, float], train_state: Any, step_idx: int, *, map_idx: int = 0) -> None:
        """Update EMA win rate from rollout outcomes, log PFSP fields, and periodically snapshot."""
        pfsp_after = _unwrap_pfsp_carry(train_state.carry.env_state)
        total_wins = float(np.sum(jax.device_get(pfsp_after.wins)))
        total_eps = float(np.sum(jax.device_get(pfsp_after.episodes)))
        delta_wins = total_wins - self.prev_wins[map_idx]
        delta_eps = total_eps - self.prev_eps[map_idx]
        self.prev_wins[map_idx] = total_wins
        self.prev_eps[map_idx] = total_eps
        self.rates = update_pfsp_win_rate(self.rates, self.active_idx, delta_wins, delta_eps)
        row["pfsp_opponent_idx"] = float(self.active_idx)
        row["pfsp_pool_size"] = float(len(self.pool))
        row["pfsp_opponent_win_rate"] = float(jax.device_get(self.rates[self.active_idx]))
        row["pfsp_episodes"] = float(delta_eps)
        row["pfsp_use_learned"] = float(self.using_learned)
        if self.pool_size > 1 and step_idx % self.snapshot_every == 0:
            snapshot = (_clone_tree(train_state.params), _clone_tree(train_state.obs_stats))
            if len(self.pool) < self.pool_size:
                self.pool.append(snapshot)
            else:
                self.pool[self.next_write] = snapshot
                self.next_write = 1 + (self.next_write % (self.pool_size - 1))


def _prepare_core_env(
    level: CoreLevel,
    map_spec: MapSpec,
    cfg: CoreTrainConfig,
    rl_cfg: TrainerConfig,
    *,
    stride: int,
    k_opp: PRNGKey,
    resolved_npc: NpcPolicyFn | None,
    track_pickups: bool,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
) -> tuple[Any, Any, Any]:
    """Construct the standard or PFSP-enabled env tuple for ``_train_core``."""
    if not cfg.use_pfsp:
        return _build_level_env(
            level,
            map_spec,
            cfg,
            stride=stride,
            resolved_npc=resolved_npc,
            track_pickups=track_pickups,
            lower_policy=lower_policy,
            l0_policy=l0_policy,
        )
    if level == "level2":
        raise ValueError("use_pfsp is only supported for flat level0/level1 policies, not level2 Team Commander")
    if cfg.control_full_team:
        raise ValueError("control_full_team is not supported with use_pfsp=True")
    probe_spec, _, _ = _build_level_env(
        level,
        map_spec,
        cfg,
        stride=stride,
        resolved_npc=None,
        track_pickups=False,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
    )
    probe_model = RecurrentActorCritic.from_spec(probe_spec, rl_cfg)
    init_opp_params = probe_model.init_params(k_opp)
    init_opp_obs_stats = init_running_stats(cast(ArraySpec, probe_spec.obs_spec).shape)
    return _build_pfsp_env(
        level,
        map_spec,
        cfg,
        stride=stride,
        rl_cfg=rl_cfg,
        init_opp_params=init_opp_params,
        init_opp_obs_stats=init_opp_obs_stats,
        track_pickups=track_pickups,
        resolved_npc=resolved_npc,
        lower_policy=lower_policy,
    )


def _write_stages_status(run_dir: Path, stage: str, state: str, step: int) -> None:
    """Atomically write ``stages.json`` so the live dashboard tracks run progress."""
    doc: dict[str, Any] = {
        "schema": STAGES_SCHEMA_VERSION,
        "current": stage,
        "step": int(step),
        "stages": {stage: {"state": state}},
    }
    write_text_atomic(run_dir / STAGES_NAME, json.dumps(doc, indent=2, sort_keys=True) + "\n")


def _compute_single_map_digest(map_spec: MapSpec) -> str:
    """Compute a deterministic SHA-256 hex digest covering ``map_spec`` metadata and static tables."""
    hasher = hashlib.sha256()
    header = {
        "map_name": map_spec.map_name,
        "cell_size": float(map_spec.cell_size),
        "origin_xy": [float(v) for v in np.asarray(jax.device_get(map_spec.origin_xy), dtype=np.float32).reshape(-1)],
        "valid_area_count": int(map_spec.valid_area_count),
        "valid_edge_count": int(map_spec.valid_edge_count),
        "valid_door_count": int(map_spec.valid_door_count),
        "valid_breakable_count": int(map_spec.valid_breakable_count),
    }
    hasher.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for path, leaf in jax.tree_util.tree_leaves_with_path(map_spec.tables):
        hasher.update(jax.tree_util.keystr(path).encode("utf-8"))
        if isinstance(leaf, (jax.Array, np.ndarray)):
            arr = np.ascontiguousarray(np.asarray(jax.device_get(leaf)))
            hasher.update(f"{arr.dtype}:{arr.shape}".encode())
            hasher.update(arr.tobytes())
        else:
            hasher.update(repr(leaf).encode("utf-8"))
    return hasher.hexdigest()


def _combine_map_digests(digests: Sequence[str]) -> str:
    """Combine ordered per-map SHA-256 hex digests into one deterministic digest."""
    if len(digests) == 1:
        return digests[0]
    hasher = hashlib.sha256()
    for digest in digests:
        hasher.update(digest.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _compute_maps_digest(map_specs: Sequence[MapSpec]) -> str:
    """Compute a deterministic SHA-256 hex digest covering one or more ``MapSpec`` entries in order."""
    return _combine_map_digests([_compute_single_map_digest(spec) for spec in map_specs])


def _build_checkpoint_extra_meta(
    map_specs: Sequence[MapSpec],
    *,
    stride: int,
    max_ticks: int,
    level: CoreLevel = "level0",
    cfg: CoreTrainConfig | None = None,
    obs_width: int | None = None,
    lower_checkpoint_digest: str | None = None,
    l0_checkpoint_digest: str | None = None,
) -> dict[str, Any]:
    """Build loader-verification metadata stored in checkpoint ``extra_meta``."""
    primary = map_specs[0]
    origin_xy = np.asarray(jax.device_get(primary.origin_xy), dtype=np.float32).reshape(-1)
    caps = primary.config.caps
    is_commander = level == "level2"
    lower_checkpoint = None if cfg is None or cfg.lower_checkpoint is None else str(cfg.lower_checkpoint)
    l0_checkpoint = None if cfg is None or cfg.l0_checkpoint is None else str(cfg.l0_checkpoint)
    resolved_lower_digest = lower_checkpoint_digest
    if resolved_lower_digest is None and cfg is not None and cfg.lower_checkpoint is not None:
        resolved_lower_digest = compute_checkpoint_digest(cfg.lower_checkpoint)
    resolved_l0_digest = l0_checkpoint_digest
    if resolved_l0_digest is None and cfg is not None and cfg.l0_checkpoint is not None:
        resolved_l0_digest = compute_checkpoint_digest(cfg.l0_checkpoint)
    per_map_digests = [_compute_single_map_digest(spec) for spec in map_specs]
    map_digests = {spec.map_name: digest for spec, digest in zip(map_specs, per_map_digests, strict=True)}
    partial_control_prob = 0.0 if cfg is None else float(cfg.partial_control_prob)
    include_l1_directive = False if cfg is None else bool(cfg.include_l1_directive)
    unfreeze_lower_lr_scale = 0.0 if cfg is None else float(cfg.unfreeze_lower_lr_scale)
    resolved_width = (
        obs_width if obs_width is not None else obs_dim(caps) + (L1_DIRECTIVE_DIM if include_l1_directive else 0)
    )
    obs_min_std_meta: float | list[float]
    if cfg is not None and cfg.obs_min_std is not None:
        obs_min_std_meta = list(cfg.obs_min_std) if isinstance(cfg.obs_min_std, tuple) else float(cfg.obs_min_std)
    elif is_commander:
        obs_min_std_meta = [0.0] * resolved_width
    else:
        obs_min_std_meta = list(default_core_obs_min_std(resolved_width, num_rays=int(caps.rays)))
    if is_commander:
        action_space = "commander_orders"
    elif level == "level1" and lower_checkpoint is not None:
        action_space = "l1_directive"
    else:
        action_space = "flat_bot"
    extra: dict[str, Any] = {
        "obs_layout_version": OBS_LAYOUT_VERSION,
        "hierarchy_version": HIERARCHY_VERSION,
        "maps": [spec.map_name for spec in map_specs],
        "map_digest": _combine_map_digests(per_map_digests),
        "map_digests": map_digests,
        "origin": [float(origin_xy[0]), float(origin_xy[1])],
        "stride": int(stride),
        "max_ticks": int(max_ticks),
        "dt": float(primary.config.dt),
        "caps": {
            "areas": int(caps.areas),
            "edges": int(caps.edges),
            "agents": int(caps.agents),
            "rays": int(caps.rays),
        },
        "team": int(primary.rules.attacking_team),
        "commander_mode": is_commander,
        "lower_checkpoint": lower_checkpoint,
        "lower_checkpoint_digest": resolved_lower_digest,
        "l0_checkpoint": l0_checkpoint,
        "l0_checkpoint_digest": resolved_l0_digest,
        "partial_control_prob": partial_control_prob,
        "include_l1_directive": include_l1_directive,
        "unfreeze_lower_lr_scale": unfreeze_lower_lr_scale,
        "obs_min_std": obs_min_std_meta,
        "action_space": action_space,
    }
    if level == "level0":
        extra["obs_zero_mask"] = list(L0_MACRO_OBS_INDICES)
    return extra


def _build_run_info(
    level: CoreLevel,
    map_specs: Sequence[MapSpec],
    cfg: CoreTrainConfig,
    *,
    stride: int,
    map_digest: str,
    map_digests: Mapping[str, str],
    lower_checkpoint_digest: str | None = None,
    l0_checkpoint_digest: str | None = None,
    resolved_npc: NpcPolicyFn | None,
    opponent_mix_count: int = 0,
) -> dict[str, Any]:
    """Build the JSON metadata dict written to ``run.json``."""
    primary = map_specs[0]
    run_info: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "version": RUN_SCHEMA_VERSION,
        "hierarchy_version": HIERARCHY_VERSION,
        "backend": "core",
        "level": level,
        "include_l1_directive": cfg.include_l1_directive,
        "unfreeze_lower_lr_scale": cfg.unfreeze_lower_lr_scale,
        "map_name": primary.map_name,
        "maps": [spec.map_name for spec in map_specs],
        "map_digest": map_digest,
        "map_digests": dict(map_digests),
        "seed": cfg.seed,
        "iterations": cfg.iterations,
        "batch_size": cfg.batch_size,
        "horizon": cfg.horizon,
        "decision_stride": stride,
        "hidden_dim": cfg.hidden_dim,
        "num_agents": int(primary.config.caps.agents),
        "num_rays": int(primary.config.caps.rays),
        "use_bf16": cfg.use_bf16,
        "value_mode": cfg.value_mode,
        "action_dist": cfg.action_dist,
        "use_obs_norm": cfg.use_obs_norm,
        "obs_min_std": (
            None
            if cfg.obs_min_std is None
            else (list(cfg.obs_min_std) if isinstance(cfg.obs_min_std, tuple) else float(cfg.obs_min_std))
        ),
        "use_pfsp": cfg.use_pfsp,
        "pfsp_mode": cfg.pfsp_mode,
        "pfsp_pool_size": cfg.pfsp_pool_size,
        "use_her": cfg.use_her,
        "her_strategy": cfg.her_strategy,
        "checkpoint_every": cfg.checkpoint_every,
        "resume_from": None if cfg.resume_from is None else str(cfg.resume_from),
        "commander_mode": level == "level2",
        "action_space": "commander_orders" if level == "level2" else "flat_bot",
        "lower_checkpoint": None if cfg.lower_checkpoint is None else str(cfg.lower_checkpoint),
        "lower_checkpoint_digest": lower_checkpoint_digest,
        "l0_checkpoint": None if cfg.l0_checkpoint is None else str(cfg.l0_checkpoint),
        "l0_checkpoint_digest": l0_checkpoint_digest,
        "partial_control_prob": float(cfg.partial_control_prob),
        "min_controlled_bots": int(cfg.min_controlled_bots),
        "control_full_team": bool(cfg.control_full_team),
        "randomize_stage": bool(cfg.randomize_stage),
        "randomize_round_clock": bool(cfg.randomize_round_clock),
        "npc_policy": (
            "none" if resolved_npc is None else getattr(resolved_npc, "__name__", type(resolved_npc).__name__)
        ),
    }
    if level == "level0":
        run_info["pickup_order_prob"] = cfg.pickup_order_prob
    elif level == "level1" and opponent_mix_count > 0:
        run_info["opponent_mix_count"] = opponent_mix_count
    elif level == "level2":
        run_info["min_defenders"] = cfg.min_defenders
        run_info["max_defenders"] = cfg.max_defenders
    return run_info


def _resolve_train_npc_policy(
    level: CoreLevel,
    cfg: CoreTrainConfig,
    npc_policy: NpcPolicyFn | object | None,
    opponent_mix: Sequence[ScriptedPolicyParams] | None,
    opponent_mix_weights: Sequence[float] | None,
) -> tuple[NpcPolicyFn | None, int]:
    """Resolve the active NPC policy and optional L1 opponent-mix profile count."""
    if opponent_mix is not None:
        if npc_policy is not _USE_DEFAULT_NPC and npc_policy is not None:
            raise ValueError("Provide at most one of npc_policy and opponent_mix")
        mix_profiles = tuple(opponent_mix)
        weights = cfg.l1_opponent_mix_weights if opponent_mix_weights is None else opponent_mix_weights
        return make_opponent_mix_npc_policy(mix_profiles, weights=weights), len(mix_profiles)
    if level == "level1" and npc_policy is _USE_DEFAULT_NPC and cfg.l1_opponent_mix_weights is not None:
        mix_profiles = default_l1_opponent_mix()
        return make_opponent_mix_npc_policy(mix_profiles, weights=cfg.l1_opponent_mix_weights), len(mix_profiles)
    resolved: NpcPolicyFn | None = (
        scripted_sim_action if npc_policy is _USE_DEFAULT_NPC else cast(NpcPolicyFn | None, npc_policy)
    )
    return resolved, 0


def _init_map_carry(
    key: PRNGKey,
    reset_fn: Any,
    tables: SimStaticTables,
    cfg: CoreTrainConfig,
) -> RolloutCarry:
    """Allocate a fresh distinct-buffer :class:`RolloutCarry` for an additional training map."""
    env_state, obs = reset_fn(key, tables)
    policy_batch = int(obs.shape[0])
    policy_state = RecurrentPolicyState(
        init_gru_carry(policy_batch, cfg.hidden_dim, jnp.float32),
        jnp.zeros((policy_batch,), dtype=jnp.bool_),
    )
    return _clone_tree(RolloutCarry(env_state, obs, policy_state))


def _prepare_map_envs(
    level: CoreLevel,
    map_specs: Sequence[MapSpec],
    cfg: CoreTrainConfig,
    rl_cfg: TrainerConfig,
    *,
    stride: int,
    k_opp: PRNGKey,
    resolved_npc: NpcPolicyFn | None,
    track_pickups: bool,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Build per-map ``(env_specs, reset_fns, step_fns)`` lists sharing the same policy contract."""
    num_maps = len(map_specs)
    env_specs: list[Any] = []
    reset_fns: list[Any] = []
    step_fns: list[Any] = []
    for map_idx, map_spec in enumerate(map_specs):
        k_opp_i = k_opp if num_maps == 1 else jax.random.fold_in(k_opp, map_idx)
        es_i, rfn_i, sfn_i = _prepare_core_env(
            level,
            map_spec,
            cfg,
            rl_cfg,
            stride=stride,
            k_opp=k_opp_i,
            resolved_npc=resolved_npc,
            track_pickups=track_pickups,
            lower_policy=lower_policy,
            l0_policy=l0_policy,
        )
        env_specs.append(es_i)
        reset_fns.append(rfn_i)
        step_fns.append(sfn_i)
    return env_specs, reset_fns, step_fns


def _select_map_idx(step_idx: int, num_maps: int, map_rotate_every: int) -> int:
    """Select the active map index for 1-based ``step_idx``."""
    if num_maps == 1:
        return 0
    if map_rotate_every > 0:
        return ((step_idx - 1) // map_rotate_every) % num_maps
    return (step_idx - 1) % num_maps


def _compile_map_train_steps(
    env_specs: Sequence[Any],
    step_fns: Sequence[Any],
    reset_fns: Sequence[Any],
    map_specs: Sequence[MapSpec],
    *,
    rl_cfg: TrainerConfig,
    cfg: CoreTrainConfig,
) -> list[Any]:
    """Compile one donated PPO step per unique map signature so matching buckets share kernels."""
    compiled_by_sig: dict[tuple[Any, ...], Any] = {}
    train_steps: list[Any] = []
    for i, map_spec in enumerate(map_specs):
        sig = _tables_cache_signature(map_spec)
        compiled = compiled_by_sig.get(sig)
        if compiled is None:
            compiled = make_train_step_with_params(
                env_specs[i],
                step_fns[i],
                reset_fns[i],
                rl_cfg,
                auto_reset=False,
                use_her=cfg.use_her,
                her_strategy=cfg.her_strategy,
            )
            compiled_by_sig[sig] = compiled
        train_steps.append(compiled)
    return train_steps


def _run_training_loop(
    train_state: Any,
    train_steps: Sequence[Any],
    map_specs: Sequence[MapSpec],
    map_carries: list[RolloutCarry] | None,
    *,
    level: CoreLevel,
    cfg: CoreTrainConfig,
    start_step: int,
    end_step: int,
    loop_key: PRNGKey,
    metrics_path: Path,
    checkpoints_dir: Path,
    obs_width: int,
    act_width: int,
    ckpt_extra_meta: dict[str, Any],
    track_pickups: bool,
    heartbeat: Heartbeat | None = None,
) -> tuple[Any, PRNGKey, dict[str, float]]:
    """Run the rotating single- or multi-map PPO loop, logging metrics and saving periodic checkpoints."""
    run_dir = metrics_path.parent
    num_maps = len(train_steps)
    league = _PfspLeagueState.create(cfg, num_maps=num_maps) if cfg.use_pfsp else None
    final_metrics: dict[str, float] = {}
    prev_ordered = [0.0] * num_maps
    prev_completed = [0.0] * num_maps
    metrics_mode = "a" if (cfg.resume_from is not None and metrics_path.is_file()) else "w"
    prev_map_idx: int | None = None

    with metrics_path.open(metrics_mode, encoding="utf-8") as mf:
        for step_idx in range(start_step + 1, end_step + 1):
            loop_key, step_key, aux_key = jax.random.split(loop_key, 3)
            map_idx = _select_map_idx(step_idx, num_maps, cfg.map_rotate_every)
            if cfg.map_rotate_every > 0 and prev_map_idx is not None and map_idx != prev_map_idx:
                release_map_spec(map_specs[prev_map_idx], map_specs[map_idx].config.caps)
            prev_map_idx = map_idx
            if map_carries is not None:
                train_state = train_state._replace(carry=map_carries[map_idx])
            if league is not None:
                train_state = league.inject_opponent(aux_key, train_state)
            train_state, raw_metrics = train_steps[map_idx](step_key, train_state, map_specs[map_idx].tables)
            if map_carries is not None:
                map_carries[map_idx] = train_state.carry
            row: dict[str, float] = {k: float(v) for k, v in jax.device_get(raw_metrics).items()}
            row["step"] = float(step_idx)
            if num_maps > 1:
                row["map_idx"] = float(map_idx)
            if track_pickups:
                _record_pickup_metrics(
                    row,
                    train_state.carry.env_state,
                    prev_ordered=prev_ordered,
                    prev_completed=prev_completed,
                    map_idx=map_idx,
                )
            if league is not None:
                league.record_and_snapshot(row, train_state, step_idx, map_idx=map_idx)
            if cfg.checkpoint_every > 0 and step_idx % cfg.checkpoint_every == 0:
                save_core_checkpoint(
                    checkpoints_dir / f"step_{step_idx:06d}",
                    train_state,
                    level=level,
                    obs_dim=obs_width,
                    action_dim=act_width,
                    config=cfg,
                    step=step_idx,
                    prng_key=loop_key,
                    extra_meta=ckpt_extra_meta,
                )
            if heartbeat is not None:
                heartbeat.update(phase="training", step=step_idx)
            _write_stages_status(run_dir, level, "training", step_idx)
            final_metrics = row
            mf.write(json.dumps(row, sort_keys=True) + "\n")
    return train_state, loop_key, final_metrics


def _set_stage_phase(
    beat: Heartbeat,
    run_dir: Path,
    level: CoreLevel,
    phase: str,
    step: int,
    *,
    state: str = "training",
) -> None:
    """Synchronize heartbeat phase/step and atomic ``stages.json`` status."""
    beat.update(phase=phase, step=step)
    beat.set_phase(level, phase, step)
    _write_stages_status(run_dir, level, state, step)


def _load_lower_policies(
    cfg: CoreTrainConfig,
) -> tuple[LoadedCorePolicy | None, str | None, LoadedCorePolicy | None, str | None]:
    """Load optional frozen lower/l0 checkpoints and compute their deterministic SHA-256 digests."""
    lower_policy = load_core_policy(cfg.lower_checkpoint) if cfg.lower_checkpoint is not None else None
    lower_digest = None if cfg.lower_checkpoint is None else compute_checkpoint_digest(cfg.lower_checkpoint)
    l0_policy = load_core_policy(cfg.l0_checkpoint) if cfg.l0_checkpoint is not None else None
    l0_digest = None if cfg.l0_checkpoint is None else compute_checkpoint_digest(cfg.l0_checkpoint)
    return lower_policy, lower_digest, l0_policy, l0_digest


def _resolve_train_rl_config(
    level: CoreLevel,
    cfg: CoreTrainConfig,
    primary_caps: BucketCaps,
    *,
    track_pickups: bool,
) -> TrainerConfig:
    """Build ``TrainerConfig`` with resolved action width and per-channel ``obs_min_std``."""
    resolved_action_dim = (
        L1_ACTION_DIM
        if (level == "level1" and cfg.lower_checkpoint is not None)
        else (PICKUP_ACTION_DIM if track_pickups else FLAT_ACTION_DIM)
    )
    if track_pickups:
        expected_obs_width = pickup_order_obs_dim(primary_caps)
    elif level == "level0" and cfg.include_l1_directive:
        expected_obs_width = obs_dim(primary_caps) + L1_DIRECTIVE_DIM
    else:
        expected_obs_width = obs_dim(primary_caps)
    return cfg.to_rl_trainer_config(
        level=level,
        action_dim=resolved_action_dim,
        obs_width=expected_obs_width,
        num_rays=int(primary_caps.rays),
    )


def _train_core(
    level: CoreLevel,
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    opponent_mix: Sequence[ScriptedPolicyParams] | None = None,
    opponent_mix_weights: Sequence[float] | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> CoreTrainResult:
    """Execute recurrent PPO training for ``level`` on the unified core and write run artifacts."""
    cfg = CoreTrainConfig() if config is None else config
    if cfg.resume_from is not None:
        cfg = replace(cfg, obs_min_std=obs_min_std_from_meta(_read_checkpoint_meta(cfg.resume_from)))
    resolved_npc, opponent_mix_count = _resolve_train_npc_policy(
        level, cfg, npc_policy, opponent_mix, opponent_mix_weights
    )
    stride = DEFAULT_STRIDES[level] if cfg.decision_stride is None else cfg.decision_stride
    track_pickups = level == "level0" and cfg.pickup_order_prob > 0.0
    map_specs = _resolve_map_specs(
        maps,
        num_agents=cfg.num_agents,
        num_rays=cfg.num_rays,
        enable_rays=level == "level0" or cfg.num_rays > 0,
        weapon_stats_doc=weapon_stats_doc,
        map_cache_dir=cfg.map_cache_dir,
    )
    num_maps = len(map_specs)

    rl_cfg = _resolve_train_rl_config(level, cfg, map_specs[0].config.caps, track_pickups=track_pickups)
    lower_policy, lower_checkpoint_digest, l0_policy, l0_checkpoint_digest = _load_lower_policies(cfg)
    k_init, k_opp, loop_key = jax.random.split(jax.random.key(cfg.seed), 3)
    env_specs, reset_fns, step_fns = _prepare_map_envs(
        level,
        map_specs,
        cfg,
        rl_cfg,
        stride=stride,
        k_opp=k_opp,
        resolved_npc=resolved_npc,
        track_pickups=track_pickups,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    run_info_path = run_dir / RUN_INFO_NAME
    metrics_path = run_dir / METRICS_NAME
    checkpoints_dir = run_dir / CHECKPOINTS_DIR_NAME
    obs_width = int(np.prod(cast(ArraySpec, env_specs[0].obs_spec).shape))
    act_width = int(np.prod(cast(ArraySpec, env_specs[0].action_spec).shape))
    _, resolved_max_ticks = _resolve_rules_and_max_ticks(map_specs[0].rules, cfg.max_ticks)
    ckpt_extra_meta = _build_checkpoint_extra_meta(
        map_specs,
        level=level,
        cfg=cfg,
        obs_width=obs_width,
        stride=stride,
        max_ticks=resolved_max_ticks,
        lower_checkpoint_digest=lower_checkpoint_digest,
        l0_checkpoint_digest=l0_checkpoint_digest,
    )
    run_info = _build_run_info(
        level,
        map_specs,
        cfg,
        stride=stride,
        map_digest=str(ckpt_extra_meta["map_digest"]),
        map_digests=cast(Mapping[str, str], ckpt_extra_meta["map_digests"]),
        lower_checkpoint_digest=lower_checkpoint_digest,
        l0_checkpoint_digest=l0_checkpoint_digest,
        resolved_npc=resolved_npc,
        opponent_mix_count=opponent_mix_count,
    )
    write_text_atomic(run_info_path, json.dumps(run_info, indent=2, sort_keys=True) + "\n")

    t0 = time.perf_counter()
    last_step = 0
    with Heartbeat(run_dir) as beat:
        try:
            _set_stage_phase(beat, run_dir, level, "setup", 0)

            train_state = init_train_state(k_init, env_specs[0], reset_fns[0], map_specs[0].tables, rl_cfg)
            start_step = 0
            if cfg.resume_from is not None:
                loaded = load_core_checkpoint(cfg.resume_from, train_state)
                train_state, loop_key, start_step = loaded.train_state, loaded.prng_key, loaded.step
                last_step = start_step

            train_steps = _compile_map_train_steps(env_specs, step_fns, reset_fns, map_specs, rl_cfg=rl_cfg, cfg=cfg)
            map_carries: list[RolloutCarry] | None = None
            if num_maps > 1:
                map_carries = [train_state.carry] + [
                    _init_map_carry(jax.random.fold_in(k_init, i + 1), reset_fns[i], map_specs[i].tables, cfg)
                    for i in range(1, num_maps)
                ]

            end_step = start_step + cfg.iterations
            _set_stage_phase(beat, run_dir, level, "training", start_step)

            train_state, loop_key, final_metrics = _run_training_loop(
                train_state,
                train_steps,
                map_specs,
                map_carries,
                level=level,
                cfg=cfg,
                start_step=start_step,
                end_step=end_step,
                loop_key=loop_key,
                metrics_path=metrics_path,
                checkpoints_dir=checkpoints_dir,
                obs_width=obs_width,
                act_width=act_width,
                ckpt_extra_meta=ckpt_extra_meta,
                track_pickups=track_pickups,
                heartbeat=beat,
            )
            last_step = end_step

            latest_ckpt_path = save_core_checkpoint(
                checkpoints_dir / LATEST_CHECKPOINT_NAME,
                train_state,
                level=level,
                obs_dim=obs_width,
                action_dim=act_width,
                config=cfg,
                step=end_step,
                prng_key=loop_key,
                extra_meta=ckpt_extra_meta,
            )
            beat.update(phase="training", step=end_step)
            _write_stages_status(run_dir, level, "passed", end_step)
            beat.stop_reason(FINISHED)
        except BaseException:
            _write_stages_status(run_dir, level, "failed", last_step)
            raise
    return CoreTrainResult(
        level=level,
        run_dir=run_dir,
        steps_completed=end_step,
        final_metrics=final_metrics,
        run_info_path=run_info_path,
        metrics_path=metrics_path,
        elapsed_seconds=time.perf_counter() - t0,
        checkpoint_path=latest_ckpt_path,
    )


def train_level0_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> CoreTrainResult:
    """Train a level-0 (1-tick stride, 0.1 s at default dt=0.1 s) policy on the unified JAX core."""
    return _train_core("level0", maps, run_dir, config, npc_policy=npc_policy, weapon_stats_doc=weapon_stats_doc)


def train_level1_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    opponent_mix: Sequence[ScriptedPolicyParams] | None = None,
    opponent_mix_weights: Sequence[float] | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> CoreTrainResult:
    """Train a level-1 (default 6-tick stride, 0.6 s at default dt=0.1 s) policy on the unified JAX core."""
    return _train_core(
        "level1",
        maps,
        run_dir,
        config,
        npc_policy=npc_policy,
        opponent_mix=opponent_mix,
        opponent_mix_weights=opponent_mix_weights,
        weapon_stats_doc=weapon_stats_doc,
    )


def train_level2_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> CoreTrainResult:
    """Train a level-2 Team Commander (default 10-tick stride, 1.0 s at default dt=0.1 s) on the unified JAX core."""
    return _train_core("level2", maps, run_dir, config, npc_policy=npc_policy, weapon_stats_doc=weapon_stats_doc)


__all__ = [
    "CHECKPOINTS_DIR_NAME",
    "DEFAULT_OBS_MIN_STD",
    "DEFAULT_PFSP_EMA_ALPHA",
    "DEFAULT_STRIDES",
    "LATEST_CHECKPOINT_NAME",
    "METRICS_NAME",
    "RUN_INFO_NAME",
    "RUN_SCHEMA",
    "RUN_SCHEMA_VERSION",
    "STAGES_NAME",
    "STAGES_SCHEMA_VERSION",
    "CoreLevel",
    "CoreTrainConfig",
    "CoreTrainResult",
    "MapSource",
    "build_differential_lr_optimizer",
    "core_config_from_train_config",
    "default_flat_action_init_bias",
    "default_training_map_spec",
    "release_map_spec",
    "train_level0_core",
    "train_level1_core",
    "train_level2_core",
    "update_pfsp_win_rate",
]
