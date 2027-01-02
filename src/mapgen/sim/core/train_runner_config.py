"""Configuration, map-spec resolution, and run/checkpoint metadata helpers for core RL training.

Provides :class:`CoreTrainConfig`, :class:`CoreTrainResult`, synthetic/cached :class:`MapSpec`
resolution, deterministic map digests, and JSON metadata builders for ``run.json``,
``stages.json``, and checkpoint ``extra_meta``.

This module performs no JAX array allocation at import time and contains zero imports of legacy
simulator modules.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.atomic import write_text_atomic
from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    DEFAULT_DENSE_SHAPING,
    DEFAULT_PICKUP_GRENADE_PROB,
    DEFAULT_PICKUP_REWARD,
    DEFAULT_PICKUP_SPAWN_RADIUS,
    FLAT_ACTION_DIM,
    PICKUP_ACTION_DIM,
    DenseRewardShaping,
    NpcPolicyFn,
    _validate_defender_range,
    flat_binary_action_indices,
    flat_categorical_action_slices,
    pickup_order_obs_dim,
)
from mapgen.sim.core.bvh import SightBVH
from mapgen.sim.core.checkpoint import (
    LoadedCorePolicy,
    compute_checkpoint_digest,
    load_core_policy,
)
from mapgen.sim.core.hierarchy import (
    HIERARCHY_VERSION,
    L1_ACTION_DIM,
    L1_BINARY_ACTION_INDICES,
    L1_CATEGORICAL_ACTION_SLICES,
    L1_DIRECTIVE_DIM,
    L2_ORDER_DIM,
    l1_order_obs_dim,
)
from mapgen.sim.core.map_bridge import (
    USE_DEFAULT_WEAPON_STATS,
    CommonMapPadTarget,
    MapSpec,
    _build_ballistics_from_weapon_stats,
    map_spec_from_simmap,
    resolve_weapon_stats_doc,
)
from mapgen.sim.core.map_cache import load_or_build_map_spec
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
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    bucket_caps_for,
)
from mapgen.sim.core.step import (
    ENEMY_SET_K,
    ENEMY_SLOT_DIM,
    L1_C4_ACTIVE_OBS_DIM,
    OBS_FRAG_STOCK_IDX,
    OBS_LAYOUT_VERSION,
    ORDNANCE_STOCK_OBS_DIM,
    default_core_obs_min_std,
    enemy_set_obs_start,
    l0_obs_dim,
    obs_dim,
)
from mapgen.sim.map import SimMap, read_sim_map
from mapgen.sim.rl_bptt_schedule import (
    StagedBpttStage,  # noqa: F401
    parse_staged_bptt_chunks,  # noqa: F401
    resolve_staged_bptt_chunk_len,  # noqa: F401
    resolve_staged_bptt_schedule_for_passes,  # noqa: F401
)
from mapgen.sim.rl_league import HERStrategy, PFSPMode
from mapgen.sim.rl_norm import ObsMinStd, validate_obs_min_std
from mapgen.sim.rl_ppo import OptimizerMode
from mapgen.sim.rl_trainer_core import ActionDistMode, TrainerConfig, ValueMode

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

# Negative logit bias on rare trigger channels (jump=9, slide=10, fire=11, reload=12,
# throw_underhand=15) and strong keep bias on the 4-way weapon_slot categorical head
# (keep=16: +2.0, primary=17: -0.5, secondary=18: -2.5, knife=19: -2.5 -> ~90.6% keep,
# ~7.4% primary, ~1.0% secondary, ~1.0% knife) so untrained policies keep their gun ready
# >80% of the time at init instead of thrashing between secondary/knife every second.
# Channels 4..6 (3-way stance: stand, crouch, prone) are left at 0.0 for a uniform ~1/3 prior.
# Channel 14 (deploy_ordered_utility) is intentionally left at 0.0 because it is already strictly
# masked to 0 whenever L1 has not ordered a utility, letting L0 explore obeying L1's utility
# orders at 50/50 when an order is active.
ACTION_RELOAD_INDEX: Final[int] = 12
_RARE_TRIGGER_CHANNELS: Final[frozenset[int]] = frozenset({9, 10, 11, 12, 15})
_WEAPON_SLOT_INIT_BIASES: Final[dict[int, float]] = {
    16: 2.0,  # keep (~90.6%)
    17: -0.5,  # primary (~7.4%)
    18: -2.5,  # secondary (~1.0%)
    19: -2.5,  # knife (~1.0%)
}
_L1_RARE_UTILITY_CHANNELS: Final[frozenset[int]] = frozenset(range(5, L1_ACTION_DIM))
_RARE_TRIGGER_INIT_BIAS: Final[float] = -1.5


def apply_reload_log_std_override[T](train_state: T, reload_log_std: float | None) -> T:
    """Override ``pi_log_std[ACTION_RELOAD_INDEX]`` in ``train_state.params`` when requested."""
    if reload_log_std is None:
        return train_state
    if not math.isfinite(reload_log_std):
        raise ValueError(f"reload_log_std must be finite, got {reload_log_std}")
    params = getattr(train_state, "params", None)
    if params is None:
        return train_state
    log_std = getattr(params, "pi_log_std", None)
    if log_std is None:
        return train_state
    if int(log_std.shape[-1]) <= ACTION_RELOAD_INDEX:
        raise ValueError(f"pi_log_std shape {log_std.shape} is too narrow for reload index {ACTION_RELOAD_INDEX}")
    new_log_std = log_std.at[ACTION_RELOAD_INDEX].set(jnp.float32(reload_log_std))
    return cast(T, cast(Any, train_state)._replace(params=params._replace(pi_log_std=new_log_std)))


def default_flat_action_init_bias(
    action_dim: int = FLAT_ACTION_DIM,
    *,
    weapon_keep_init_bias: float | None = None,
) -> tuple[float, ...]:
    """Return initial actor bias vector with negative bias on rare triggers and strong keep bias on weapon_slot."""
    if action_dim < 1:
        raise ValueError(f"action_dim must be >= 1, got {action_dim}")
    if weapon_keep_init_bias is not None and not math.isfinite(weapon_keep_init_bias):
        raise ValueError(f"weapon_keep_init_bias must be finite, got {weapon_keep_init_bias}")
    weapon_biases = (
        _WEAPON_SLOT_INIT_BIASES
        if weapon_keep_init_bias is None
        else {**_WEAPON_SLOT_INIT_BIASES, 16: float(weapon_keep_init_bias)}
    )
    return tuple(
        weapon_biases.get(idx, _RARE_TRIGGER_INIT_BIAS if idx in _RARE_TRIGGER_CHANNELS else 0.0)
        for idx in range(action_dim)
    )


def default_l1_action_init_bias(action_dim: int = L1_ACTION_DIM) -> tuple[float, ...]:
    """Return initial actor bias vector for L1 directives with negative bias on non-none utility kinds."""
    if action_dim < 1:
        raise ValueError(f"action_dim must be >= 1, got {action_dim}")
    return tuple(_RARE_TRIGGER_INIT_BIAS if idx in _L1_RARE_UTILITY_CHANNELS else 0.0 for idx in range(action_dim))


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
    action_dist: ActionDistMode = "hybrid_bernoulli"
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
    use_l0_throw_policy: bool = True
    partial_control_prob: float = 0.0
    min_controlled_bots: int = 1
    min_defenders: int | None = None
    max_defenders: int | None = None
    l1_opponent_mix_weights: tuple[float, ...] | None = None
    use_dense_shaping: bool = True
    dense_shaping: DenseRewardShaping = DEFAULT_DENSE_SHAPING
    control_full_team: bool = False
    randomize_stage: bool = False
    cache_stage_prob: float = 0.0
    cache_near_spawn_prob: float = 0.0
    attacker_frag_stock_max: int = 0
    randomize_round_clock: bool = True
    map_rotate_every: int = 0
    map_cache_dir: Path | None = None
    action_init_bias: tuple[float, ...] | None = None
    weapon_keep_init_bias: float | None = None
    reload_log_std: float | None = None
    include_l1_directive: bool = False
    directive_renew_ticks: int = 0
    directive_reward_scale: float = 1.0
    penalize_all_loaded_reloads: bool = False
    include_l2_order: bool = False
    l2_order_dropout_prob: float = 0.25
    min_order_hold_ticks: int = 50
    unfreeze_lower_lr_scale: float = 0.0
    lower_ent_coef: float = 0.0012
    lower_kl_coef: float = 0.05
    lower_watch_yaw_reward: float = 0.025
    lower_move_speed_reward: float = 0.015
    lower_directive_move_reward: float = 0.0
    lower_directive_utility_reward: float = 0.0
    l0_no_vis_spin_penalty: float = 0.002
    l0_no_vis_spin_penalty_free_err_deg: float = 20.0
    l0_no_vis_transit_crouch_penalty: float = 0.003
    l0_no_vis_crouch_penalty: float = 0.0
    l0_directive_utility_throw_reward: float = 0.25
    l0_directive_look_align_reward: float = 0.002
    l0_uncommanded_utility_press_penalty: float = 0.0
    l0_directive_utility_order_prob_scale: float = 1.0
    l0_directive_local_radius_u: float = 0.0
    l0_immediate_ordered_utility: bool = False
    l1_target_jump_penalty: float = 0.005
    lower_num_minibatches: int | None = None
    aim_obs_noise_scale: float = 0.0
    enemy_weapon_unknown_prob: float = 0.08
    action_mean_hinge_coef: float = 0.0
    action_mean_hinge_limit: float = 2.0
    neuron_revival_every: int = 0
    neuron_revival_threshold: float = 0.01
    scale_enemy_slot_features: bool = False
    use_enemy_qk_norm_gate: bool = False
    use_enemy_ste_top1: bool = False
    use_encoder_rmsnorm_silu: bool = False
    optimizer_mode: OptimizerMode = "adam"
    mup_base_width: int | None = None
    hard_state_mix_prob: float = 0.0
    hard_state_buffer_size: int = 256
    hard_state_lead_ticks: int = 20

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
        if not math.isfinite(self.l2_order_dropout_prob) or not (0.0 <= self.l2_order_dropout_prob <= 1.0):
            raise ValueError(f"l2_order_dropout_prob must be in [0.0, 1.0], got {self.l2_order_dropout_prob}")
        if self.min_order_hold_ticks < 0:
            raise ValueError(f"min_order_hold_ticks must be >= 0, got {self.min_order_hold_ticks}")
        if not math.isfinite(self.cache_stage_prob) or not (0.0 <= self.cache_stage_prob <= 1.0):
            raise ValueError(f"cache_stage_prob must be in [0.0, 1.0], got {self.cache_stage_prob}")
        if not math.isfinite(self.cache_near_spawn_prob) or not (0.0 <= self.cache_near_spawn_prob <= 1.0):
            raise ValueError(f"cache_near_spawn_prob must be in [0.0, 1.0], got {self.cache_near_spawn_prob}")
        if self.attacker_frag_stock_max < 0:
            raise ValueError(f"attacker_frag_stock_max must be >= 0, got {self.attacker_frag_stock_max}")
        self._validate_joint_and_obs()
        self._validate_hard_state_config()

    def _validate_hard_state_config(self) -> None:
        if not math.isfinite(self.hard_state_mix_prob) or not (0.0 <= self.hard_state_mix_prob <= 1.0):
            raise ValueError(f"hard_state_mix_prob must be finite and in [0.0, 1.0], got {self.hard_state_mix_prob}")
        if self.hard_state_buffer_size < 1:
            raise ValueError(f"hard_state_buffer_size must be >= 1, got {self.hard_state_buffer_size}")
        if self.hard_state_lead_ticks < 0:
            raise ValueError(f"hard_state_lead_ticks must be >= 0, got {self.hard_state_lead_ticks}")

    def _validate_joint_and_obs(self) -> None:
        if self.unfreeze_lower_lr_scale < 0.0:
            raise ValueError(f"unfreeze_lower_lr_scale must be >= 0.0, got {self.unfreeze_lower_lr_scale}")
        for name in (
            "lower_ent_coef",
            "lower_kl_coef",
            "lower_watch_yaw_reward",
            "lower_move_speed_reward",
            "lower_directive_move_reward",
            "lower_directive_utility_reward",
            "l0_no_vis_spin_penalty",
            "l0_no_vis_transit_crouch_penalty",
            "l0_no_vis_crouch_penalty",
            "l0_directive_utility_throw_reward",
            "l0_directive_look_align_reward",
            "l0_uncommanded_utility_press_penalty",
            "l0_directive_utility_order_prob_scale",
            "l0_directive_local_radius_u",
            "directive_reward_scale",
            "l1_target_jump_penalty",
            "aim_obs_noise_scale",
            "action_mean_hinge_coef",
            "action_mean_hinge_limit",
            "neuron_revival_threshold",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val}")
        if not math.isfinite(self.l0_no_vis_spin_penalty_free_err_deg) or not (
            0.0 <= self.l0_no_vis_spin_penalty_free_err_deg <= 180.0
        ):
            raise ValueError(
                f"l0_no_vis_spin_penalty_free_err_deg must be in [0.0, 180.0], "
                f"got {self.l0_no_vis_spin_penalty_free_err_deg}"
            )
        if self.neuron_revival_every < 0:
            raise ValueError(f"neuron_revival_every must be >= 0, got {self.neuron_revival_every}")
        if not math.isfinite(self.enemy_weapon_unknown_prob) or not (0.0 <= self.enemy_weapon_unknown_prob <= 1.0):
            raise ValueError(f"enemy_weapon_unknown_prob must be in [0.0, 1.0], got {self.enemy_weapon_unknown_prob}")
        if self.lower_num_minibatches is not None and self.lower_num_minibatches < 1:
            raise ValueError(f"lower_num_minibatches must be >= 1, got {self.lower_num_minibatches}")
        if self.reload_log_std is not None and not math.isfinite(self.reload_log_std):
            raise ValueError(f"reload_log_std must be finite, got {self.reload_log_std}")
        if self.weapon_keep_init_bias is not None and not math.isfinite(self.weapon_keep_init_bias):
            raise ValueError(f"weapon_keep_init_bias must be finite, got {self.weapon_keep_init_bias}")
        if self.obs_min_std is not None:
            validate_obs_min_std(self.obs_min_std)
        if self.optimizer_mode not in ("adam", "adamh", "muonh"):
            raise ValueError(f"Unsupported optimizer_mode {self.optimizer_mode!r}")
        if self.mup_base_width is not None and self.mup_base_width < 1:
            raise ValueError(f"mup_base_width must be >= 1, got {self.mup_base_width}")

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
        dim = FLAT_ACTION_DIM if action_dim is None else action_dim
        if resolved_bias is None and level != "level2":
            if dim >= FLAT_ACTION_DIM:
                resolved_bias = default_flat_action_init_bias(dim, weapon_keep_init_bias=self.weapon_keep_init_bias)
            elif level == "level1" and dim == L1_ACTION_DIM:
                resolved_bias = default_l1_action_init_bias(dim)
        resolved_dist: ActionDistMode = self.action_dist
        binary_indices: tuple[int, ...] = ()
        cat_slices: tuple[tuple[int, int], ...] = ()
        cat_mask_obs_indices: tuple[tuple[int, ...], ...] = ()
        rays = self.num_rays if num_rays is None else num_rays
        l1_ord_start = l0_obs_dim(BucketCaps(rays=rays))
        l1_ord_obs_idx = (
            OBS_FRAG_STOCK_IDX,
            *range(l1_ord_start, l1_ord_start + ORDNANCE_STOCK_OBS_DIM + L1_C4_ACTIVE_OBS_DIM),
        )
        if resolved_dist == "hybrid_bernoulli":
            if level == "level1" and dim == L1_ACTION_DIM:
                binary_indices = L1_BINARY_ACTION_INDICES
                cat_slices = L1_CATEGORICAL_ACTION_SLICES
                cat_mask_obs_indices = (l1_ord_obs_idx,)
            elif level != "level2" and dim >= FLAT_ACTION_DIM:
                binary_indices = flat_binary_action_indices(dim)
                cat_slices = flat_categorical_action_slices(dim)
                cat_mask_obs_indices = ()
            else:
                resolved_dist = "tanh_gaussian"
        resolved_min_std: ObsMinStd
        if self.obs_min_std is not None:
            resolved_min_std = self.obs_min_std
        elif level == "level2":
            resolved_min_std = 0.0
        else:
            default_width = l0_obs_dim(BucketCaps(rays=rays)) if level == "level0" else obs_dim(BucketCaps(rays=rays))
            width = default_width if obs_width is None else obs_width
            resolved_min_std = default_core_obs_min_std(width, num_rays=rays)
        return TrainerConfig(
            horizon=self.horizon,
            hidden_dim=self.hidden_dim,
            value_mode=self.value_mode,
            action_dist=resolved_dist,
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
            binary_action_indices=binary_indices,
            categorical_action_slices=cat_slices,
            categorical_mask_obs_indices=cat_mask_obs_indices,
            action_mean_hinge_coef=self.action_mean_hinge_coef,
            action_mean_hinge_limit=self.action_mean_hinge_limit,
            enemy_set_k=0 if level == "level2" else ENEMY_SET_K,
            enemy_slot_dim=0 if level == "level2" else ENEMY_SLOT_DIM,
            enemy_set_start=None if level == "level2" else enemy_set_obs_start(rays),
            scale_enemy_slot_features=self.scale_enemy_slot_features,
            use_enemy_qk_norm_gate=self.use_enemy_qk_norm_gate,
            use_enemy_ste_top1=self.use_enemy_ste_top1,
            use_encoder_rmsnorm_silu=self.use_encoder_rmsnorm_silu,
            optimizer_mode=self.optimizer_mode,
            mup_base_width=self.mup_base_width,
            hard_state_mix_prob=self.hard_state_mix_prob,
            hard_state_buffer_size=self.hard_state_buffer_size,
            hard_state_lead_ticks=self.hard_state_lead_ticks,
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


def _load_path_map_specs(
    paths: Sequence[Path],
    *,
    cache_dir: Path | None,
    num_agents: int,
    num_rays: int,
    enable_rays: bool,
    weapon_stats_doc: Mapping[str, Any] | object | None,
    read_sim_map_fn: Callable[[Path], SimMap],
    map_spec_from_simmap_fn: Callable[..., MapSpec],
    device: jax.Device | None,
) -> list[MapSpec]:
    """Load one or more ``Path`` map entries, parallelizing multi-map loads while preserving order."""

    def _load_one(path: Path) -> MapSpec:
        return load_or_build_map_spec(
            path,
            cache_dir=cache_dir,
            num_agents=num_agents,
            num_rays=num_rays,
            enable_rays=enable_rays,
            weapon_stats_doc=weapon_stats_doc,
            read_sim_map_fn=read_sim_map_fn,
            map_spec_from_simmap_fn=map_spec_from_simmap_fn,
            device=device,
        )

    if len(paths) == 1:
        return [_load_one(paths[0])]
    with ThreadPoolExecutor(max_workers=min(8, len(paths)), thread_name_prefix="mapspec-load") as pool:
        return list(pool.map(_load_one, paths))


def _validate_shared_map_caps(resolved: Sequence[MapSpec]) -> None:
    """Verify every resolved map in a multi-map run shares agent/ray capacities."""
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


def _resolve_map_specs(
    maps: MapSource | None,
    *,
    num_agents: int,
    num_rays: int,
    enable_rays: bool,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    map_cache_dir: Path | None = None,
    read_sim_map_fn: Callable[[Path], SimMap] = read_sim_map,
    map_spec_from_simmap_fn: Callable[..., MapSpec] = map_spec_from_simmap,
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

    resolved_slots: list[MapSpec | None] = [None] * len(items)
    path_indices: list[int] = []
    for idx, item in enumerate(items):
        if isinstance(item, MapSpec):
            if enable_rays and (not item.config.enable_rays or item.config.caps.rays < 1):
                raise ValueError("MapSpec passed to level0 training must have enable_rays=True and caps.rays >= 1")
            resolved_slots[idx] = item
        elif isinstance(item, Path):
            path_indices.append(idx)
        else:
            resolved_slots[idx] = map_spec_from_simmap_fn(
                item,
                weapon_stats_doc=weapon_stats_doc,
                num_agents=num_agents,
                num_rays=num_rays,
            )

    if path_indices:
        load_device = jax.devices("cpu")[0] if len(items) > 1 else None
        loaded_specs = _load_path_map_specs(
            [cast(Path, items[i]) for i in path_indices],
            cache_dir=map_cache_dir,
            num_agents=num_agents,
            num_rays=num_rays,
            enable_rays=enable_rays,
            weapon_stats_doc=weapon_stats_doc,
            read_sim_map_fn=read_sim_map_fn,
            map_spec_from_simmap_fn=map_spec_from_simmap_fn,
            device=load_device,
        )
        for idx, spec in zip(path_indices, loaded_specs, strict=True):
            resolved_slots[idx] = spec

    resolved = [cast(MapSpec, spec) for spec in resolved_slots]
    _validate_shared_map_caps(resolved)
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
    raw_dist = str(getattr(train_cfg, "action_dist", "hybrid_bernoulli"))
    action_dist: ActionDistMode = (
        "beta" if raw_dist == "beta" else ("tanh_gaussian" if raw_dist == "tanh_gaussian" else "hybrid_bernoulli")
    )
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


def _tables_with_pad_target_shapes(tables: SimStaticTables, pad_target: CommonMapPadTarget) -> SimStaticTables:
    """Return a zero-allocation shape-only view of ``tables`` reflecting ``pad_target`` shapes."""
    max_caps = pad_target.caps
    walk_cols = max_caps.areas if pad_target.walk_cols is None else int(pad_target.walk_cols)
    updates: dict[str, Any] = {
        "area_centers": jax.ShapeDtypeStruct((max_caps.areas, 3), tables.area_centers.dtype),
        "area_rects": jax.ShapeDtypeStruct((max_caps.areas, 4), tables.area_rects.dtype),
        "area_heights": jax.ShapeDtypeStruct((max_caps.areas, 2), tables.area_heights.dtype),
        "edge_src": jax.ShapeDtypeStruct((max_caps.edges,), tables.edge_src.dtype),
        "edge_dst": jax.ShapeDtypeStruct((max_caps.edges,), tables.edge_dst.dtype),
        "edge_flags": jax.ShapeDtypeStruct((max_caps.edges,), tables.edge_flags.dtype),
        "walk_next": jax.ShapeDtypeStruct((max_caps.areas, walk_cols), tables.walk_next.dtype),
        "walk_dist": jax.ShapeDtypeStruct((max_caps.areas, walk_cols), tables.walk_dist.dtype),
    }
    if pad_target.walk_cols is not None:
        updates["walk_target_col"] = jax.ShapeDtypeStruct((max_caps.areas,), jnp.int32)
        updates["walk_target_areas"] = jax.ShapeDtypeStruct((walk_cols,), jnp.int32)
    for attr, target_shape in pad_target.optional_field_shapes:
        val = getattr(tables, attr)
        if val is not None:
            leaf_dtype = jnp.uint8 if (attr == "sight_table" and pad_target.sight_table_packed) else val.dtype
            updates[attr] = jax.ShapeDtypeStruct(target_shape, leaf_dtype)
    if pad_target.sight_bvh_shape is not None and tables.sight_bvh is not None:
        max_nodes, max_leaves, leaf_size = pad_target.sight_bvh_shape
        b = tables.sight_bvh
        updates["sight_bvh"] = cast(Any, SightBVH)(
            origin=jax.ShapeDtypeStruct(b.origin.shape, b.origin.dtype),
            bmin=jax.ShapeDtypeStruct((max_nodes, 3), b.bmin.dtype),
            bmax=jax.ShapeDtypeStruct((max_nodes, 3), b.bmax.dtype),
            miss_next=jax.ShapeDtypeStruct((max_nodes,), b.miss_next.dtype),
            leaf_idx=jax.ShapeDtypeStruct((max_nodes,), b.leaf_idx.dtype),
            leaf_v0=jax.ShapeDtypeStruct((max_leaves, leaf_size, 3), b.leaf_v0.dtype),
            leaf_e1=jax.ShapeDtypeStruct((max_leaves, leaf_size, 3), b.leaf_e1.dtype),
            leaf_e2=jax.ShapeDtypeStruct((max_leaves, leaf_size, 3), b.leaf_e2.dtype),
        )
    return tables._replace(**updates)


def _tables_cache_signature(
    spec: MapSpec,
    *,
    pad_target: CommonMapPadTarget | None = None,
) -> tuple[Any, ...]:
    """Return a hashable compile-cache key capturing config, rules, and static table shapes/dtypes."""
    if pad_target is not None:
        cfg = replace(spec.config, caps=pad_target.caps)
        rules = spec.rules if pad_target.unified_rules is None else pad_target.unified_rules
        tables_view = _tables_with_pad_target_shapes(spec.tables, pad_target)
    else:
        cfg = spec.config
        rules = spec.rules
        tables_view = spec.tables
    leaf_sigs = tuple(
        (leaf.shape, str(leaf.dtype))
        if isinstance(leaf, (jax.Array, np.ndarray, jax.ShapeDtypeStruct))
        else type(leaf).__name__
        for leaf in jax.tree_util.tree_leaves(tables_view)
    )
    return (cfg, rules, leaf_sigs)


def _clone_tree[T](tree: T) -> T:
    """Copy every JAX array leaf in ``tree`` so donated updates never alias pool snapshots."""
    return jax.tree.map(lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x, tree)


def _select_tree[T](flag: jax.Array, on_true: T, on_false: T) -> T:
    """Branchlessly select between two PyTrees based on a scalar boolean array."""
    return jax.tree.map(lambda a, b: jnp.where(flag, a, b), on_true, on_false)


def _write_stages_status(run_dir: Path, stage: str, state: str, step: int) -> None:
    """Atomically write ``stages.json`` so the live dashboard tracks run progress."""
    doc: dict[str, Any] = {
        "schema": STAGES_SCHEMA_VERSION,
        "current": stage,
        "step": int(step),
        "stages": {stage: {"state": state}},
    }
    write_text_atomic(run_dir / STAGES_NAME, json.dumps(doc, indent=2, sort_keys=True) + "\n")


def _canonical_sight_bvh_arrays(bvh: SightBVH) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Return ``(origin, sorted_triangles)`` for ``bvh`` invariant to triangle and BVH ordering.

    BVH node bounds and leaf layout depend on ``np.argpartition`` tie-breaking and input face
    order even when two builds represent the exact same triangle set. Hashing only the
    recentering ``origin`` and the lexicographically sorted non-padding ``(v0, e1, e2)``
    triangle rows keeps the digest invariant to triangle ordering while remaining sensitive to
    any geometry change.
    """
    origin = np.array(jax.device_get(bvh.origin), dtype="<f4", copy=True, order="C")
    origin += np.float32(0.0)
    v0 = np.asarray(jax.device_get(bvh.leaf_v0), dtype="<f4").reshape(-1, 3)
    e1 = np.asarray(jax.device_get(bvh.leaf_e1), dtype="<f4").reshape(-1, 3)
    e2 = np.asarray(jax.device_get(bvh.leaf_e2), dtype="<f4").reshape(-1, 3)
    tris = np.concatenate((v0, e1, e2), axis=1)
    tris = tris[np.any(tris != 0.0, axis=1)]
    tris = np.ascontiguousarray(tris, dtype="<f4")
    if tris.shape[0] > 0:
        tris += np.float32(0.0)
        row_dtype = np.dtype((np.void, tris.shape[1] * tris.dtype.itemsize))
        tris.view(row_dtype).ravel().sort()
    return origin, tris


def _compute_single_map_digest(map_spec: MapSpec) -> str:
    """Compute a deterministic SHA-256 hex digest covering ``map_spec`` metadata and static tables."""
    if map_spec.source_digest is not None:
        return map_spec.source_digest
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
    sight_bvh = map_spec.tables.sight_bvh
    tables_without_bvh = map_spec.tables._replace(sight_bvh=None, nav_progress_scale=None)
    for path, leaf in jax.tree_util.tree_leaves_with_path(tables_without_bvh):
        hasher.update(jax.tree_util.keystr(path).encode("utf-8"))
        if isinstance(leaf, (jax.Array, np.ndarray)):
            arr = np.ascontiguousarray(np.asarray(jax.device_get(leaf)))
            hasher.update(f"{arr.dtype}:{arr.shape}".encode())
            hasher.update(memoryview(arr))
        else:
            hasher.update(repr(leaf).encode("utf-8"))
    if sight_bvh is not None:
        origin, tris = _canonical_sight_bvh_arrays(sight_bvh)
        hasher.update(b".sight_bvh.origin")
        hasher.update(f"{origin.dtype}:{origin.shape}".encode())
        hasher.update(memoryview(np.ascontiguousarray(origin)))
        hasher.update(b".sight_bvh.triangles")
        hasher.update(f"{tris.dtype}:{tris.shape}".encode())
        hasher.update(memoryview(np.ascontiguousarray(tris)))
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


def _resolve_checkpoint_action_dist_meta(
    cfg: CoreTrainConfig | None,
    *,
    level: CoreLevel,
    action_space: str,
) -> tuple[str | None, list[int], list[list[int]]]:
    """Return ``(resolved_action_dist, binary_action_indices, categorical_action_slices)`` for ``extra_meta``."""
    if cfg is None:
        return None, [], []
    if action_space == "flat_bot" and cfg.action_dist == "hybrid_bernoulli":
        has_pickups = level == "level0" and cfg.pickup_order_prob > 0.0
        act_dim_meta = PICKUP_ACTION_DIM if has_pickups else FLAT_ACTION_DIM
        return (
            "hybrid_bernoulli",
            list(flat_binary_action_indices(act_dim_meta)),
            [list(s) for s in flat_categorical_action_slices(act_dim_meta)],
        )
    if action_space == "l1_directive" and cfg.action_dist == "hybrid_bernoulli":
        return (
            "hybrid_bernoulli",
            list(L1_BINARY_ACTION_INDICES),
            [list(s) for s in L1_CATEGORICAL_ACTION_SLICES],
        )
    if cfg.action_dist == "hybrid_bernoulli":
        return "tanh_gaussian", [], []
    return cfg.action_dist, [], []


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
    pad_target: CommonMapPadTarget | None = None,
) -> dict[str, Any]:
    """Build loader-verification metadata stored in checkpoint ``extra_meta``."""
    primary = map_specs[0]
    origin_xy = np.asarray(jax.device_get(primary.origin_xy), dtype=np.float32).reshape(-1)
    caps = primary.config.caps if pad_target is None else pad_target.caps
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
    include_l2_order = False if cfg is None else bool(cfg.include_l2_order)
    l2_order_dropout_prob = 0.25 if cfg is None else float(cfg.l2_order_dropout_prob)
    unfreeze_lower_lr_scale = 0.0 if cfg is None else float(cfg.unfreeze_lower_lr_scale)
    base_width = l0_obs_dim(caps) if level == "level0" else obs_dim(caps)
    extra_suffix_width = (L1_DIRECTIVE_DIM if include_l1_directive else 0) + (
        L2_ORDER_DIM if (level == "level1" and include_l2_order) else 0
    )
    resolved_width = obs_width if obs_width is not None else base_width + extra_suffix_width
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
    resolved_action_dist, binary_action_indices_meta, cat_slices_meta = _resolve_checkpoint_action_dist_meta(
        cfg, level=level, action_space=action_space
    )
    extra: dict[str, Any] = {
        "obs_layout_version": OBS_LAYOUT_VERSION,
        "action_layout_version": ACTION_LAYOUT_VERSION,
        "hierarchy_version": HIERARCHY_VERSION,
        "enemy_set_k": 0 if is_commander else ENEMY_SET_K,
        "enemy_slot_dim": 0 if is_commander else ENEMY_SLOT_DIM,
        "enemy_set_start": None if is_commander else enemy_set_obs_start(int(caps.rays)),
        "scale_enemy_slot_features": False if cfg is None else bool(cfg.scale_enemy_slot_features),
        "use_enemy_qk_norm_gate": False if cfg is None else bool(cfg.use_enemy_qk_norm_gate),
        "use_enemy_ste_top1": False if cfg is None else bool(cfg.use_enemy_ste_top1),
        "use_encoder_rmsnorm_silu": False if cfg is None else bool(cfg.use_encoder_rmsnorm_silu),
        "mup_base_width": None if cfg is None else cfg.mup_base_width,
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
        "include_l2_order": include_l2_order,
        "l2_order_dropout_prob": l2_order_dropout_prob,
        "min_order_hold_ticks": 50 if cfg is None else int(cfg.min_order_hold_ticks),
        "attacker_frag_stock_max": 0 if cfg is None else int(cfg.attacker_frag_stock_max),
        "unfreeze_lower_lr_scale": unfreeze_lower_lr_scale,
        "obs_min_std": obs_min_std_meta,
        "action_space": action_space,
    }
    if resolved_action_dist is not None:
        extra["action_dist"] = resolved_action_dist
    if binary_action_indices_meta:
        extra["binary_action_indices"] = binary_action_indices_meta
    if cat_slices_meta:
        extra["categorical_action_slices"] = cat_slices_meta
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
        "include_l2_order": cfg.include_l2_order,
        "l2_order_dropout_prob": float(cfg.l2_order_dropout_prob),
        "unfreeze_lower_lr_scale": cfg.unfreeze_lower_lr_scale,
        "lower_ent_coef": cfg.lower_ent_coef,
        "lower_kl_coef": cfg.lower_kl_coef,
        "lower_watch_yaw_reward": cfg.lower_watch_yaw_reward,
        "lower_move_speed_reward": cfg.lower_move_speed_reward,
        "lower_directive_move_reward": cfg.lower_directive_move_reward,
        "lower_directive_utility_reward": cfg.lower_directive_utility_reward,
        "l0_no_vis_spin_penalty": cfg.l0_no_vis_spin_penalty,
        "l0_no_vis_spin_penalty_free_err_deg": cfg.l0_no_vis_spin_penalty_free_err_deg,
        "l0_no_vis_transit_crouch_penalty": cfg.l0_no_vis_transit_crouch_penalty,
        "l0_no_vis_crouch_penalty": cfg.l0_no_vis_crouch_penalty,
        "l0_directive_utility_throw_reward": cfg.l0_directive_utility_throw_reward,
        "l0_directive_look_align_reward": cfg.l0_directive_look_align_reward,
        "l0_uncommanded_utility_press_penalty": cfg.l0_uncommanded_utility_press_penalty,
        "l0_directive_utility_order_prob_scale": cfg.l0_directive_utility_order_prob_scale,
        "l0_directive_local_radius_u": cfg.l0_directive_local_radius_u,
        "l0_immediate_ordered_utility": cfg.l0_immediate_ordered_utility,
        "l1_target_jump_penalty": cfg.l1_target_jump_penalty,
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
        "scale_enemy_slot_features": cfg.scale_enemy_slot_features,
        "weapon_keep_init_bias": cfg.weapon_keep_init_bias,
        "use_enemy_qk_norm_gate": cfg.use_enemy_qk_norm_gate,
        "use_enemy_ste_top1": cfg.use_enemy_ste_top1,
        "use_encoder_rmsnorm_silu": cfg.use_encoder_rmsnorm_silu,
        "optimizer_mode": cfg.optimizer_mode,
        "mup_base_width": cfg.mup_base_width,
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
        "cache_stage_prob": float(cfg.cache_stage_prob),
        "cache_near_spawn_prob": float(cfg.cache_near_spawn_prob),
        "cache_damage_scale": float(cfg.dense_shaping.cache_damage_scale),
        "attacker_frag_stock_max": int(cfg.attacker_frag_stock_max),
        "min_order_hold_ticks": int(cfg.min_order_hold_ticks),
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


def _load_lower_policies(
    cfg: CoreTrainConfig,
    *,
    preloaded_lower_policy: LoadedCorePolicy | None = None,
    preloaded_l0_policy: LoadedCorePolicy | None = None,
) -> tuple[LoadedCorePolicy | None, str | None, LoadedCorePolicy | None, str | None]:
    """Load optional frozen lower/l0 checkpoints (or reuse pre-loaded ones) and compute their SHA-256 digests."""
    lower_policy = (
        preloaded_lower_policy
        if preloaded_lower_policy is not None
        else (load_core_policy(cfg.lower_checkpoint) if cfg.lower_checkpoint is not None else None)
    )
    lower_digest = None if cfg.lower_checkpoint is None else compute_checkpoint_digest(cfg.lower_checkpoint)
    l0_policy = (
        preloaded_l0_policy
        if preloaded_l0_policy is not None
        else (load_core_policy(cfg.l0_checkpoint) if cfg.l0_checkpoint is not None else None)
    )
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
    if track_pickups and level == "level0" and cfg.include_l1_directive:
        expected_obs_width = pickup_order_obs_dim(primary_caps) + L1_DIRECTIVE_DIM
    elif track_pickups:
        expected_obs_width = pickup_order_obs_dim(primary_caps)
    elif level == "level0" and cfg.include_l1_directive:
        expected_obs_width = l0_obs_dim(primary_caps) + L1_DIRECTIVE_DIM
    elif level == "level0":
        expected_obs_width = l0_obs_dim(primary_caps)
    elif level == "level1" and cfg.include_l2_order:
        expected_obs_width = l1_order_obs_dim(primary_caps)
    else:
        expected_obs_width = obs_dim(primary_caps)
    return cfg.to_rl_trainer_config(
        level=level,
        action_dim=resolved_action_dim,
        obs_width=expected_obs_width,
        num_rays=int(primary_caps.rays),
    )
