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

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.adapters import (
    DEFAULT_PICKUP_GRENADE_PROB,
    DEFAULT_PICKUP_REWARD,
    DEFAULT_PICKUP_SPAWN_RADIUS,
    NpcPolicyFn,
    make_level0_env_from_map_spec,
    make_level1_env_from_map_spec,
    make_level2_env_from_map_spec,
)
from mapgen.sim.core.map_bridge import MapSpec, map_spec_from_simmap
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import scripted_sim_action
from mapgen.sim.core.state import (
    DEFAULT_AGENTS,
    DEFAULT_RAYS,
    TEAM_SECURITY,
    SimConfig,
    SimState,
    SimStaticTables,
    bucket_caps_for,
)
from mapgen.sim.env_contract import PRNGKey, ResetFn, StepFn, StepOut
from mapgen.sim.map import SimMap, read_sim_map
from mapgen.sim.rl_league import HERStrategy, PFSPMode
from mapgen.sim.rl_trainer_core import (
    ActionDistMode,
    TrainerConfig,
    ValueMode,
    apply_her_outcome_relabel,
    init_train_state,
    make_train_step,
    pfsp_select_opponent,
)

type CoreLevel = Literal["level0", "level1", "level2"]
type MapSource = SimMap | MapSpec | Path | Sequence[SimMap | MapSpec | Path]

RUN_INFO_NAME: Final = "run.json"
METRICS_NAME: Final = "metrics.jsonl"
RUN_SCHEMA: Final = "core_train_run"
RUN_SCHEMA_VERSION: Final = 1

DEFAULT_STRIDES: Final[dict[CoreLevel, int]] = {
    "level0": 1,
    "level1": 6,
    "level2": 60,
}

_USE_DEFAULT_NPC: Final = object()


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

    def to_rl_trainer_config(self) -> TrainerConfig:
        """Build the matching :class:`~mapgen.sim.rl_trainer_core.TrainerConfig`."""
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


def default_training_map_spec(
    *,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    enable_rays: bool = True,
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
        objective_zones=jnp.asarray([[200.0, 0.0, 0.0, 96.0, 0.0]], dtype=jnp.float32),
        spawn_zones=jnp.asarray([[[-200.0, 0.0, 0.0], [200.0, 0.0, 0.0]]], dtype=jnp.float32),
    )
    config = SimConfig(caps=caps, enable_rays=enable_rays)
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


def _resolve_map_spec(
    maps: MapSource | None,
    *,
    num_agents: int,
    num_rays: int,
    enable_rays: bool,
) -> MapSpec:
    """Resolve a ``SimMap``, ``MapSpec``, ``Path``, or sequence into a single :class:`MapSpec`."""
    if maps is None:
        return default_training_map_spec(num_agents=num_agents, num_rays=num_rays, enable_rays=enable_rays)

    item: SimMap | MapSpec | Path
    if isinstance(maps, (SimMap, MapSpec, Path)):
        item = maps
    else:
        if len(maps) == 0:
            raise ValueError("maps sequence must be non-empty")
        item = maps[0]

    if isinstance(item, MapSpec):
        if enable_rays and (not item.config.enable_rays or item.config.caps.rays < 1):
            raise ValueError("MapSpec passed to level0 training must have enable_rays=True and caps.rays >= 1")
        return item
    if isinstance(item, Path):
        sim_map = read_sim_map(item)
        return map_spec_from_simmap(
            sim_map,
            num_agents=num_agents,
            num_rays=num_rays,
            sim_cache=item.parent,
        )
    return map_spec_from_simmap(
        item,
        num_agents=num_agents,
        num_rays=num_rays,
    )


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
        num_rays=num_rays,
        decision_stride=DEFAULT_STRIDES[level],
        seed=int(getattr(train_cfg, "seed", 1)),
    )


class _PickupMetricsCarry(NamedTuple):
    """Per-lane cumulative pickup order counters carried across rollout steps."""

    env_state: SimState
    ordered: jax.Array  # float32[B]
    completed: jax.Array  # float32[B]


def _wrap_pickup_metrics(
    reset_fn: ResetFn[SimState, jax.Array, SimStaticTables],
    step_fn: StepFn[SimState, jax.Array, SimStaticTables],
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
) -> tuple[Any, Any, Any]:
    """Construct ``(env_spec, reset_fn, step_fn)`` for ``level`` with optional pickup tracking."""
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
        )
    elif level == "level1":
        env_spec, raw_reset_fn, raw_step_fn = make_level1_env_from_map_spec(
            map_spec,
            decision_stride=stride,
            batch_size=cfg.batch_size,
            max_ticks=cfg.max_ticks,
            controlled_agent=cfg.controlled_agent,
            auto_reset=True,
            npc_policy=resolved_npc,
        )
    else:
        env_spec, raw_reset_fn, raw_step_fn = make_level2_env_from_map_spec(
            map_spec,
            decision_stride=stride,
            batch_size=cfg.batch_size,
            max_ticks=cfg.max_ticks,
            controlled_agent=cfg.controlled_agent,
            auto_reset=True,
            npc_policy=resolved_npc,
        )
    if track_pickups:
        reset_fn, step_fn = _wrap_pickup_metrics(raw_reset_fn, raw_step_fn, cfg.batch_size)
        return env_spec, reset_fn, step_fn
    return env_spec, raw_reset_fn, raw_step_fn


def _record_pickup_metrics(
    row: dict[str, float],
    env_state: Any,
    *,
    prev_ordered: float,
    prev_completed: float,
) -> tuple[float, float]:
    """Populate per-iteration and cumulative pickup completion fields in ``row``."""
    pickup_carry = cast(_PickupMetricsCarry, env_state)
    total_ordered = float(np.sum(jax.device_get(pickup_carry.ordered)))
    total_completed = float(np.sum(jax.device_get(pickup_carry.completed)))
    row["pickup_ordered"] = total_ordered - prev_ordered
    row["pickup_completed"] = total_completed - prev_completed
    row["pickup_ordered_total"] = total_ordered
    row["pickup_completed_total"] = total_completed
    row["pickup_completion_rate"] = (total_completed / total_ordered) if total_ordered > 0.0 else 0.0
    return total_ordered, total_completed


def _train_core(
    level: CoreLevel,
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
) -> CoreTrainResult:
    """Execute recurrent PPO training for ``level`` on the unified core and write run artifacts."""
    cfg = CoreTrainConfig() if config is None else config
    resolved_npc: NpcPolicyFn | None = (
        scripted_sim_action if npc_policy is _USE_DEFAULT_NPC else cast(NpcPolicyFn | None, npc_policy)
    )
    stride = DEFAULT_STRIDES[level] if cfg.decision_stride is None else cfg.decision_stride
    enable_rays = level == "level0" or cfg.num_rays > 0
    track_pickups = level == "level0" and cfg.pickup_order_prob > 0.0
    map_spec = _resolve_map_spec(
        maps,
        num_agents=cfg.num_agents,
        num_rays=cfg.num_rays,
        enable_rays=enable_rays,
    )

    env_spec, reset_fn, step_fn = _build_level_env(
        level,
        map_spec,
        cfg,
        stride=stride,
        resolved_npc=resolved_npc,
        track_pickups=track_pickups,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    run_info_path = run_dir / RUN_INFO_NAME
    metrics_path = run_dir / METRICS_NAME

    run_info: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "version": RUN_SCHEMA_VERSION,
        "backend": "core",
        "level": level,
        "map_name": map_spec.map_name,
        "seed": cfg.seed,
        "iterations": cfg.iterations,
        "batch_size": cfg.batch_size,
        "horizon": cfg.horizon,
        "decision_stride": stride,
        "hidden_dim": cfg.hidden_dim,
        "num_agents": int(map_spec.config.caps.agents),
        "num_rays": int(map_spec.config.caps.rays),
        "use_bf16": cfg.use_bf16,
        "value_mode": cfg.value_mode,
        "action_dist": cfg.action_dist,
        "use_obs_norm": cfg.use_obs_norm,
        "use_pfsp": cfg.use_pfsp,
        "pfsp_mode": cfg.pfsp_mode,
        "use_her": cfg.use_her,
        "her_strategy": cfg.her_strategy,
        "npc_policy": (
            "none" if resolved_npc is None else getattr(resolved_npc, "__name__", type(resolved_npc).__name__)
        ),
    }
    if level == "level0":
        run_info["pickup_order_prob"] = cfg.pickup_order_prob
    run_info_path.write_text(json.dumps(run_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    rl_cfg = cfg.to_rl_trainer_config()
    root_key = jax.random.key(cfg.seed)
    k_init, loop_key = jax.random.split(root_key)
    train_state = init_train_state(k_init, env_spec, reset_fn, map_spec.tables, rl_cfg)
    train_step = make_train_step(env_spec, step_fn, reset_fn, map_spec.tables, rl_cfg, auto_reset=False)

    pfsp_rates = jnp.full((cfg.pfsp_pool_size,), 0.5, dtype=jnp.float32)
    final_metrics: dict[str, float] = {}
    prev_ordered = 0.0
    prev_completed = 0.0

    with metrics_path.open("w", encoding="utf-8") as mf:
        for step_idx in range(1, cfg.iterations + 1):
            loop_key, step_key, aux_key = jax.random.split(loop_key, 3)
            train_state, raw_metrics = train_step(step_key, train_state)
            host_metrics = jax.device_get(raw_metrics)
            row: dict[str, float] = {k: float(v) for k, v in host_metrics.items()}
            row["step"] = float(step_idx)

            if track_pickups:
                prev_ordered, prev_completed = _record_pickup_metrics(
                    row,
                    train_state.carry.env_state,
                    prev_ordered=prev_ordered,
                    prev_completed=prev_completed,
                )

            if cfg.use_pfsp:
                opp_idx, _ = pfsp_select_opponent(aux_key, pfsp_rates, mode=cfg.pfsp_mode)
                row["pfsp_opponent_idx"] = float(jax.device_get(opp_idx))

            if cfg.use_her:
                # Exercise sparse outcome relabeling on the controlled agent's final-step positions.
                env_st: SimState = (
                    cast(_PickupMetricsCarry, train_state.carry.env_state).env_state
                    if track_pickups
                    else train_state.carry.env_state
                )
                pos = env_st.agents.pos[:, cfg.controlled_agent, :][None, :, :]
                reset_m = jnp.zeros((1, cfg.batch_size), dtype=jnp.bool_)
                _, her_r, relabeled = apply_her_outcome_relabel(
                    aux_key,
                    pos,
                    pos,
                    jnp.zeros((1, cfg.batch_size), dtype=jnp.float32),
                    reset_m,
                    strategy=cfg.her_strategy,
                )
                row["her_relabeled_frac"] = float(jax.device_get(jnp.mean(relabeled.astype(jnp.float32))))
                row["her_mean_reward"] = float(jax.device_get(jnp.mean(her_r)))

            final_metrics = row
            mf.write(json.dumps(row, sort_keys=True) + "\n")

    elapsed = time.perf_counter() - t0
    return CoreTrainResult(
        level=level,
        run_dir=run_dir,
        steps_completed=cfg.iterations,
        final_metrics=final_metrics,
        run_info_path=run_info_path,
        metrics_path=metrics_path,
        elapsed_seconds=elapsed,
    )


def train_level0_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
) -> CoreTrainResult:
    """Train a level-0 (60 Hz, 1-tick stride) policy on the unified JAX core."""
    return _train_core("level0", maps, run_dir, config, npc_policy=npc_policy)


def train_level1_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
) -> CoreTrainResult:
    """Train a level-1 (10 Hz, default 6-tick stride) policy on the unified JAX core."""
    return _train_core("level1", maps, run_dir, config, npc_policy=npc_policy)


def train_level2_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
) -> CoreTrainResult:
    """Train a level-2 (1 Hz, default 60-tick stride) policy on the unified JAX core."""
    return _train_core("level2", maps, run_dir, config, npc_policy=npc_policy)


__all__ = [
    "DEFAULT_STRIDES",
    "METRICS_NAME",
    "RUN_INFO_NAME",
    "RUN_SCHEMA",
    "RUN_SCHEMA_VERSION",
    "CoreLevel",
    "CoreTrainConfig",
    "CoreTrainResult",
    "MapSource",
    "core_config_from_train_config",
    "default_training_map_spec",
    "train_level0_core",
    "train_level1_core",
    "train_level2_core",
]
