"""PFSP opponent-pool environments, league state, and pickup-metric wrappers for core RL training.

Implements branchless learned-vs-scripted opponent switching inside the unified JAX core so PFSP
snapshots swap without XLA recompilation, along with per-lane pickup completion tracking.

This module performs no JAX array allocation at import time and contains zero imports of legacy
simulator modules.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.adapters import (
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
    compute_dense_step_shaping,
    decode_flat_action,
    pickup_order_obs_dim,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.explosives import ORD_DETONATE_C4, latch_ordered_utility_kind, ordnance_action_mask
from mapgen.sim.core.hierarchy import (
    L1_ACTION_DIM,
    decode_l1_directive,
    eval_frozen_policy_single,
    policy_hidden_dim,
    project_l1_directive_obs,
    validate_lower_policy_obs_dim,
)
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import scripted_sim_action
from mapgen.sim.core.state import (
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_TIMEOUT,
    SimConfig,
    SimState,
    SimStaticTables,
)
from mapgen.sim.core.step import (
    _build_obs,
    _resolve_rules_and_max_ticks,
    l0_obs_dim,
    obs_dim,
    randomize_episode_round_clock,
    randomize_episode_stage,
    sim_reset,
    sim_step,
    slice_l0_obs,
)
from mapgen.sim.core.train_runner_config import (
    DEFAULT_PFSP_EMA_ALPHA,
    CoreLevel,
    CoreTrainConfig,
    _clone_tree,
    _select_tree,
)
from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    PRNGKey,
    ResetFn,
    StepFn,
    StepOut,
    make_step_out,
)
from mapgen.sim.rl_dist import hybrid_bernoulli_mode, tanh_gaussian_mode
from mapgen.sim.rl_league import PFSPMode
from mapgen.sim.rl_norm import RunningStats
from mapgen.sim.rl_trainer_core import (
    ActorCriticParams,
    RecurrentActorCritic,
    TrainerConfig,
    pfsp_select_opponent,
)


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
        if model.config.action_dist == "hybrid_bernoulli":
            act = hybrid_bernoulli_mode(
                pi_raw,
                model.binary_action_indices,
                categorical_slices=model.categorical_action_slices,
            )
        elif model.config.action_dist == "beta":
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
    cache_stage_prob: float = 0.0
    cache_near_spawn_prob: float = 0.0
    randomize_round_clock: bool = False
    drop_macro_obs: bool = False


def _pfsp_reset_sim(ctx: _PfspEnvCtx, key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
    """Reset the underlying ``SimState`` and return ``(sim_state, controlled_obs)``."""
    k_sim, k_def, k_pickup = jax.random.split(key, 3)
    sim_state, full_obs = sim_reset(k_sim, params, ctx.config, batch_size=ctx.batch_size, rules=ctx.active_rules)
    obs_dirty = False
    if ctx.randomize_stage and ctx.active_rules.num_stages > 1:
        k_stage = jax.random.fold_in(key, 7)
        sim_state = randomize_episode_stage(
            k_stage,
            sim_state,
            params,
            ctx.active_rules,
            cache_stage_prob=ctx.cache_stage_prob,
            cache_near_spawn_prob=ctx.cache_near_spawn_prob,
            config=ctx.config,
        )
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
    base_obs = slice_l0_obs(full_obs, ctx.config.caps) if ctx.drop_macro_obs else full_obs
    ctrl_obs = _extract_commander_obs(
        base_obs,
        sim_state,
        controlled_agent=ctx.controlled_agent,
        controlled_mask=None,
        include_pickup_obs=ctx.enable_pickups,
    )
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
    if ctx.drop_macro_obs:
        obs_all = slice_l0_obs(obs_all, ctx.config.caps)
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
        base_obs = slice_l0_obs(out.obs, ctx.config.caps) if ctx.drop_macro_obs else out.obs
        final_obs = _extract_commander_obs(
            base_obs,
            post_state,
            controlled_agent=ctx.controlled_agent,
            controlled_mask=None,
            include_pickup_obs=ctx.enable_pickups,
        )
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
                ord_mask_ctrl = ordnance_action_mask(sc.state.agents, sc.state.pickups, sc.state.world)[
                    :, ctx.controlled_agent, :
                ]
                l0_act, tick_lower_h = eval_frozen_policy_single(
                    ctx.lower_policy,
                    obs_all[:, ctx.controlled_agent, :],
                    sc.lower_hidden,
                    sc.done,
                    suffix=dir_obs,
                    categorical_masks=(ord_mask_ctrl,),
                )
                tick_ctrl_action = decode_flat_action(
                    l0_act[:, :FLAT_ACTION_DIM],
                    ctx.batch_size,
                    ctx.num_agents,
                    controlled_agent=ctx.controlled_agent,
                    ordered_utility_kind=latch_ordered_utility_kind(
                        anchored_directive.utility_kind, sc.state.agents.cooking_kind
                    ),
                    detonate_c4=(anchored_directive.utility_kind == jnp.int8(ORD_DETONATE_C4)),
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
                    move_xy=merged.move.move_xy,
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
    if enable_pickups:
        step_obs_dim = pickup_order_obs_dim(caps)
    elif level == "level0":
        step_obs_dim = l0_obs_dim(caps)
    else:
        step_obs_dim = obs_dim(caps)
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
        cache_stage_prob=cfg.cache_stage_prob,
        cache_near_spawn_prob=cfg.cache_near_spawn_prob,
        randomize_round_clock=cfg.randomize_round_clock,
        drop_macro_obs=(level == "level0"),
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
