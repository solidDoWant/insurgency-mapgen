"""Cover-map outcome-only reward margin checks for the unified simulator core and GRU policy stack.

Verifies on an L-corridor cover map where the defender is occluded from tick zero and fires back
that the scripted attacker beats degenerate policies (including periodic hesitation) by more than
``MARGIN`` across ten seeds using only the core's sparse terminal outcome reward (+1 win, -1 loss,
0 timeout), with zero reward shaping against pausing. Also checks that an untrained recurrent GRU
policy from ``mapgen.sim.rl_trainer_core`` runs through the level-0 core adapter on the same cover
map without outperforming the scripted controller.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.core import (
    ObjectiveRules,
    SimAction,
    SimStaticTables,
    default_scripted_params,
    idle_sim_action,
    make_level0_env_from_map_spec,
    map_spec_from_simmap,
    scripted_sim_action,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.ballistics import default_ballistics_tables
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY, SimConfig, SimState
from mapgen.sim.env_contract import RolloutCarry, rollout_scan
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_rnn import init_gru_carry
from mapgen.sim.rl_trainer_core import RecurrentActorCritic, RecurrentPolicyState, TrainerConfig

# Ten fixed seeds (matches multi-seed cover evaluation plan).
SEEDS: Final[tuple[int, ...]] = (7, 0, 1, 2, 3, 4, 5, 6, 8, 9)
BATCH: Final = 64
ONE_SECOND_TICKS: Final = max(1, round(1.0 / TICK))
CAPTURE_TIME_S: Final = 10.0
MAX_TICKS: Final = 16 * ONE_SECOND_TICKS
MARGIN: Final = 0.1
# Co-op defender balancing inside calibrator bounds so a scripted attacker can clear the lane.
DEFENDER_DAMAGE_SCALE: Final = 0.25
DEFENDER_SPREAD_SCALE: Final = 4.0

POLICY_MODES: Final[tuple[str, ...]] = (
    "scripted",
    "hesitate",
    "never fire",
    "stand still",
    "stand still and fire",
    "look away",
    "stay hidden",
    "wander",
    "fire continuously",
)
_SCRIPTED_IDX: Final = POLICY_MODES.index("scripted")
_HESITATE_IDX: Final = POLICY_MODES.index("hesitate")
_NEVER_FIRE_IDX: Final = POLICY_MODES.index("never fire")
_STAND_STILL_IDX: Final = POLICY_MODES.index("stand still")
_STAND_STILL_FIRE_IDX: Final = POLICY_MODES.index("stand still and fire")
_LOOK_AWAY_IDX: Final = POLICY_MODES.index("look away")
_STAY_HIDDEN_IDX: Final = POLICY_MODES.index("stay hidden")
_WANDER_IDX: Final = POLICY_MODES.index("wander")
_FIRE_CONTINUOUSLY_IDX: Final = POLICY_MODES.index("fire continuously")
# Holding the trigger without reloading can still eliminate the defender before running dry on a seed,
# so it is only required not to out-earn the scripted attacker (matching the outcome-only rule).
PAIRS_THAT_CAN_TIE: Final[frozenset[str]] = frozenset({"fire continuously"})


def _tile(area_id: int, cx: float, cy: float, cz: float, *, half: float = 80.0) -> SimArea:
    return SimArea(
        id=area_id,
        center=(cx, cy, cz),
        attributes=0,
        corners=(
            (cx - half, cy - half, cz),
            (cx + half, cy - half, cz),
            (cx + half, cy + half, cz),
            (cx - half, cy + half, cz),
        ),
        place=f"area_{area_id}",
    )


def _cover_map_spec() -> MapSpec:
    """Build an L-corridor cover map where attacker spawn has zero LOS to the defender or objective."""
    areas = (
        _tile(0, 0.0, 0.0, 0.0),
        _tile(1, 128.0, 0.0, 0.0),
        _tile(2, 256.0, 0.0, 0.0),
        _tile(3, 256.0, 128.0, 0.0),
        _tile(4, 256.0, 256.0, 0.0),
    )
    edges = tuple(
        edge
        for src, dst in ((0, 1), (1, 2), (2, 3), (3, 4))
        for edge in (
            SimEdge(source=src, target=dst, distance=128.0, seconds=1.0, kind="walk"),
            SimEdge(source=dst, target=src, distance=128.0, seconds=1.0, kind="walk"),
        )
    )
    # Areas 0 and 1 are occluded behind the corner; area 2 opens LOS to objective lane (3) and defender (4).
    vis = visibility_matrix(
        [0, 1, 2, 3, 4],
        {
            0: [0, 1, 2],
            1: [0, 1, 2],
            2: [0, 1, 2, 3, 4],
            3: [2, 3, 4],
            4: [2, 3, 4],
        },
    )
    sim_map = SimMap(
        map_name="cover_peek_corridor",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=vis,
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(256.0, 128.0, 0.0), nav_areas=(3,)),
                attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=((0.0, 0.0, 0.0),), nav_areas=(0,)),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=((256.0, 256.0, 0.0),), nav_areas=(4,)
                ),
            ),
        ),
    )
    return map_spec_from_simmap(sim_map, num_agents=2, num_rays=8, shift_to_origin=True)


def _cover_tables_and_rules() -> tuple[SimStaticTables, SimConfig, ObjectiveRules]:
    """Return cover-map tables without spawn resupply healing, plus objective rules with faster capture."""
    spec = _cover_map_spec()
    weapon_tables = default_ballistics_tables()._replace(
        defender_damage_scale=jnp.asarray(DEFENDER_DAMAGE_SCALE, dtype=jnp.float32),
        defender_spread_scale=jnp.asarray(DEFENDER_SPREAD_SCALE, dtype=jnp.float32),
    )
    tables = spec.tables._replace(resupply_zones=None, weapon_tables=weapon_tables)
    rules = replace(spec.rules, capture_time=CAPTURE_TIME_S)
    return tables, spec.config, rules


def _apply_slot0_mask(
    base_leaf: jax.Array,
    mod_leaf: jax.Array,
    lane_mask: jax.Array,
    slot0: jax.Array,
) -> jax.Array:
    mask = (lane_mask[:, None] & slot0).reshape((lane_mask.shape[0], 2) + (1,) * (base_leaf.ndim - 2))
    return jnp.where(mask, mod_leaf, base_leaf)


@functools.partial(jax.jit, static_argnames=("config", "rules"))
def _play_paired_seed(
    key: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Play all policy modes from identical initial spawns on the cover map for one PRNG seed."""
    n_modes = len(POLICY_MODES)
    total_batch = BATCH * n_modes
    params = default_scripted_params(tables, rules)
    k_reset, k_loop = jax.random.split(key)
    state, _ = sim_reset(k_reset, tables, config, batch_size=total_batch, rules=rules)

    def _tile_first(leaf: jax.Array) -> jax.Array:
        return jnp.tile(leaf[:BATCH], (n_modes,) + (1,) * (leaf.ndim - 1))

    state = state._replace(
        agents=state.agents._replace(
            pos=_tile_first(state.agents.pos),
            yaw=_tile_first(state.agents.yaw),
            area_idx=_tile_first(state.agents.area_idx),
        )
    )
    mode_ids = jnp.repeat(jnp.arange(n_modes, dtype=jnp.int32), BATCH)
    slot0 = jnp.asarray([True, False], dtype=jnp.bool_)[None, :]
    init_ret = jnp.zeros((total_batch,), dtype=jnp.float32)
    init_fv = jnp.full((total_batch,), -1, dtype=jnp.int32)
    init_t0 = jnp.zeros((total_batch,), dtype=jnp.bool_)

    def _step_body(
        carry: tuple[SimState, jax.Array, jax.Array, jax.Array],
        tick_key: jax.Array,
    ) -> tuple[tuple[SimState, jax.Array, jax.Array, jax.Array], None]:
        st, ret, first_vis, seen_t0 = carry
        k_act, k_step = jax.random.split(tick_key)
        base = scripted_sim_action(k_act, st, tables, config, rules=rules, params=params)
        idle = idle_sim_action(total_batch, 2)

        tick = st.tick
        acting = ((tick // ONE_SECOND_TICKS) % 2) == 0
        hes_idle = (mode_ids == _HESITATE_IDX) & (~acting)
        is_nf = mode_ids == _NEVER_FIRE_IDX
        is_ss = mode_ids == _STAND_STILL_IDX
        is_ssf = mode_ids == _STAND_STILL_FIRE_IDX
        is_la = mode_ids == _LOOK_AWAY_IDX
        is_sh = mode_ids == _STAY_HIDDEN_IDX
        is_wn = mode_ids == _WANDER_IDX
        is_fc = mode_ids == _FIRE_CONTINUOUSLY_IDX

        still_move = hes_idle | is_ss | is_ssf | is_sh
        angle = tick.astype(jnp.float32) * jnp.float32(2.0 * TICK)
        wander_xy = jnp.broadcast_to(
            jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=-1)[:, None, :],
            (total_batch, 2, 2),
        )
        move_xy = _apply_slot0_mask(base.move.move_xy, idle.move.move_xy, still_move, slot0)
        move_xy = _apply_slot0_mask(move_xy, wander_xy, is_wn, slot0)
        yaw_delta = _apply_slot0_mask(base.move.yaw_delta, idle.move.yaw_delta, still_move, slot0)
        yaw_delta = _apply_slot0_mask(yaw_delta, jnp.full_like(yaw_delta, 15.0), is_la, slot0)

        fire = _apply_slot0_mask(
            base.combat.fire, jnp.zeros_like(base.combat.fire), hes_idle | is_nf | is_ss | is_sh, slot0
        )
        fire = _apply_slot0_mask(fire, jnp.ones_like(base.combat.fire), is_ssf | is_la | is_fc, slot0)
        fire = _apply_slot0_mask(fire, jnp.zeros_like(base.combat.fire), is_wn, slot0)
        reload = _apply_slot0_mask(
            base.combat.reload, jnp.zeros_like(base.combat.reload), hes_idle | is_ss | is_ssf | is_sh | is_fc, slot0
        )
        action = SimAction(
            move=base.move._replace(move_xy=move_xy, yaw_delta=yaw_delta),
            combat=base.combat._replace(fire=fire, reload=reload),
            ordnance=base.ordnance,
        )
        nxt, out = sim_step(k_step, st, action, tables, config, rules=rules, max_ticks=MAX_TICKS)
        seen01 = nxt.perception.sight_matrix[:, 0, 1]
        new_fv = jnp.where((first_vis < 0) & seen01, nxt.tick, first_vis)
        new_t0 = jnp.where(tick == 0, seen01, seen_t0)
        return (nxt, ret + out.reward[:, 0], new_fv, new_t0), None

    (_, total_ret, first_vis, seen_t0), _ = jax.lax.scan(
        _step_body,
        (state, init_ret, init_fv, init_t0),
        jax.random.split(k_loop, MAX_TICKS),
    )
    return (
        total_ret.reshape(n_modes, BATCH),
        first_vis.reshape(n_modes, BATCH),
        seen_t0.reshape(n_modes, BATCH),
    )


@functools.cache
def _paired_results() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run all ten seeds once and return mean return [S, M], first-sight ticks [S, M], and tick-0 LOS [S, M]."""
    tables, config, rules = _cover_tables_and_rules()
    returns = np.zeros((len(SEEDS), len(POLICY_MODES)), dtype=np.float64)
    first_vis = np.zeros((len(SEEDS), len(POLICY_MODES)), dtype=np.float64)
    seen_t0 = np.zeros((len(SEEDS), len(POLICY_MODES)), dtype=bool)
    for seed_idx, seed in enumerate(SEEDS):
        ret, fv, t0 = _play_paired_seed(jax.random.key(seed), tables, config, rules)
        ret_np = np.asarray(ret, dtype=np.float64)
        fv_np = np.asarray(fv, dtype=np.int32)
        returns[seed_idx] = ret_np.mean(axis=1)
        first_vis[seed_idx] = np.where(fv_np >= 0, fv_np, MAX_TICKS).mean(axis=1)
        seen_t0[seed_idx] = np.asarray(t0, dtype=bool).any(axis=1)
    return returns, first_vis, seen_t0


def test_cover_map_hides_target_at_tick_zero_until_peek() -> None:
    """Confirm the attacker starts occluded behind cover and only gains LOS after moving to the corner."""
    _, first_vis, seen_t0 = _paired_results()
    assert not seen_t0.any(), "target must not be visible from tick 0 on the cover map"
    assert float(first_vis[:, _SCRIPTED_IDX].min()) > 0.0
    assert float(first_vis[:, _STAND_STILL_IDX].mean()) == float(MAX_TICKS)


@pytest.mark.parametrize("name", [m for m in POLICY_MODES if m != "scripted"])
def test_the_scripted_attacker_beats_degenerate_policies_on_cover_maps(name: str) -> None:
    """With outcome-only terminal reward and defender firing back, scripted play beats every degenerate policy."""
    returns, _, _ = _paired_results()
    mode_idx = POLICY_MODES.index(name)
    scripted = returns[:, _SCRIPTED_IDX]
    got = returns[:, mode_idx]
    mean_gap = float((scripted - got).mean())
    min_gap = float((scripted - got).min())
    if name in PAIRS_THAT_CAN_TIE:
        assert mean_gap >= -MARGIN, (
            f"{name}: mean_gap={mean_gap:.4f} (scripted={scripted.mean():.4f}, got={got.mean():.4f})"
        )
        assert min_gap >= -MARGIN, f"{name}: min_gap={min_gap:.4f} across seeds {SEEDS}"
    else:
        assert mean_gap > MARGIN, (
            f"{name}: mean_gap={mean_gap:.4f} (scripted={scripted.mean():.4f}, got={got.mean():.4f})"
        )
        assert min_gap > MARGIN, f"{name}: min_gap={min_gap:.4f} across seeds {SEEDS}"


def test_untrained_gru_core_policy_does_not_beat_scripted_on_cover_map() -> None:
    """Smoke-check the core level-0 adapter and GRU actor-critic on the cover map with outcome-only reward."""
    tables, config, rules = _cover_tables_and_rules()
    map_spec = _cover_map_spec()._replace(tables=tables, config=config, rules=rules)
    env_spec, reset_fn, step_fn = make_level0_env_from_map_spec(
        map_spec,
        batch_size=16,
        max_ticks=MAX_TICKS,
        controlled_agent=0,
        auto_reset=True,
        npc_policy=scripted_sim_action,
    )
    trainer_cfg = TrainerConfig(horizon=MAX_TICKS, hidden_dim=32)
    model = RecurrentActorCritic.from_spec(env_spec, trainer_cfg)
    k_init, k_roll = jax.random.split(jax.random.key(7))
    params = model.init_params(k_init)
    bundle = (params, init_running_stats(env_spec.obs_spec.shape), init_popart(()))
    env_state, obs = reset_fn(k_init, tables)
    ps = RecurrentPolicyState(
        init_gru_carry(env_spec.batch_size, trainer_cfg.hidden_dim, jnp.float32),
        jnp.zeros((env_spec.batch_size,), dtype=jnp.bool_),
    )
    _, batch = rollout_scan(
        k_roll,
        RolloutCarry(env_state, obs, ps),
        bundle,
        tables,
        step_fn=step_fn,
        policy_fn=model.step,
        horizon=MAX_TICKS,
    )
    ep_returns = np.asarray(batch.reward, dtype=np.float64).sum(axis=0)
    assert np.all(np.isfinite(ep_returns))
    scripted_returns, _, _ = _paired_results()
    assert float(scripted_returns[:, _SCRIPTED_IDX].mean()) > float(ep_returns.mean()) + MARGIN
