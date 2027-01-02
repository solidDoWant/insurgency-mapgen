"""CPU unit tests for L1/L2 per-round ammo cost and stuck-wall dense reward shaping."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import (
    DEFAULT_DENSE_SHAPING,
    FLAT_ACTION_DIM,
    FLAT_FIRE_IDX,
    DenseRewardShaping,
    compute_dense_step_shaping,
    compute_dense_step_shaping_per_agent,
    make_level1_env_from_map_spec,
    make_level2_env_from_map_spec,
)
from mapgen.sim.core.ballistics import RELOAD_NONE, RELOAD_TACTICAL
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY, SimState
from mapgen.sim.core.step import sim_reset
from mapgen.sim.core.train_runner import default_training_map_spec


def _reset_tiled(key: jax.Array, spec: MapSpec, target_batch: int) -> SimState:
    """Reset with canonical batch_size=2 and tile to ``target_batch`` lanes to avoid extra sim_reset compiles."""
    base2, _ = sim_reset(key, spec.tables, spec.config, batch_size=2, rules=spec.rules)
    idx = jnp.arange(target_batch) % 2
    return jax.tree.map(lambda x: x[idx] if getattr(x, "ndim", 0) >= 1 and x.shape[0] == 2 else x, base2)


def _zero_step_info(batch_size: int, num_agents: int) -> dict[str, jax.Array]:
    return {
        "damage_dealt": jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        "kills": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "deaths": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "team_damage": jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        "team_kills": jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        "stage_captured": jnp.zeros((batch_size,), dtype=jnp.bool_),
    }


def test_dense_shaping_ammo_and_stuck_defaults_and_validation() -> None:
    """Default ammo and stuck-wall costs are small positive values and negative values fail validation."""
    assert DEFAULT_DENSE_SHAPING.ammo_round_cost == pytest.approx(0.001)
    assert DEFAULT_DENSE_SHAPING.stuck_wall_cost == pytest.approx(0.002)

    zeroed = DenseRewardShaping(ammo_round_cost=0.0, stuck_wall_cost=0.0)
    assert zeroed.ammo_round_cost == 0.0
    assert zeroed.stuck_wall_cost == 0.0

    with pytest.raises(ValueError, match="ammo_round_cost"):
        DenseRewardShaping(ammo_round_cost=-0.001)
    with pytest.raises(ValueError, match="stuck_wall_cost"):
        DenseRewardShaping(stuck_wall_cost=-0.002)


def test_compute_dense_shaping_per_round_ammo_cost_and_edge_cases() -> None:
    """Per-round ammo cost scales linearly with rounds fired and ignores reloads, slot switches, and deaths."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    base = _reset_tiled(jax.random.PRNGKey(1), spec, 5)
    alive_all = jnp.ones_like(base.agents.alive)
    base_w = base.agents.weapon._replace(
        ammo_in_clip=jnp.full_like(base.agents.weapon.ammo_in_clip, jnp.int16(30)),
        slot=jnp.zeros_like(base.agents.weapon.slot),
        reload_kind=jnp.full_like(base.agents.weapon.reload_kind, jnp.int8(RELOAD_NONE)),
    )

    # Lane 0: 1 round fired (30 -> 29)
    # Lane 1: 3 rounds fired (30 -> 27)
    # Lane 2: tactical reload completion to smaller spare mag (15 -> 10, TACTICAL -> NONE) => 0 cost
    # Lane 3: weapon slot switch to smaller clip (30 -> 15, slot 0 -> 1) => 0 cost
    # Lane 4: agent dies on tick (30 -> 29, alive True -> False) => 0 ammo cost
    prev_clip = base_w.ammo_in_clip.at[:, 0].set(jnp.asarray([30, 30, 15, 30, 30], dtype=jnp.int16))
    next_clip = base_w.ammo_in_clip.at[:, 0].set(jnp.asarray([29, 27, 10, 15, 29], dtype=jnp.int16))
    prev_rk = base_w.reload_kind.at[2, 0].set(jnp.int8(RELOAD_TACTICAL))
    next_slot = base_w.slot.at[3, 0].set(jnp.int8(1))
    next_alive = alive_all.at[4, 0].set(False)

    prev_state = base._replace(
        agents=base.agents._replace(
            alive=alive_all,
            weapon=base_w._replace(ammo_in_clip=prev_clip, reload_kind=prev_rk),
        )
    )
    next_state = base._replace(
        agents=base.agents._replace(
            alive=next_alive,
            weapon=base_w._replace(ammo_in_clip=next_clip, slot=next_slot),
        )
    )
    info = _zero_step_info(5, 4)

    rew_single = np.asarray(
        jax.jit(
            lambda p, n: compute_dense_step_shaping(
                p,
                n,
                info,
                controlled_agent=0,
                attacking_team=TEAM_SECURITY,
                shaping=DEFAULT_DENSE_SHAPING,
                tables=spec.tables,
            )
        )(prev_state, next_state)
    )
    expected = np.asarray([-0.001, -0.003, 0.0, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(rew_single, expected, atol=1e-6)

    rew_per_agent = np.asarray(
        compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            info,
            attacking_team=TEAM_SECURITY,
            shaping=DEFAULT_DENSE_SHAPING,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_per_agent[:, 0], expected, atol=1e-6)
    np.testing.assert_allclose(rew_per_agent[:, 1], 0.0, atol=1e-6)

    # Team-masked L2 averaging: 2 controlled bots, only agent 0 fires => half per-bot cost.
    ctrl_mask = jnp.zeros((5, 4), dtype=jnp.bool_).at[:, :2].set(True)
    rew_masked = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=DEFAULT_DENSE_SHAPING,
            controlled_mask=ctrl_mask,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_masked, expected * 0.5, atol=1e-6)

    # Disabling ammo_round_cost=0.0 zeroes out the penalty completely.
    disabled = DenseRewardShaping(ammo_round_cost=0.0)
    rew_disabled = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=disabled,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_disabled, 0.0, atol=1e-6)


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_l1_and_l2_env_step_applies_and_disables_ammo_round_cost(level: str) -> None:
    """Firing rounds in L1 and L2 envs reduces step reward by -0.001/round and ammo_round_cost=0.0 disables it."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    shaping_on = DenseRewardShaping(ammo_round_cost=0.001, stuck_wall_cost=0.0)
    shaping_off = DenseRewardShaping(ammo_round_cost=0.0, stuck_wall_cost=0.0)

    make_env = make_level1_env_from_map_spec if level == "level1" else make_level2_env_from_map_spec
    _, rst_on, step_on = make_env(
        spec,
        decision_stride=3,
        batch_size=2,
        auto_reset=False,
        npc_policy=None,
        reward_shaping=shaping_on,
    )
    _, _, step_off = make_env(
        spec,
        decision_stride=3,
        batch_size=2,
        auto_reset=False,
        npc_policy=None,
        reward_shaping=shaping_off,
    )

    state0, _ = jax.jit(rst_on)(jax.random.PRNGKey(10), spec.tables)
    # Turn controlled attacker 90 degrees away from defenders so all shots miss (zero damage/kills).
    state_miss = state0._replace(agents=state0.agents._replace(yaw=state0.agents.yaw.at[:, 0].add(jnp.float32(90.0))))
    fire_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_FIRE_IDX].set(1.0)

    next_on, out_on = jax.jit(step_on)(jax.random.PRNGKey(11), state_miss, fire_act, spec.tables)
    next_off, out_off = jax.jit(step_off)(jax.random.PRNGKey(11), state_miss, fire_act, spec.tables)

    prev_clip = np.asarray(state_miss.agents.weapon.ammo_in_clip[:, 0], dtype=np.int32)
    next_clip = np.asarray(next_on.agents.weapon.ammo_in_clip[:, 0], dtype=np.int32)
    rounds_fired = prev_clip - next_clip
    assert np.all(rounds_fired >= 1)
    np.testing.assert_array_equal(next_clip, np.asarray(next_off.agents.weapon.ammo_in_clip[:, 0], dtype=np.int32))
    np.testing.assert_allclose(np.asarray(out_on.info["damage_dealt"][:, 0]), 0.0, atol=1e-6)

    reward_delta = np.asarray(out_on.reward, dtype=np.float32) - np.asarray(out_off.reward, dtype=np.float32)
    np.testing.assert_allclose(reward_delta, -0.001 * rounds_fired.astype(np.float32), atol=1e-6)


def test_stuck_wall_penalty_conditions_and_disable() -> None:
    """Stuck-wall penalty applies only when alive, outside objective, commanding move, and slow."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    # Objective zone in default_training_map_spec is at (200, 0, 0) with radius 96.
    base = _reset_tiled(jax.random.PRNGKey(20), spec, 5)
    alive_all = jnp.ones_like(base.agents.alive)

    # Lane 0: outside objective (-200, 0, 0), move_mag=1.0, horiz_speed=3.5 => stuck (-0.002)
    # Lane 1: outside objective (-200, 0, 0), stationary move_mag=0.0, horiz_speed=0.0 => 0.0
    # Lane 2: inside objective (200, 0, 0), move_mag=1.0, horiz_speed=2.0 => 0.0 (exempt inside zone)
    # Lane 3: outside objective (-200, 0, 0), move_mag=1.0, horiz_speed=120.0 => 0.0 (moving freely)
    # Lane 4: outside objective (-200, 0, 0), move_mag=1.0, horiz_speed=0.0, dead => 0.0
    pos = base.agents.pos.at[:, 0, :].set(
        jnp.asarray(
            [
                [-200.0, 0.0, 0.0],
                [-200.0, 0.0, 0.0],
                [200.0, 0.0, 0.0],
                [-200.0, 0.0, 0.0],
                [-200.0, 0.0, 0.0],
            ],
            dtype=jnp.float32,
        )
    )
    vel = base.agents.vel.at[:, 0, :].set(
        jnp.asarray(
            [
                [3.5, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [120.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=jnp.float32,
        )
    )
    move_xy = jnp.zeros((5, 4, 2), dtype=jnp.float32).at[:, 0, 0].set(jnp.asarray([1.0, 0.0, 1.0, 1.0, 1.0]))
    prev_state = base._replace(agents=base.agents._replace(alive=alive_all, pos=pos))
    next_state = base._replace(
        agents=base.agents._replace(alive=alive_all.at[4, 0].set(False), pos=pos, vel=vel),
    )
    info = _zero_step_info(5, 4)

    shaping = DenseRewardShaping(ammo_round_cost=0.0, stuck_wall_cost=0.002)
    rew_single = np.asarray(
        jax.jit(
            lambda p, n, m: compute_dense_step_shaping(
                p,
                n,
                info,
                controlled_agent=0,
                attacking_team=TEAM_SECURITY,
                shaping=shaping,
                tables=spec.tables,
                move_xy=m,
            )
        )(prev_state, next_state, move_xy)
    )
    expected = np.asarray([-0.002, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(rew_single, expected, atol=1e-6)

    rew_per_agent = np.asarray(
        compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            info,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
            move_xy=move_xy,
        )
    )
    np.testing.assert_allclose(rew_per_agent[:, 0], expected, atol=1e-6)
    np.testing.assert_allclose(rew_per_agent[:, 1], 0.0, atol=1e-6)

    # Disabling stuck_wall_cost=0.0 zeroes out the penalty completely.
    shaping_off = DenseRewardShaping(ammo_round_cost=0.0, stuck_wall_cost=0.0)
    rew_off = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=shaping_off,
            tables=spec.tables,
            move_xy=move_xy,
        )
    )
    np.testing.assert_allclose(rew_off, 0.0, atol=1e-6)


def test_cache_damage_scale_default_and_validation() -> None:
    """Default cache_damage_scale is 0.005 (symmetric with 0.5 capture over 100 HP) and rejects negative values."""
    assert DEFAULT_DENSE_SHAPING.cache_damage_scale == pytest.approx(0.005)
    assert DenseRewardShaping(cache_damage_scale=0.0).cache_damage_scale == 0.0

    with pytest.raises(ValueError, match="cache_damage_scale"):
        DenseRewardShaping(cache_damage_scale=-0.001)


def test_cache_damage_shaping_attacker_defender_clamping_and_zero_scale() -> None:
    """Cache damage pays signed outcome reward clamped to remaining cache_health in single and per-agent shaping."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    base = _reset_tiled(jax.random.PRNGKey(7), spec, 4)
    teams = jnp.broadcast_to(
        jnp.asarray([TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT], dtype=jnp.int8)[None, :],
        (4, 4),
    )
    alive_all = jnp.ones((4, 4), dtype=jnp.bool_)
    prev_state = base._replace(
        agents=base.agents._replace(team=teams, alive=alive_all, active_mask=alive_all),
        objectives=base.objectives._replace(
            cache_health=jnp.asarray([100.0, 40.0, 0.0, 100.0], dtype=jnp.float32),
        ),
    )
    next_state = prev_state

    # Lane 0: 30 damage on 100 HP -> 30 effective
    # Lane 1: 200 overkill on 40 HP -> clamped to 40 effective
    # Lane 2: 50 damage on 0 HP -> clamped to 0 effective
    # Lane 3: negative raw damage -> clamped to 0 effective
    info = {
        **_zero_step_info(4, 4),
        "cache_damage": jnp.asarray([30.0, 200.0, 50.0, -10.0], dtype=jnp.float32),
    }
    shaping = DenseRewardShaping(cache_damage_scale=0.015, ammo_round_cost=0.0, stuck_wall_cost=0.0)
    expected_eff = np.asarray([30.0, 40.0, 0.0, 0.0], dtype=np.float32)
    expected_att = 0.015 * expected_eff
    expected_def = -expected_att

    rew_att = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_att, expected_att, atol=1e-6)

    rew_def = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            info,
            controlled_agent=2,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_def, expected_def, atol=1e-6)

    rew_per_agent = np.asarray(
        compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            info,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_per_agent[:, 0], expected_att, atol=1e-6)
    np.testing.assert_allclose(rew_per_agent[:, 1], expected_att, atol=1e-6)
    np.testing.assert_allclose(rew_per_agent[:, 2], expected_def, atol=1e-6)
    np.testing.assert_allclose(rew_per_agent[:, 3], expected_def, atol=1e-6)

    # cache_damage_scale == 0.0 yields zero cache reward for both functions.
    zero_shaping = DenseRewardShaping(cache_damage_scale=0.0, ammo_round_cost=0.0, stuck_wall_cost=0.0)
    rew_zero_single = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=zero_shaping,
            tables=spec.tables,
        )
    )
    rew_zero_pa = np.asarray(
        compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            info,
            attacking_team=TEAM_SECURITY,
            shaping=zero_shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_zero_single, 0.0, atol=1e-6)
    np.testing.assert_allclose(rew_zero_pa, 0.0, atol=1e-6)

    # Missing cache_damage key in step_info defaults cleanly to 0.0.
    no_cache_info = _zero_step_info(4, 4)
    rew_missing_single = np.asarray(
        compute_dense_step_shaping(
            prev_state,
            next_state,
            no_cache_info,
            controlled_agent=0,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    rew_missing_pa = np.asarray(
        compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            no_cache_info,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
            tables=spec.tables,
        )
    )
    np.testing.assert_allclose(rew_missing_single, 0.0, atol=1e-6)
    np.testing.assert_allclose(rew_missing_pa, 0.0, atol=1e-6)
