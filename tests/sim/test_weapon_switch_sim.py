"""Tests for per-weapon switch timing (weapon_switch.json), coop_bot_draw_rate, has_melee, and keep-bias init."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_switch
from mapgen.sim.core.adapters import FLAT_ACTION_DIM, FLAT_WEAPON_SLOT_SLICE
from mapgen.sim.core.ballistics import CombatAction, step_ballistics
from mapgen.sim.core.map_bridge_weapons import (
    _build_ballistics_from_weapon_stats,
    default_game_weapon_stats_doc,
    extract_weapon_row,
)
from mapgen.sim.core.state import (
    NO_INDEX,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step_obs import l0_obs_dim
from mapgen.sim.core.train_runner_config import CoreTrainConfig, default_flat_action_init_bias
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_trainer_core import RecurrentActorCritic, RecurrentPolicyState, init_gru_carry


def _minimal_tables(caps: BucketCaps, weapon_tables: object) -> SimStaticTables:
    return SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.tile(jnp.asarray([-2000.0, -2000.0, 2000.0, 2000.0], dtype=jnp.float32), (caps.areas, 1)),
        area_heights=jnp.tile(jnp.asarray([0.0, 128.0], dtype=jnp.float32), (caps.areas, 1)),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.zeros((caps.areas, caps.areas), dtype=jnp.int32),
        walk_dist=jnp.zeros((caps.areas, caps.areas), dtype=jnp.float32),
        num_areas=jnp.int32(1),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        weapon_tables=weapon_tables,
    )


def _zero_combat(batch_size: int, num_agents: int) -> CombatAction:
    return CombatAction(
        fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
        sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )


def _firearm_index_map() -> dict[str, int]:
    ws = default_game_weapon_stats_doc()
    names = [
        name
        for name in sorted(ws["weapons"])
        if extract_weapon_row(ws["weapons"][name], ws["ammo"], weapon_name=name) is not None
    ]
    return {name: idx for idx, name in enumerate(names)}


def test_real_weapon_switch_put_away_draw_and_first_draw() -> None:
    """Switching between two real weapons uses distinct put_away(old) + first_draw/draw(new) from weapon_switch.json."""
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False)
    wt = _build_ballistics_from_weapon_stats(default_game_weapon_stats_doc())
    tables = _minimal_tables(caps, wt)
    idx = _firearm_index_map()
    sw = weapon_switch.load()["weapons"]

    akm_id = idx["weapon_akm"]
    m9_id = idx["weapon_m9"]
    akm_sw = sw["weapon_akm"]
    m9_sw = sw["weapon_m9"]
    assert akm_sw["put_away"] != m9_sw["put_away"]
    assert akm_sw["draw"] != m9_sw["draw"]
    assert m9_sw["first_draw"] != m9_sw["draw"]

    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)
    # Agent 0 (attacker) starts holding AKM (racked=True), with M9 in secondary (other_slot_racked=False).
    agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            slot=jnp.zeros((1, 2), dtype=jnp.int8),
            weapon_id=jnp.asarray([[akm_id, akm_id]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[30, 30]], dtype=jnp.int16),
            other_slot_weapon_id=jnp.asarray([[m9_id, m9_id]], dtype=jnp.int32),
            other_slot_clip=jnp.asarray([[15, 15]], dtype=jnp.int16),
            racked=jnp.asarray([[True, True]], dtype=jnp.bool_),
            other_slot_racked=jnp.asarray([[False, False]], dtype=jnp.bool_),
        ),
    )

    # 1. First switch AKM -> M9: put_away(AKM) + first_draw(M9).
    to_sec = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int8))
    out1 = step_ballistics(jax.random.PRNGKey(1), agents, state.perception, to_sec, tables, config)
    expected_first = akm_sw["put_away"] + m9_sw["first_draw"]
    np.testing.assert_allclose(float(out1.agents.weapon.draw_timer[0, 0]), expected_first, atol=1e-5)
    assert bool(out1.agents.weapon.racked[0, 0])
    assert bool(out1.agents.weapon.other_slot_racked[0, 0])

    # 2. Once draw finishes, switch back M9 -> AKM (AKM already racked): put_away(M9) + draw(AKM).
    ready1 = out1.agents._replace(
        weapon=out1.agents.weapon._replace(draw_timer=jnp.zeros_like(out1.agents.weapon.draw_timer))
    )
    to_pri = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[0, NO_INDEX]], dtype=jnp.int8))
    out2 = step_ballistics(jax.random.PRNGKey(2), ready1, state.perception, to_pri, tables, config)
    expected_back = m9_sw["put_away"] + akm_sw["draw"]
    np.testing.assert_allclose(float(out2.agents.weapon.draw_timer[0, 0]), expected_back, atol=1e-5)

    # 3. Once draw finishes, second switch AKM -> M9 (M9 now racked): put_away(AKM) + draw(M9) (NOT first_draw).
    ready2 = out2.agents._replace(
        weapon=out2.agents.weapon._replace(draw_timer=jnp.zeros_like(out2.agents.weapon.draw_timer))
    )
    out3 = step_ballistics(jax.random.PRNGKey(3), ready2, state.perception, to_sec, tables, config)
    expected_second = akm_sw["put_away"] + m9_sw["draw"]
    np.testing.assert_allclose(float(out3.agents.weapon.draw_timer[0, 0]), expected_second, atol=1e-5)
    assert expected_second < expected_first


def test_empty_clip_uses_put_away_empty_and_draw_empty() -> None:
    """Empty clips select put_away_empty(old) and draw_empty(new) when distinct from loaded times."""
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False)
    wt = _build_ballistics_from_weapon_stats(default_game_weapon_stats_doc())
    tables = _minimal_tables(caps, wt)
    idx = _firearm_index_map()
    sw = weapon_switch.load()["weapons"]

    bar_id = idx["weapon_m1918bar"]
    mp40_id = idx["weapon_mp40"]
    bar_sw = sw["weapon_m1918bar"]
    mp40_sw = sw["weapon_mp40"]
    assert bar_sw["put_away_empty"] != bar_sw["put_away"]
    assert mp40_sw["draw_empty"] != mp40_sw["draw"]

    state = init_empty_state(jax.random.PRNGKey(10), 1, caps)
    base_agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            slot=jnp.zeros((1, 2), dtype=jnp.int8),
            weapon_id=jnp.asarray([[bar_id, bar_id]], dtype=jnp.int32),
            other_slot_weapon_id=jnp.asarray([[mp40_id, mp40_id]], dtype=jnp.int32),
            racked=jnp.asarray([[True, True]], dtype=jnp.bool_),
            other_slot_racked=jnp.asarray([[True, True]], dtype=jnp.bool_),
        ),
    )

    to_sec = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int8))

    # Loaded BAR -> loaded MP40.
    loaded_ag = base_agents._replace(
        weapon=base_agents.weapon._replace(
            ammo_in_clip=jnp.asarray([[20, 20]], dtype=jnp.int16),
            other_slot_clip=jnp.asarray([[32, 32]], dtype=jnp.int16),
        )
    )
    out_loaded = step_ballistics(jax.random.PRNGKey(11), loaded_ag, state.perception, to_sec, tables, config)
    np.testing.assert_allclose(
        float(out_loaded.agents.weapon.draw_timer[0, 0]),
        bar_sw["put_away"] + mp40_sw["draw"],
        atol=1e-5,
    )

    # Empty BAR -> empty MP40.
    empty_ag = base_agents._replace(
        weapon=base_agents.weapon._replace(
            ammo_in_clip=jnp.asarray([[0, 0]], dtype=jnp.int16),
            other_slot_clip=jnp.asarray([[0, 0]], dtype=jnp.int16),
        )
    )
    out_empty = step_ballistics(jax.random.PRNGKey(12), empty_ag, state.perception, to_sec, tables, config)
    np.testing.assert_allclose(
        float(out_empty.agents.weapon.draw_timer[0, 0]),
        bar_sw["put_away_empty"] + mp40_sw["draw_empty"],
        atol=1e-5,
    )


def test_coop_bot_draw_rate_scales_draw_not_put_away_for_defenders() -> None:
    """Co-op enemy bots (non-attacking team) draw 3x faster while put_away remains 1x."""
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False)
    wt = _build_ballistics_from_weapon_stats(default_game_weapon_stats_doc())
    tables = _minimal_tables(caps, wt)
    idx = _firearm_index_map()
    sw_doc = weapon_switch.load()
    rate = float(sw_doc["coop_bot_draw_rate"])
    assert rate == 3.0

    akm_id = idx["weapon_akm"]
    m9_id = idx["weapon_m9"]
    akm_sw = sw_doc["weapons"]["weapon_akm"]
    m9_sw = sw_doc["weapons"]["weapon_m9"]

    state = init_empty_state(jax.random.PRNGKey(20), 1, caps)
    # Agent 0 = attacker (TEAM_SECURITY, rate=1.0), Agent 1 = co-op bot defender (TEAM_INSURGENT, rate=3.0).
    agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            slot=jnp.zeros((1, 2), dtype=jnp.int8),
            weapon_id=jnp.asarray([[akm_id, akm_id]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[30, 30]], dtype=jnp.int16),
            other_slot_weapon_id=jnp.asarray([[m9_id, m9_id]], dtype=jnp.int32),
            other_slot_clip=jnp.asarray([[15, 15]], dtype=jnp.int16),
            racked=jnp.asarray([[True, True]], dtype=jnp.bool_),
            other_slot_racked=jnp.asarray([[False, False]], dtype=jnp.bool_),
        ),
    )

    both_to_sec = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[1, 1]], dtype=jnp.int8))
    out_first = step_ballistics(
        jax.random.PRNGKey(21),
        agents,
        state.perception,
        both_to_sec,
        tables,
        config,
        attacking_team=TEAM_SECURITY,
    )
    np.testing.assert_allclose(
        float(out_first.agents.weapon.draw_timer[0, 0]),
        akm_sw["put_away"] + m9_sw["first_draw"],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        float(out_first.agents.weapon.draw_timer[0, 1]),
        akm_sw["put_away"] + m9_sw["first_draw"] / rate,
        atol=1e-5,
    )

    # Once draw finishes, switch to knife: gun put_away + knife draw / rate.
    ready_first = out_first.agents._replace(
        weapon=out_first.agents.weapon._replace(draw_timer=jnp.zeros_like(out_first.agents.weapon.draw_timer))
    )
    both_to_knife = _zero_combat(1, 2)._replace(
        switch_slot=jnp.asarray([[WEAPON_SLOT_KNIFE, WEAPON_SLOT_KNIFE]], dtype=jnp.int8)
    )
    out_knife = step_ballistics(
        jax.random.PRNGKey(22),
        ready_first,
        state.perception,
        both_to_knife,
        tables,
        config,
        attacking_team=TEAM_SECURITY,
    )
    assert wt.melee_draw_time is not None
    melee_draw = float(wt.melee_draw_time)
    np.testing.assert_allclose(
        float(out_knife.agents.weapon.draw_timer[0, 0]),
        m9_sw["put_away"] + melee_draw,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        float(out_knife.agents.weapon.draw_timer[0, 1]),
        m9_sw["put_away"] + melee_draw / rate,
        atol=1e-5,
    )


def test_weapon_without_switch_row_falls_back_to_0_55_draw_and_0_0_put_away() -> None:
    """Weapons absent from weapon_switch.json default to 0.55 s draw and 0.0 s put_away."""
    synthetic_stats = {
        "ammo": {
            "ammo_custom": {
                "magsize": 20,
                "damage/100": 40.0,
                "penetrationpower/100": 80.0,
            }
        },
        "weapons": {
            "weapon_unknown_alpha": {
                "ammo": "ammo_custom",
                "values": {"rounds_per_minute": 600.0},
            },
            "weapon_unknown_beta": {
                "ammo": "ammo_custom",
                "values": {"rounds_per_minute": 700.0},
            },
        },
    }
    wt = _build_ballistics_from_weapon_stats(synthetic_stats, weapon_switch_doc={"schema_version": 1, "weapons": {}})
    assert wt.put_away_time is not None
    assert wt.first_draw_time is not None
    assert wt.put_away_empty_time is not None
    assert wt.draw_empty_time is not None
    np.testing.assert_allclose(np.asarray(wt.draw_time), [0.55, 0.55], atol=1e-6)
    np.testing.assert_allclose(np.asarray(wt.put_away_time), [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(wt.first_draw_time), [0.55, 0.55], atol=1e-6)
    np.testing.assert_allclose(np.asarray(wt.put_away_empty_time), [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(wt.draw_empty_time), [0.55, 0.55], atol=1e-6)

    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False)
    tables = _minimal_tables(caps, wt)
    state = init_empty_state(jax.random.PRNGKey(30), 1, caps)
    agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            slot=jnp.zeros((1, 2), dtype=jnp.int8),
            weapon_id=jnp.asarray([[0, 0]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[20, 20]], dtype=jnp.int16),
            other_slot_weapon_id=jnp.asarray([[1, 1]], dtype=jnp.int32),
            other_slot_clip=jnp.asarray([[20, 20]], dtype=jnp.int16),
        ),
    )
    to_sec = _zero_combat(1, 2)._replace(switch_slot=jnp.asarray([[1, NO_INDEX]], dtype=jnp.int8))
    out = step_ballistics(jax.random.PRNGKey(31), agents, state.perception, to_sec, tables, config)
    np.testing.assert_allclose(float(out.agents.weapon.draw_timer[0, 0]), 0.55, atol=1e-5)


def test_per_agent_has_melee_flag_blocks_knife_switch_only_for_false_agents() -> None:
    """Per-agent bool[B, A] has_melee=False refuses WEAPON_SLOT_KNIFE while has_melee=True switches."""
    caps = BucketCaps(agents=2, rays=0)
    config = SimConfig(caps=caps, dt=0.1, enable_rays=False)
    wt = _build_ballistics_from_weapon_stats(default_game_weapon_stats_doc())._replace(
        has_melee=jnp.asarray([[False, True]], dtype=jnp.bool_)
    )
    tables = _minimal_tables(caps, wt)
    state = init_empty_state(jax.random.PRNGKey(40), 1, caps)
    agents = state.agents._replace(
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        weapon=state.agents.weapon._replace(
            slot=jnp.zeros((1, 2), dtype=jnp.int8),
            weapon_id=jnp.asarray([[0, 0]], dtype=jnp.int32),
            ammo_in_clip=jnp.asarray([[30, 30]], dtype=jnp.int16),
        ),
    )
    both_to_knife = _zero_combat(1, 2)._replace(
        switch_slot=jnp.asarray([[WEAPON_SLOT_KNIFE, WEAPON_SLOT_KNIFE]], dtype=jnp.int8)
    )
    out = step_ballistics(jax.random.PRNGKey(41), agents, state.perception, both_to_knife, tables, config)
    assert int(out.agents.weapon.slot[0, 0]) == 0
    assert float(out.agents.weapon.draw_timer[0, 0]) == 0.0
    assert int(out.agents.weapon.slot[0, 1]) == WEAPON_SLOT_KNIFE
    assert float(out.agents.weapon.draw_timer[0, 1]) > 0.0


def test_weapon_slot_keep_init_bias_prefers_keep_on_fresh_policy() -> None:
    """Freshly initialized L0 policy strongly prefers weapon_slot_keep instead of thrashing slots."""
    bias = default_flat_action_init_bias(FLAT_ACTION_DIM)
    slot_start, slot_end = FLAT_WEAPON_SLOT_SLICE
    slot_biases = bias[slot_start:slot_end]
    assert slot_biases[0] > max(slot_biases[1:])

    trainer_cfg = CoreTrainConfig(hidden_dim=32, num_rays=16).to_rl_trainer_config(
        level="level0",
        action_dim=FLAT_ACTION_DIM,
    )
    obs_dim_val = l0_obs_dim(BucketCaps(rays=16))
    batch_size = 64
    spec = EnvSpec(
        obs_spec=ArraySpec((obs_dim_val,), jnp.float32),
        action_spec=ArraySpec((FLAT_ACTION_DIM,), jnp.float32),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=64,
    )
    model = RecurrentActorCritic.from_spec(spec, trainer_cfg)
    params = model.init_params(jax.random.PRNGKey(50))
    obs_stats = init_running_stats((obs_dim_val,))
    popart_state = init_popart()
    obs = jnp.zeros((batch_size, obs_dim_val), dtype=jnp.float32)
    policy_state = RecurrentPolicyState(
        hidden=init_gru_carry(batch_size, trainer_cfg.hidden_dim, jnp.float32),
        prev_done=jnp.zeros((batch_size,), dtype=jnp.bool_),
    )
    _, feat = model.gru_step(params.gru, policy_state.hidden, model.encode(params, obs), policy_state.prev_done)
    logits = feat @ params.pi_w + params.pi_b
    probs = jax.nn.softmax(logits[:, slot_start:slot_end], axis=-1)
    assert float(jnp.mean(probs[:, 0])) > 0.85

    action, _, _ = model.step(
        jax.random.PRNGKey(51),
        (params, obs_stats, popart_state),
        policy_state,
        obs,
    )
    chosen_slot = jnp.argmax(action[:, slot_start:slot_end], axis=-1)
    assert float(jnp.mean(chosen_slot == 0)) > 0.80
