"""Unit tests for pure-JAX checkpoint objective rules, respawns, and round outcomes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import mapgen.sim.core.objectives as objectives_mod
from mapgen.sim.core.objectives import DEFAULT_INITIAL_CACHE_HEALTH, ObjectiveRules, step_objectives
from mapgen.sim.core.state import (
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}


def _make_tables(
    caps: BucketCaps,
    *,
    objective_zones: jax.Array | None = None,
    spawn_zones: jax.Array | None = None,
    resupply_zones: jax.Array | None = None,
) -> SimStaticTables:
    return SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(4, dtype=jnp.int32),
        num_edges=jnp.asarray(4, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        objective_zones=objective_zones,
        spawn_zones=spawn_zones,
        resupply_zones=resupply_zones,
    )


def _setup_state(batch_size: int = 1) -> tuple[SimState, SimConfig]:
    caps = BucketCaps(agents=4)
    config = SimConfig(dt=0.1, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(0), batch_size, caps)
    # Agents 0,1 = attackers (Security); agents 2,3 = defenders (Insurgent).
    active = jnp.ones((batch_size, 4), dtype=jnp.bool_)
    team = jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT]], dtype=jnp.int8)
    team = jnp.broadcast_to(team, (batch_size, 4))
    pos = jnp.full((batch_size, 4, 3), 1000.0, dtype=jnp.float32)  # outside zone by default
    agents = state.agents._replace(pos=pos, alive=active, active_mask=active, team=team)
    obj = state.objectives._replace(cache_health=jnp.full((batch_size,), 100.0, dtype=jnp.float32))
    return state._replace(agents=agents, objectives=obj), config


def test_no_import_time_jax_arrays() -> None:
    for name, value in vars(objectives_mod).items():
        assert not isinstance(value, jax.Array), f"unexpected module-level JAX array: {name}"


def test_capture_timing_vs_attacker_count_contested_stall_and_empty_decay() -> None:
    state, config = _setup_state(batch_size=3)
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 150.0, 0.0]], dtype=jnp.float32)
    tables = _make_tables(config.caps, objective_zones=obj_zones)
    rules = ObjectiveRules(num_stages=1, capture_time=10.0, speedup_rate=0.5, empty_decay_rate=0.25)

    # Lane 0: 1 attacker in zone.
    # Lane 1: 2 attackers in zone (faster).
    # Lane 2: 1 attacker + 1 defender in zone (contested -> stalled).
    pos = state.agents.pos
    pos = pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0]))
    pos = pos.at[1, :2].set(jnp.asarray([0.0, 0.0, 0.0]))
    pos = pos.at[2, 0].set(jnp.asarray([0.0, 0.0, 0.0]))
    pos = pos.at[2, 2].set(jnp.asarray([0.0, 0.0, 0.0]))
    agents = state.agents._replace(pos=pos)
    zero_cache = jnp.zeros((3,), dtype=jnp.float32)

    out = step_objectives(agents, state.objectives, zero_cache, tables, config, rules)
    p0 = float(out.objectives.capture_progress[0])
    p1 = float(out.objectives.capture_progress[1])
    p2 = float(out.objectives.capture_progress[2])
    assert np.isclose(p0, 0.01, atol=1e-5)
    assert np.isclose(p1, 0.015, atol=1e-5)
    assert p1 > p0
    assert p2 == 0.0

    # Empty zone decays progress downward.
    empty_agents = state.agents  # all at 1000.0
    out_decay = step_objectives(empty_agents, out.objectives, zero_cache, tables, config, rules)
    assert float(out_decay.objectives.capture_progress[0]) < p0


def test_cache_destruction_advances_stage() -> None:
    state, config = _setup_state()
    # Stage 0 is cache (flag 1.0), stage 1 is capture zone (flag 0.0).
    obj_zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 150.0, 1.0],
            [500.0, 0.0, 0.0, 150.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(config.caps, objective_zones=obj_zones)
    rules = ObjectiveRules(num_stages=2, counterattack_disable=False)

    out = step_objectives(
        state.agents, state.objectives, jnp.asarray([120.0], dtype=jnp.float32), tables, config, rules
    )
    assert bool(out.stage_captured[0]) is True
    assert int(out.objectives.stage[0]) == 1
    assert bool(out.objectives.counterattack[0]) is False
    assert float(out.objectives.cache_health[0]) == 200.0
    assert float(DEFAULT_INITIAL_CACHE_HEALTH) == 200.0
    assert ObjectiveRules().initial_cache_health == 200.0
    assert int(out.objectives.outcome[0]) == OUTCOME_ONGOING


def test_capture_respawns_dead_and_heals_living_attackers_half_missing() -> None:
    state, config = _setup_state()
    obj_zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 150.0, 0.0],
            [500.0, 0.0, 0.0, 150.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    spawn_zones = jnp.asarray(
        [
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
            [[250.0, 50.0, 0.0], [650.0, 50.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(config.caps, objective_zones=obj_zones, spawn_zones=spawn_zones)
    rules = ObjectiveRules(num_stages=2, capture_time=10.0)

    # Attacker 0 alive inside zone at 55 HP -> heals floor((100-55)/2) = 22 -> 77 HP.
    # Attacker 1 and Defender 2 dead -> both respawn at stage 1 spawns.
    # Defender 3 alive outside zone at 40 HP -> untouched.
    pos = state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0]))
    alive = jnp.asarray([[True, False, False, True]], dtype=jnp.bool_)
    health = jnp.asarray([[55.0, 0.0, 0.0, 40.0]], dtype=jnp.float32)
    agents = state.agents._replace(pos=pos, alive=alive, health=health)
    obj = state.objectives._replace(capture_progress=jnp.asarray([0.995], dtype=jnp.float32))

    out = step_objectives(agents, obj, jnp.zeros((1,), dtype=jnp.float32), tables, config, rules)
    assert bool(out.stage_captured[0]) is True
    assert int(out.objectives.stage[0]) == 1
    assert float(out.agents.health[0, 0]) == 77.0
    assert bool(out.agents.alive[0, 1]) is True
    assert float(out.agents.health[0, 1]) == 100.0
    np.testing.assert_allclose(np.asarray(out.agents.pos[0, 1]), [250.0, 50.0, 0.0])
    assert bool(out.agents.alive[0, 2]) is True
    np.testing.assert_allclose(np.asarray(out.agents.pos[0, 2]), [650.0, 50.0, 0.0])
    assert float(out.agents.health[0, 3]) == 40.0


def test_attacker_elimination_defender_win_and_dead_defenders_keep_playing() -> None:
    state, config = _setup_state()
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 150.0, 0.0]], dtype=jnp.float32)
    tables = _make_tables(config.caps, objective_zones=obj_zones)
    rules = ObjectiveRules(num_stages=1)
    zero_cache = jnp.zeros((1,), dtype=jnp.float32)

    # All defenders dead, attacker alive -> round stays ongoing.
    def_dead = state.agents._replace(alive=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    out_cont = step_objectives(def_dead, state.objectives, zero_cache, tables, config, rules)
    assert bool(out_cont.round_over[0]) is False
    assert int(out_cont.objectives.outcome[0]) == OUTCOME_ONGOING

    # All attackers dead, defender alive -> defender win immediately.
    att_dead = state.agents._replace(alive=jnp.asarray([[False, False, True, False]], dtype=jnp.bool_))
    out_def = step_objectives(att_dead, state.objectives, zero_cache, tables, config, rules)
    assert bool(out_def.round_over[0]) is True
    assert int(out_def.objectives.outcome[0]) == OUTCOME_DEFEND_WIN


def test_time_limit_counterattack_and_resupply_and_no_while_loop() -> None:
    state, config = _setup_state()
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 150.0, 0.0]], dtype=jnp.float32)
    resupply_zones = jnp.asarray(
        [
            [1000.0, 1000.0, 1000.0, 100.0],
            [-1000.0, -1000.0, -1000.0, 100.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(config.caps, objective_zones=obj_zones, resupply_zones=resupply_zones)
    rules = ObjectiveRules(
        num_stages=1,
        capture_time=10.0,
        counterattack_disable=False,
        counterattack_duration_ticks=2,
        resupply_clip=30,
        resupply_reserve=120,
    )
    zero_cache = jnp.zeros((1,), dtype=jnp.float32)

    # Time limit expires when counter_ticks hits 0 outside counterattack.
    expiring_obj = state.objectives._replace(counter_ticks=jnp.asarray([1], dtype=jnp.int32))
    out_to = step_objectives(state.agents, expiring_obj, zero_cache, tables, config, rules)
    assert bool(out_to.round_over[0]) is True
    assert int(out_to.objectives.outcome[0]) == OUTCOME_TIMEOUT
    # Attacker 0 standing inside own resupply zone gets ammo refreshed.
    assert int(out_to.agents.weapon.ammo_in_clip[0, 0]) == 30
    assert int(out_to.agents.weapon.ammo_reserve[0, 0]) == 120

    # Counterattack starts on zone capture, then holding through countdown wins for attackers.
    cap_agents = state.agents._replace(pos=state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0])))
    near_cap_obj = state.objectives._replace(capture_progress=jnp.asarray([0.995], dtype=jnp.float32))
    c1 = step_objectives(cap_agents, near_cap_obj, zero_cache, tables, config, rules)
    assert bool(c1.objectives.counterattack[0]) is True
    assert int(c1.objectives.outcome[0]) == OUTCOME_ONGOING
    c2 = step_objectives(cap_agents, c1.objectives, zero_cache, tables, config, rules)
    c3 = step_objectives(cap_agents, c2.objectives, zero_cache, tables, config, rules)
    assert int(c3.objectives.outcome[0]) == OUTCOME_ATTACK_WIN
    assert bool(c3.round_over[0]) is True

    # Ensure zero while_loop and strictly <=32-bit dtypes under jit.
    jaxpr = jax.make_jaxpr(lambda a, o, cd: step_objectives(a, o, cd, tables, config, rules))(
        cap_agents, near_cap_obj, zero_cache
    )
    assert "while" not in str(jaxpr)
    for leaf in jax.tree_util.tree_leaves(c3):
        assert np.dtype(leaf.dtype) not in FORBIDDEN_64BIT_DTYPES


def test_resupply_grace_refills_then_delay_blocks_per_tick_refill() -> None:
    state, config = _setup_state()
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 150.0, 0.0]], dtype=jnp.float32)
    resupply_zones = jnp.asarray(
        [
            [1000.0, 1000.0, 1000.0, 100.0],
            [-1000.0, -1000.0, -1000.0, 100.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(config.caps, objective_zones=obj_zones, resupply_zones=resupply_zones)
    rules = ObjectiveRules(num_stages=1, resupply_clip=30, resupply_reserve=120)
    zero_cache = jnp.zeros((1,), dtype=jnp.float32)

    agents = state.agents
    obj = state.objectives

    # First 4 grace refills early in life work with 0.5s (5 ticks at dt=0.1) between them.
    for refill_num in range(1, 5):
        agents = agents._replace(
            weapon=agents.weapon._replace(
                ammo_in_clip=agents.weapon.ammo_in_clip.at[0, 0].set(jnp.int16(10)),
            )
        )
        out = step_objectives(agents, obj, zero_cache, tables, config, rules)
        agents, obj = out.agents, out.objectives
        assert int(agents.weapon.ammo_in_clip[0, 0]) == 30
        assert int(agents.resupply_count[0, 0]) == refill_num
        expected_cd = 0.5 if refill_num < 4 else 15.0
        assert np.isclose(float(agents.resupply_cooldown[0, 0]), expected_cd, atol=1e-5)

        if refill_num < 4:
            # Deplete ammo immediately on the next tick: cooldown blocks per-tick refills for 4 ticks.
            agents = agents._replace(
                weapon=agents.weapon._replace(
                    ammo_in_clip=agents.weapon.ammo_in_clip.at[0, 0].set(jnp.int16(10)),
                )
            )
            for _ in range(4):
                out = step_objectives(agents, obj, zero_cache, tables, config, rules)
                agents, obj = out.agents, out.objectives
                assert int(agents.weapon.ammo_in_clip[0, 0]) == 10
                assert int(agents.resupply_count[0, 0]) == refill_num

    # After 4 grace refills are spent, standing in the resupply zone does NOT refill for 149 ticks (14.9s).
    agents = agents._replace(
        weapon=agents.weapon._replace(
            ammo_in_clip=agents.weapon.ammo_in_clip.at[0, 0].set(jnp.int16(10)),
        )
    )
    for _ in range(149):
        out = step_objectives(agents, obj, zero_cache, tables, config, rules)
        agents, obj = out.agents, out.objectives
        assert int(agents.weapon.ammo_in_clip[0, 0]) == 10
        assert int(agents.resupply_count[0, 0]) == 4

    # On tick 150 (15.0s elapsed), the 5th resupply succeeds and resets cooldown to 15.0s.
    out = step_objectives(agents, obj, zero_cache, tables, config, rules)
    assert int(out.agents.weapon.ammo_in_clip[0, 0]) == 30
    assert int(out.agents.resupply_count[0, 0]) == 5
    assert np.isclose(float(out.agents.resupply_cooldown[0, 0]), 15.0, atol=1e-5)


def test_resupply_health_requires_sixty_second_life_age() -> None:
    state, config = _setup_state()
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 150.0, 0.0]], dtype=jnp.float32)
    resupply_zones = jnp.asarray(
        [
            [1000.0, 1000.0, 1000.0, 100.0],
            [-1000.0, -1000.0, -1000.0, 100.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(config.caps, objective_zones=obj_zones, resupply_zones=resupply_zones)
    rules = ObjectiveRules(num_stages=1, resupply_clip=30, resupply_reserve=120)
    zero_cache = jnp.zeros((1,), dtype=jnp.float32)

    # Young life (10s < 60s): ammo refills, health does NOT refill.
    young_agents = state.agents._replace(
        health=state.agents.health.at[0, 0].set(jnp.float32(45.0)),
        life_age=state.agents.life_age.at[0, 0].set(jnp.float32(10.0)),
        weapon=state.agents.weapon._replace(
            ammo_in_clip=state.agents.weapon.ammo_in_clip.at[0, 0].set(jnp.int16(10)),
        ),
    )
    out_young = step_objectives(young_agents, state.objectives, zero_cache, tables, config, rules)
    assert int(out_young.agents.weapon.ammo_in_clip[0, 0]) == 30
    assert float(out_young.agents.health[0, 0]) == 45.0

    # At 59.8s -> 59.9s (still < 60s) with full ammo: no heal and cooldown is not wasted.
    almost_old = state.agents._replace(
        health=state.agents.health.at[0, 0].set(jnp.float32(45.0)),
        life_age=state.agents.life_age.at[0, 0].set(jnp.float32(59.8)),
        weapon=state.agents.weapon._replace(
            ammo_in_clip=state.agents.weapon.ammo_in_clip.at[0, 0].set(jnp.int16(30)),
            ammo_reserve=state.agents.weapon.ammo_reserve.at[0, 0].set(jnp.int16(120)),
        ),
    )
    out_59_9 = step_objectives(almost_old, state.objectives, zero_cache, tables, config, rules)
    assert float(out_59_9.agents.health[0, 0]) == 45.0
    assert int(out_59_9.agents.resupply_count[0, 0]) == 0
    assert float(out_59_9.agents.resupply_cooldown[0, 0]) == 0.0

    # Next tick reaches 60.0s (>= 60s): health is restored to full and cooldown engages.
    out_60 = step_objectives(out_59_9.agents, out_59_9.objectives, zero_cache, tables, config, rules)
    assert float(out_60.agents.health[0, 0]) == 100.0
    assert int(out_60.agents.resupply_count[0, 0]) == 1
    assert np.isclose(float(out_60.agents.resupply_cooldown[0, 0]), 15.0, atol=1e-5)

    # Taking damage on the next tick does NOT heal while resupply cooldown is active.
    damaged_again = out_60.agents._replace(health=out_60.agents.health.at[0, 0].set(jnp.float32(50.0)))
    out_blocked = step_objectives(damaged_again, out_60.objectives, zero_cache, tables, config, rules)
    assert float(out_blocked.agents.health[0, 0]) == 50.0


def test_respawn_resets_life_age_resupply_grace_and_cooldown() -> None:
    state, config = _setup_state()
    obj_zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 150.0, 0.0],
            [500.0, 0.0, 0.0, 150.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    spawn_zones = jnp.asarray(
        [
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
            [[250.0, 50.0, 0.0], [650.0, 50.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    resupply_zones = jnp.asarray(
        [
            [250.0, 50.0, 0.0, 100.0],
            [650.0, 50.0, 0.0, 100.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(
        config.caps, objective_zones=obj_zones, spawn_zones=spawn_zones, resupply_zones=resupply_zones
    )
    rules = ObjectiveRules(num_stages=2, capture_time=10.0, resupply_clip=30, resupply_reserve=120)
    zero_cache = jnp.zeros((1,), dtype=jnp.float32)

    # Attacker 0 captures stage 0; dead Attacker 1 had aged life, spent grace refills, and active cooldown.
    pos = state.agents.pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0]))
    alive = jnp.asarray([[True, False, True, True]], dtype=jnp.bool_)
    agents = state.agents._replace(
        pos=pos,
        alive=alive,
        life_age=state.agents.life_age.at[0, 1].set(jnp.float32(90.0)),
        resupply_cooldown=state.agents.resupply_cooldown.at[0, 1].set(jnp.float32(12.0)),
        resupply_count=state.agents.resupply_count.at[0, 1].set(jnp.int16(4)),
        left_resupply_zone=state.agents.left_resupply_zone.at[0, 1].set(True),
    )
    obj = state.objectives._replace(capture_progress=jnp.asarray([0.995], dtype=jnp.float32))

    with jax.disable_jit():
        eager_out = step_objectives(agents, obj, zero_cache, tables, config, rules)
    jit_out = jax.jit(lambda a, o, cd: step_objectives(a, o, cd, tables, config, rules))(agents, obj, zero_cache)

    assert bool(jit_out.stage_captured[0]) is True
    assert bool(jit_out.agents.alive[0, 1]) is True
    assert float(jit_out.agents.life_age[0, 1]) == 0.0
    assert float(jit_out.agents.resupply_cooldown[0, 1]) == 0.0
    assert int(jit_out.agents.resupply_count[0, 1]) == 0
    assert bool(jit_out.agents.left_resupply_zone[0, 1]) is False

    for e_leaf, j_leaf in zip(
        jax.tree_util.tree_leaves(eager_out),
        jax.tree_util.tree_leaves(jit_out),
        strict=True,
    ):
        assert np.dtype(j_leaf.dtype) not in FORBIDDEN_64BIT_DTYPES
        np.testing.assert_allclose(np.asarray(j_leaf), np.asarray(e_leaf), rtol=1e-5, atol=1e-5)
