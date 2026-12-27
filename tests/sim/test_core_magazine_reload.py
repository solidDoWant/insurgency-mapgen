"""Unit tests for per-magazine spare tracking, fullest-spare swaps, and closed-bolt reloads."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.ballistics import (
    GROUP_CHEST,
    RELOAD_DRY,
    RELOAD_NONE,
    RELOAD_TACTICAL,
    BallisticsTables,
    CombatAction,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.map_bridge import _build_ballistics_from_weapon_stats, default_game_weapon_stats_doc
from mapgen.sim.core.objectives import ObjectiveRules, step_objectives
from mapgen.sim.core.state import (
    MAX_SPARE_MAGS,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    AgentState,
    BucketCaps,
    PerceptionState,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
    init_spare_mags,
)

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}


def _make_tables(
    weapon_tables: BallisticsTables | None = None,
    *,
    caps: BucketCaps | None = None,
    objective_zones: jax.Array | None = None,
    spawn_zones: jax.Array | None = None,
    resupply_zones: jax.Array | None = None,
) -> SimStaticTables:
    c = BucketCaps(agents=4) if caps is None else caps
    return SimStaticTables(
        area_centers=jnp.zeros((c.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((c.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((c.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((c.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((c.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((c.edges,), dtype=jnp.int16),
        walk_next=jnp.full((c.areas, c.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((c.areas, c.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(4, dtype=jnp.int32),
        num_edges=jnp.asarray(4, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        weapon_tables=weapon_tables,
        objective_zones=objective_zones,
        spawn_zones=spawn_zones,
        resupply_zones=resupply_zones,
    )


def _zero_action(batch_size: int = 1, num_agents: int = 4) -> CombatAction:
    return CombatAction(
        fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        switch_slot=jnp.full((batch_size, num_agents), -1, dtype=jnp.int8),
        sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        aim_group=jnp.full((batch_size, num_agents), GROUP_CHEST, dtype=jnp.int8),
    )


def _setup_agent(
    *,
    clip: int,
    reserve: int,
    clip_size: int = 30,
    spare_mags: list[int] | None = None,
    weapon_id: int = 0,
    dt: float = 0.1,
) -> tuple[SimState, SimConfig]:
    caps = BucketCaps(agents=4)
    config = SimConfig(dt=dt, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)
    alive = jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True)
    active = jnp.array(alive, copy=True)
    team = jnp.full((1, 4), TEAM_SECURITY, dtype=jnp.int8)

    if spare_mags is None:
        mags = init_spare_mags(
            jnp.full((1, 4), reserve, dtype=jnp.int16),
            jnp.full((1, 4), clip_size, dtype=jnp.int16),
        )
    else:
        padded = list(spare_mags) + [0] * (MAX_SPARE_MAGS - len(spare_mags))
        mags = (
            jnp.zeros((1, 4, MAX_SPARE_MAGS), dtype=jnp.int16)
            .at[:, 0, :]
            .set(jnp.asarray(padded[:MAX_SPARE_MAGS], dtype=jnp.int16))
        )

    weapon = state.agents.weapon._replace(
        weapon_id=jnp.full((1, 4), weapon_id, dtype=jnp.int32),
        ammo_in_clip=jnp.full((1, 4), clip, dtype=jnp.int16),
        ammo_reserve=jnp.full((1, 4), reserve, dtype=jnp.int16),
        spare_mags=mags,
    )
    agents = state.agents._replace(
        alive=alive,
        active_mask=active,
        team=team,
        weapon=weapon,
    )
    return state._replace(agents=agents), config


def _run_reload(
    agents: AgentState,
    perception: PerceptionState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    ticks: int = 2,
) -> AgentState:
    key = jax.random.PRNGKey(7)
    reload_act = _zero_action()._replace(reload=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    idle_act = _zero_action()
    cur = step_ballistics(key, agents, perception, reload_act, tables, config).agents
    for _ in range(ticks):
        cur = step_ballistics(key, cur, perception, idle_act, tables, config).agents
    return cur


def _non_empty_mags(agents: AgentState) -> list[int]:
    return sorted(int(v) for v in np.asarray(agents.weapon.spare_mags[0, 0]) if v > 0)


def test_closed_bolt_fire_two_and_reload_swaps_full_spare_and_retains_chambered() -> None:
    wt = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([30], dtype=jnp.int16),
        fire_interval=jnp.asarray([0.05], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([0.2], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([0.3], dtype=jnp.float32),
        closed_bolt=jnp.asarray([True], dtype=jnp.bool_),
        single_round=jnp.asarray([False], dtype=jnp.bool_),
    )
    state, config = _setup_agent(clip=30, reserve=90, clip_size=30)
    tables = _make_tables(wt, caps=config.caps)
    key = jax.random.PRNGKey(1)
    fire_act = _zero_action()._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))

    # Fire 2 rounds: 30 -> 28 in gun, spares remain [30, 30, 30].
    s1 = step_ballistics(key, state.agents, state.perception, fire_act, tables, config).agents
    s2 = step_ballistics(key, s1, state.perception, fire_act, tables, config).agents
    assert int(s2.weapon.ammo_in_clip[0, 0]) == 28
    assert _non_empty_mags(s2) == [30, 30, 30]

    # Reload: swaps in a 30-round spare (+1 chambered = 31) and returns 27-round mag to spares.
    reloaded = _run_reload(s2, state.perception, tables, config, ticks=2)
    assert int(reloaded.weapon.reload_kind[0, 0]) == RELOAD_NONE
    assert int(reloaded.weapon.ammo_in_clip[0, 0]) == 31
    assert _non_empty_mags(reloaded) == [27, 30, 30]
    assert int(reloaded.weapon.ammo_reserve[0, 0]) == 87


def test_repeated_reloads_pick_fullest_spare_and_never_consolidate_loose_rounds() -> None:
    wt = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([30], dtype=jnp.int16),
        fire_interval=jnp.asarray([0.05], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([0.2], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([0.3], dtype=jnp.float32),
        closed_bolt=jnp.asarray([True], dtype=jnp.bool_),
        single_round=jnp.asarray([False], dtype=jnp.bool_),
    )
    # Start with 2 spare mags of 30 rounds each.
    state, config = _setup_agent(clip=30, reserve=60, clip_size=30)
    tables = _make_tables(wt, caps=config.caps)
    key = jax.random.PRNGKey(2)
    fire_act = _zero_action()._replace(fire=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))

    # Fire 2 (28 left) -> reload -> 31 in gun, spares [27, 30].
    cur = state.agents
    for _ in range(2):
        cur = step_ballistics(key, cur, state.perception, fire_act, tables, config).agents
    cur = _run_reload(cur, state.perception, tables, config, ticks=2)
    assert int(cur.weapon.ammo_in_clip[0, 0]) == 31
    assert _non_empty_mags(cur) == [27, 30]

    # Fire 3 (28 left) -> reload picks the 30-round spare -> 31 in gun, spares [27, 27].
    for _ in range(3):
        cur = step_ballistics(key, cur, state.perception, fire_act, tables, config).agents
    assert int(cur.weapon.ammo_in_clip[0, 0]) == 28
    cur = _run_reload(cur, state.perception, tables, config, ticks=2)
    assert int(cur.weapon.ammo_in_clip[0, 0]) == 31
    assert _non_empty_mags(cur) == [27, 27]

    # Fire 3 (28 left) -> reload picks a 27-round spare (+1 chambered = 28, NOT 30!), spares [27, 27].
    for _ in range(3):
        cur = step_ballistics(key, cur, state.perception, fire_act, tables, config).agents
    assert int(cur.weapon.ammo_in_clip[0, 0]) == 28
    cur = _run_reload(cur, state.perception, tables, config, ticks=2)
    assert int(cur.weapon.ammo_in_clip[0, 0]) == 28
    assert _non_empty_mags(cur) == [27, 27]
    assert int(cur.weapon.ammo_reserve[0, 0]) == 54


def test_reload_start_at_full_clip_for_chamber_topoff_and_with_smaller_spare() -> None:
    wt = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([30], dtype=jnp.int16),
        reload_time_tactical=jnp.asarray([0.2], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([0.25], dtype=jnp.float32),
        closed_bolt=jnp.asarray([True], dtype=jnp.bool_),
        single_round=jnp.asarray([False], dtype=jnp.bool_),
    )
    tables = _make_tables(wt)
    key = jax.random.PRNGKey(3)
    reload_act = _zero_action()._replace(reload=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))

    # Closed-bolt at 30/30 can start a tactical reload to reach 31 (returning 29).
    state_full, config = _setup_agent(clip=30, reserve=30, clip_size=30)
    started = step_ballistics(key, state_full.agents, state_full.perception, reload_act, tables, config).agents
    assert int(started.weapon.reload_kind[0, 0]) == RELOAD_TACTICAL
    topped = _run_reload(state_full.agents, state_full.perception, tables, config, ticks=2)
    assert int(topped.weapon.ammo_in_clip[0, 0]) == 31
    assert _non_empty_mags(topped) == [29]

    # At 31/30 (full magazine + chambered), reload does NOT start.
    refused = step_ballistics(key, topped, state_full.perception, reload_act, tables, config).agents
    assert int(refused.weapon.reload_kind[0, 0]) == RELOAD_NONE

    # Reload starts even when the only spare holds fewer rounds than the current mag.
    state_small, _ = _setup_agent(clip=28, reserve=5, clip_size=30, spare_mags=[5])
    swapped_small = _run_reload(state_small.agents, state_small.perception, tables, config, ticks=2)
    assert int(swapped_small.weapon.ammo_in_clip[0, 0]) == 6
    assert _non_empty_mags(swapped_small) == [27]
    assert int(swapped_small.weapon.ammo_reserve[0, 0]) == 27

    # Dry reload (0 in clip) loads spare without chamber bonus and leaves 0 in the emptied slot.
    state_dry, _ = _setup_agent(clip=0, reserve=30, clip_size=30, spare_mags=[30])
    dry_start = step_ballistics(key, state_dry.agents, state_dry.perception, reload_act, tables, config).agents
    assert int(dry_start.weapon.reload_kind[0, 0]) == RELOAD_DRY
    dry_done = _run_reload(state_dry.agents, state_dry.perception, tables, config, ticks=3)
    assert int(dry_done.weapon.reload_kind[0, 0]) == RELOAD_NONE
    assert int(dry_done.weapon.ammo_in_clip[0, 0]) == 30
    assert _non_empty_mags(dry_done) == []
    assert int(dry_done.weapon.ammo_reserve[0, 0]) == 0


def test_open_bolt_gun_has_no_chamber_round_and_blocks_full_reload() -> None:
    wt = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([32], dtype=jnp.int16),
        reload_time_tactical=jnp.asarray([0.2], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([0.3], dtype=jnp.float32),
        closed_bolt=jnp.asarray([False], dtype=jnp.bool_),
        single_round=jnp.asarray([False], dtype=jnp.bool_),
    )
    tables = _make_tables(wt)
    key = jax.random.PRNGKey(4)
    reload_act = _zero_action()._replace(reload=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))

    # Open-bolt at 32/32 cannot start reload.
    state_full, config = _setup_agent(clip=32, reserve=64, clip_size=32)
    blocked = step_ballistics(key, state_full.agents, state_full.perception, reload_act, tables, config).agents
    assert int(blocked.weapon.reload_kind[0, 0]) == RELOAD_NONE

    # Open-bolt at 20/32 swaps in 32-round spare (no +1) and returns 20-round mag.
    state_part, _ = _setup_agent(clip=20, reserve=64, clip_size=32)
    reloaded = _run_reload(state_part.agents, state_part.perception, tables, config, ticks=2)
    assert int(reloaded.weapon.ammo_in_clip[0, 0]) == 32
    assert _non_empty_mags(reloaded) == [20, 32]
    assert int(reloaded.weapon.ammo_reserve[0, 0]) == 52


def test_single_round_loader_uses_loose_reserve_and_weapon_stats_flags() -> None:
    wt = default_ballistics_tables()._replace(
        clip_size=jnp.asarray([8], dtype=jnp.int16),
        reload_time_tactical=jnp.asarray([0.2], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([0.3], dtype=jnp.float32),
        closed_bolt=jnp.asarray([True], dtype=jnp.bool_),
        single_round=jnp.asarray([True], dtype=jnp.bool_),
    )
    tables = _make_tables(wt)
    key = jax.random.PRNGKey(5)
    reload_act = _zero_action()._replace(reload=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))

    # Full 8-shell tube cannot start reload.
    state_full, config = _setup_agent(clip=8, reserve=24, clip_size=8, spare_mags=[])
    blocked = step_ballistics(key, state_full.agents, state_full.perception, reload_act, tables, config).agents
    assert int(blocked.weapon.reload_kind[0, 0]) == RELOAD_NONE

    # Partial 5-shell tube tops up to 8 from loose reserve (24 -> 21).
    state_part, _ = _setup_agent(clip=5, reserve=24, clip_size=8, spare_mags=[])
    reloaded = _run_reload(state_part.agents, state_part.perception, tables, config, ticks=2)
    assert int(reloaded.weapon.ammo_in_clip[0, 0]) == 8
    assert int(reloaded.weapon.ammo_reserve[0, 0]) == 21

    # Verify weapon_stats_doc populates closed_bolt and single_round accurately.
    doc = default_game_weapon_stats_doc()
    built = _build_ballistics_from_weapon_stats(doc)
    assert built.closed_bolt is not None
    assert built.single_round is not None
    assert bool(jnp.any(built.single_round))
    assert bool(jnp.any(~built.closed_bolt))
    assert bool(jnp.any(built.closed_bolt & ~built.single_round))


def test_resupply_and_respawn_restore_full_spare_magazines() -> None:
    wt = default_ballistics_tables()._replace(clip_size=jnp.asarray([30], dtype=jnp.int16))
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
            [1000.0, 1000.0, 1000.0, 100.0],
            [-1000.0, -1000.0, -1000.0, 100.0],
        ],
        dtype=jnp.float32,
    )
    caps = BucketCaps(agents=4)
    config = SimConfig(dt=0.1, caps=caps)
    tables = _make_tables(
        wt,
        caps=caps,
        objective_zones=obj_zones,
        spawn_zones=spawn_zones,
        resupply_zones=resupply_zones,
    )
    rules = ObjectiveRules(num_stages=2, capture_time=10.0, resupply_clip=30, resupply_reserve=120)

    state = init_empty_state(jax.random.PRNGKey(6), 1, caps)
    # Agent 0: alive attacker capturing zone; Agent 1: dead attacker with depleted spares;
    # Agent 2: alive attacker standing inside resupply zone with partially spent spares.
    pos = jnp.full((1, 4, 3), 5000.0, dtype=jnp.float32)
    pos = pos.at[0, 0].set(jnp.asarray([0.0, 0.0, 0.0]))
    pos = pos.at[0, 2].set(jnp.asarray([1000.0, 1000.0, 1000.0]))
    alive = jnp.asarray([[True, False, True, True]], dtype=jnp.bool_)
    active = jnp.ones((1, 4), dtype=jnp.bool_)
    team = jnp.asarray([[TEAM_SECURITY, TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8)

    depleted_mags = jnp.zeros((1, 4, MAX_SPARE_MAGS), dtype=jnp.int16)
    depleted_mags = depleted_mags.at[0, 1, 0].set(4)
    depleted_mags = depleted_mags.at[0, 2, :2].set(jnp.asarray([12, 15], dtype=jnp.int16))

    weapon = state.agents.weapon._replace(
        weapon_id=jnp.zeros((1, 4), dtype=jnp.int32),
        ammo_in_clip=jnp.asarray([[10, 0, 12, 30]], dtype=jnp.int16),
        ammo_reserve=jnp.asarray([[0, 4, 27, 0]], dtype=jnp.int16),
        spare_mags=depleted_mags,
    )
    agents = state.agents._replace(pos=pos, alive=alive, active_mask=active, team=team, weapon=weapon)
    obj = state.objectives._replace(capture_progress=jnp.asarray([0.995], dtype=jnp.float32))

    out = step_objectives(agents, obj, jnp.zeros((1,), dtype=jnp.float32), tables, config, rules)
    assert bool(out.stage_captured[0]) is True

    # Respawned agent 1 gets full clip and 4 full 30-round spare magazines.
    assert bool(out.agents.alive[0, 1]) is True
    assert int(out.agents.weapon.ammo_in_clip[0, 1]) == 30
    assert int(out.agents.weapon.ammo_reserve[0, 1]) == 120
    assert sorted(int(v) for v in np.asarray(out.agents.weapon.spare_mags[0, 1]) if v > 0) == [30, 30, 30, 30]

    # Resupplied agent 2 gets full clip and 4 full 30-round spare magazines.
    assert int(out.agents.weapon.ammo_in_clip[0, 2]) == 30
    assert int(out.agents.weapon.ammo_reserve[0, 2]) == 120
    assert sorted(int(v) for v in np.asarray(out.agents.weapon.spare_mags[0, 2]) if v > 0) == [30, 30, 30, 30]


def test_magazine_reload_is_jittable_branchless_and_strictly_32bit() -> None:
    wt = default_ballistics_tables()._replace(
        reload_time_tactical=jnp.asarray([0.1], dtype=jnp.float32),
        closed_bolt=jnp.asarray([True], dtype=jnp.bool_),
        single_round=jnp.asarray([False], dtype=jnp.bool_),
    )
    state, config = _setup_agent(clip=25, reserve=60, clip_size=30)
    tables = _make_tables(wt, caps=config.caps)
    reload_act = _zero_action()._replace(reload=jnp.zeros((1, 4), dtype=jnp.bool_).at[:, 0].set(True))
    idle_act = _zero_action()

    @jax.jit
    def two_ticks(ag: AgentState) -> AgentState:
        k = jax.random.PRNGKey(9)
        mid = step_ballistics(k, ag, state.perception, reload_act, tables, config).agents
        return step_ballistics(k, mid, state.perception, idle_act, tables, config).agents

    jaxpr = jax.make_jaxpr(two_ticks)(state.agents)
    assert "while" not in str(jaxpr)

    out = two_ticks(state.agents)
    assert int(out.weapon.ammo_in_clip[0, 0]) == 31
    assert _non_empty_mags(out) == [24, 30]
    assert int(out.weapon.ammo_reserve[0, 0]) == 54
    for leaf in jax.tree_util.tree_leaves(out):
        assert np.dtype(leaf.dtype) not in FORBIDDEN_64BIT_DTYPES
