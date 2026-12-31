"""Unit tests for underbarrel attachment drop/transfer on primary pickup and launcher tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import mapgen.sim.core as core_pkg
from mapgen.sim.core import (
    LAUNCHER_CARRY_SEPARATE,
    LAUNCHER_CARRY_UNDERBARREL,
    LAUNCHER_CLASS_GL_40MM_HE,
    LAUNCHER_CLASS_GL_40MM_INCID,
    LAUNCHER_CLASS_GL_40MM_SMOKE,
    LAUNCHER_CLASS_ROCKET,
    NUM_UNDERBARREL_KINDS,
    PICKUP_FIREARM,
    PICKUP_GRENADE,
    UNDERBARREL_GP25_HE,
    UNDERBARREL_GP25_SMOKE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_INCID,
    UNDERBARREL_M203_SMOKE,
    UNDERBARREL_NONE,
    UNDERBARREL_RIFLE_GRENADE,
    BucketCaps,
    LauncherTables,
    ObjectiveRules,
    PickupState,
    SimConfig,
    SimState,
    SimStaticTables,
    build_launcher_tables,
    default_game_launcher_table_doc,
    default_game_weapon_stats_doc,
    default_training_map_spec,
    idle_sim_action,
    init_empty_state,
    init_pickup_state,
    load_map_spec_cache,
    save_map_spec_cache,
    sim_step,
    step_pickups,
)
from mapgen.sim.core.explosives import (
    DEFAULT_GL_RELOAD_BUSY_SECONDS,
    NUM_ORD_KINDS,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_NONE,
    make_ordnance_action,
    step_explosives,
)
from mapgen.sim.core.map_bridge import _build_ballistics_from_weapon_stats, default_game_weapon_timings_doc
from mapgen.sim.core.map_bridge_weapons import extract_weapon_row
from mapgen.sim.core.movement import CRAWL_LOWER_SECONDS
from mapgen.sim.core.state import NO_INDEX, STANCE_CROUCH, STANCE_PRONE, TEAM_INSURGENT, TEAM_SECURITY

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_ENV_PRIMITIVES = {
    "while",
    "while_loop",
    "cond",
    "pure_callback",
    "io_callback",
    "debug_callback",
    "host_callback",
    "outside_call",
}


def _assert_no_64bit_leaves(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        dtype = getattr(leaf, "dtype", None)
        if dtype is None or jnp.issubdtype(dtype, jax.dtypes.prng_key):
            continue
        assert np.dtype(dtype) not in FORBIDDEN_64BIT_DTYPES, f"unexpected 64-bit dtype: {dtype}"


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param_val in eqn.params.values():
            if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
                names.update(_collect_primitive_names(param_val))
            elif isinstance(param_val, (tuple, list)):
                for item in param_val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names.update(_collect_primitive_names(item))
    return names


def _make_tables(caps: BucketCaps) -> SimStaticTables:
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([-200.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([200.0, 0.0, 0.0], dtype=jnp.float32))
    return SimStaticTables(
        area_centers=centers,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(2, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
    )


def _make_live_state(batch_size: int, caps: BucketCaps) -> SimState:
    state = init_empty_state(jax.random.key(0), batch_size, caps)
    positions = jnp.zeros((batch_size, caps.agents, 3), dtype=jnp.float32)
    for slot in range(caps.agents):
        positions = positions.at[:, slot, :].set(jnp.asarray([float(slot) * 300.0, 0.0, 0.0], dtype=jnp.float32))
    teams = jnp.full((batch_size, caps.agents), TEAM_SECURITY, dtype=jnp.int8)
    if caps.agents >= 2:
        teams = teams.at[:, caps.agents // 2 :].set(TEAM_INSURGENT)
    agents = state.agents._replace(
        pos=positions,
        alive=jnp.ones((batch_size, caps.agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch_size, caps.agents), dtype=jnp.bool_),
        team=teams,
    )
    return state._replace(agents=agents)


def _put_firearm(
    pickups: PickupState,
    slot: int,
    *,
    pos: jax.Array,
    weapon_id: int,
    underbarrel_kind: int = UNDERBARREL_NONE,
    underbarrel_ammo: int = 0,
) -> PickupState:
    return pickups._replace(
        item_pos=pickups.item_pos.at[:, slot, :].set(pos),
        item_kind=pickups.item_kind.at[:, slot].set(jnp.int8(PICKUP_FIREARM)),
        item_ordnance_kind=pickups.item_ordnance_kind.at[:, slot].set(jnp.int8(ORD_NONE)),
        item_active=pickups.item_active.at[:, slot].set(jnp.bool_(True)),
        item_weapon_id=pickups.item_weapon_id.at[:, slot].set(jnp.int32(weapon_id)),
        item_underbarrel_kind=pickups.item_underbarrel_kind.at[:, slot].set(jnp.int8(underbarrel_kind)),
        item_underbarrel_ammo=pickups.item_underbarrel_ammo.at[:, slot].set(jnp.int16(underbarrel_ammo)),
    )


def test_underbarrel_and_launcher_exports_and_default_state() -> None:
    for symbol in (
        "LAUNCHER_CARRY_SEPARATE",
        "LAUNCHER_CARRY_UNDERBARREL",
        "LAUNCHER_CLASS_ROCKET",
        "LAUNCHER_CLASS_GL_40MM_HE",
        "LAUNCHER_CLASS_GL_40MM_SMOKE",
        "LAUNCHER_CLASS_GL_40MM_INCID",
        "NUM_UNDERBARREL_KINDS",
        "UNDERBARREL_NONE",
        "UNDERBARREL_M203_HE",
        "UNDERBARREL_M203_SMOKE",
        "UNDERBARREL_M203_INCID",
        "UNDERBARREL_GP25_HE",
        "UNDERBARREL_GP25_SMOKE",
        "UNDERBARREL_RIFLE_GRENADE",
        "LauncherTables",
        "build_launcher_tables",
        "default_game_launcher_table_doc",
    ):
        assert hasattr(core_pkg, symbol), f"missing export {symbol}"

    assert NUM_UNDERBARREL_KINDS == 7
    caps = BucketCaps(agents=4, rays=8, pickups=4)
    with jax.enable_x64(True):
        state = init_empty_state(jax.random.key(1), 2, caps)
        pickups = init_pickup_state(2, caps, num_ord_kinds=NUM_ORD_KINDS)

    _assert_no_64bit_leaves(state)
    _assert_no_64bit_leaves(pickups)
    assert state.agents.weapon.underbarrel_kind.dtype == jnp.int8
    assert state.agents.weapon.underbarrel_ammo.dtype == jnp.int16
    assert bool(jnp.all(state.agents.weapon.underbarrel_kind == UNDERBARREL_NONE))
    assert bool(jnp.all(state.agents.weapon.underbarrel_ammo == 0))
    assert pickups.item_weapon_id.dtype == jnp.int32
    assert pickups.item_underbarrel_kind.dtype == jnp.int8
    assert pickups.item_underbarrel_ammo.dtype == jnp.int16
    assert bool(jnp.all(pickups.item_weapon_id == NO_INDEX))
    assert bool(jnp.all(pickups.item_underbarrel_kind == UNDERBARREL_NONE))
    assert bool(jnp.all(pickups.item_underbarrel_ammo == 0))


def test_picking_up_replacement_primary_drops_underbarrel_and_second_agent_equips_it() -> None:
    caps = BucketCaps(agents=2, rays=8, pickups=4)
    state = _make_live_state(batch_size=1, caps=caps)

    # Agent 0 carries rifle 5 with an attached M203 HE (1 round).
    # Agent 1 carries plain rifle 3 with no underbarrel.
    weapon = state.agents.weapon._replace(
        weapon_id=jnp.asarray([[5, 3]], dtype=jnp.int32),
        underbarrel_kind=jnp.asarray([[UNDERBARREL_M203_HE, UNDERBARREL_NONE]], dtype=jnp.int8),
        underbarrel_ammo=jnp.asarray([[1, 0]], dtype=jnp.int16),
    )
    agents = state.agents._replace(weapon=weapon)

    # Ground slot 0: plain rifle 12 right next to Agent 0 at (10, 0, 0).
    pickups = init_pickup_state(1, caps, num_ord_kinds=NUM_ORD_KINDS)
    pickups = _put_firearm(
        pickups,
        0,
        pos=jnp.asarray([[10.0, 0.0, 0.0]], dtype=jnp.float32),
        weapon_id=12,
        underbarrel_kind=UNDERBARREL_NONE,
        underbarrel_ammo=0,
    )

    # Step 1: Agent 0 picks up rifle 12 -> drops rifle 5 + M203 HE into free slot 1.
    want_a0 = jnp.asarray([[True, False]], dtype=jnp.bool_)
    out1 = step_pickups(agents, pickups, want_a0)
    _assert_no_64bit_leaves(out1)
    assert out1.agents is not None

    assert bool(out1.picked_up[0, 0])
    assert int(out1.agents.weapon.weapon_id[0, 0]) == 12
    assert int(out1.agents.weapon.underbarrel_kind[0, 0]) == UNDERBARREL_NONE
    assert int(out1.agents.weapon.underbarrel_ammo[0, 0]) == 0

    # Original slot 0 is inactive; dropped rifle 5 with M203 HE sits in slot 1 at Agent 0's position.
    assert not bool(out1.pickups.item_active[0, 0])
    assert bool(out1.pickups.item_active[0, 1])
    assert int(out1.pickups.item_kind[0, 1]) == PICKUP_FIREARM
    assert int(out1.pickups.item_weapon_id[0, 1]) == 5
    assert int(out1.pickups.item_underbarrel_kind[0, 1]) == UNDERBARREL_M203_HE
    assert int(out1.pickups.item_underbarrel_ammo[0, 1]) == 1
    np.testing.assert_allclose(np.asarray(out1.pickups.item_pos[0, 1]), np.asarray(agents.pos[0, 0]))

    # Step 2: Move Agent 1 onto the dropped rifle and pick it up -> equips rifle 5 + M203 HE, drops rifle 3.
    agents_step2 = out1.agents._replace(
        pos=out1.agents.pos.at[0, 1, :].set(out1.pickups.item_pos[0, 1]),
    )
    want_a1 = jnp.asarray([[False, True]], dtype=jnp.bool_)
    out2 = step_pickups(agents_step2, out1.pickups, want_a1)
    assert out2.agents is not None

    assert bool(out2.picked_up[0, 1])
    assert int(out2.agents.weapon.weapon_id[0, 1]) == 5
    assert int(out2.agents.weapon.underbarrel_kind[0, 1]) == UNDERBARREL_M203_HE
    assert int(out2.agents.weapon.underbarrel_ammo[0, 1]) == 1
    # Slot 1 was picked up; Agent 1's old plain rifle 3 dropped into slot 0 (which was free).
    assert not bool(out2.pickups.item_active[0, 1])
    assert bool(out2.pickups.item_active[0, 0])
    assert int(out2.pickups.item_weapon_id[0, 0]) == 3
    assert int(out2.pickups.item_underbarrel_kind[0, 0]) == UNDERBARREL_NONE
    assert int(out2.pickups.item_underbarrel_ammo[0, 0]) == 0


def test_pickup_primary_while_holding_secondary_swaps_primary_and_underbarrel() -> None:
    caps = BucketCaps(agents=2, rays=8, pickups=4)
    state = _make_live_state(batch_size=1, caps=caps)

    # Agent 0 is currently holding secondary (slot 1, wid=20) with primary wid=7 + GP-25 HE (2 rounds) in other_slot.
    weapon = state.agents.weapon._replace(
        slot=jnp.asarray([[1, 0]], dtype=jnp.int8),
        weapon_id=jnp.asarray([[20, 4]], dtype=jnp.int32),
        other_slot_weapon_id=jnp.asarray([[7, NO_INDEX]], dtype=jnp.int32),
        underbarrel_kind=jnp.asarray([[UNDERBARREL_GP25_HE, UNDERBARREL_NONE]], dtype=jnp.int8),
        underbarrel_ammo=jnp.asarray([[2, 0]], dtype=jnp.int16),
    )
    agents = state.agents._replace(weapon=weapon)

    pickups = _put_firearm(
        init_pickup_state(1, caps, num_ord_kinds=NUM_ORD_KINDS),
        0,
        pos=jnp.asarray([[5.0, 0.0, 0.0]], dtype=jnp.float32),
        weapon_id=9,
        underbarrel_kind=UNDERBARREL_M203_SMOKE,
        underbarrel_ammo=1,
    )
    out = step_pickups(agents, pickups, jnp.asarray([[True, False]], dtype=jnp.bool_))
    assert out.agents is not None

    # Active secondary weapon stays untouched; primary slot (other_slot_weapon_id) and underbarrel swap.
    assert int(out.agents.weapon.slot[0, 0]) == 1
    assert int(out.agents.weapon.weapon_id[0, 0]) == 20
    assert int(out.agents.weapon.other_slot_weapon_id[0, 0]) == 9
    assert int(out.agents.weapon.underbarrel_kind[0, 0]) == UNDERBARREL_M203_SMOKE
    assert int(out.agents.weapon.underbarrel_ammo[0, 0]) == 1

    # Dropped old primary rifle 7 + GP-25 HE (2 rounds) sits in slot 1.
    assert bool(out.pickups.item_active[0, 1])
    assert int(out.pickups.item_weapon_id[0, 1]) == 7
    assert int(out.pickups.item_underbarrel_kind[0, 1]) == UNDERBARREL_GP25_HE
    assert int(out.pickups.item_underbarrel_ammo[0, 1]) == 2


def test_simultaneous_drops_and_full_pool_reuse_and_grenade_preserves_underbarrel() -> None:
    # Simultaneous drops by two agents into distinct free slots.
    caps = BucketCaps(agents=2, rays=8, pickups=4)
    state = _make_live_state(batch_size=1, caps=caps)
    weapon = state.agents.weapon._replace(
        weapon_id=jnp.asarray([[1, 2]], dtype=jnp.int32),
        underbarrel_kind=jnp.asarray([[UNDERBARREL_M203_HE, UNDERBARREL_GP25_SMOKE]], dtype=jnp.int8),
        underbarrel_ammo=jnp.asarray([[1, 3]], dtype=jnp.int16),
    )
    agents = state.agents._replace(weapon=weapon)
    pickups = init_pickup_state(1, caps, num_ord_kinds=NUM_ORD_KINDS)
    pickups = _put_firearm(pickups, 0, pos=agents.pos[:, 0, :], weapon_id=10, underbarrel_kind=UNDERBARREL_NONE)
    pickups = _put_firearm(
        pickups,
        1,
        pos=agents.pos[:, 1, :],
        weapon_id=11,
        underbarrel_kind=UNDERBARREL_M203_INCID,
        underbarrel_ammo=2,
    )
    out = step_pickups(agents, pickups, jnp.asarray([[True, True]], dtype=jnp.bool_))
    assert out.agents is not None

    assert int(out.agents.weapon.weapon_id[0, 0]) == 10
    assert int(out.agents.weapon.underbarrel_kind[0, 0]) == UNDERBARREL_NONE
    assert int(out.agents.weapon.weapon_id[0, 1]) == 11
    assert int(out.agents.weapon.underbarrel_kind[0, 1]) == UNDERBARREL_M203_INCID
    assert int(out.agents.weapon.underbarrel_ammo[0, 1]) == 2

    assert not bool(out.pickups.item_active[0, 0])
    assert not bool(out.pickups.item_active[0, 1])
    assert bool(out.pickups.item_active[0, 2])
    assert bool(out.pickups.item_active[0, 3])
    assert int(out.pickups.item_weapon_id[0, 2]) == 1
    assert int(out.pickups.item_underbarrel_kind[0, 2]) == UNDERBARREL_M203_HE
    assert int(out.pickups.item_weapon_id[0, 3]) == 2
    assert int(out.pickups.item_underbarrel_kind[0, 3]) == UNDERBARREL_GP25_SMOKE
    assert int(out.pickups.item_underbarrel_ammo[0, 3]) == 3

    # Full pool (K_pick=1): dropped rifle cleanly reuses the just-picked slot 0.
    caps_full = BucketCaps(agents=2, rays=8, pickups=1)
    st_full = _make_live_state(batch_size=1, caps=caps_full)
    ag_full = st_full.agents._replace(
        weapon=st_full.agents.weapon._replace(
            weapon_id=jnp.asarray([[6, NO_INDEX]], dtype=jnp.int32),
            underbarrel_kind=jnp.asarray([[UNDERBARREL_M203_HE, UNDERBARREL_NONE]], dtype=jnp.int8),
            underbarrel_ammo=jnp.asarray([[1, 0]], dtype=jnp.int16),
        )
    )
    pk_full = _put_firearm(
        init_pickup_state(1, caps_full, num_ord_kinds=NUM_ORD_KINDS),
        0,
        pos=ag_full.pos[:, 0, :],
        weapon_id=8,
        underbarrel_kind=UNDERBARREL_NONE,
    )
    out_full = step_pickups(ag_full, pk_full, jnp.asarray([[True, False]], dtype=jnp.bool_))
    assert out_full.agents is not None
    assert int(out_full.agents.weapon.weapon_id[0, 0]) == 8
    assert int(out_full.agents.weapon.underbarrel_kind[0, 0]) == UNDERBARREL_NONE
    assert bool(out_full.pickups.item_active[0, 0])
    assert int(out_full.pickups.item_weapon_id[0, 0]) == 6
    assert int(out_full.pickups.item_underbarrel_kind[0, 0]) == UNDERBARREL_M203_HE
    assert int(out_full.pickups.item_underbarrel_ammo[0, 0]) == 1

    # Picking up a grenade does not alter the equipped underbarrel or drop the primary rifle.
    pk_gren = init_pickup_state(1, caps, num_ord_kinds=NUM_ORD_KINDS)
    pk_gren = pk_gren._replace(
        item_pos=pk_gren.item_pos.at[:, 0, :].set(agents.pos[:, 0, :]),
        item_kind=pk_gren.item_kind.at[:, 0].set(jnp.int8(PICKUP_GRENADE)),
        item_ordnance_kind=pk_gren.item_ordnance_kind.at[:, 0].set(jnp.int8(ORD_FRAG)),
        item_active=pk_gren.item_active.at[:, 0].set(True),
    )
    out_gren = step_pickups(agents, pk_gren, jnp.asarray([[True, False]], dtype=jnp.bool_))
    assert out_gren.agents is not None
    assert int(out_gren.agents.weapon.underbarrel_kind[0, 0]) == UNDERBARREL_M203_HE
    assert int(out_gren.agents.weapon.underbarrel_ammo[0, 0]) == 1
    assert not bool(jnp.any(out_gren.pickups.item_active))


def test_sim_step_underbarrel_pickup_jit_parity_and_no_forbidden_primitives() -> None:
    caps = BucketCaps(agents=2, rays=8, pickups=4)
    tables = _make_tables(caps)
    config = SimConfig(dt=0.05, caps=caps, enable_rays=True)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=100)

    state = _make_live_state(batch_size=2, caps=caps)
    state = state._replace(
        agents=state.agents._replace(
            weapon=state.agents.weapon._replace(
                weapon_id=jnp.asarray([[4, 0], [5, 0]], dtype=jnp.int32),
                underbarrel_kind=jnp.asarray(
                    [[UNDERBARREL_M203_HE, UNDERBARREL_NONE], [UNDERBARREL_NONE, UNDERBARREL_NONE]],
                    dtype=jnp.int8,
                ),
                underbarrel_ammo=jnp.asarray([[1, 0], [0, 0]], dtype=jnp.int16),
            )
        )
    )
    pickups = init_pickup_state(2, caps, num_ord_kinds=NUM_ORD_KINDS)
    pickups = pickups._replace(
        item_pos=pickups.item_pos.at[:, 0, :].set(state.agents.pos[:, 0, :]),
        item_kind=pickups.item_kind.at[:, 0].set(jnp.int8(PICKUP_FIREARM)),
        item_active=pickups.item_active.at[:, 0].set(True),
        item_weapon_id=pickups.item_weapon_id.at[:, 0].set(jnp.asarray([9, 10], dtype=jnp.int32)),
        item_underbarrel_kind=pickups.item_underbarrel_kind.at[:, 0].set(
            jnp.asarray([UNDERBARREL_NONE, UNDERBARREL_GP25_HE], dtype=jnp.int8)
        ),
        item_underbarrel_ammo=pickups.item_underbarrel_ammo.at[:, 0].set(jnp.asarray([0, 2], dtype=jnp.int16)),
    )
    state = state._replace(pickups=pickups)
    action = idle_sim_action(2, 2)._replace(pickup=jnp.asarray([[True, False], [True, False]], dtype=jnp.bool_))
    key = jax.random.key(99)

    def _run(k: jax.Array, st: SimState, act: Any) -> SimState:
        next_st, _ = sim_step(k, st, act, tables, config, rules=rules, max_ticks=100)
        return next_st

    with jax.disable_jit():
        eager_st = _run(key, state, action)
    jit_st = jax.jit(_run)(key, state, action)

    _assert_no_64bit_leaves(jit_st)
    # Lane 0 dropped M203 HE; Lane 1 equipped GP-25 HE (2 rounds).
    np.testing.assert_array_equal(
        np.asarray(jit_st.agents.weapon.underbarrel_kind[:, 0]),
        np.array([UNDERBARREL_NONE, UNDERBARREL_GP25_HE], dtype=np.int8),
    )
    np.testing.assert_array_equal(
        np.asarray(jit_st.agents.weapon.underbarrel_ammo[:, 0]),
        np.array([0, 2], dtype=np.int16),
    )
    assert jit_st.pickups is not None
    np.testing.assert_array_equal(
        np.asarray(jit_st.pickups.item_underbarrel_kind[:, 1]),
        np.array([UNDERBARREL_M203_HE, UNDERBARREL_NONE], dtype=np.int8),
    )
    # Eager vs JIT parity on weapon and pickup leaves.
    np.testing.assert_array_equal(
        np.asarray(jit_st.agents.weapon.underbarrel_kind),
        np.asarray(eager_st.agents.weapon.underbarrel_kind),
    )
    np.testing.assert_array_equal(
        np.asarray(jit_st.agents.weapon.weapon_id),
        np.asarray(eager_st.agents.weapon.weapon_id),
    )
    assert eager_st.pickups is not None
    np.testing.assert_array_equal(
        np.asarray(jit_st.pickups.item_underbarrel_kind),
        np.asarray(eager_st.pickups.item_underbarrel_kind),
    )

    jaxpr = jax.make_jaxpr(_run)(key, state, action)
    bad = _collect_primitive_names(jaxpr) & FORBIDDEN_ENV_PRIMITIVES
    assert not bad, f"forbidden primitives in sim_step jaxpr: {sorted(bad)}"


def test_launcher_tables_loaded_from_game_data() -> None:
    doc = default_game_weapon_stats_doc()
    timings = default_game_weapon_timings_doc()
    launcher_doc = default_game_launcher_table_doc()

    wt = _build_ballistics_from_weapon_stats(doc)
    assert wt.launcher_tables is not None
    lt = wt.launcher_tables
    assert isinstance(lt, LauncherTables)
    _assert_no_64bit_leaves(lt)

    expected_rows = sorted(launcher_doc["launchers"].keys())
    assert int(lt.carry_kind.shape[0]) == len(expected_rows)
    row_idx = {name: i for i, name in enumerate(expected_rows)}

    # Separate disposable rocket (AT4) vs reloadable rocket (RPG-7).
    at4 = row_idx["weapon_at4"]
    rpg7 = row_idx["weapon_rpg7"]
    assert int(lt.carry_kind[at4]) == LAUNCHER_CARRY_SEPARATE
    assert int(lt.ordnance_class[at4]) == LAUNCHER_CLASS_ROCKET
    assert bool(lt.single_use[at4]) is True
    assert float(lt.gravity[at4]) == 0.0
    assert float(lt.reload_time[at4]) == 0.0

    assert int(lt.carry_kind[rpg7]) == LAUNCHER_CARRY_SEPARATE
    assert int(lt.ordnance_class[rpg7]) == LAUNCHER_CLASS_ROCKET
    assert bool(lt.single_use[rpg7]) is False
    assert float(lt.reload_time[rpg7]) > 0.0

    # Separate 40mm GL (M79 HE, smoke, napalm).
    m79 = row_idx["weapon_m79"]
    assert int(lt.carry_kind[m79]) == LAUNCHER_CARRY_SEPARATE
    assert int(lt.ordnance_class[m79]) == LAUNCHER_CLASS_GL_40MM_HE
    assert float(lt.gravity[m79]) > 0.0
    assert float(lt.arming_distance[m79]) > 0.0
    assert int(lt.ordnance_class[row_idx["weapon_m79_smoke"]]) == LAUNCHER_CLASS_GL_40MM_SMOKE
    assert int(lt.ordnance_class[row_idx["weapon_m79_napalm"]]) == LAUNCHER_CLASS_GL_40MM_INCID

    # Underbarrel launchers & host rifle compatibility mask.
    m203_he = row_idx["weapon_m203_he+underbarrel_m203_he"]
    gp25_he = row_idx["weapon_gp25_he+underbarrel_gp25_he"]
    assert int(lt.carry_kind[m203_he]) == LAUNCHER_CARRY_UNDERBARREL
    assert int(lt.underbarrel_kind[m203_he]) == UNDERBARREL_M203_HE
    assert int(lt.carry_kind[gp25_he]) == LAUNCHER_CARRY_UNDERBARREL
    assert int(lt.underbarrel_kind[gp25_he]) == UNDERBARREL_GP25_HE
    assert int(lt.underbarrel_kind[row_idx["weapon_rifle_grenade+underbarrel_rifle_grenade"]]) == (
        UNDERBARREL_RIFLE_GRENADE
    )

    assert lt.host_weapon_mask is not None
    loaded_firearms = [
        name
        for name in sorted(doc["weapons"])
        if isinstance(doc["weapons"][name], dict)
        and extract_weapon_row(doc["weapons"][name], doc["ammo"], weapon_name=name, cocking_map=timings["cocking"])
        is not None
    ]
    fw_idx = {name: i for i, name in enumerate(loaded_firearms)}
    assert bool(lt.host_weapon_mask[m203_he, fw_idx["weapon_m4a1"]]) is True
    assert bool(lt.host_weapon_mask[m203_he, fw_idx["weapon_akm"]]) is False
    assert bool(lt.host_weapon_mask[gp25_he, fw_idx["weapon_akm"]]) is True
    assert bool(lt.host_weapon_mask[gp25_he, fw_idx["weapon_m4a1"]]) is False
    assert not bool(jnp.any(lt.host_weapon_mask[at4]))


def test_launcher_tables_builder_fallbacks_and_map_spec_cache_round_trip(tmp_path: Path) -> None:
    launcher_doc = default_game_launcher_table_doc()
    lt_no_hosts = build_launcher_tables(launcher_doc)
    assert lt_no_hosts is not None
    assert lt_no_hosts.host_weapon_mask is None
    assert build_launcher_tables(None) is None

    wt = _build_ballistics_from_weapon_stats(default_game_weapon_stats_doc())
    assert wt.launcher_tables is not None
    lt = wt.launcher_tables

    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    spec_with_wt = spec._replace(tables=spec.tables._replace(weapon_tables=wt))
    cache_prefix = tmp_path / "launcher_cache_test"
    save_map_spec_cache(spec_with_wt, cache_prefix)
    reloaded = load_map_spec_cache(cache_prefix)
    assert reloaded.tables.weapon_tables is not None
    assert reloaded.tables.weapon_tables.launcher_tables is not None
    np.testing.assert_array_equal(
        np.asarray(reloaded.tables.weapon_tables.launcher_tables.underbarrel_kind),
        np.asarray(lt.underbarrel_kind),
    )
    np.testing.assert_array_equal(
        np.asarray(reloaded.tables.weapon_tables.launcher_tables.host_weapon_mask),
        np.asarray(lt.host_weapon_mask),
    )


def test_prone_crawling_blocks_40mm_underbarrel_reload_while_stationary_prone_and_crouch_allow_it() -> None:
    """Prone crawling blocks starting a 40mm underbarrel launch/reload; stationary prone and crouch allow it."""
    caps = BucketCaps(agents=2, rays=0, ordnance=4)
    tables = _make_tables(caps)
    config = SimConfig(dt=0.1, caps=caps, enable_rays=False)
    base = _make_live_state(batch_size=3, caps=caps)
    # Lane 0: prone + crawling (moving & crawl_time >= CRAWL_LOWER_SECONDS) -> blocked.
    # Lane 1: prone + stationary -> allowed (fires 40mm & starts reload busy timer).
    # Lane 2: crouched + moving -> allowed (fires 40mm & starts reload busy timer).
    stance = jnp.asarray([[STANCE_PRONE, 0], [STANCE_PRONE, 0], [STANCE_CROUCH, 0]], dtype=jnp.int8)
    vel = jnp.zeros((3, 2, 3), dtype=jnp.float32).at[0, 0, 0].set(60.0).at[2, 0, 0].set(90.0)
    crawl_time = jnp.zeros((3, 2), dtype=jnp.float32).at[0, 0].set(CRAWL_LOWER_SECONDS)
    agents = base.agents._replace(
        stance=stance,
        vel=vel,
        motor=base.agents.motor._replace(crawl_time=crawl_time),
        weapon=base.agents.weapon._replace(
            underbarrel_kind=jnp.full((3, 2), UNDERBARREL_M203_HE, dtype=jnp.int8),
            underbarrel_ammo=jnp.full((3, 2), 2, dtype=jnp.int16),
        ),
    )
    ord_act = make_ordnance_action(
        throw_kind=jnp.asarray(
            [[ORD_GL_40MM, ORD_NONE], [ORD_GL_40MM, ORD_NONE], [ORD_GL_40MM, ORD_NONE]],
            dtype=jnp.int8,
        ),
        throw_vel=jnp.zeros((3, 2, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((3, 2), dtype=jnp.bool_),
    )
    out = step_explosives(
        jax.random.PRNGKey(123),
        agents,
        base.perception,
        base.world,
        ord_act,
        tables,
        config,
        enforce_all_stocks=True,
    )
    # Lane 0 (prone crawling): blocked, ammo untouched, no reload busy timer.
    assert int(out.agents.weapon.underbarrel_ammo[0, 0]) == 2
    assert float(out.agents.throw_busy_timer[0, 0]) == 0.0
    # Lane 1 (stationary prone) & Lane 2 (crouched moving): fired & entered 40mm reload busy timer.
    assert int(out.agents.weapon.underbarrel_ammo[1, 0]) == 1
    assert int(out.agents.weapon.underbarrel_ammo[2, 0]) == 1
    np.testing.assert_allclose(float(out.agents.throw_busy_timer[1, 0]), DEFAULT_GL_RELOAD_BUSY_SECONDS, atol=1e-4)
    np.testing.assert_allclose(float(out.agents.throw_busy_timer[2, 0]), DEFAULT_GL_RELOAD_BUSY_SECONDS, atol=1e-4)
