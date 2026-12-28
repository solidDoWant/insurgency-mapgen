"""Unit tests for pure-JAX defender patrol, noise investigation, and objective anchoring."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core import (
    ScriptedPolicyParams,
    default_scripted_params,
    map_spec_from_simmap,
    scripted_sim_action,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.explosives import ORD_NONE, OrdnanceAction
from mapgen.sim.core.movement import MoveAction
from mapgen.sim.core.state import (
    NO_INDEX,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    SimState,
)
from mapgen.sim.core.step import SimAction
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_PRIMITIVES = {
    "while",
    "while_loop",
    "cond",
    "pure_callback",
    "io_callback",
    "debug_callback",
    "host_callback",
    "outside_call",
}


def _collect_primitives(closed_jaxpr: Any) -> set[str]:
    """Recursively collect primitive names from a ClosedJaxpr and nested subjaxprs."""
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param_val in eqn.params.values():
            if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
                names.update(_collect_primitives(param_val))
            elif isinstance(param_val, (tuple, list)):
                for item in param_val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names.update(_collect_primitives(item))
    return names


def _tile(aid: int, cx: float, cy: float, cz: float, *, half: float = 80.0, place: str = "") -> SimArea:
    return SimArea(
        id=aid,
        center=(cx, cy, cz),
        attributes=0,
        corners=(
            (cx - half, cy - half, cz),
            (cx + half, cy - half, cz),
            (cx + half, cy + half, cz),
            (cx - half, cy + half, cz),
        ),
        place=place or f"area_{aid}",
    )


def _patrol_corridor_simmap() -> SimMap:
    """Six-area corridor where attacker spawn and objective have no mutual LOS."""
    # Area 0: attacker spawn (x=80), 1..2: approach halls, 3: objective (x=560),
    # 4: back hall, 5: defender spawn (x=880). Adjacent areas see each other.
    areas = tuple(_tile(10 + i, 80.0 + i * 160.0, 80.0, 0.0, half=80.0, place=f"hall_{i}") for i in range(6))
    edges = tuple(
        edge
        for i in range(5)
        for edge in (
            SimEdge(source=10 + i, target=11 + i, distance=160.0, seconds=1.0, kind="walk"),
            SimEdge(source=11 + i, target=10 + i, distance=160.0, seconds=1.0, kind="walk"),
        )
    )
    ids = [a.id for a in areas]
    vis_map = {10 + i: [10 + j for j in range(max(0, i - 1), min(6, i + 2))] for i in range(6)}
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[3].center, nav_areas=(13,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(10,)),
            defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=(areas[5].center,), nav_areas=(15,)),
        ),
    )
    return SimMap(
        map_name="test_defender_patrol_corridor",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, vis_map),
        stages=stages,
    )


def _flank_arena_simmap() -> SimMap:
    """Multi-lane arena with center, left-flank, and right-flank routes between objective and spawn."""
    areas = (
        _tile(10, 80.0, 240.0, 0.0, half=80.0, place="att_spawn"),
        _tile(11, 240.0, 80.0, 0.0, half=80.0, place="fwd_left"),
        _tile(12, 240.0, 240.0, 0.0, half=80.0, place="fwd_center"),
        _tile(13, 240.0, 400.0, 0.0, half=80.0, place="fwd_right"),
        _tile(14, 400.0, 80.0, 0.0, half=80.0, place="mid_left"),
        _tile(15, 400.0, 240.0, 0.0, half=80.0, place="mid_center"),
        _tile(16, 400.0, 400.0, 0.0, half=80.0, place="mid_right"),
        _tile(17, 560.0, 240.0, 0.0, half=80.0, place="objective"),
        _tile(18, 720.0, 240.0, 0.0, half=80.0, place="def_spawn"),
    )
    links = (
        (10, 11),
        (10, 12),
        (10, 13),
        (11, 14),
        (12, 15),
        (13, 16),
        (11, 12),
        (12, 13),
        (14, 15),
        (15, 16),
        (14, 17),
        (15, 17),
        (16, 17),
        (17, 18),
    )
    edges = tuple(
        edge
        for u, v in links
        for edge in (
            SimEdge(source=u, target=v, distance=160.0, seconds=1.0, kind="walk"),
            SimEdge(source=v, target=u, distance=160.0, seconds=1.0, kind="walk"),
        )
    )
    ids = [a.id for a in areas]
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[7].center, nav_areas=(17,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(10,)),
            defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=(areas[8].center,), nav_areas=(18,)),
        ),
    )
    return SimMap(
        map_name="test_defender_patrol_flanks",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=visibility_matrix(ids, {i: [i] for i in ids}),
        stages=stages,
    )


def _idle_action(batch_size: int, num_agents: int) -> SimAction:
    return SimAction(
        move=MoveAction(
            move_xy=jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
            yaw_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            pitch_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            want_stance=jnp.full((batch_size, num_agents), STANCE_STAND, dtype=jnp.int8),
            want_sprint=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_jump=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_slide=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_lean=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        ),
        combat=CombatAction(
            fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
            sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        ),
        ordnance=OrdnanceAction(
            throw_kind=jnp.full((batch_size, num_agents), ORD_NONE, dtype=jnp.int8),
            throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        ),
    )


def _mask_action_for_defenders(full_action: SimAction, idle_action: SimAction, is_def: jax.Array) -> SimAction:
    def _pick(def_leaf: jax.Array, idle_leaf: jax.Array | None) -> jax.Array:
        mask = is_def.reshape(is_def.shape + (1,) * (def_leaf.ndim - is_def.ndim))
        idle_arr = jnp.zeros_like(def_leaf) if idle_leaf is None else idle_leaf
        return jnp.where(mask, def_leaf, idle_arr)

    return jax.tree_util.tree_map(_pick, full_action, idle_action)


def test_patrolling_defenders_advance_and_kill_idle_attackers_while_anchor_holds_objective() -> None:
    sim_map = _patrol_corridor_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=0, shift_to_origin=False)
    tables = spec.tables

    base_state, _ = sim_reset(jax.random.key(7), tables, spec.config, batch_size=1, rules=spec.rules)
    base_params = default_scripted_params(tables, spec.rules)._replace(aim_error_deg=1.5)
    idle = _idle_action(1, 8)
    is_def = base_state.agents.team == TEAM_INSURGENT

    @jax.jit
    def _run_rollout_jit(patrol_enabled: jax.Array) -> tuple[SimState, jax.Array, jax.Array]:
        params = base_params._replace(defender_patrol_enabled=cast(Any, patrol_enabled))

        def _step_fn(carry: tuple[SimState, jax.Array], _unused: None) -> tuple[tuple[SimState, jax.Array], jax.Array]:
            st, k = carry
            k, k_act, k_step = jax.random.split(k, 3)
            raw_act = scripted_sim_action(k_act, st, tables, spec.config, rules=spec.rules, params=params)
            act = _mask_action_for_defenders(raw_act, idle, is_def)
            nxt, _ = sim_step(k_step, st, act, tables, spec.config, rules=spec.rules, max_ticks=300)
            return (nxt, k), nxt.agents.pos[0, 4:, 0]

        (final_state, _), def_xs = jax.lax.scan(_step_fn, (base_state, jax.random.key(8)), None, length=160)
        return final_state, jnp.min(def_xs[:, 0]), jnp.min(def_xs[:, 1:])

    def _run_rollout(patrol_enabled: bool) -> tuple[SimState, float, float]:
        final_state, min_anchor_x, min_patrol_x = _run_rollout_jit(jnp.asarray(patrol_enabled, dtype=jnp.bool_))
        return final_state, float(min_anchor_x), float(min_patrol_x)

    patrol_state, anchor_min_x, patrol_min_x = _run_rollout(patrol_enabled=True)
    camp_state, camp_anchor_min_x, camp_patrol_min_x = _run_rollout(patrol_enabled=False)

    # With patrol enabled: anchor defender stays near objective (x=560) while patrol defenders
    # advance into attacker spawn and wipe the idle attackers.
    assert anchor_min_x >= 460.0, f"anchor defender strayed too far from objective: min x={anchor_min_x:.1f}"
    assert patrol_min_x <= 320.0, f"patrol defenders did not advance toward attacker spawn: min x={patrol_min_x:.1f}"
    assert int(jnp.sum(patrol_state.agents.alive[0, :4])) == 0
    assert int(patrol_state.objectives.outcome[0]) == OUTCOME_DEFEND_WIN

    # With patrol disabled: all defenders hold the objective and idle attackers at spawn stay untouched.
    assert camp_anchor_min_x >= 460.0
    assert camp_patrol_min_x >= 460.0
    assert int(jnp.sum(camp_state.agents.alive[0, :4])) == 4
    assert int(camp_state.objectives.outcome[0]) == OUTCOME_ONGOING


def test_patrol_defenders_investigate_gunshot_and_rally_when_objective_contested() -> None:
    sim_map = _flank_arena_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=0, shift_to_origin=False)
    state, _ = sim_reset(jax.random.key(15), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    params = default_scripted_params(spec.tables, spec.rules)._replace(defender_anchor_frac=0.25)

    # Place patrol defenders at mid_center (area 5, x=400, y=240) and anchor at objective (area 7, x=560, y=240).
    # Place an attacker shooting in mid_left (area 4, x=400, y=80) without LOS.
    pos = jnp.asarray(
        [
            [
                [400.0, 80.0, 0.0],
                [80.0, 240.0, 0.0],
                [80.0, 240.0, 0.0],
                [80.0, 240.0, 0.0],
                [560.0, 240.0, 0.0],
                [400.0, 240.0, 0.0],
                [400.0, 240.0, 0.0],
                [400.0, 240.0, 0.0],
            ]
        ],
        dtype=jnp.float32,
    )
    base_state = state._replace(
        agents=state.agents._replace(
            pos=pos,
            area_idx=jnp.asarray([[4, 0, 0, 0, 7, 5, 5, 5]], dtype=jnp.int32),
            weapon=state.agents.weapon._replace(
                fire_cooldown=jnp.asarray([[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
            ),
        ),
        perception=state.perception._replace(sight_matrix=jnp.zeros((1, 8, 8), dtype=jnp.bool_)),
    )

    # Patrol defenders (slots 5..7) hear the gunshot at y=80 and steer toward -y.
    act_noise = scripted_sim_action(
        jax.random.key(16), base_state, spec.tables, spec.config, rules=spec.rules, params=params
    )
    assert float(act_noise.move.move_xy[0, 5, 1]) < -0.5
    assert float(act_noise.move.move_xy[0, 6, 1]) < -0.5

    # When the objective is actively being captured, patrol defenders rally back toward objective (+x).
    contested_state = base_state._replace(
        objectives=base_state.objectives._replace(capture_progress=jnp.asarray([0.25], dtype=jnp.float32)),
    )
    act_rally = scripted_sim_action(
        jax.random.key(17), contested_state, spec.tables, spec.config, rules=spec.rules, params=params
    )
    assert float(act_rally.move.move_xy[0, 5, 0]) > 0.5
    assert float(act_rally.move.move_xy[0, 6, 0]) > 0.5


def test_patrol_staggered_waypoints_jit_vmap_and_dtype_hygiene() -> None:
    sim_map = _flank_arena_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=0, shift_to_origin=False)
    state, _ = sim_reset(jax.random.key(20), spec.tables, spec.config, batch_size=2, rules=spec.rules)
    # Place patrol defenders at mid_center (area 5) with no enemies visible or shooting.
    pos = jnp.broadcast_to(
        jnp.asarray(
            [
                [
                    [80.0, 240.0, 0.0],
                    [80.0, 240.0, 0.0],
                    [80.0, 240.0, 0.0],
                    [80.0, 240.0, 0.0],
                    [560.0, 240.0, 0.0],
                    [400.0, 240.0, 0.0],
                    [400.0, 240.0, 0.0],
                    [400.0, 240.0, 0.0],
                ]
            ],
            dtype=jnp.float32,
        ),
        (2, 8, 3),
    )
    state = state._replace(
        agents=state.agents._replace(
            pos=pos,
            area_idx=jnp.broadcast_to(jnp.asarray([[0, 0, 0, 0, 7, 5, 5, 5]], dtype=jnp.int32), (2, 8)),
        ),
        perception=state.perception._replace(sight_matrix=jnp.zeros((2, 8, 8), dtype=jnp.bool_)),
    )
    params = default_scripted_params(spec.tables, spec.rules)._replace(defender_anchor_frac=0.25)

    def _policy_call(key: jax.Array, st: SimState, pol_params: ScriptedPolicyParams) -> SimAction:
        return scripted_sim_action(key, st, spec.tables, spec.config, rules=spec.rules, params=pol_params)

    jitted_call = jax.jit(_policy_call)
    act_jit = jitted_call(jax.random.key(21), state, params)

    # Check zero forbidden primitives and zero 64-bit dtypes.
    closed = jax.make_jaxpr(_policy_call)(jax.random.key(21), state, params)
    used_prims = _collect_primitives(closed)
    assert used_prims.isdisjoint(FORBIDDEN_PRIMITIVES), f"forbidden primitives: {used_prims & FORBIDDEN_PRIMITIVES}"
    for leaf in jax.tree_util.tree_leaves(act_jit):
        if leaf is None:
            continue
        assert np.dtype(leaf.dtype) not in FORBIDDEN_64BIT_DTYPES, f"unexpected 64-bit dtype: {leaf.dtype}"

    # Verify exact parity between JIT and eager execution.
    with jax.disable_jit():
        act_eager = _policy_call(jax.random.key(21), state, params)
    np.testing.assert_allclose(np.asarray(act_jit.move.move_xy), np.asarray(act_eager.move.move_xy), atol=1e-5)

    # Patrol bots 5, 6, 7 are staggered across waypoints (not all heading in identical direction at tick 0).
    dirs = np.asarray(act_jit.move.move_xy[0, 5:8])
    assert np.linalg.norm(dirs[0] - dirs[1]) > 0.2 or np.linalg.norm(dirs[1] - dirs[2]) > 0.2

    # Verify jax.vmap over per-call keys and patrol_enabled toggles works cleanly.
    keys = jax.random.split(jax.random.key(22), 2)
    vmapped = jax.vmap(
        lambda k, enabled: scripted_sim_action(
            k,
            state,
            spec.tables,
            spec.config,
            rules=spec.rules,
            params=params._replace(defender_patrol_enabled=enabled),
        ),
        in_axes=(0, 0),
    )
    act_vmap = vmapped(keys, jnp.asarray([True, False], dtype=jnp.bool_))
    assert act_vmap.move.move_xy.shape == (2, 2, 8, 2)


def test_default_defender_anchor_ratio_keeps_most_defenders_spread_around_objective() -> None:
    sim_map = _flank_arena_simmap()
    spec = map_spec_from_simmap(sim_map, num_agents=16, num_rays=0, shift_to_origin=False)
    state, _ = sim_reset(jax.random.key(30), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    params = default_scripted_params(spec.tables, spec.rules)
    assert abs(params.defender_anchor_frac - 0.75) < 1e-6
    assert params.defender_anchor_spread_radius > 0.0

    # Place all 8 defenders at the objective (area 7, x=560, y=240) with no visible enemies.
    att_pos = jnp.broadcast_to(jnp.asarray([[[80.0, 240.0, 0.0]]], dtype=jnp.float32), (1, 8, 3))
    def_pos = jnp.broadcast_to(jnp.asarray([[[560.0, 240.0, 0.0]]], dtype=jnp.float32), (1, 8, 3))
    pos = jnp.concatenate([att_pos, def_pos], axis=1)
    areas = jnp.asarray([[0] * 8 + [7] * 8], dtype=jnp.int32)
    base_state = state._replace(
        agents=state.agents._replace(pos=pos, area_idx=areas),
        perception=state.perception._replace(sight_matrix=jnp.zeros((1, 16, 16), dtype=jnp.bool_)),
    )
    act = scripted_sim_action(jax.random.key(31), base_state, spec.tables, spec.config, rules=spec.rules, params=params)
    move_xy = np.asarray(act.move.move_xy[0, 8:])
    # Rank 0 (slot 8) holds the objective center (near zero movement); at least one anchored
    # defender spreads vertically (|vy| > 0.2) onto flank nav areas rather than stacking on slot 8.
    assert np.linalg.norm(move_xy[0]) < 0.2
    assert float(np.max(np.abs(move_xy[1:6, 1]))) > 0.2
