"""Parity tests for fused Pallas-Triton ballistics and waypoint kernels vs pure-JAX reference."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.ballistics import (
    KNIFE_WINDUP_SECONDS,
    RELOAD_DRY,
    RELOAD_NONE,
    RELOAD_TACTICAL,
    BallisticsTables,
    CombatAction,
    CombatStepOut,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.ballistics_pallas import (
    BALLISTICS_PALLAS_BLOCK_SIZE,
    supports_pallas_ballistics,
)
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    BREAKABLE_WINDOW,
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step_waypoints import (
    WAYPOINT_STUCK_RECOVERED,
    WAYPOINT_STUCK_TICKS,
    WaypointStepOut,
    _update_step_waypoints,
    advance_waypoint_state,
)
from mapgen.sim.core.waypoints_pallas import (
    WAYPOINT_PALLAS_BLOCK_SIZE,
    supports_pallas_waypoints,
)

_INTERPRET = not pallas_triton_available()


def _assert_waypoint_parity(ref: WaypointStepOut, got: WaypointStepOut) -> None:
    np.testing.assert_array_equal(np.asarray(got.waypoint_area_idx), np.asarray(ref.waypoint_area_idx))
    np.testing.assert_array_equal(np.asarray(got.waypoint_stuck_ticks), np.asarray(ref.waypoint_stuck_ticks))
    np.testing.assert_allclose(
        np.asarray(got.waypoint_anchor_pos),
        np.asarray(ref.waypoint_anchor_pos),
        rtol=0.0,
        atol=1e-5,
    )


def _assert_combat_parity(ref: CombatStepOut, got: CombatStepOut, *, atol: float = 1e-5) -> None:
    np.testing.assert_array_equal(np.asarray(got.fired), np.asarray(ref.fired))
    np.testing.assert_array_equal(np.asarray(got.kills), np.asarray(ref.kills))
    np.testing.assert_array_equal(np.asarray(got.team_kills), np.asarray(ref.team_kills))
    np.testing.assert_array_equal(np.asarray(got.deaths), np.asarray(ref.deaths))
    np.testing.assert_array_equal(np.asarray(got.agents.alive), np.asarray(ref.agents.alive))

    for name in ("damage_dealt", "damage_taken", "team_damage", "suppression_added"):
        np.testing.assert_allclose(
            np.asarray(getattr(got, name)),
            np.asarray(getattr(ref, name)),
            rtol=0.0,
            atol=atol,
            err_msg=f"Mismatch in CombatStepOut.{name}",
        )

    if ref.breakable_damage is None:
        assert got.breakable_damage is None
    else:
        assert got.breakable_damage is not None
        np.testing.assert_allclose(
            np.asarray(got.breakable_damage),
            np.asarray(ref.breakable_damage),
            rtol=0.0,
            atol=atol,
            err_msg="Mismatch in CombatStepOut.breakable_damage",
        )

    np.testing.assert_allclose(np.asarray(got.agents.health), np.asarray(ref.agents.health), rtol=0.0, atol=atol)
    np.testing.assert_allclose(np.asarray(got.agents.yaw), np.asarray(ref.agents.yaw), rtol=0.0, atol=atol)
    np.testing.assert_allclose(np.asarray(got.agents.pitch), np.asarray(ref.agents.pitch), rtol=0.0, atol=atol)

    rw = ref.agents.weapon
    gw = got.agents.weapon
    for field in (
        "slot",
        "weapon_id",
        "ammo_in_clip",
        "ammo_reserve",
        "spare_mags",
        "reload_kind",
        "other_slot_weapon_id",
        "other_slot_clip",
        "other_slot_reserve",
        "other_slot_spare_mags",
        "bipod_deployed",
        "trigger_held",
    ):
        np.testing.assert_array_equal(
            np.asarray(getattr(gw, field)),
            np.asarray(getattr(rw, field)),
            err_msg=f"Mismatch in WeaponSubState.{field}",
        )
    for field in (
        "fire_cooldown",
        "reload_timer",
        "reload_elapsed",
        "draw_timer",
        "recoil_pitch",
        "recoil_yaw",
        "spread",
        "sights_up",
        "swing_timer",
        "melee_cooldown",
    ):
        np.testing.assert_allclose(
            np.asarray(getattr(gw, field)),
            np.asarray(getattr(rw, field)),
            rtol=0.0,
            atol=atol,
            err_msg=f"Mismatch in WeaponSubState.{field}",
        )


def _build_waypoint_tables(
    *,
    batched_batch: int | None = None,
    with_obj_area_idx: bool = True,
    with_obj_area_mask: bool = True,
    invalid_stage1_obj_idx: bool = False,
) -> SimStaticTables:
    """Build a multi-stage nav graph for waypoint hysteresis and stuck-recovery parity testing."""
    area_cap = 16
    centers = np.zeros((area_cap, 3), dtype=np.float32)
    rects = np.zeros((area_cap, 4), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            idx = r * 4 + c
            cx = float(c) * 200.0 + 100.0
            cy = float(r) * 200.0 + 100.0
            cz = 120.0 if idx >= 12 else 0.0
            centers[idx] = [cx, cy, cz]
            rects[idx] = [cx - 100.0, cy - 100.0, cx + 100.0, cy + 100.0]

    walk_next = np.full((area_cap, area_cap), NO_INDEX, dtype=np.int32)
    walk_dist = np.full((area_cap, area_cap), np.inf, dtype=np.float32)
    for i in range(area_cap):
        walk_next[i, i] = i
        walk_dist[i, i] = 0.0
    for r in range(4):
        for c in range(4):
            u = r * 4 + c
            if c + 1 < 4:
                v = r * 4 + (c + 1)
                walk_next[u, v] = v
                walk_next[v, u] = u
                walk_dist[u, v] = walk_dist[v, u] = 200.0
            if r + 1 < 4:
                v = (r + 1) * 4 + c
                walk_next[u, v] = v
                walk_next[v, u] = u
                walk_dist[u, v] = walk_dist[v, u] = 200.0
    for k in range(area_cap):
        for i in range(area_cap):
            for j in range(area_cap):
                cand = walk_dist[i, k] + walk_dist[k, j]
                if cand < walk_dist[i, j]:
                    walk_dist[i, j] = cand
                    walk_next[i, j] = walk_next[i, k]

    # Stage 0: area 15 (z=120), Stage 1: area 5 (z=0), Stage 2: NaN (no objective).
    obj_zones = np.asarray(
        [
            [centers[15, 0], centers[15, 1], centers[15, 2], 140.0, 0.0],
            [centers[5, 0], centers[5, 1], centers[5, 2], 120.0, 1.0],
            [np.nan, np.nan, np.nan, 100.0, 0.0],
        ],
        dtype=np.float32,
    )
    obj_area_idx_np = np.asarray([15, NO_INDEX if invalid_stage1_obj_idx else 5, NO_INDEX], dtype=np.int32)
    obj_area_mask_np = np.zeros((3, area_cap), dtype=np.bool_)
    obj_area_mask_np[0, 15] = True
    obj_area_mask_np[0, 14] = True
    # Leave stage 1 mask empty to exercise sphere fallback inside objective_area_mask path!

    def _maybe_batch(arr: np.ndarray, dtype: Any) -> jax.Array:
        j = jnp.asarray(arr, dtype=dtype)
        return j if batched_batch is None else jnp.broadcast_to(j[None, ...], (batched_batch, *j.shape))

    num_areas = jnp.int32(area_cap) if batched_batch is None else jnp.full((batched_batch,), area_cap, jnp.int32)
    return SimStaticTables(
        area_centers=_maybe_batch(centers, jnp.float32),
        area_rects=_maybe_batch(rects, jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((4,), dtype=jnp.int32),
        edge_dst=jnp.zeros((4,), dtype=jnp.int32),
        edge_flags=jnp.zeros((4,), dtype=jnp.int16),
        walk_next=_maybe_batch(walk_next, jnp.int32),
        walk_dist=_maybe_batch(walk_dist, jnp.float32),
        num_areas=num_areas,
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        objective_zones=_maybe_batch(obj_zones, jnp.float32),
        objective_area_idx=_maybe_batch(obj_area_idx_np, jnp.int32) if with_obj_area_idx else None,
        objective_area_mask=_maybe_batch(obj_area_mask_np, jnp.bool_) if with_obj_area_mask else None,
    )


def _populate_waypoint_agent(bufs: dict[str, np.ndarray], b: int, a: int, *, num_agents: int, stage_b: int) -> None:
    """Populate one agent slot in the waypoint hysteresis / stuck-recovery test buffers."""
    case = (b * num_agents + a) % 10
    if case == 0:
        bufs["pos"][b, a], bufs["prev_pos"][b, a], bufs["anchor"][b, a] = (
            [295.0, 100.0, 0.0],
            [250.0, 100.0, 0.0],
            [250.0, 100.0, 0.0],
        )
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a] = 1, 1
    elif case == 1:
        bufs["prev_pos"][b, a], bufs["pos"][b, a], bufs["anchor"][b, a] = (
            [260.0, 110.0, 0.0],
            [340.0, 110.0, 0.0],
            [260.0, 110.0, 0.0],
        )
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a] = 0, 1
    elif case == 2:
        bufs["prev_pos"][b, a], bufs["pos"][b, a], bufs["anchor"][b, a] = (
            [100.0, 100.0, 0.0],
            [400.0, 100.0, 0.0],
            [395.0, 100.0, 0.0],
        )
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a], bufs["stuck"][b, a] = 0, 1, 5
    elif case == 3:
        bufs["pos"][b, a], bufs["prev_pos"][b, a], bufs["anchor"][b, a] = (
            [105.0, 100.0, 0.0],
            [100.0, 100.0, 0.0],
            [100.0, 100.0, 0.0],
        )
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a], bufs["stuck"][b, a] = 0, 1, WAYPOINT_STUCK_TICKS - 1
    elif case == 4:
        bufs["pos"][b, a], bufs["prev_pos"][b, a], bufs["anchor"][b, a] = (
            [110.0, 100.0, 0.0],
            [108.0, 100.0, 0.0],
            [100.0, 100.0, 0.0],
        )
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a], bufs["stuck"][b, a] = 0, 1, WAYPOINT_STUCK_RECOVERED
    elif case == 5:
        bufs["pos"][b, a], bufs["prev_pos"][b, a], bufs["anchor"][b, a] = (
            [110.0, 100.0, 80.0],
            [110.0, 100.0, 40.0],
            [100.0, 100.0, 0.0],
        )
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a], bufs["stuck"][b, a] = 0, 1, WAYPOINT_STUCK_RECOVERED
    elif case == 6:
        p = [305.0, 305.0, 0.0] if stage_b == 1 else [505.0, 705.0, 120.0]
        bufs["pos"][b, a] = bufs["prev_pos"][b, a] = bufs["anchor"][b, a] = p
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a], bufs["stuck"][b, a] = (
            (5 if stage_b == 1 else 14),
            (6 if stage_b == 1 else 15),
            12,
        )
    elif case == 7:
        bufs["pos"][b, a] = bufs["prev_pos"][b, a] = bufs["anchor"][b, a] = [100.0, 100.0, 0.0]
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a], bufs["stuck"][b, a] = 0, 1, 20
        bufs["move_xy"][b, a] = [0.0, 0.0]
    elif case == 8:
        bufs["pos"][b, a] = [100.0, 100.0, 0.0]
        bufs["prev_pos"][b, a] = bufs["anchor"][b, a] = [np.nan, np.nan, np.nan]
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a] = 0, 2
        bufs["prev_alive"][b, a], bufs["alive"][b, a] = False, True
    else:
        bufs["pos"][b, a] = bufs["prev_pos"][b, a] = bufs["anchor"][b, a] = [500.0, 500.0, 0.0]
        bufs["area_idx"][b, a], bufs["wp_idx"][b, a] = 2, 3
        bufs["alive"][b, a], bufs["active"][b, a] = False, b % 2 == 0


def _build_waypoint_test_state(batch: int, num_agents: int) -> tuple[SimState, SimState, jax.Array]:
    """Build (prev_state, work_state, move_xy) exercising all waypoint hysteresis & stuck-recovery branches."""
    caps = BucketCaps(agents=num_agents)
    base = init_empty_state(jax.random.PRNGKey(7), batch, caps)
    bufs: dict[str, np.ndarray] = {
        "pos": np.zeros((batch, num_agents, 3), dtype=np.float32),
        "prev_pos": np.zeros((batch, num_agents, 3), dtype=np.float32),
        "anchor": np.zeros((batch, num_agents, 3), dtype=np.float32),
        "area_idx": np.zeros((batch, num_agents), dtype=np.int32),
        "wp_idx": np.full((batch, num_agents), NO_INDEX, dtype=np.int32),
        "stuck": np.zeros((batch, num_agents), dtype=np.int32),
        "alive": np.ones((batch, num_agents), dtype=np.bool_),
        "prev_alive": np.ones((batch, num_agents), dtype=np.bool_),
        "active": np.ones((batch, num_agents), dtype=np.bool_),
        "move_xy": np.full((batch, num_agents, 2), 0.5, dtype=np.float32),
    }
    stage = np.zeros((batch,), dtype=np.int32)
    prev_stage = np.zeros((batch,), dtype=np.int32)

    for b in range(batch):
        stage[b] = b % 3
        prev_stage[b] = 0 if (b % 5 == 0) else stage[b]
        for a in range(num_agents):
            _populate_waypoint_agent(bufs, b, a, num_agents=num_agents, stage_b=int(stage[b]))

    prev_state = base._replace(
        agents=base.agents._replace(
            pos=jnp.asarray(bufs["prev_pos"]),
            alive=jnp.asarray(bufs["prev_alive"]),
            active_mask=jnp.asarray(bufs["active"]),
        ),
        objectives=base.objectives._replace(stage=jnp.asarray(prev_stage)),
    )
    work_state = base._replace(
        agents=base.agents._replace(
            pos=jnp.asarray(bufs["pos"]),
            area_idx=jnp.asarray(bufs["area_idx"]),
            waypoint_area_idx=jnp.asarray(bufs["wp_idx"]),
            waypoint_anchor_pos=jnp.asarray(bufs["anchor"]),
            waypoint_stuck_ticks=jnp.asarray(bufs["stuck"]),
            alive=jnp.asarray(bufs["alive"]),
            active_mask=jnp.asarray(bufs["active"]),
        ),
        objectives=base.objectives._replace(stage=jnp.asarray(stage)),
    )
    return prev_state, work_state, jnp.asarray(bufs["move_xy"])


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (17, 10)])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    ("with_obj_idx", "with_obj_mask", "invalid_s1"),
    [
        (True, True, False),
        (True, True, True),
        (False, False, False),
    ],
)
def test_waypoints_pallas_parity(
    shape: tuple[int, int],
    batched: bool,
    with_obj_idx: bool,
    with_obj_mask: bool,
    invalid_s1: bool,
) -> None:
    """Fused Pallas-Triton waypoint kernel matches pure-JAX reference across all branches and block boundaries."""
    batch, num_agents = shape
    if batch * num_agents > WAYPOINT_PALLAS_BLOCK_SIZE:
        assert batch * num_agents > WAYPOINT_PALLAS_BLOCK_SIZE
    tables = _build_waypoint_tables(
        batched_batch=batch if batched else None,
        with_obj_area_idx=with_obj_idx,
        with_obj_area_mask=with_obj_mask,
        invalid_stage1_obj_idx=invalid_s1,
    )
    assert supports_pallas_waypoints(tables)
    prev_state, work_state, move_xy = _build_waypoint_test_state(batch, num_agents)

    wp_reset = (
        (work_state.objectives.stage != prev_state.objectives.stage)[:, None]
        | (~work_state.agents.alive)
        | (work_state.agents.alive & (~prev_state.agents.alive))
    )
    moving_mask = (move_xy[..., 0] ** 2 + move_xy[..., 1] ** 2) > jnp.float32(0.05**2)

    ref = advance_waypoint_state(
        work_state.agents,
        tables,
        work_state.objectives.stage,
        reset_mask=wp_reset,
        prev_pos=prev_state.agents.pos,
        moving_mask=moving_mask,
        use_pallas=False,
    )
    got = advance_waypoint_state(
        work_state.agents,
        tables,
        work_state.objectives.stage,
        reset_mask=wp_reset,
        prev_pos=prev_state.agents.pos,
        moving_mask=moving_mask,
        use_pallas=True,
        pallas_interpret=_INTERPRET,
    )
    _assert_waypoint_parity(ref, got)

    # Also test without prev_pos / reset_mask / moving_mask.
    ref_simple = advance_waypoint_state(work_state.agents, tables, work_state.objectives.stage, use_pallas=False)
    got_simple = advance_waypoint_state(
        work_state.agents,
        tables,
        work_state.objectives.stage,
        use_pallas=True,
        pallas_interpret=_INTERPRET,
    )
    _assert_waypoint_parity(ref_simple, got_simple)


def test_waypoints_pallas_jit_and_step_wrapper() -> None:
    """``_update_step_waypoints`` and ``jax.jit`` work cleanly with Pallas waypoint dispatch."""
    tables = _build_waypoint_tables()
    prev_state, work_state, move_xy = _build_waypoint_test_state(15, 10)

    ref_state = _update_step_waypoints(prev_state, work_state, tables, move_xy=move_xy)
    jitted_pallas = jax.jit(
        lambda ag, st, pp: advance_waypoint_state(
            ag, tables, st, prev_pos=pp, use_pallas=True, pallas_interpret=_INTERPRET
        )
    )
    ref_wp = advance_waypoint_state(
        work_state.agents,
        tables,
        work_state.objectives.stage,
        prev_pos=prev_state.agents.pos,
        use_pallas=False,
    )
    got_wp = jitted_pallas(work_state.agents, work_state.objectives.stage, prev_state.agents.pos)
    _assert_waypoint_parity(ref_wp, got_wp)
    assert ref_state.agents.waypoint_area_idx.shape == (15, 10)


def _build_ballistics_bvh() -> SightBVH:
    """Build a SightBVH with two solid vertical walls:
    - Wall 1 at x = 250, y in [-50, 50], z in [0, 120] (blocks lane between x=100 and x=400 along y=0).
    - Wall 2 at x = 60, y in [180, 260], z in [0, 120] (barrel obstruction for agent at x=50 facing +x).
    """
    verts = np.asarray(
        [
            # Wall 1 (x=250, y in [-50, 50], z in [0, 120])
            [250.0, -50.0, 0.0],
            [250.0, 50.0, 0.0],
            [250.0, 50.0, 120.0],
            [250.0, -50.0, 120.0],
            # Wall 2 (x=60, y in [180, 260], z in [0, 120])
            [60.0, 180.0, 0.0],
            [60.0, 260.0, 0.0],
            [60.0, 260.0, 120.0],
            [60.0, 180.0, 120.0],
        ],
        dtype=np.float32,
    )
    faces = np.asarray(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
        ],
        dtype=np.int32,
    )
    return build_sight_bvh(verts, faces)


def _build_ballistics_tables(
    batch: int,
    num_agents: int,
    *,
    with_doors_breakables: bool = True,
    with_optional_fields: bool = True,
) -> tuple[SimStaticTables, BallisticsTables]:
    """Build multi-weapon BallisticsTables and SimStaticTables with SightBVH, doors, breakables, and spawn zones."""
    base_wt = default_ballistics_tables()
    # 3 weapons: 0=rifle (closed bolt, mag-fed), 1=shotgun (single-round loose reserve), 2=pistol (secondary)
    wt = base_wt._replace(
        clip_size=jnp.asarray([30, 8, 15], dtype=jnp.int16),
        fire_interval=jnp.asarray([0.085, 0.45, 0.15], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([2.0, 1.5, 1.4], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([2.6, 2.0, 1.8], dtype=jnp.float32),
        draw_time=jnp.asarray([0.55, 0.65, 0.35], dtype=jnp.float32),
        sights_time=jnp.asarray([0.25, 0.30, 0.18], dtype=jnp.float32),
        base_damage=jnp.asarray([60.0, 85.0, 40.0], dtype=jnp.float32),
        min_damage=jnp.asarray([25.0, 20.0, 15.0], dtype=jnp.float32),
        falloff_start=jnp.asarray([300.0, 150.0, 200.0], dtype=jnp.float32),
        falloff_end=jnp.asarray([2000.0, 1000.0, 1200.0], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 4.0, 0.7], [1.0, 2.5, 0.8], [1.0, 3.0, 0.65]], dtype=jnp.float32),
        penetration_power=jnp.asarray([120.0, 60.0, 40.0], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([1.4, 3.0, 0.9], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.6, 1.2, 0.4], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([6.0, 5.0, 8.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.002, 0.015, 0.003], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0005, 0.005, 0.001], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.01, 0.02, 0.008], dtype=jnp.float32),
        spread_recover_rate=jnp.asarray([0.08, 0.06, 0.10], dtype=jnp.float32),
        suppression_increment=jnp.asarray([35.0, 45.0, 20.0], dtype=jnp.float32),
        armour_loss=jnp.asarray(50.0, dtype=jnp.float32),
        armour_hitgroup_mult=jnp.asarray([0.75, 1.0, 0.9], dtype=jnp.float32),
        armour_pen_damage_scale=jnp.asarray(0.85, dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(0.25, dtype=jnp.float32),
        slot_weapon_id=jnp.asarray([0, 2], dtype=jnp.int32) if with_optional_fields else None,
        agent_armour_loss=(
            jnp.asarray(
                np.tile(np.linspace(0.0, 100.0, num_agents, dtype=np.float32), (batch, 1)),
                dtype=jnp.float32,
            )
            if with_optional_fields
            else None
        ),
        defender_damage_scale=jnp.asarray(0.8, dtype=jnp.float32) if with_optional_fields else None,
        defender_spread_scale=jnp.asarray(1.25, dtype=jnp.float32) if with_optional_fields else None,
        closed_bolt=jnp.asarray([True, False, True], dtype=jnp.bool_),
        single_round=jnp.asarray([False, True, False], dtype=jnp.bool_),
        friendly_fire_spawn_scale=jnp.asarray(0.0, dtype=jnp.float32),
        can_reload_crawl=jnp.asarray([False, True, True], dtype=jnp.bool_),
        can_reload_sprint=jnp.asarray([True, False, True], dtype=jnp.bool_),
        can_reload_jump=jnp.asarray([False, False, True], dtype=jnp.bool_),
        recoil_aim_punch=jnp.asarray([0.55, 0.4, 0.5], dtype=jnp.float32) if with_optional_fields else None,
        recoil_base_scale=jnp.asarray([1.0, 1.2, 0.9], dtype=jnp.float32),
        recoil_move_scale=jnp.asarray([1.6, 1.8, 1.3], dtype=jnp.float32),
        recoil_stand_scale=jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float32),
        recoil_crouch_scale=jnp.asarray([0.75, 0.8, 0.7], dtype=jnp.float32),
        recoil_prone_scale=jnp.asarray([0.4, 0.5, 0.4], dtype=jnp.float32),
        recoil_max_scale=jnp.asarray([2.0, 2.5, 1.8], dtype=jnp.float32),
        recoil_bipod_scale=jnp.asarray([0.35, 0.5, 0.35], dtype=jnp.float32),
        melee_damage=jnp.asarray(60.0, dtype=jnp.float32) if with_optional_fields else None,
        melee_behind_bonus=jnp.asarray(200.0, dtype=jnp.float32) if with_optional_fields else None,
        melee_range=jnp.asarray(75.0, dtype=jnp.float32) if with_optional_fields else None,
        has_melee=jnp.asarray(True, dtype=jnp.bool_) if with_optional_fields else None,
    )

    door_bounds = (
        jnp.asarray(
            [
                [175.0, 90.0, 0.0, 185.0, 130.0, 100.0],  # door 0 on y=110 lane
                [495.0, 90.0, 0.0, 505.0, 130.0, 100.0],  # door 1
            ],
            dtype=jnp.float32,
        )
        if with_doors_breakables
        else None
    )
    brk_bounds = (
        jnp.asarray(
            [
                [195.0, 90.0, 0.0, 215.0, 130.0, 100.0],  # breakable 0: crate on y=110 lane
                [215.0, 390.0, 0.0, 225.0, 430.0, 100.0],  # breakable 1: glass on y=410 lane
            ],
            dtype=jnp.float32,
        )
        if with_doors_breakables
        else None
    )
    brk_kind = jnp.asarray([BREAKABLE_CRATE, BREAKABLE_WINDOW], dtype=jnp.int8) if with_doors_breakables else None
    spawn_zones = jnp.asarray(
        [[[0.0, 500.0, 0.0], [800.0, 500.0, 0.0]]],
        dtype=jnp.float32,
    )

    tables = SimStaticTables(
        area_centers=jnp.zeros((4, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((4, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((4, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((4,), dtype=jnp.int32),
        edge_dst=jnp.zeros((4,), dtype=jnp.int32),
        edge_flags=jnp.zeros((4,), dtype=jnp.int16),
        walk_next=jnp.zeros((4, 4), dtype=jnp.int32),
        walk_dist=jnp.zeros((4, 4), dtype=jnp.float32),
        num_areas=jnp.int32(4),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(2 if with_doors_breakables else 0),
        num_breakables=jnp.int32(2 if with_doors_breakables else 0),
        sight_bvh=_build_ballistics_bvh(),
        weapon_tables=wt,
        door_bounds=door_bounds,
        breakable_bounds=brk_bounds,
        breakable_kind=brk_kind,
        spawn_zones=spawn_zones,
    )
    return tables, wt


def _populate_ballistics_lane(bufs: dict[str, np.ndarray], b: int, *, num_agents: int) -> None:
    """Populate one batch lane of combat buffers covering firing, reload, switch, melee, and obstacles."""
    bufs["door_open"][b, 0] = b % 2 == 1
    bufs["pos"][b, 0], bufs["vel"][b, 0] = [100.0, 110.0, 0.0], [90.0, 0.0, 0.0]
    bufs["fire"][b, 0], bufs["sights_act"][b, 0], bufs["sights_up"][b, 0], bufs["bipod"][b, 0] = (
        True,
        True,
        0.5,
        b % 2 == 1,
    )
    bufs["pos"][b, 1], bufs["fire"][b, 1] = [100.0, 0.0, 0.0], True
    bufs["pos"][b, 2], bufs["fire"][b, 2] = [50.0, 220.0, 0.0], True
    # Agent 3 (Security): knife melee strike completing windup against enemy agent 7.
    bufs["pos"][b, 3], bufs["slot"][b, 3], bufs["swing_t"][b, 3] = [100.0, 310.0, 0.0], WEAPON_SLOT_KNIFE, 0.05
    bufs["stance"][b, 3] = STANCE_CROUCH if (b % 2 == 0) else STANCE_STAND

    bufs["pos"][b, 4] = [0.0, 500.0, 0.0]
    if b % 3 == 0:
        bufs["clip"][b, 4], bufs["rel_kind"][b, 4], bufs["rel_timer"][b, 4] = 5, RELOAD_TACTICAL, 0.05
    elif b % 3 == 1:
        bufs["wid"][b, 4], bufs["clip"][b, 4], bufs["res"][b, 4] = 1, 0, 12
        bufs["rel_kind"][b, 4], bufs["rel_timer"][b, 4] = RELOAD_DRY, 0.05
    else:
        bufs["switch_slot"][b, 4] = 1

    bufs["team"][b, 5:] = TEAM_INSURGENT
    bufs["pos"][b, 5], bufs["yaw"][b, 5] = [300.0, 110.0, 0.0], 180.0
    bufs["stance"][b, 5] = STANCE_CROUCH if (b % 2 == 0) else STANCE_STAND
    bufs["sights_up"][b, 5], bufs["lean"][b, 5], bufs["lean_off"][b, 5] = 1.0, 0.8, [10.0, -2.0, 6.0]
    bufs["health"][b, 5] = 20.0 if (b % 2 == 0) else 100.0
    bufs["rec_p"][b, 5], bufs["rec_y"][b, 5], bufs["fire"][b, 5] = 1.5, -0.8, True

    if num_agents > 6:
        bufs["pos"][b, 6], bufs["yaw"][b, 6] = [400.0, 0.0, 0.0], 180.0
    if num_agents > 7:
        bufs["pos"][b, 7], bufs["yaw"][b, 7] = [160.0, 310.0, 0.0], (0.0 if (b % 2 == 0) else 180.0)
    if num_agents > 8:
        bufs["pos"][b, 8], bufs["yaw"][b, 8], bufs["stance"][b, 8] = [280.0, 130.0, 0.0], 180.0, STANCE_PRONE
        if b % 2 == 1:
            bufs["pos"][b, 8], bufs["yaw"][b, 8], bufs["fire"][b, 8] = [150.0, 410.0, 0.0], 0.0, True
    if num_agents > 9:
        bufs["team"][b, 9] = TEAM_SECURITY
        bufs["pos"][b, 9] = [140.0, 110.0, 0.0] if (b % 2 == 0) else [30.0, 500.0, 0.0]
        if b % 4 == 3:
            bufs["alive"][b, 9], bufs["active"][b, 9] = False, False


def _build_ballistics_scenario(
    batch: int,
    num_agents: int,
) -> tuple[SimState, CombatAction, SimConfig, jax.Array]:
    """Build rich multi-agent combat state covering shooting, reloads, switches, melee, suppression, and obstacles."""
    caps = BucketCaps(agents=num_agents, doors=2, breakables=2)
    config = SimConfig(caps=caps, dt=0.1, enable_sights=True, enable_bipod=True, enable_weapon_lowering=True)
    state = init_empty_state(jax.random.PRNGKey(99), batch, caps)

    spare_mags = np.zeros((batch, num_agents, 8), dtype=np.int16)
    spare_mags[:, :, 0], spare_mags[:, :, 1], spare_mags[:, :, 2] = 30, 20, 30
    other_mags = np.zeros((batch, num_agents, 8), dtype=np.int16)
    other_mags[:, :, 0] = 15
    bufs: dict[str, np.ndarray] = {
        "pos": np.zeros((batch, num_agents, 3), dtype=np.float32),
        "vel": np.zeros((batch, num_agents, 3), dtype=np.float32),
        "yaw": np.zeros((batch, num_agents), dtype=np.float32),
        "pitch": np.zeros((batch, num_agents), dtype=np.float32),
        "health": np.full((batch, num_agents), 100.0, dtype=np.float32),
        "stance": np.full((batch, num_agents), STANCE_STAND, dtype=np.int8),
        "team": np.full((batch, num_agents), TEAM_SECURITY, dtype=np.int8),
        "alive": np.ones((batch, num_agents), dtype=np.bool_),
        "active": np.ones((batch, num_agents), dtype=np.bool_),
        "lean": np.zeros((batch, num_agents), dtype=np.float32),
        "lean_off": np.zeros((batch, num_agents, 3), dtype=np.float32),
        "slot": np.zeros((batch, num_agents), dtype=np.int8),
        "wid": np.zeros((batch, num_agents), dtype=np.int32),
        "clip": np.full((batch, num_agents), 30, dtype=np.int16),
        "res": np.full((batch, num_agents), 90, dtype=np.int16),
        "rel_timer": np.zeros((batch, num_agents), dtype=np.float32),
        "rel_kind": np.full((batch, num_agents), RELOAD_NONE, dtype=np.int8),
        "sights_up": np.zeros((batch, num_agents), dtype=np.float32),
        "bipod": np.zeros((batch, num_agents), dtype=np.bool_),
        "swing_t": np.zeros((batch, num_agents), dtype=np.float32),
        "rec_p": np.zeros((batch, num_agents), dtype=np.float32),
        "rec_y": np.zeros((batch, num_agents), dtype=np.float32),
        "fire": np.zeros((batch, num_agents), dtype=np.bool_),
        "switch_slot": np.full((batch, num_agents), -1, dtype=np.int8),
        "sights_act": np.zeros((batch, num_agents), dtype=np.bool_),
        "door_open": np.zeros((batch, 2), dtype=np.bool_),
    }
    for b in range(batch):
        _populate_ballistics_lane(bufs, b, num_agents=num_agents)

    new_weapon = state.agents.weapon._replace(
        slot=jnp.asarray(bufs["slot"]),
        weapon_id=jnp.asarray(bufs["wid"]),
        ammo_in_clip=jnp.asarray(bufs["clip"]),
        ammo_reserve=jnp.asarray(bufs["res"]),
        spare_mags=jnp.asarray(spare_mags),
        reload_timer=jnp.asarray(bufs["rel_timer"]),
        reload_kind=jnp.asarray(bufs["rel_kind"]),
        other_slot_weapon_id=jnp.full((batch, num_agents), 2, dtype=jnp.int32),
        other_slot_clip=jnp.full((batch, num_agents), 15, dtype=jnp.int16),
        other_slot_reserve=jnp.full((batch, num_agents), 45, dtype=jnp.int16),
        other_slot_spare_mags=jnp.asarray(other_mags),
        sights_up=jnp.asarray(bufs["sights_up"]),
        bipod_deployed=jnp.asarray(bufs["bipod"]),
        swing_timer=jnp.asarray(bufs["swing_t"]),
        melee_cooldown=jnp.zeros((batch, num_agents), dtype=jnp.float32),
        recoil_pitch=jnp.asarray(bufs["rec_p"]),
        recoil_yaw=jnp.asarray(bufs["rec_y"]),
    )
    new_agents = state.agents._replace(
        pos=jnp.asarray(bufs["pos"]),
        vel=jnp.asarray(bufs["vel"]),
        yaw=jnp.asarray(bufs["yaw"]),
        pitch=jnp.asarray(bufs["pitch"]),
        health=jnp.asarray(bufs["health"]),
        stance=jnp.asarray(bufs["stance"]),
        team=jnp.asarray(bufs["team"]),
        alive=jnp.asarray(bufs["alive"]),
        active_mask=jnp.asarray(bufs["active"]),
        on_ground=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        motor=state.agents.motor._replace(lean=jnp.asarray(bufs["lean"]), lean_offsets=jnp.asarray(bufs["lean_off"])),
        weapon=new_weapon,
    )
    new_world = state.world._replace(
        door_open=jnp.asarray(bufs["door_open"]),
        breakable_hp=jnp.full((batch, 2), 100.0, dtype=jnp.float32),
    )
    action = CombatAction(
        fire=jnp.asarray(bufs["fire"]),
        reload=jnp.zeros((batch, num_agents), dtype=jnp.bool_),
        switch_slot=jnp.asarray(bufs["switch_slot"]),
        sights_up=jnp.asarray(bufs["sights_act"]),
        aim_group=jnp.zeros((batch, num_agents), dtype=jnp.int8),
    )
    return state._replace(agents=new_agents, world=new_world), action, config, jnp.zeros((batch, num_agents), jnp.bool_)


@pytest.mark.parametrize("shape", [(2, 6), (14, 10)])
@pytest.mark.parametrize("with_doors_breakables", [True, False])
@pytest.mark.parametrize("with_optional_fields", [True, False])
def test_ballistics_pallas_parity(
    shape: tuple[int, int],
    with_doors_breakables: bool,
    with_optional_fields: bool,
) -> None:
    """Fused Pallas-Triton ballistics kernels match pure-JAX reference across all combat paths."""
    batch, num_agents = shape
    if batch * num_agents > BALLISTICS_PALLAS_BLOCK_SIZE:
        assert batch * num_agents > BALLISTICS_PALLAS_BLOCK_SIZE
    tables, _ = _build_ballistics_tables(
        batch,
        num_agents,
        with_doors_breakables=with_doors_breakables,
        with_optional_fields=with_optional_fields,
    )
    assert supports_pallas_ballistics(tables)
    state, action, config, will_start_throw = _build_ballistics_scenario(batch, num_agents)
    key = jax.random.PRNGKey(2027)

    ref = step_ballistics(
        key,
        state.agents,
        state.perception,
        action,
        tables,
        config,
        world=state.world,
        stage_idx=state.objectives.stage,
        will_start_throw=will_start_throw,
        use_pallas=False,
    )
    got = step_ballistics(
        key,
        state.agents,
        state.perception,
        action,
        tables,
        config,
        world=state.world,
        stage_idx=state.objectives.stage,
        will_start_throw=will_start_throw,
        use_pallas=True,
        pallas_interpret=_INTERPRET,
    )
    _assert_combat_parity(ref, got)
    # Sanity-check that the scenario actually exercised hits, kills, melee, and suppression.
    assert bool(jnp.any(ref.fired))
    assert float(jnp.sum(ref.damage_taken)) > 0.0
    if num_agents >= 8:
        assert int(jnp.sum(ref.kills)) > 0
    if with_doors_breakables:
        assert ref.breakable_damage is not None
        assert float(jnp.sum(ref.breakable_damage)) > 0.0


def test_ballistics_pallas_multi_tick_scan_parity() -> None:
    """Multi-tick ``jax.lax.scan`` rollout under ``jax.jit`` matches pure-JAX reference."""
    batch, num_agents = 8, 10
    tables, _ = _build_ballistics_tables(batch, num_agents, with_doors_breakables=True, with_optional_fields=True)
    state, action, config, will_start_throw = _build_ballistics_scenario(batch, num_agents)

    def _run(use_pallas: bool) -> CombatStepOut:
        def _body(carry: Any, tick_key: jax.Array) -> tuple[Any, CombatStepOut]:
            ag = carry
            out = step_ballistics(
                tick_key,
                ag,
                state.perception,
                action,
                tables,
                config,
                world=state.world,
                stage_idx=state.objectives.stage,
                will_start_throw=will_start_throw,
                use_pallas=use_pallas,
                pallas_interpret=_INTERPRET if use_pallas else False,
            )
            return out.agents, out

        keys = jax.random.split(jax.random.PRNGKey(42), 5)
        _, outs = jax.lax.scan(_body, state.agents, keys)
        return outs

    ref_outs = jax.jit(_run, static_argnums=(0,))(False)
    got_outs = jax.jit(_run, static_argnums=(0,))(True)
    _assert_combat_parity(ref_outs, got_outs, atol=2e-5)


def test_ballistics_pallas_knife_windup_and_fallback_errors() -> None:
    """Verify knife windup start/completion and strict erroring when Pallas is forced without SightBVH."""
    batch, num_agents = 2, 6
    tables, _ = _build_ballistics_tables(batch, num_agents, with_doors_breakables=False, with_optional_fields=True)
    state, action, config, _ = _build_ballistics_scenario(batch, num_agents)
    # Set agent 3 to start a fresh knife swing (swing_timer=0, fire=True, slot=KNIFE).
    agents = state.agents._replace(
        weapon=state.agents.weapon._replace(
            slot=state.agents.weapon.slot.at[:, 3].set(jnp.int8(WEAPON_SLOT_KNIFE)),
            swing_timer=jnp.zeros((batch, num_agents), dtype=jnp.float32),
        )
    )
    act = action._replace(fire=action.fire.at[:, 3].set(True))
    key = jax.random.PRNGKey(77)

    ref = step_ballistics(key, agents, state.perception, act, tables, config, use_pallas=False)
    got = step_ballistics(
        key, agents, state.perception, act, tables, config, use_pallas=True, pallas_interpret=_INTERPRET
    )
    _assert_combat_parity(ref, got)
    np.testing.assert_allclose(np.asarray(got.agents.weapon.swing_timer[:, 3]), KNIFE_WINDUP_SECONDS, atol=1e-6)

    # Without SightBVH: use_pallas=None falls back gracefully, use_pallas=True raises ValueError.
    no_bvh_tables = tables._replace(sight_bvh=None)
    assert not supports_pallas_ballistics(no_bvh_tables)
    fb = step_ballistics(key, agents, state.perception, act, no_bvh_tables, config, use_pallas=None)
    assert fb.fired.shape == (batch, num_agents)
    with pytest.raises(ValueError, match="sight_bvh"):
        step_ballistics(
            key, agents, state.perception, act, no_bvh_tables, config, use_pallas=True, pallas_interpret=True
        )
