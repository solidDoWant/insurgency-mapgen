"""Parity tests comparing Pallas-Triton ``step_perception`` against the pure-JAX reference."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.ballistics import default_ballistics_tables
from mapgen.sim.core.bvh import (
    SightBVH,
    build_sight_bvh,
    bvh_indexed_pairs_blocked_pallas,
    bvh_segments_blocked,
)
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    BREAKABLE_WINDOW,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    WEAPON_SLOT_PRIMARY,
    AgentState,
    BucketCaps,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    init_empty_state,
    init_gear_state,
)


def _assert_perception_parity(pallas_out: PerceptionState, ref_out: PerceptionState, *, atol: float = 1e-5) -> None:
    """Assert every PerceptionState leaf matches between Pallas and pure-JAX reference."""
    np.testing.assert_array_equal(np.asarray(pallas_out.sight_matrix), np.asarray(ref_out.sight_matrix))
    np.testing.assert_array_equal(np.asarray(pallas_out.held_look_ok), np.asarray(ref_out.held_look_ok))
    np.testing.assert_array_equal(np.asarray(pallas_out.held_look_ttl), np.asarray(ref_out.held_look_ttl))
    np.testing.assert_allclose(np.asarray(pallas_out.last_seen_pos), np.asarray(ref_out.last_seen_pos), atol=atol)
    np.testing.assert_array_equal(np.asarray(pallas_out.last_seen_tick), np.asarray(ref_out.last_seen_tick))
    np.testing.assert_allclose(np.asarray(pallas_out.ray_ring), np.asarray(ref_out.ray_ring), atol=atol)
    np.testing.assert_array_equal(np.asarray(pallas_out.blind_ticks), np.asarray(ref_out.blind_ticks))
    np.testing.assert_array_equal(np.asarray(pallas_out.deaf_ticks), np.asarray(ref_out.deaf_ticks))
    np.testing.assert_allclose(np.asarray(pallas_out.suppression), np.asarray(ref_out.suppression), atol=atol)
    np.testing.assert_allclose(
        np.asarray(pallas_out.suppression_hold_timer), np.asarray(ref_out.suppression_hold_timer), atol=atol
    )
    np.testing.assert_allclose(
        np.asarray(pallas_out.deaf_hearing_scale), np.asarray(ref_out.deaf_hearing_scale), atol=atol
    )


def _box_mesh(bounds: tuple[float, float, float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0, x1, y1, z1 = bounds
    verts = np.asarray(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _build_bvh() -> SightBVH:
    v, f = _box_mesh((140.0, -40.0, 0.0, 160.0, 40.0, 120.0))
    return build_sight_bvh(v, f)


def _make_tables_for_scenario(
    rng: np.random.Generator,
    *,
    batch: int,
    area_cap: int,
    sight_mode: str,
    batched_solids: bool,
    with_bvh: bool,
    with_area_light: bool,
) -> SimStaticTables:
    base_doors = np.asarray(
        [
            [-20.0, -20.0, 0.0, 20.0, 20.0, 100.0],
            [40.0, -80.0, 0.0, 60.0, 80.0, 110.0],
            [-90.0, 10.0, 0.0, -70.0, 120.0, 100.0],
            [180.0, -120.0, 0.0, 210.0, 120.0, 110.0],
        ],
        dtype=np.float32,
    )
    base_brks = np.asarray(
        [
            [-30.0, -110.0, 0.0, 30.0, -60.0, 90.0],
            [80.0, 60.0, 0.0, 130.0, 110.0, 90.0],
            [0.0, -10.0, 0.0, 10.0, 10.0, 90.0],  # glass window (does not block sight!)
            [100.0, -50.0, 0.0, 140.0, 50.0, 100.0],
        ],
        dtype=np.float32,
    )
    brk_kind = np.asarray([BREAKABLE_CRATE, BREAKABLE_CRATE, BREAKABLE_WINDOW, BREAKABLE_CRATE], dtype=np.int8)
    door_bounds = (
        jnp.broadcast_to(jnp.asarray(base_doors)[None, :, :], (batch, 4, 6))
        if batched_solids
        else jnp.asarray(base_doors)
    )
    brk_bounds = (
        jnp.broadcast_to(jnp.asarray(base_brks)[None, :, :], (batch, 4, 6))
        if batched_solids
        else jnp.asarray(base_brks)
    )
    area_rects = rng.uniform([-250.0, -250.0], [50.0, 50.0], size=(area_cap, 2)).astype(np.float32)
    area_rects_full = np.concatenate([area_rects, area_rects + 200.0], axis=-1).astype(np.float32)
    if sight_mode == "none":
        sight_table: jax.Array | None = None
    elif sight_mode == "2d":
        sight_table = jnp.asarray(rng.random((area_cap, area_cap)) > 0.25)
    elif sight_mode == "3d":
        sight_table = jnp.asarray(rng.random((batch, area_cap, area_cap)) > 0.25)
    elif sight_mode == "4d":
        sight_table = jnp.asarray(rng.random((area_cap, area_cap, 4, 4)) > 0.25)
    elif sight_mode == "5d":
        sight_table = jnp.asarray(rng.random((batch, area_cap, area_cap, 4, 4)) > 0.25)
        area_rects_full = np.broadcast_to(area_rects_full[None, :, :], (batch, area_cap, 4)).copy()
    else:
        raise ValueError(sight_mode)

    area_light = jnp.asarray(rng.uniform(40.0, 320.0, size=(area_cap,)), dtype=jnp.float32) if with_area_light else None
    return SimStaticTables(
        area_centers=jnp.zeros((area_cap, 3), dtype=jnp.float32),
        area_rects=jnp.asarray(area_rects_full),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((64,), dtype=jnp.int32),
        edge_dst=jnp.zeros((64,), dtype=jnp.int32),
        edge_flags=jnp.zeros((64,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(area_cap),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(4),
        num_breakables=jnp.int32(4),
        sight_table=sight_table,
        weapon_tables=default_ballistics_tables(),
        sight_bvh=_build_bvh() if with_bvh else None,
        door_bounds=door_bounds,
        breakable_bounds=brk_bounds,
        breakable_kind=jnp.asarray(brk_kind),
        area_light=area_light,
    )


def _make_world_for_scenario(
    rng: np.random.Generator,
    base_world: WorldDynamicState,
    batch: int,
) -> WorldDynamicState:
    smoke_pos = rng.uniform([-100.0, -100.0, 0.0], [200.0, 100.0, 80.0], size=(batch, 4, 3)).astype(np.float32)
    smoke_active = np.zeros((batch, 4), dtype=np.bool_)
    smoke_ttl = np.zeros((batch, 4), dtype=np.int16)
    smoke_active[0, 0], smoke_ttl[0, 0] = True, 120
    smoke_active[0, 2], smoke_ttl[0, 2] = True, 10
    if batch > 2:
        smoke_active[2, 1], smoke_ttl[2, 1] = True, 80

    fire_pos = rng.uniform([-100.0, -100.0, 0.0], [200.0, 100.0, 30.0], size=(batch, 4, 3)).astype(np.float32)
    fire_active = np.zeros((batch, 4), dtype=np.bool_)
    fire_ttl = np.zeros((batch, 4), dtype=np.int16)
    fire_active[0, 1], fire_ttl[0, 1] = True, 60
    if batch > 2:
        fire_active[2, 0], fire_ttl[2, 0] = True, 45

    door_open = np.zeros((batch, 4), dtype=np.bool_)
    door_open[:, 0] = True
    if batch > 1:
        door_open[1, :] = True
    breakable_hp = np.asarray([[100.0, 0.0, 20.0, 100.0]] * batch, dtype=np.float32)
    if batch > 1:
        breakable_hp[1, :] = 0.0

    return base_world._replace(
        smoke_pos=jnp.asarray(smoke_pos),
        smoke_active=jnp.asarray(smoke_active),
        smoke_ttl=jnp.asarray(smoke_ttl),
        fire_pos=jnp.asarray(fire_pos),
        fire_active=jnp.asarray(fire_active),
        fire_ttl=jnp.asarray(fire_ttl),
        door_open=jnp.asarray(door_open),
        breakable_hp=jnp.asarray(breakable_hp),
    )


def _make_rich_scenario(
    *,
    batch: int = 3,
    num_agents: int = 7,
    area_cap: int = 16,
    sight_mode: str = "2d",
    batched_solids: bool = False,
    with_bvh: bool = False,
    with_area_light: bool = True,
    seed: int = 17,
) -> tuple[AgentState, PerceptionState, WorldDynamicState, SimStaticTables, BucketCaps]:
    rng = np.random.default_rng(seed)
    caps = BucketCaps(areas=area_cap, agents=num_agents, rays=16, smoke=4, fire=4, doors=4, breakables=4)
    state = init_empty_state(jax.random.PRNGKey(seed), batch, caps)

    pos = rng.uniform([-250.0, -250.0, 0.0], [350.0, 250.0, 40.0], size=(batch, num_agents, 3)).astype(np.float32)
    yaw = rng.uniform(-180.0, 180.0, size=(batch, num_agents)).astype(np.float32)
    pitch = rng.uniform(-25.0, 25.0, size=(batch, num_agents)).astype(np.float32)
    alive = rng.random((batch, num_agents)) > 0.2
    alive[:, 1:3] = True
    active = rng.random((batch, num_agents)) > 0.1
    active[:, 1:3] = True
    team = np.where(np.arange(num_agents)[None, :] < num_agents // 2, TEAM_SECURITY, TEAM_INSURGENT).astype(np.int8)
    team = np.broadcast_to(team, (batch, num_agents)).copy()
    stance = rng.choice(
        np.asarray([STANCE_STAND, STANCE_CROUCH, STANCE_PRONE], dtype=np.int8), size=(batch, num_agents)
    )
    area_idx = rng.integers(-1, area_cap + 1, size=(batch, num_agents), dtype=np.int32)
    if num_agents > 2:
        area_idx[:, 1], area_idx[:, 2] = 1, 2
    eye_h = np.where(rng.random((batch, num_agents)) > 0.5, 58.0, 0.0).astype(np.float32)
    lean = rng.uniform(-15.0, 15.0, size=(batch, num_agents, 2)).astype(np.float32)
    fire_cd = np.where(rng.random((batch, num_agents)) > 0.65, 0.1, 0.0).astype(np.float32)
    suppressed_w = rng.random((batch, num_agents)) > 0.5
    slot = np.where(rng.random((batch, num_agents)) > 0.8, WEAPON_SLOT_KNIFE, WEAPON_SLOT_PRIMARY).astype(np.int8)

    agents = state.agents._replace(
        pos=jnp.asarray(pos),
        yaw=jnp.asarray(yaw),
        pitch=jnp.asarray(pitch),
        alive=jnp.asarray(alive),
        active_mask=jnp.asarray(active),
        team=jnp.asarray(team),
        stance=jnp.asarray(stance),
        area_idx=jnp.asarray(area_idx),
        motor=state.agents.motor._replace(eye_height=jnp.asarray(eye_h), lean_offsets=jnp.asarray(lean)),
        weapon=state.agents.weapon._replace(
            fire_cooldown=jnp.asarray(fire_cd),
            suppressed_weapon=jnp.asarray(suppressed_w),
            slot=jnp.asarray(slot),
        ),
    )
    perception = state.perception._replace(
        held_look_ok=jnp.asarray(rng.random((batch, num_agents, num_agents)) > 0.5),
        held_look_ttl=jnp.asarray(rng.integers(0, 6, size=(batch, num_agents, num_agents), dtype=np.int16)),
        blind_ticks=jnp.asarray(rng.integers(0, 12, size=(batch, num_agents), dtype=np.int16)),
        deaf_ticks=jnp.asarray(rng.integers(0, 12, size=(batch, num_agents), dtype=np.int16)),
        suppression=jnp.asarray(rng.uniform(0.0, 1.0, size=(batch, num_agents)).astype(np.float32)),
        suppression_hold_timer=jnp.asarray(rng.uniform(0.0, 0.5, size=(batch, num_agents)).astype(np.float32)),
        deaf_hearing_scale=jnp.asarray(rng.uniform(0.0, 0.8, size=(batch, num_agents)).astype(np.float32)),
    )
    world = _make_world_for_scenario(rng, state.world, batch)
    tables = _make_tables_for_scenario(
        rng,
        batch=batch,
        area_cap=area_cap,
        sight_mode=sight_mode,
        batched_solids=batched_solids,
        with_bvh=with_bvh,
        with_area_light=with_area_light,
    )
    return agents, perception, world, tables, caps


@pytest.mark.parametrize("sight_mode", ["none", "2d", "3d", "4d", "5d"])
@pytest.mark.parametrize("batched_solids", [False, True])
def test_pallas_perception_mode_a_all_sight_tables_and_solids_parity(
    sight_mode: str,
    batched_solids: bool,
) -> None:
    """Verify Mode A (gear=None) across all sight_table shapes, smoke, fire, doors, crates, and area light."""
    agents, perception, world, tables, caps = _make_rich_scenario(
        batch=3,
        num_agents=7,
        sight_mode=sight_mode,
        batched_solids=batched_solids,
        with_bvh=(sight_mode == "2d"),
        with_area_light=True,
    )
    key = jax.random.PRNGKey(101)
    tick = jnp.asarray([10, 20, 30], dtype=jnp.int32)
    use_interpret = not pallas_triton_available()

    for enable_low_light in (False, True):
        config = SimConfig(
            caps=caps,
            enable_rays=False,
            enable_low_light=enable_low_light,
            enable_glare=False,
        )
        out_pallas = jax.jit(
            lambda k, a, p, w, t, c=config: step_perception(
                k, a, p, w, tables, c, tick=t, gear=None, use_pallas=True, pallas_interpret=use_interpret
            )
        )(key, agents, perception, world, tick)
        out_ref = jax.jit(
            lambda k, a, p, w, t, c=config: step_perception(k, a, p, w, tables, c, tick=t, gear=None, use_pallas=False)
        )(key, agents, perception, world, tick)
        _assert_perception_parity(out_pallas, out_ref)


@pytest.mark.parametrize("is_night_map", [False, True])
@pytest.mark.parametrize(
    ("enable_low_light", "enable_glare"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_pallas_perception_mode_b_gear_lighting_glare_and_night_parity(
    is_night_map: bool,
    enable_low_light: bool,
    enable_glare: bool,
) -> None:
    """Verify Mode B (gear active: flashlights, lasers, NVG, glare, night map) matches pure-JAX reference."""
    agents, perception, world, tables, caps = _make_rich_scenario(
        batch=3,
        num_agents=8,
        sight_mode="2d",
        with_bvh=True,
        with_area_light=True,
        seed=42,
    )
    rng = np.random.default_rng(77)
    # Lane 0: mixed flashlights, lasers, NVGs.
    # Lane 1: all lights OFF (tests block-level lighting/glare early-out!).
    # Lane 2: multiple flashlights ON (tests splash-ball + multi-light glare product).
    light_on = np.zeros((3, 8), dtype=np.bool_)
    laser_on = np.zeros((3, 8), dtype=np.bool_)
    nvg_on = np.zeros((3, 8), dtype=np.bool_)
    light_on[0] = rng.random(8) > 0.55
    laser_on[0] = rng.random(8) > 0.65
    nvg_on[0] = rng.random(8) > 0.65
    laser_on[1, 2] = True
    nvg_on[1, 1] = True
    light_on[2, [0, 2, 5]] = True
    nvg_on[2, 3] = True
    gear = init_gear_state(3, caps)._replace(
        light_on=jnp.asarray(light_on),
        laser_on=jnp.asarray(laser_on),
        nvg_on=jnp.asarray(nvg_on),
    )

    config = SimConfig(
        caps=caps,
        enable_rays=False,
        is_night_map=is_night_map,
        enable_low_light=enable_low_light,
        enable_glare=enable_glare,
    )
    key = jax.random.PRNGKey(202)
    tick = jnp.asarray([5, 15, 25], dtype=jnp.int32)
    use_interpret = not pallas_triton_available()

    out_pallas = jax.jit(
        lambda k, a, p, w, t, g: step_perception(
            k, a, p, w, tables, config, tick=t, gear=g, use_pallas=True, pallas_interpret=use_interpret
        )
    )(key, agents, perception, world, tick, gear)
    out_ref = jax.jit(
        lambda k, a, p, w, t, g: step_perception(k, a, p, w, tables, config, tick=t, gear=g, use_pallas=False)
    )(key, agents, perception, world, tick, gear)
    _assert_perception_parity(out_pallas, out_ref)


def test_pallas_perception_multi_tick_scan_and_held_look_decay_parity() -> None:
    """Verify multi-tick scan parity including held_look_ttl countdown, redraws, and sight memory."""
    agents, perception, world, tables, caps = _make_rich_scenario(
        batch=4,
        num_agents=10,
        sight_mode="2d",
        with_bvh=True,
        with_area_light=True,
        seed=99,
    )
    gear = init_gear_state(4, caps)
    gear = gear._replace(
        light_on=gear.light_on.at[0, 1].set(True).at[2, 3].set(True),
        laser_on=gear.laser_on.at[1, 2].set(True),
        nvg_on=gear.nvg_on.at[3, 0].set(True),
    )
    config = SimConfig(
        caps=caps,
        enable_rays=False,
        enable_low_light=True,
        enable_glare=True,
    )
    use_interpret = not pallas_triton_available()

    def _run_scan(*, use_pallas: bool) -> PerceptionState:
        def body(
            carry: tuple[jax.Array, PerceptionState, jax.Array], _: None
        ) -> tuple[tuple[jax.Array, PerceptionState, jax.Array], None]:
            k, perc, t = carry
            k_step, k_next = jax.random.split(k)
            next_perc = step_perception(
                k_step,
                agents,
                perc,
                world,
                tables,
                config,
                tick=t,
                gear=gear,
                use_pallas=use_pallas,
                pallas_interpret=use_interpret and use_pallas,
            )
            return (k_next, next_perc, t + jnp.int32(1)), None

        (_, final_perc, _), _ = jax.lax.scan(
            body,
            (jax.random.PRNGKey(303), perception, jnp.zeros((4,), dtype=jnp.int32)),
            xs=None,
            length=8,
        )
        return final_perc

    out_pallas = jax.jit(lambda: _run_scan(use_pallas=True))()
    out_ref = jax.jit(lambda: _run_scan(use_pallas=False))()
    _assert_perception_parity(out_pallas, out_ref)


def test_pallas_perception_empty_obscurants_and_no_solids_parity() -> None:
    """Verify fast path when tables have no doors/breakables and world has no active smoke/fire."""
    agents, perception, world, tables, caps = _make_rich_scenario(
        batch=2,
        num_agents=6,
        sight_mode="2d",
        with_bvh=False,
        with_area_light=False,
        seed=55,
    )
    world_clean = world._replace(
        smoke_active=jnp.zeros_like(world.smoke_active),
        fire_active=jnp.zeros_like(world.fire_active),
    )
    tables_clean = tables._replace(door_bounds=None, breakable_bounds=None)
    config = SimConfig(caps=caps, enable_rays=False, enable_low_light=True, enable_glare=False)
    use_interpret = not pallas_triton_available()

    out_pallas = jax.jit(
        lambda k: step_perception(
            k,
            agents,
            perception,
            world_clean,
            tables_clean,
            config,
            gear=None,
            use_pallas=True,
            pallas_interpret=use_interpret,
        )
    )(jax.random.PRNGKey(404))
    out_ref = jax.jit(
        lambda k: step_perception(
            k,
            agents,
            perception,
            world_clean,
            tables_clean,
            config,
            gear=None,
            use_pallas=False,
        )
    )(jax.random.PRNGKey(404))
    _assert_perception_parity(out_pallas, out_ref)


def test_bvh_pallas_prefix_sum_compaction_parity() -> None:
    """Verify bijective prefix-sum active-ray compaction in ``bvh_segments_blocked`` is bit-exact."""
    bvh = _build_bvh()
    rng = np.random.default_rng(707)
    num_rays = 523  # >= 8 * 32 and non-multiple of 32
    p0 = rng.uniform([-100.0, -150.0, 5.0], [300.0, 150.0, 140.0], size=(num_rays, 3)).astype(np.float32)
    p1 = rng.uniform([-100.0, -150.0, 5.0], [300.0, 150.0, 140.0], size=(num_rays, 3)).astype(np.float32)
    active = rng.random(num_rays) < 0.08  # sparse 8% active mask

    p0_j, p1_j, act_j = jnp.asarray(p0), jnp.asarray(p1), jnp.asarray(active)
    use_interpret = not pallas_triton_available()

    out_pallas = jax.jit(
        lambda a, b, m: bvh_segments_blocked(bvh, a, b, active_mask=m, use_pallas=True, interpret=use_interpret)
    )(p0_j, p1_j, act_j)
    out_ref = jax.jit(lambda a, b, m: bvh_segments_blocked(bvh, a, b, active_mask=m, use_pallas=False))(
        p0_j, p1_j, act_j
    )
    np.testing.assert_array_equal(np.asarray(out_pallas), np.asarray(out_ref))
    assert not bool(np.any(np.asarray(out_pallas)[~active]))
    assert bool(np.any(np.asarray(out_pallas)))


@pytest.mark.parametrize(("batch", "num_agents"), [(2, 6), (12, 10)])
def test_bvh_indexed_pairs_blocked_pallas_parity(batch: int, num_agents: int) -> None:
    """Verify index-only BVH compaction matches ``bvh_segments_blocked`` bit-exactly (small & large batches)."""
    bvh = _build_bvh()
    rng = np.random.default_rng(808 + batch)
    eyes = rng.uniform([-100.0, -150.0, 5.0], [300.0, 150.0, 140.0], size=(batch, num_agents, 3)).astype(np.float32)
    # Include coincident eyes to exercise degenerate zero-length segment handling.
    eyes[0, 1] = eyes[0, 0]
    tri_i_np, tri_j_np = np.triu_indices(num_agents, k=1)
    num_tri = int(tri_i_np.shape[0])
    need_np = rng.random((batch, num_tri)) < 0.15
    need_np[0, 0] = True
    need_np[batch - 1, :] = False  # all-inactive lane

    eyes_j = jnp.asarray(eyes, dtype=jnp.float32)
    eyes_flat = eyes_j.reshape(batch * num_agents, 3)
    tri_i_j = jnp.asarray(tri_i_np, dtype=jnp.int32)
    tri_j_j = jnp.asarray(tri_j_np, dtype=jnp.int32)
    need_j = jnp.asarray(need_np, dtype=jnp.bool_)
    use_interpret = not pallas_triton_available()

    out_indexed = jax.jit(
        lambda ef, m: bvh_indexed_pairs_blocked_pallas(bvh, ef, tri_i_j, tri_j_j, m, interpret=use_interpret)
    )(eyes_flat, need_j)
    out_indexed_1d = jax.jit(
        lambda ef, m: bvh_indexed_pairs_blocked_pallas(bvh, ef, tri_i_j, tri_j_j, m, interpret=use_interpret)
    )(eyes_flat, need_j.reshape(-1))
    out_ref = jax.jit(
        lambda e, m: bvh_segments_blocked(bvh, e[:, tri_i_j, :], e[:, tri_j_j, :], active_mask=m, use_pallas=False)
    )(eyes_j, need_j)

    np.testing.assert_array_equal(np.asarray(out_indexed), np.asarray(out_ref))
    np.testing.assert_array_equal(np.asarray(out_indexed_1d).reshape(batch, num_tri), np.asarray(out_ref))
    assert not bool(np.any(np.asarray(out_indexed)[~need_np]))


def test_pallas_perception_fused_large_batch_nan_yaw_and_diag_smoke_parity() -> None:
    """Verify fused pre-BVH kernel + index-only BVH compaction on B=12, A=10 with NaN yaw and diagonal smoke."""
    agents, perception, world, tables, caps = _make_rich_scenario(
        batch=12,
        num_agents=10,
        sight_mode="2d",
        with_bvh=True,
        with_area_light=True,
        seed=515,
    )
    # Place agent 0 in lane 0 directly inside active smoke cloud 0 (tests diagonal obscured parity)
    # and give agent 3 a non-finite yaw (tests omnidirectional FOV fallback).
    smoke_0 = world.smoke_pos[0, 0]
    agents = agents._replace(
        pos=agents.pos.at[0, 0].set(jnp.asarray([smoke_0[0], smoke_0[1], smoke_0[2] - 64.0], dtype=jnp.float32)),
        yaw=agents.yaw.at[:, 3].set(jnp.float32(np.nan)),
    )
    key = jax.random.PRNGKey(606)
    tick = jnp.arange(12, dtype=jnp.int32)
    use_interpret = not pallas_triton_available()

    for is_night in (False, True):
        config = SimConfig(
            caps=caps,
            enable_rays=False,
            is_night_map=is_night,
            enable_low_light=True,
            enable_glare=False,
        )
        out_pallas = jax.jit(
            lambda k, a, p, w, t, c=config: step_perception(
                k, a, p, w, tables, c, tick=t, gear=None, use_pallas=True, pallas_interpret=use_interpret
            )
        )(key, agents, perception, world, tick)
        out_ref = jax.jit(
            lambda k, a, p, w, t, c=config: step_perception(k, a, p, w, tables, c, tick=t, gear=None, use_pallas=False)
        )(key, agents, perception, world, tick)
        _assert_perception_parity(out_pallas, out_ref)


def test_pallas_perception_single_agent_diagonal_smoke_parity() -> None:
    """Verify single-agent (num_tri=0) path preserves diagonal smoke obscuration bit-exactly."""
    agents, perception, world, tables, caps = _make_rich_scenario(
        batch=2,
        num_agents=1,
        sight_mode="2d",
        with_bvh=True,
        with_area_light=False,
        seed=717,
    )
    smoke_0 = world.smoke_pos[0, 0]
    agents = agents._replace(
        pos=agents.pos.at[0, 0].set(jnp.asarray([smoke_0[0], smoke_0[1], smoke_0[2] - 64.0], dtype=jnp.float32))
    )
    config = SimConfig(caps=caps, enable_rays=False, enable_low_light=False, enable_glare=False)
    use_interpret = not pallas_triton_available()
    key = jax.random.PRNGKey(818)

    out_pallas = jax.jit(
        lambda k: step_perception(
            k, agents, perception, world, tables, config, gear=None, use_pallas=True, pallas_interpret=use_interpret
        )
    )(key)
    out_ref = jax.jit(
        lambda k: step_perception(k, agents, perception, world, tables, config, gear=None, use_pallas=False)
    )(key)
    _assert_perception_parity(out_pallas, out_ref)
