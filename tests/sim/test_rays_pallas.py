"""Unit and parity tests for the fused Pallas-Triton SDF ray-ring kernel."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.triton import lowering as triton_lowering
from jax._src.state.types import AbstractRef

from mapgen.sim.core.movement import _sample_grid_floor
from mapgen.sim.core.rays_pallas import (
    HULL_RAY_PACKED_NAN,
    RAY_KINDS,
    RayKind,
    cast_ray_ring_pallas,
    is_valid_pallas_ray_stride,
    pack_hull_ray_grid,
    pallas_triton_available,
    ray_open,
)
from mapgen.sim.core.sight import DEFAULT_SDF_STEPS, bake_clearance_sdf, cast_ray_ring_sdf
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.rays import FLOOR_SCALE
from mapgen.sim.rays import RANGE as DEFAULT_RAY_RANGE


def _build_scene(
    width: int = 48,
    height: int = 40,
    cell_size: float = 16.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build standing SDF, crouching SDF (with low cover), and stepped floor grid."""
    stand_walk = np.ones((width, height), dtype=bool)
    # Outer walls on two sides.
    stand_walk[:2, :] = False
    stand_walk[-2:, :] = False
    stand_walk[:, :2] = False
    stand_walk[:, -2:] = False
    # Solid interior pillar blocking both standing and crouching rays.
    stand_walk[18:23, 14:20] = False
    # Low-cover barrier blocking standing rays only.
    crouch_walk = stand_walk.copy()
    stand_walk[30:33, 10:28] = False

    sdf_stand = jnp.asarray(bake_clearance_sdf(stand_walk, cell_size=cell_size))
    sdf_crouch = jnp.asarray(bake_clearance_sdf(crouch_walk, cell_size=cell_size))

    floor = np.zeros((width, height), dtype=np.float32)
    floor[10:20, :] = -32.0
    floor[20:30, 20:] = 24.0
    floor[30:, 5:15] = -64.0
    floor[12, 12] = np.nan  # Exercise finite-value fallback.
    return sdf_stand, sdf_crouch, jnp.asarray(floor)


def _build_agents(batch: int, num_agents: int, cell_size: float = 16.0) -> tuple[jax.Array, jax.Array]:
    """Generate varied positions (including near/outside boundary) and yaw angles."""
    rng = np.random.default_rng(1234)
    pos = np.zeros((batch, num_agents, 3), dtype=np.float32)
    pos[:, :, 0] = rng.uniform(40.0, 46.0 * cell_size, size=(batch, num_agents))
    pos[:, :, 1] = rng.uniform(40.0, 38.0 * cell_size, size=(batch, num_agents))
    pos[:, :, 2] = rng.uniform(-16.0, 16.0, size=(batch, num_agents))
    # Place one agent outside bounds and one right on the edge to verify clamping.
    pos[0, 0, :2] = np.asarray([-20.0, 100.0], dtype=np.float32)
    pos[0, 1, :2] = np.asarray([0.0, 0.0], dtype=np.float32)
    yaw = rng.uniform(-180.0, 180.0, size=(batch, num_agents)).astype(np.float32)
    return jnp.asarray(pos), jnp.asarray(yaw)


def _reference_batched(
    sdf_stand: jax.Array,
    floor: jax.Array | None,
    origin_xy: jax.Array,
    *,
    cell_size: float,
    pos: jax.Array,
    yaw: jax.Array,
    num_rays: int,
    max_range: float,
    sdf_crouch: jax.Array | None,
) -> jax.Array:
    if origin_xy.ndim == 1:
        return jax.vmap(
            jax.vmap(
                lambda p, y: cast_ray_ring_sdf(
                    sdf_stand,
                    floor,
                    origin_xy,
                    cell_size,
                    p,
                    y,
                    num_rays,
                    max_range=max_range,
                    steps=DEFAULT_SDF_STEPS,
                    sdf_crouch=sdf_crouch,
                    use_pallas=False,
                )
            )
        )(pos, yaw)
    return jax.vmap(
        lambda o_b, p_b, y_b: jax.vmap(
            lambda p, y: cast_ray_ring_sdf(
                sdf_stand,
                floor,
                o_b,
                cell_size,
                p,
                y,
                num_rays,
                max_range=max_range,
                steps=DEFAULT_SDF_STEPS,
                sdf_crouch=sdf_crouch,
                use_pallas=False,
            )
        )(p_b, y_b)
    )(origin_xy, pos, yaw)


def test_pallas_triton_available_false_on_cpu() -> None:
    assert jax.default_backend() == "cpu"
    assert pallas_triton_available() is False


def test_cpu_fallback_matches_reference_bit_for_bit() -> None:
    cell_size = 16.0
    sdf_stand, sdf_crouch, floor = _build_scene(cell_size=cell_size)
    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    pos = jnp.asarray([320.0, 240.0, 0.0], dtype=jnp.float32)
    yaw = jnp.float32(37.5)

    auto_out = cast_ray_ring_sdf(
        sdf_stand,
        floor,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        sdf_crouch=sdf_crouch,
        use_pallas=None,
    )
    ref_out = cast_ray_ring_sdf(
        sdf_stand,
        floor,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        sdf_crouch=sdf_crouch,
        use_pallas=False,
    )
    assert auto_out.dtype == jnp.float32
    assert auto_out.shape == (32, 3)
    np.testing.assert_array_equal(np.asarray(auto_out), np.asarray(ref_out))


@pytest.mark.parametrize("num_rays", [16, 32])
def test_pallas_interpret_parity_obstacles_floor_crouch_and_yaw(num_rays: int) -> None:
    cell_size = 16.0
    max_range = 384.0
    batch, num_agents = 4, 4
    sdf_stand, sdf_crouch, floor = _build_scene(cell_size=cell_size)
    origin = jnp.asarray([16.0, -32.0], dtype=jnp.float32)
    pos, yaw = _build_agents(batch, num_agents, cell_size=cell_size)

    got = cast_ray_ring_pallas(
        sdf_stand,
        floor,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=num_rays,
        max_range=max_range,
        steps=DEFAULT_SDF_STEPS,
        sdf_crouch=sdf_crouch,
        interpret=True,
    )
    expected = _reference_batched(
        sdf_stand,
        floor,
        origin,
        cell_size=cell_size,
        pos=pos,
        yaw=yaw,
        num_rays=num_rays,
        max_range=max_range,
        sdf_crouch=sdf_crouch,
    )

    assert got.dtype == jnp.float32
    assert got.shape == (batch, num_agents, num_rays, 3)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), atol=1e-3, rtol=1e-3)
    # Confirm non-trivial coverage across all three output channels.
    got_np = np.asarray(got)
    assert float(np.std(got_np[..., 0])) > 0.05
    assert float(np.max(np.abs(got_np[..., 1]))) > 0.05
    assert float(np.max(got_np[..., 2])) > 0.0


def test_pallas_interpret_batched_origin_no_optional_grids_and_jit() -> None:
    cell_size = 16.0
    max_range = 384.0
    batch, num_agents, num_rays = 3, 5, 16
    sdf_stand, _, _ = _build_scene(width=37, height=29, cell_size=cell_size)
    origin_batched = jnp.asarray([[0.0, 0.0], [16.0, -16.0], [-32.0, 24.0]], dtype=jnp.float32)
    pos, yaw = _build_agents(batch, num_agents, cell_size=cell_size)

    fn = jax.jit(
        lambda s, o, p, y: cast_ray_ring_pallas(
            s,
            None,
            o,
            cell_size,
            p,
            y,
            num_rays=num_rays,
            max_range=max_range,
            sdf_crouch=None,
            interpret=True,
        )
    )
    got = fn(sdf_stand, origin_batched, pos, yaw)
    expected = _reference_batched(
        sdf_stand,
        None,
        origin_batched,
        cell_size=cell_size,
        pos=pos,
        yaw=yaw,
        num_rays=num_rays,
        max_range=max_range,
        sdf_crouch=None,
    )
    assert got.shape == (batch, num_agents, num_rays, 3)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), atol=1e-3, rtol=1e-3)
    np.testing.assert_array_equal(np.asarray(got[..., 1]), 0.0)
    np.testing.assert_array_equal(np.asarray(got[..., 2]), 0.0)


def test_zero_and_invalid_ray_counts() -> None:
    cell_size = 16.0
    sdf_stand, sdf_crouch, floor = _build_scene(cell_size=cell_size)
    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    pos, yaw = _build_agents(2, 3, cell_size=cell_size)

    empty_batched = cast_ray_ring_pallas(
        sdf_stand,
        floor,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=0,
        sdf_crouch=sdf_crouch,
        interpret=True,
    )
    assert empty_batched.shape == (2, 3, 0, 3)
    assert empty_batched.dtype == jnp.float32

    empty_single = cast_ray_ring_sdf(
        sdf_stand,
        floor,
        origin,
        cell_size,
        pos[0, 0],
        yaw[0, 0],
        num_rays=0,
        use_pallas=True,
    )
    assert empty_single.shape == (0, 3)
    assert empty_single.dtype == jnp.float32

    for bad_r in (-1, 4, 8, 15, 24, 30, 48):
        with pytest.raises(ValueError, match="power of 2"):
            cast_ray_ring_pallas(
                sdf_stand,
                floor,
                origin,
                cell_size,
                pos,
                yaw,
                num_rays=bad_r,
                interpret=True,
            )
        with pytest.raises(ValueError, match="power of 2"):
            cast_ray_ring_sdf(
                sdf_stand,
                floor,
                origin,
                cell_size,
                pos[0, 0],
                yaw[0, 0],
                num_rays=bad_r,
                use_pallas=True,
            )


def test_kernel_jaxpr_satisfies_triton_lowering_invariants() -> None:
    sdf_stand, sdf_crouch, floor = _build_scene(width=37, height=29, cell_size=16.0)
    origin = jnp.asarray([[0.0, 0.0], [16.0, 16.0]], dtype=jnp.float32)
    pos, yaw = _build_agents(2, 3, cell_size=16.0)

    outer = jax.make_jaxpr(
        lambda s, fl, c, o, p, y: cast_ray_ring_pallas(
            s,
            fl,
            o,
            16.0,
            p,
            y,
            num_rays=32,
            sdf_crouch=c,
            interpret=False,
        )
    )(sdf_stand, floor, sdf_crouch, origin, pos, yaw)
    pallas_eqns = [eqn for eqn in outer.jaxpr.eqns if eqn.primitive.name == "pallas_call"]
    assert len(pallas_eqns) == 1
    inner = pallas_eqns[0].params["jaxpr"]

    supported = {str(key) for key in triton_lowering.triton_lowering_rules}
    seen_prims: set[str] = set()
    non_pow2: list[tuple[int, ...]] = []
    has_f64 = False

    def walk(jaxpr: Any) -> None:
        nonlocal has_f64
        for var in [*jaxpr.invars, *jaxpr.constvars, *(v for e in jaxpr.eqns for v in e.outvars)]:
            aval = var.aval
            if getattr(aval, "dtype", None) == jnp.float64:
                has_f64 = True
            if hasattr(aval, "shape") and not isinstance(aval, AbstractRef):
                size = math.prod(aval.shape) if aval.shape else 1
                if size == 0 or (size & (size - 1)) != 0:
                    non_pow2.append(tuple(aval.shape))
        for eqn in jaxpr.eqns:
            seen_prims.add(eqn.primitive.name)
            for param in eqn.params.values():
                if hasattr(param, "jaxpr"):
                    walk(param.jaxpr)
                elif hasattr(param, "eqns"):
                    walk(param)

    walk(inner)
    assert not has_f64
    assert non_pow2 == []
    assert sorted(seen_prims - supported) == []


def test_pallas_long_line_parity_and_triton_lowering() -> None:
    cell_size = 16.0
    width, height = 180, 16
    grid = np.zeros((width, height), dtype=bool)
    grid[2 : width - 2, 6:10] = True
    grid[120, 6:8] = False  # Partial pillar narrowing corridor far downrange.
    sdf = jnp.asarray(bake_clearance_sdf(grid, cell_size=cell_size))
    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    pos = jnp.asarray([[[64.0, 8.5 * cell_size, 0.0]]], dtype=jnp.float32)
    yaw = jnp.asarray([[0.0]], dtype=jnp.float32)
    max_range = 2500.0

    got = cast_ray_ring_pallas(
        sdf,
        None,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=16,
        max_range=max_range,
        interpret=True,
    )
    expected = cast_ray_ring_sdf(
        sdf,
        None,
        origin,
        cell_size,
        pos[0, 0],
        yaw[0, 0],
        num_rays=16,
        max_range=max_range,
        use_pallas=False,
    )
    assert float(got[0, 0, 0, 0]) * max_range == pytest.approx(max_range, abs=1.0)
    np.testing.assert_allclose(np.asarray(got[0, 0]), np.asarray(expected), atol=1e-3, rtol=1e-3)

    outer = jax.make_jaxpr(
        lambda s, o, p, y: cast_ray_ring_pallas(
            s,
            None,
            o,
            cell_size,
            p,
            y,
            num_rays=16,
            max_range=max_range,
            interpret=False,
        )
    )(sdf, origin, pos, yaw)
    pallas_eqns = [eqn for eqn in outer.jaxpr.eqns if eqn.primitive.name == "pallas_call"]
    assert len(pallas_eqns) == 1
    inner = pallas_eqns[0].params["jaxpr"]
    supported = {str(key) for key in triton_lowering.triton_lowering_rules}
    seen_prims: set[str] = set()
    for eqn in inner.eqns:
        seen_prims.add(eqn.primitive.name)
    assert sorted(seen_prims - supported) == []


def test_pallas_ray_open_kind_exports() -> None:
    assert "view" in RAY_KINDS
    assert "sound" in RAY_KINDS
    cell_size = 16.0
    sdf = jnp.asarray(bake_clearance_sdf(np.ones((16, 16), dtype=bool), cell_size=cell_size))
    kind: RayKind = "view"
    start = jnp.asarray([32.0, 32.0], dtype=jnp.float32)
    end = jnp.asarray([192.0, 192.0], dtype=jnp.float32)
    assert bool(ray_open(sdf, start, end, kind=kind, cell_size=cell_size)) is True


def _build_multifloor_wall_scene(
    *,
    width: int = 64,
    height: int = 32,
    cell_size: float = 8.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build a multi-floor scene with a skybox-capped yard wall, upper-floor wall over a lower room, and low ceiling."""
    floors = np.full((3, width, height), np.nan, dtype=np.float32)
    free = np.full((3, width, height), np.nan, dtype=np.float32)

    # Layer 0: ground floor at z=50 with 160u headroom; skybox roof at layer 1 (z=1024).
    floors[0, :, :] = 50.0
    free[0, :, :] = 160.0
    floors[1, :, :] = 1024.0
    free[1, :, :] = 10000.0

    # Yard wall at x-cell 20 (x in [160, 168)): solid at ground level, only skybox at z=1024 remains.
    floors[0, 20, :] = 1024.0
    free[0, 20, :] = 10000.0
    floors[1, 20, :] = np.nan
    free[1, 20, :] = np.nan

    # Low ceiling strip at x-cell 40 (x in [320, 328)): 60u headroom (blocks standing, allows crouching).
    free[0, 40, :] = 60.0

    # Upper storey on x in [24, 56), y in [18, 28) at z=200 with a wall at x-cell 34 (lower room stays open).
    floors[1, 24:56, 18:28] = 200.0
    free[1, 24:56, 18:28] = 160.0
    floors[2, 24:56, 18:28] = 1024.0
    free[2, 24:56, 18:28] = 10000.0
    # Upper-floor wall at x=34: layer 0 has z=50, free=100 (blocks z=200 agent), no layer 1 floor.
    floors[1, 34, 18:28] = np.nan
    free[1, 34, 18:28] = np.nan
    free[0, 34, 18:28] = 100.0

    # Collapsed 2D SDF would be everywhere-open because every cell has a finite high-free layer.
    walk_collapsed = np.any(np.isfinite(floors) & (free >= 72.0), axis=0)
    assert bool(np.all(walk_collapsed))
    sdf_stand = jnp.asarray(bake_clearance_sdf(walk_collapsed, cell_size=cell_size))
    return sdf_stand, jnp.asarray(floors), jnp.asarray(free), jnp.asarray([0.0, 0.0], dtype=jnp.float32)


def test_multifloor_rays_match_movement_walls_cpu_and_pallas() -> None:
    cell_size = 8.0
    sdf_stand, floors, free, origin = _build_multifloor_wall_scene(cell_size=cell_size)

    # Bot at x=224, y=80, z=50: yard wall east face is at x=168 -> exact west distance = 56u.
    pos_yard = jnp.asarray([224.0, 80.0, 50.0], dtype=jnp.float32)
    yaw = jnp.float32(0.0)
    ring_cpu = cast_ray_ring_sdf(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos_yard,
        yaw,
        num_rays=32,
        free_grid=free,
        use_pallas=False,
    )
    ring_pallas = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos_yard[None, None, :],
        jnp.zeros((1, 1), dtype=jnp.float32),
        num_rays=32,
        free_grid=free,
        interpret=True,
    )[0, 0]

    np.testing.assert_allclose(np.asarray(ring_pallas), np.asarray(ring_cpu), atol=1e-5, rtol=1e-5)

    # Ray 16 points due west (-X) into the yard wall (east face at x=168 -> 56u away).
    west_dist = float(ring_cpu[16, 0]) * DEFAULT_RAY_RANGE
    assert west_dist == pytest.approx(56.0, abs=1.0)

    # Confirm movement stops at the same wall when walking west from x=224.
    blocked_x = None
    for x_step in range(224, 150, -2):
        ok, _ = _sample_grid_floor(
            floors,
            jnp.asarray([[[float(x_step), 80.0]]], dtype=jnp.float32),
            jnp.asarray([[50.0]], dtype=jnp.float32),
            origin_xy=origin[None, :],
            cell_size=cell_size,
            body_radius=HULL_HALF_WIDTH,
            hull_free=free,
        )
        if not bool(ok[0, 0]):
            blocked_x = x_step
            break
    assert blocked_x is not None
    # Movement center stops roughly HULL_HALF_WIDTH before the wall face that the ray hits.
    assert abs((224.0 - float(blocked_x)) - (west_dist - HULL_HALF_WIDTH)) <= cell_size

    # Ray 0 points due east (+X) into the low ceiling at x=320 (96u away): standing stops, crouching passes.
    east_dist = float(ring_cpu[0, 0]) * DEFAULT_RAY_RANGE
    east_low = float(ring_cpu[0, 2]) * DEFAULT_RAY_RANGE
    assert east_dist == pytest.approx(96.0, abs=1.0)
    assert east_low > 100.0

    # Upper-floor bot at x=240, y=184, z=200 facing east (+X): upper wall at x=272 (32u away) blocks ray
    # even though the lower floor underneath is open.
    pos_upper = jnp.asarray([240.0, 184.0, 200.0], dtype=jnp.float32)
    ring_upper_cpu = cast_ray_ring_sdf(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos_upper,
        yaw,
        num_rays=32,
        free_grid=free,
        use_pallas=False,
    )
    ring_upper_pallas = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos_upper[None, None, :],
        jnp.zeros((1, 1), dtype=jnp.float32),
        num_rays=32,
        free_grid=free,
        interpret=True,
    )[0, 0]
    np.testing.assert_allclose(np.asarray(ring_upper_pallas), np.asarray(ring_upper_cpu), atol=1e-5, rtol=1e-5)
    assert float(ring_upper_cpu[0, 0]) * DEFAULT_RAY_RANGE == pytest.approx(32.0, abs=1.0)

    # Lower-floor bot directly underneath at z=50 sees past x=272 to the low ceiling at x=320 (80u away).
    pos_lower = jnp.asarray([240.0, 184.0, 50.0], dtype=jnp.float32)
    ring_lower_cpu = cast_ray_ring_sdf(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos_lower,
        yaw,
        num_rays=32,
        free_grid=free,
        use_pallas=False,
    )
    assert float(ring_lower_cpu[0, 0]) * DEFAULT_RAY_RANGE == pytest.approx(80.0, abs=1.0)


def test_multifloor_rays_climb_ramps_and_report_drops() -> None:
    cell_size = 8.0
    floors = np.full((2, 64, 16), np.nan, dtype=np.float32)
    free = np.full((2, 64, 16), np.nan, dtype=np.float32)
    for ix in range(64):
        if ix < 20:
            z = 0.0
        elif ix < 36:
            z = float((ix - 19) * 8)  # 8u rise per cell (< STEP_HEIGHT=18)
        else:
            z = 0.0  # Drop back down to z=0
        floors[0, ix, :] = z
        free[0, ix, :] = 10000.0
    sdf_stand = jnp.asarray(bake_clearance_sdf(np.ones((64, 16), dtype=bool), cell_size=cell_size))
    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    pos = jnp.asarray([100.0, 64.0, 0.0], dtype=jnp.float32)

    # Heading east climbs the 128u ramp without stopping, then drops to 0.
    ring_cpu = cast_ray_ring_sdf(
        sdf_stand,
        jnp.asarray(floors),
        origin,
        cell_size,
        pos,
        jnp.float32(0.0),
        num_rays=16,
        free_grid=jnp.asarray(free),
        use_pallas=False,
    )
    ring_pallas = cast_ray_ring_pallas(
        sdf_stand,
        jnp.asarray(floors),
        origin,
        cell_size,
        pos[None, None, :],
        jnp.zeros((1, 1), dtype=jnp.float32),
        num_rays=16,
        free_grid=jnp.asarray(free),
        interpret=True,
    )[0, 0]
    np.testing.assert_allclose(np.asarray(ring_pallas), np.asarray(ring_cpu), atol=1e-5, rtol=1e-5)
    assert float(ring_cpu[0, 0]) * DEFAULT_RAY_RANGE == pytest.approx(DEFAULT_RAY_RANGE, abs=1.0)

    # Standing at the top of the ramp (x=280, z=128) looking east sees the 128u drop (-1.0).
    pos_top = jnp.asarray([280.0, 64.0, 128.0], dtype=jnp.float32)
    ring_drop = cast_ray_ring_sdf(
        sdf_stand,
        jnp.asarray(floors),
        origin,
        cell_size,
        pos_top,
        jnp.float32(0.0),
        num_rays=16,
        free_grid=jnp.asarray(free),
        use_pallas=False,
    )
    assert float(ring_drop[0, 1]) * FLOOR_SCALE == pytest.approx(-128.0, abs=1.0)


def test_multifloor_kernel_jaxpr_satisfies_triton_lowering_invariants() -> None:
    cell_size = 8.0
    sdf_stand, floors, free, _ = _build_multifloor_wall_scene(width=53, height=29, cell_size=cell_size)
    origin = jnp.asarray([[0.0, 0.0], [8.0, 8.0]], dtype=jnp.float32)
    pos = jnp.asarray(
        [[[100.0, 80.0, 50.0], [224.0, 80.0, 50.0]], [[240.0, 184.0, 200.0], [240.0, 184.0, 50.0]]],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 45.0], [180.0, -90.0]], dtype=jnp.float32)

    outer = jax.make_jaxpr(
        lambda s, fl, fr, o, p, y: cast_ray_ring_pallas(
            s,
            fl,
            o,
            cell_size,
            p,
            y,
            num_rays=32,
            free_grid=fr,
            interpret=False,
        )
    )(sdf_stand, floors, free, origin, pos, yaw)
    pallas_eqns = [eqn for eqn in outer.jaxpr.eqns if eqn.primitive.name == "pallas_call"]
    assert len(pallas_eqns) == 1
    inner = pallas_eqns[0].params["jaxpr"]

    supported = {str(key) for key in triton_lowering.triton_lowering_rules}
    seen_prims: set[str] = set()
    non_pow2: list[tuple[int, ...]] = []
    has_f64 = False

    def walk(jaxpr: Any) -> None:
        nonlocal has_f64
        for var in [*jaxpr.invars, *jaxpr.constvars, *(v for e in jaxpr.eqns for v in e.outvars)]:
            aval = var.aval
            if getattr(aval, "dtype", None) == jnp.float64:
                has_f64 = True
            if hasattr(aval, "shape") and not isinstance(aval, AbstractRef):
                size = math.prod(aval.shape) if aval.shape else 1
                if size == 0 or (size & (size - 1)) != 0:
                    non_pow2.append(tuple(aval.shape))
        for eqn in jaxpr.eqns:
            seen_prims.add(eqn.primitive.name)
            for param in eqn.params.values():
                if hasattr(param, "jaxpr"):
                    walk(param.jaxpr)
                elif hasattr(param, "eqns"):
                    walk(param)

    walk(inner)
    assert not has_f64
    assert non_pow2 == []
    assert sorted(seen_prims - supported) == []


def test_alive_mask_early_out_bit_exact_for_living_agents_and_triton_invariants() -> None:
    """Dead agents return exact zeros while living agents are bit-identical across 2D SDF and 3D multifloor kernels."""
    cell_size = 8.0
    sdf_stand, floors, free, _ = _build_multifloor_wall_scene(width=53, height=29, cell_size=cell_size)
    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    pos = jnp.asarray(
        [
            [[100.0, 80.0, 50.0], [160.0, 96.0, 50.0], [220.0, 112.0, 50.0], [140.0, 140.0, 50.0]],
            [[120.0, 88.0, 50.0], [180.0, 104.0, 50.0], [240.0, 120.0, 50.0], [150.0, 150.0, 50.0]],
        ],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 45.0, 90.0, 180.0], [-45.0, 15.0, 135.0, -90.0]], dtype=jnp.float32)
    alive_mask = jnp.asarray([[True, False, True, False], [False, True, False, True]], dtype=jnp.bool_)

    # 1. 2D SDF kernel: bit-exact parity for living agents, exact zeros for dead agents.
    ref_2d = cast_ray_ring_pallas(
        sdf_stand,
        floors[0],
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=16,
        interpret=True,
    )
    masked_2d = cast_ray_ring_pallas(
        sdf_stand,
        floors[0],
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=16,
        alive_mask=alive_mask,
        interpret=True,
    )
    alive_np = np.asarray(alive_mask)
    np.testing.assert_array_equal(np.asarray(masked_2d)[alive_np], np.asarray(ref_2d)[alive_np])
    np.testing.assert_array_equal(np.asarray(masked_2d)[~alive_np], 0.0)

    # 2. 3D multifloor kernel: bit-exact parity for living agents, exact zeros for dead agents.
    ref_3d = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=16,
        free_grid=free,
        interpret=True,
    )
    masked_3d = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=16,
        free_grid=free,
        alive_mask=alive_mask,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(masked_3d)[alive_np], np.asarray(ref_3d)[alive_np])
    np.testing.assert_array_equal(np.asarray(masked_3d)[~alive_np], 0.0)

    # 3. Verify Triton lowering invariants with alive_mask enabled on both 2D and 3D kernels.
    supported = {str(key) for key in triton_lowering.triton_lowering_rules}
    for floor_arg, free_arg in ((floors[0], None), (floors, free)):
        outer = jax.make_jaxpr(
            lambda s, fl, o, p, y, a, _fr=free_arg: cast_ray_ring_pallas(
                s,
                fl,
                o,
                cell_size,
                p,
                y,
                num_rays=32,
                free_grid=_fr,
                alive_mask=a,
                interpret=False,
            )
        )(sdf_stand, floor_arg, origin, pos, yaw, alive_mask)
        pallas_eqns = [eqn for eqn in outer.jaxpr.eqns if eqn.primitive.name == "pallas_call"]
        assert len(pallas_eqns) == 1
        seen_prims: set[str] = set()

        def _collect(jaxpr: Any, _seen: set[str] = seen_prims) -> None:
            for eqn in jaxpr.eqns:
                _seen.add(eqn.primitive.name)
                for param in eqn.params.values():
                    if hasattr(param, "jaxpr"):
                        _collect(param.jaxpr, _seen)
                    elif hasattr(param, "eqns"):
                        _collect(param, _seen)
                    elif isinstance(param, tuple):
                        for item in param:
                            if hasattr(item, "jaxpr"):
                                _collect(item.jaxpr, _seen)

        _collect(pallas_eqns[0].params["jaxpr"])
        assert sorted(seen_prims - supported) == []


def test_pallas_alive_mask_skips_dead_agents_and_satisfies_triton_lowering() -> None:
    cell_size = 8.0
    sdf_stand, floors, free, origin = _build_multifloor_wall_scene(width=64, height=32, cell_size=cell_size)
    pos = jnp.asarray(
        [
            [[224.0, 80.0, 50.0], [240.0, 184.0, 200.0]],
            [[240.0, 184.0, 50.0], [100.0, 80.0, 50.0]],
        ],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 30.0], [-45.0, 180.0]], dtype=jnp.float32)
    alive_mask = jnp.asarray([[True, False], [False, True]], dtype=jnp.bool_)

    # Multi-floor fused kernel with alive_mask: live agents match full-ring reference, dead emit zeros.
    got_mf = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        free_grid=free,
        alive_mask=alive_mask,
        interpret=True,
    )
    ref_mf = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        free_grid=free,
        interpret=True,
    )
    np.testing.assert_allclose(np.asarray(got_mf[0, 0]), np.asarray(ref_mf[0, 0]), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(got_mf[1, 1]), np.asarray(ref_mf[1, 1]), atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(got_mf[0, 1]), 0.0)
    np.testing.assert_array_equal(np.asarray(got_mf[1, 0]), 0.0)

    # 2D SDF kernel with alive_mask.
    sdf_2d, crouch_2d, floor_2d = _build_scene(cell_size=16.0)
    pos_2d, yaw_2d = _build_agents(2, 2, cell_size=16.0)
    got_2d = cast_ray_ring_pallas(
        sdf_2d,
        floor_2d,
        origin,
        16.0,
        pos_2d,
        yaw_2d,
        num_rays=16,
        sdf_crouch=crouch_2d,
        alive_mask=alive_mask,
        interpret=True,
    )
    ref_2d = cast_ray_ring_pallas(
        sdf_2d,
        floor_2d,
        origin,
        16.0,
        pos_2d,
        yaw_2d,
        num_rays=16,
        sdf_crouch=crouch_2d,
        interpret=True,
    )
    np.testing.assert_allclose(np.asarray(got_2d[0, 0]), np.asarray(ref_2d[0, 0]), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(got_2d[1, 1]), np.asarray(ref_2d[1, 1]), atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(got_2d[0, 1]), 0.0)
    np.testing.assert_array_equal(np.asarray(got_2d[1, 0]), 0.0)

    # Triton lowering invariants with alive_mask enabled.
    outer = jax.make_jaxpr(
        lambda s, fl, fr, o, p, y, al: cast_ray_ring_pallas(
            s,
            fl,
            o,
            cell_size,
            p,
            y,
            num_rays=32,
            free_grid=fr,
            alive_mask=al,
            interpret=False,
        )
    )(sdf_stand, floors, free, origin, pos, yaw, alive_mask)
    pallas_eqns = [eqn for eqn in outer.jaxpr.eqns if eqn.primitive.name == "pallas_call"]
    assert len(pallas_eqns) == 1
    inner = pallas_eqns[0].params["jaxpr"]

    supported = {str(key) for key in triton_lowering.triton_lowering_rules}
    seen_prims: set[str] = set()
    non_pow2: list[tuple[int, ...]] = []
    has_f64 = False

    def walk_alive(jaxpr: Any) -> None:
        nonlocal has_f64
        for var in [*jaxpr.invars, *jaxpr.constvars, *(v for e in jaxpr.eqns for v in e.outvars)]:
            aval = var.aval
            if getattr(aval, "dtype", None) == jnp.float64:
                has_f64 = True
            if hasattr(aval, "shape") and not isinstance(aval, AbstractRef):
                size = math.prod(aval.shape) if aval.shape else 1
                if size == 0 or (size & (size - 1)) != 0:
                    non_pow2.append(tuple(aval.shape))
        for eqn in jaxpr.eqns:
            seen_prims.add(eqn.primitive.name)
            for param in eqn.params.values():
                if hasattr(param, "jaxpr"):
                    walk_alive(param.jaxpr)
                elif hasattr(param, "eqns"):
                    walk_alive(param)
                elif isinstance(param, tuple):
                    for item in param:
                        if hasattr(item, "jaxpr"):
                            walk_alive(item.jaxpr)

    walk_alive(inner)
    assert not has_f64
    assert non_pow2 == []
    assert sorted(seen_prims - supported) == []


def test_packed_multifloor_parity_wall_scene_and_stand_only() -> None:
    cell_size = 8.0
    sdf_stand, floors, free, origin = _build_multifloor_wall_scene(cell_size=cell_size)
    packed_np = pack_hull_ray_grid(floors, free)
    assert packed_np is not None
    # L=3 is padded to L_pad=4 (power of 2) and padded layer is sentinel HULL_RAY_PACKED_NAN.
    assert packed_np.shape == (64, 32, 4)
    assert packed_np.dtype == np.int32
    assert bool(np.all(packed_np[:, :, 3] == HULL_RAY_PACKED_NAN))
    packed = jnp.asarray(packed_np, dtype=jnp.int32)

    pos = jnp.asarray(
        [
            [[224.0, 80.0, 50.0], [240.0, 184.0, 200.0]],
            [[240.0, 184.0, 50.0], [100.0, 80.0, 50.0]],
        ],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 30.0], [-45.0, 180.0]], dtype=jnp.float32)

    got_packed = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        free_grid=free,
        hull_ray_packed=packed,
        interpret=True,
    )
    ref_unpacked = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        free_grid=free,
        interpret=True,
    )
    # Integer heights are bit-exact in 0.25u fixed-point.
    np.testing.assert_allclose(np.asarray(got_packed), np.asarray(ref_unpacked), atol=1e-6, rtol=1e-6)

    # Stand-only (free_grid=None) with packed grid also matches unpacked reference bit-exactly.
    got_stand = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        free_grid=None,
        hull_ray_packed=packed,
        interpret=True,
    )
    ref_stand = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        free_grid=None,
        interpret=True,
    )
    np.testing.assert_allclose(np.asarray(got_stand), np.asarray(ref_stand), atol=1e-6, rtol=1e-6)

    # Packed grid with alive_mask zeroes dead agents and matches live agents.
    alive_mask = jnp.asarray([[True, False], [False, True]], dtype=jnp.bool_)
    got_masked = cast_ray_ring_pallas(
        sdf_stand,
        floors,
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        free_grid=free,
        hull_ray_packed=packed,
        alive_mask=alive_mask,
        interpret=True,
    )
    np.testing.assert_allclose(np.asarray(got_masked[0, 0]), np.asarray(ref_unpacked[0, 0]), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(got_masked[1, 1]), np.asarray(ref_unpacked[1, 1]), atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(got_masked[0, 1]), 0.0)
    np.testing.assert_array_equal(np.asarray(got_masked[1, 0]), 0.0)


def test_packed_multifloor_fractional_heights_parity_and_range_fallback() -> None:
    cell_size = 8.0
    width, height = 48, 32
    rng = np.random.default_rng(7)
    floors = np.full((4, width, height), np.nan, dtype=np.float32)
    free = np.full((4, width, height), np.nan, dtype=np.float32)
    # Continuous fractional z in [-1500, +1500] with gentle slopes well inside STEP_HEIGHT.
    base_z = -512.37 + np.linspace(0.0, 96.83, width, dtype=np.float32)[:, None]
    noise = rng.uniform(-2.0, 2.0, size=(width, height)).astype(np.float32)
    floors[0] = base_z + noise
    free[0] = 180.33 + rng.uniform(0.0, 40.0, size=(width, height)).astype(np.float32)
    # Solid wall and low-clearance band.
    floors[0, 22, 4:26] = np.nan
    free[0, 22, 4:26] = np.nan
    free[0, 34, :] = 60.3  # Low ceiling: blocks stand (72), allows crouch (56).
    # Upper floor layer at +240.13u.
    floors[1, 8:40, 8:24] = base_z[8:40, :] + 240.13
    free[1, 8:40, 8:24] = 10000.0

    packed_np = pack_hull_ray_grid(floors, free)
    assert packed_np is not None
    assert packed_np.shape == (width, height, 4)

    sdf_stand = jnp.asarray(bake_clearance_sdf(np.ones((width, height), dtype=bool), cell_size=cell_size))
    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    pos = jnp.asarray(
        [[[100.0, 120.0, float(floors[0, 12, 15])], [140.0, 128.0, float(floors[1, 17, 16])]]],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[17.0, -123.0]], dtype=jnp.float32)

    got_packed = cast_ray_ring_pallas(
        sdf_stand,
        jnp.asarray(floors),
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        free_grid=jnp.asarray(free),
        hull_ray_packed=jnp.asarray(packed_np),
        interpret=True,
    )
    ref_f32 = cast_ray_ring_pallas(
        sdf_stand,
        jnp.asarray(floors),
        origin,
        cell_size,
        pos,
        yaw,
        num_rays=32,
        free_grid=jnp.asarray(free),
        interpret=True,
    )
    # 0.25u quantization error <= 0.125u -> floor_delta / 128.0 <= 9.8e-4 < 1e-3.
    np.testing.assert_allclose(np.asarray(got_packed), np.asarray(ref_f32), atol=1e-3, rtol=1e-3)

    # Out-of-range floor (> 8191.75u) returns None for clean float32 fallback.
    huge_floors = floors.copy()
    huge_floors[0, 0, 0] = 9000.0
    assert pack_hull_ray_grid(huge_floors, free) is None
    # 2D floor grid returns None.
    assert pack_hull_ray_grid(floors[0], None) is None


def test_packed_multifloor_kernel_jaxpr_triton_invariants_and_single_load() -> None:
    cell_size = 8.0
    sdf_stand, floors, free, _ = _build_multifloor_wall_scene(width=53, height=29, cell_size=cell_size)
    packed_np = pack_hull_ray_grid(floors, free)
    assert packed_np is not None
    packed = jnp.asarray(packed_np, dtype=jnp.int32)
    origin = jnp.asarray([[0.0, 0.0], [8.0, 8.0]], dtype=jnp.float32)
    pos = jnp.asarray(
        [[[100.0, 80.0, 50.0], [224.0, 80.0, 50.0]], [[240.0, 184.0, 200.0], [240.0, 184.0, 50.0]]],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 45.0], [180.0, -90.0]], dtype=jnp.float32)
    alive_mask = jnp.asarray([[True, False], [True, True]], dtype=jnp.bool_)

    outer = jax.make_jaxpr(
        lambda s, fl, fr, pk, o, p, y, al: cast_ray_ring_pallas(
            s,
            fl,
            o,
            cell_size,
            p,
            y,
            num_rays=32,
            free_grid=fr,
            hull_ray_packed=pk,
            alive_mask=al,
            interpret=False,
        )
    )(sdf_stand, floors, free, packed, origin, pos, yaw, alive_mask)
    pallas_eqns = [eqn for eqn in outer.jaxpr.eqns if eqn.primitive.name == "pallas_call"]
    assert len(pallas_eqns) == 1
    inner = pallas_eqns[0].params["jaxpr"]

    supported = {str(key) for key in triton_lowering.triton_lowering_rules}
    seen_prims: set[str] = set()
    non_pow2: list[tuple[int, ...]] = []
    has_f64 = False
    masked_loads = 0

    def walk_packed(jaxpr: Any) -> None:
        nonlocal has_f64, masked_loads
        for var in [*jaxpr.invars, *jaxpr.constvars, *(v for e in jaxpr.eqns for v in e.outvars)]:
            aval = var.aval
            if getattr(aval, "dtype", None) == jnp.float64:
                has_f64 = True
            if hasattr(aval, "shape") and not isinstance(aval, AbstractRef):
                size = math.prod(aval.shape) if aval.shape else 1
                if size == 0 or (size & (size - 1)) != 0:
                    non_pow2.append(tuple(aval.shape))
        for eqn in jaxpr.eqns:
            seen_prims.add(eqn.primitive.name)
            if eqn.primitive.name == "masked_load":
                masked_loads += 1
            for param in eqn.params.values():
                if hasattr(param, "jaxpr"):
                    walk_packed(param.jaxpr)
                elif hasattr(param, "eqns"):
                    walk_packed(param)
                elif isinstance(param, tuple):
                    for item in param:
                        if hasattr(item, "jaxpr"):
                            walk_packed(item.jaxpr)

    walk_packed(inner)
    assert not has_f64
    assert non_pow2 == []
    assert sorted(seen_prims - supported) == []
    # Exactly 2 coalesced masked_loads total (1 for initial cell + 1 inside DDA scan body),
    # down from 2 * 2 * L (12 for L=3, 16 for L=4) in the unpacked kernel.
    assert masked_loads == 2


def _reference_staggered(
    sdf_stand: jax.Array,
    floor: jax.Array | None,
    origin_xy: jax.Array,
    *,
    cell_size: float,
    pos: jax.Array,
    yaw: jax.Array,
    num_rays: int,
    prev_ray_ring: jax.Array,
    ray_stride: int,
    phase: jax.Array,
    sdf_crouch: jax.Array | None = None,
    free_grid: jax.Array | None = None,
) -> jax.Array:
    offsets = jnp.arange(0, num_rays, ray_stride, dtype=jnp.int32)
    phase_mod = jnp.remainder(phase.astype(jnp.int32), jnp.int32(ray_stride))
    slots = (offsets[None, :] + phase_mod[:, None]) % jnp.int32(num_rays)

    def cast_lane(pos_b: jax.Array, yaw_b: jax.Array, slots_b: jax.Array, prev_b: jax.Array) -> jax.Array:
        fresh = jax.vmap(
            lambda p, y: cast_ray_ring_sdf(
                sdf_stand,
                floor,
                origin_xy,
                cell_size,
                p,
                y,
                num_rays,
                sdf_crouch=sdf_crouch,
                free_grid=free_grid,
                slots=slots_b,
                use_pallas=False,
            )
        )(pos_b, yaw_b)
        return prev_b.at[:, slots_b, :].set(fresh)

    return jax.vmap(cast_lane)(pos, yaw, slots, prev_ray_ring)


@pytest.mark.parametrize("ray_stride", [2, 4, 8])
def test_pallas_staggered_stride_parity_2d_and_multifloor(ray_stride: int) -> None:
    """Staggered Pallas kernel matches cast_ray_ring_sdf and preserves unrefreshed prev_ray_ring slots bit-for-bit."""
    num_rays = 32
    batch, num_agents = 2, 3
    rng = np.random.default_rng(100 + ray_stride)
    prev = jnp.asarray(rng.uniform(-0.75, 0.75, size=(batch, num_agents, num_rays, 3)), dtype=jnp.float32)
    phase = jnp.asarray([0, ray_stride - 1], dtype=jnp.int32)

    # 1. 2D SDF + floor + crouch.
    cell_2d = 16.0
    sdf_2d, crouch_2d, floor_2d = _build_scene(cell_size=cell_2d)
    origin_2d = jnp.asarray([16.0, -32.0], dtype=jnp.float32)
    pos_2d, yaw_2d = _build_agents(batch, num_agents, cell_size=cell_2d)
    got_2d = cast_ray_ring_pallas(
        sdf_2d,
        floor_2d,
        origin_2d,
        cell_2d,
        pos_2d,
        yaw_2d,
        num_rays=num_rays,
        sdf_crouch=crouch_2d,
        prev_ray_ring=prev,
        ray_stride=ray_stride,
        phase=phase,
        interpret=True,
    )
    ref_2d = _reference_staggered(
        sdf_2d,
        floor_2d,
        origin_2d,
        cell_size=cell_2d,
        pos=pos_2d,
        yaw=yaw_2d,
        num_rays=num_rays,
        prev_ray_ring=prev,
        ray_stride=ray_stride,
        phase=phase,
        sdf_crouch=crouch_2d,
    )
    np.testing.assert_allclose(np.asarray(got_2d), np.asarray(ref_2d), atol=1e-3, rtol=1e-3)
    for b in range(batch):
        inactive = np.arange(num_rays) % ray_stride != int(phase[b])
        np.testing.assert_array_equal(np.asarray(got_2d[b, :, inactive, :]), np.asarray(prev[b, :, inactive, :]))

    # 2. 3D multifloor (unpacked and packed).
    cell_3d = 8.0
    sdf_3d, floors, free, origin_3d = _build_multifloor_wall_scene(cell_size=cell_3d)
    packed_np = pack_hull_ray_grid(floors, free)
    assert packed_np is not None
    packed = jnp.asarray(packed_np, dtype=jnp.int32)
    pos_3d = jnp.asarray(
        [
            [[224.0, 80.0, 50.0], [240.0, 184.0, 200.0], [100.0, 80.0, 50.0]],
            [[240.0, 184.0, 50.0], [120.0, 96.0, 50.0], [200.0, 160.0, 50.0]],
        ],
        dtype=jnp.float32,
    )
    yaw_3d = jnp.asarray([[0.0, 30.0, -60.0], [90.0, -45.0, 180.0]], dtype=jnp.float32)

    ref_3d = _reference_staggered(
        sdf_3d,
        floors,
        origin_3d,
        cell_size=cell_3d,
        pos=pos_3d,
        yaw=yaw_3d,
        num_rays=num_rays,
        prev_ray_ring=prev,
        ray_stride=ray_stride,
        phase=phase,
        free_grid=free,
    )
    for packed_arg in (None, packed):
        got_3d = cast_ray_ring_pallas(
            sdf_3d,
            floors,
            origin_3d,
            cell_3d,
            pos_3d,
            yaw_3d,
            num_rays=num_rays,
            free_grid=free,
            hull_ray_packed=packed_arg,
            prev_ray_ring=prev,
            ray_stride=ray_stride,
            phase=phase,
            interpret=True,
        )
        np.testing.assert_allclose(np.asarray(got_3d), np.asarray(ref_3d), atol=1e-5, rtol=1e-5)
        for b in range(batch):
            inactive = np.arange(num_rays) % ray_stride != int(phase[b])
            np.testing.assert_array_equal(np.asarray(got_3d[b, :, inactive, :]), np.asarray(prev[b, :, inactive, :]))

    # 3. Stepping through all phases 0..ray_stride-1 reconstructs the exact full-ring output.
    full_3d = cast_ray_ring_pallas(
        sdf_3d,
        floors,
        origin_3d,
        cell_3d,
        pos_3d,
        yaw_3d,
        num_rays=num_rays,
        free_grid=free,
        hull_ray_packed=packed,
        interpret=True,
    )
    ring = prev
    for tick in range(ray_stride):
        ring = cast_ray_ring_pallas(
            sdf_3d,
            floors,
            origin_3d,
            cell_3d,
            pos_3d,
            yaw_3d,
            num_rays=num_rays,
            free_grid=free,
            hull_ray_packed=packed,
            prev_ray_ring=ring,
            ray_stride=ray_stride,
            phase=jnp.asarray(tick, dtype=jnp.int32),
            interpret=True,
        )
    np.testing.assert_allclose(np.asarray(ring), np.asarray(full_3d), atol=1e-6, rtol=1e-6)


def test_pallas_staggered_full_refresh_mask_and_alive_mask() -> None:
    """full_refresh_mask refreshes all rays for controlled agents, staggered slots for NPCs, and zeros dead agents."""
    num_rays = 32
    ray_stride = 4
    batch, num_agents = 2, 4
    cell_size = 8.0
    sdf_stand, floors, free, origin = _build_multifloor_wall_scene(cell_size=cell_size)
    packed_np = pack_hull_ray_grid(floors, free)
    assert packed_np is not None
    packed = jnp.asarray(packed_np, dtype=jnp.int32)

    pos = jnp.asarray(
        [
            [[224.0, 80.0, 50.0], [240.0, 184.0, 200.0], [100.0, 80.0, 50.0], [200.0, 120.0, 50.0]],
            [[240.0, 184.0, 50.0], [120.0, 96.0, 50.0], [200.0, 160.0, 50.0], [150.0, 100.0, 50.0]],
        ],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 30.0, -60.0, 90.0], [90.0, -45.0, 180.0, 15.0]], dtype=jnp.float32)
    alive_mask = jnp.asarray([[True, True, False, True], [True, False, True, True]], dtype=jnp.bool_)
    # Agent 0 in lane 0 and agents 0, 3 in lane 1 are controlled RL agents; others are NPCs.
    full_refresh_mask = jnp.asarray([[True, False, True, False], [True, False, False, True]], dtype=jnp.bool_)
    phase = jnp.asarray([1, 2], dtype=jnp.int32)
    rng = np.random.default_rng(777)
    prev = jnp.asarray(rng.uniform(-0.9, 0.9, size=(batch, num_agents, num_rays, 3)), dtype=jnp.float32)

    for floor_arg, free_arg, packed_arg in (
        (floors[0], None, None),
        (floors, free, None),
        (floors, free, packed),
    ):
        ref_full = cast_ray_ring_pallas(
            sdf_stand,
            floor_arg,
            origin,
            cell_size,
            pos,
            yaw,
            num_rays=num_rays,
            free_grid=free_arg,
            hull_ray_packed=packed_arg,
            alive_mask=alive_mask,
            interpret=True,
        )
        got = cast_ray_ring_pallas(
            sdf_stand,
            floor_arg,
            origin,
            cell_size,
            pos,
            yaw,
            num_rays=num_rays,
            free_grid=free_arg,
            hull_ray_packed=packed_arg,
            alive_mask=alive_mask,
            prev_ray_ring=prev,
            ray_stride=ray_stride,
            phase=phase,
            full_refresh_mask=full_refresh_mask,
            interpret=True,
        )
        for b in range(batch):
            active_slots = np.arange(num_rays) % ray_stride == int(phase[b])
            inactive_slots = ~active_slots
            for a in range(num_agents):
                if not bool(alive_mask[b, a]):
                    np.testing.assert_array_equal(np.asarray(got[b, a]), 0.0)
                elif bool(full_refresh_mask[b, a]):
                    np.testing.assert_allclose(np.asarray(got[b, a]), np.asarray(ref_full[b, a]), atol=1e-6, rtol=1e-6)
                else:
                    np.testing.assert_allclose(
                        np.asarray(got[b, a, active_slots]),
                        np.asarray(ref_full[b, a, active_slots]),
                        atol=1e-6,
                        rtol=1e-6,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(got[b, a, inactive_slots]), np.asarray(prev[b, a, inactive_slots])
                    )


def _inspect_triton_jaxpr(inner: Any) -> tuple[bool, list[tuple[int, ...]], set[str], int]:
    """Walk a Pallas inner jaxpr and return ``(has_f64, non_pow2, seen_prims, masked_loads)``."""
    seen_prims: set[str] = set()
    non_pow2: list[tuple[int, ...]] = []
    has_f64 = False
    masked_loads = 0

    def _walk(jaxpr: Any) -> None:
        nonlocal has_f64, masked_loads
        for var in [*jaxpr.invars, *jaxpr.constvars, *(v for e in jaxpr.eqns for v in e.outvars)]:
            aval = var.aval
            if getattr(aval, "dtype", None) == jnp.float64:
                has_f64 = True
            if hasattr(aval, "shape") and not isinstance(aval, AbstractRef):
                size = math.prod(aval.shape) if aval.shape else 1
                if size == 0 or (size & (size - 1)) != 0:
                    non_pow2.append(tuple(aval.shape))
        for eqn in jaxpr.eqns:
            seen_prims.add(eqn.primitive.name)
            if eqn.primitive.name == "masked_load":
                masked_loads += 1
            for param in eqn.params.values():
                if hasattr(param, "jaxpr"):
                    _walk(param.jaxpr)
                elif hasattr(param, "eqns"):
                    _walk(param)
                elif isinstance(param, tuple):
                    for item in param:
                        if hasattr(item, "jaxpr"):
                            _walk(item.jaxpr)

    _walk(inner)
    return has_f64, non_pow2, seen_prims, masked_loads


def test_pallas_staggered_triton_lowering_invariants() -> None:
    """Staggered 2D and 3D (packed/unpacked) kernels satisfy all Triton lowering invariants."""
    cell_size = 8.0
    sdf_stand, floors, free, _ = _build_multifloor_wall_scene(width=53, height=29, cell_size=cell_size)
    packed_np = pack_hull_ray_grid(floors, free)
    assert packed_np is not None
    packed = jnp.asarray(packed_np, dtype=jnp.int32)
    origin = jnp.asarray([[0.0, 0.0], [8.0, 8.0]], dtype=jnp.float32)
    pos = jnp.asarray(
        [[[100.0, 80.0, 50.0], [224.0, 80.0, 50.0]], [[240.0, 184.0, 200.0], [240.0, 184.0, 50.0]]],
        dtype=jnp.float32,
    )
    yaw = jnp.asarray([[0.0, 45.0], [180.0, -90.0]], dtype=jnp.float32)
    alive_mask = jnp.asarray([[True, False], [True, True]], dtype=jnp.bool_)
    full_mask = jnp.asarray([[True, False], [True, False]], dtype=jnp.bool_)
    phase = jnp.asarray([1, 3], dtype=jnp.int32)
    prev = jnp.zeros((2, 2, 32, 3), dtype=jnp.float32)

    supported = {str(key) for key in triton_lowering.triton_lowering_rules}
    for floor_arg, free_arg, packed_arg, stride in (
        (floors[0], None, None, 4),
        (floors, free, None, 2),
        (floors, free, packed, 4),
    ):
        outer = jax.make_jaxpr(
            lambda s, fl, fr, pk, o, p, y, al, pr, ph, fm, _st=stride: cast_ray_ring_pallas(
                s,
                fl,
                o,
                cell_size,
                p,
                y,
                num_rays=32,
                free_grid=fr,
                hull_ray_packed=pk,
                alive_mask=al,
                prev_ray_ring=pr,
                ray_stride=_st,
                phase=ph,
                full_refresh_mask=fm,
                interpret=False,
            )
        )(sdf_stand, floor_arg, free_arg, packed_arg, origin, pos, yaw, alive_mask, prev, phase, full_mask)
        pallas_eqns = [eqn for eqn in outer.jaxpr.eqns if eqn.primitive.name == "pallas_call"]
        assert len(pallas_eqns) == 1
        assert pallas_eqns[0].params["grid_mapping"].grid == (4, stride)
        has_f64, non_pow2, seen_prims, masked_loads = _inspect_triton_jaxpr(pallas_eqns[0].params["jaxpr"])
        assert not has_f64
        assert non_pow2 == []
        assert sorted(seen_prims - supported) == []
        if packed_arg is not None:
            assert masked_loads == 2


def test_pallas_staggered_validation() -> None:
    """Validate ray_stride, prev_ray_ring, full_refresh_mask, and phase error handling."""
    cell_size = 8.0
    sdf_stand, floors, _, origin = _build_multifloor_wall_scene(cell_size=cell_size)
    pos = jnp.zeros((2, 2, 3), dtype=jnp.float32)
    yaw = jnp.zeros((2, 2), dtype=jnp.float32)

    assert is_valid_pallas_ray_stride(32, 4)
    assert not is_valid_pallas_ray_stride(32, 3)
    assert not is_valid_pallas_ray_stride(32, 64)
    for bad_stride in (0, -2, 3, 6, 64):
        with pytest.raises(ValueError, match="ray_stride"):
            cast_ray_ring_pallas(
                sdf_stand, floors, origin, cell_size, pos, yaw, num_rays=32, ray_stride=bad_stride, interpret=True
            )
    with pytest.raises(ValueError, match="prev_ray_ring"):
        cast_ray_ring_pallas(
            sdf_stand,
            floors,
            origin,
            cell_size,
            pos,
            yaw,
            num_rays=32,
            ray_stride=4,
            prev_ray_ring=jnp.zeros((2, 2, 16, 3), dtype=jnp.float32),
            interpret=True,
        )
    with pytest.raises(ValueError, match="full_refresh_mask"):
        cast_ray_ring_pallas(
            sdf_stand,
            floors,
            origin,
            cell_size,
            pos,
            yaw,
            num_rays=32,
            ray_stride=4,
            full_refresh_mask=jnp.ones((2, 3), dtype=jnp.bool_),
            interpret=True,
        )
    with pytest.raises(ValueError, match="phase"):
        cast_ray_ring_pallas(
            sdf_stand,
            floors,
            origin,
            cell_size,
            pos,
            yaw,
            num_rays=32,
            ray_stride=4,
            phase=jnp.zeros((3,), dtype=jnp.int32),
            interpret=True,
        )
