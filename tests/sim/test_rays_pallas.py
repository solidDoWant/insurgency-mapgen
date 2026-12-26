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

from mapgen.sim.core.rays_pallas import (
    RAY_KINDS,
    RayKind,
    cast_ray_ring_pallas,
    pallas_triton_available,
    ray_open,
)
from mapgen.sim.core.sight import DEFAULT_SDF_STEPS, bake_clearance_sdf, cast_ray_ring_sdf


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
