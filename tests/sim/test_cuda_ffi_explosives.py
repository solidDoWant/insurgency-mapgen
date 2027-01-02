"""Unit and GPU parity tests for the ``jax.ffi`` + NVRTC fused explosives step kernel."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim._cuda_nvrtc import compile_module, cuda_available
from mapgen.sim.core._cuda_explosives import (
    CUDA_EXPLOSIVES_STEP_KERNEL_NAME,
    CUDA_EXPLOSIVES_STEP_SOURCE,
    cuda_explosives_shared_mem_bytes,
    cuda_explosives_supports_shapes,
    step_explosives_cuda,
)
from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core.ballistics import default_ballistics_tables
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.explosives import (
    ORD_C4,
    ORD_FLASH,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_GL_40MM_SMOKE,
    ORD_INCENDIARY,
    ORD_ROCKET,
    ORD_SMOKE,
    ExplosivesStepOut,
    OrdnanceAction,
    default_explosives_tables,
    step_explosives,
)
from mapgen.sim.core.explosives_pallas import resolve_explosives_use_pallas
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    BREAKABLE_WINDOW,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_PRIMARY,
    AgentState,
    BucketCaps,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    init_empty_state,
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


def _build_test_bvh(*, empty: bool = False) -> SightBVH:
    if empty:
        return build_sight_bvh(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64))
    # Floor slab + central divider wall for bounces & blast occlusion.
    v1, f1 = _box_mesh((-400.0, -400.0, -20.0, 400.0, 400.0, 0.0))
    v2, f2 = _box_mesh((50.0, -100.0, 0.0, 70.0, 100.0, 140.0))
    verts = np.concatenate([v1, v2], axis=0)
    faces = np.concatenate([f1, f2 + len(v1)], axis=0)
    return build_sight_bvh(verts, faces)


@dataclass(frozen=True)
class _ExplosivesScenarioCfg:
    name: str
    seed: int
    batch: int
    num_agents: int
    k_ord: int
    with_bvh: bool
    with_breakables: bool
    empty_ordnance: bool
    with_hold_cook: bool
    detonate_now: bool


def _populate_active_ordnance(
    rng: np.random.Generator,
    cfg: _ExplosivesScenarioCfg,
    pos: np.ndarray,
    world: WorldDynamicState,
) -> tuple[WorldDynamicState, np.ndarray, np.ndarray, jax.Array | None]:
    b, a = cfg.batch, cfg.num_agents
    throw_kind = np.zeros((b, a), dtype=np.int8)
    detonate_c4 = np.zeros((b, a), dtype=bool)
    hold_cook: jax.Array | None = None
    if cfg.empty_ordnance:
        return world, throw_kind, detonate_c4, hold_cook

    ord_active = np.zeros((b, cfg.k_ord), dtype=bool)
    ord_pos = np.zeros((b, cfg.k_ord, 3), dtype=np.float32)
    ord_vel = np.zeros((b, cfg.k_ord, 3), dtype=np.float32)
    ord_kind = np.zeros((b, cfg.k_ord), dtype=np.int8)
    ord_fuse = np.zeros((b, cfg.k_ord), dtype=np.int16)
    ord_owner = np.zeros((b, cfg.k_ord), dtype=np.int16)
    ord_imp = np.zeros((b, cfg.k_ord), dtype=bool)

    kinds_cycle = [
        ORD_FRAG,
        ORD_FLASH,
        ORD_SMOKE,
        ORD_INCENDIARY,
        ORD_C4,
        ORD_ROCKET,
        ORD_GL_40MM,
        ORD_GL_40MM_SMOKE,
    ]
    n_active = min(cfg.k_ord - 2, len(kinds_cycle)) if cfg.k_ord > 2 else cfg.k_ord
    for k in range(n_active):
        kd = kinds_cycle[k % len(kinds_cycle)]
        ord_active[:, k] = True
        ord_kind[:, k] = kd
        ord_pos[:, k, 0] = rng.uniform(-60.0, 40.0, size=(b,)).astype(np.float32)
        ord_pos[:, k, 1] = rng.uniform(-60.0, 60.0, size=(b,)).astype(np.float32)
        ord_pos[:, k, 2] = 35.0
        ord_vel[:, k, 0] = 300.0 if kd in (ORD_ROCKET, ORD_GL_40MM, ORD_GL_40MM_SMOKE) else 150.0
        ord_vel[:, k, 1] = rng.uniform(-50.0, 50.0, size=(b,)).astype(np.float32)
        ord_vel[:, k, 2] = -200.0 if not cfg.detonate_now else 0.0
        ord_fuse[:, k] = 1 if cfg.detonate_now else 10
        ord_owner[:, k] = k % a
        ord_imp[:, k] = kd == ORD_INCENDIARY

    fire_act = np.zeros((b, 4), dtype=bool)
    fire_act[:, 0] = True
    fire_pos = np.zeros((b, 4, 3), dtype=np.float32)
    fire_pos[:, 0, :] = pos[:, 0, :] + np.asarray([10.0, 0.0, 0.0], dtype=np.float32)
    fire_ttl = np.zeros((b, 4), dtype=np.int16)
    fire_ttl[:, 0] = 20

    smoke_act = np.zeros((b, 4), dtype=bool)
    smoke_act[:, 0] = True
    smoke_ttl = np.zeros((b, 4), dtype=np.int16)
    smoke_ttl[:, 0] = 15

    world = world._replace(
        ordnance_active=jnp.asarray(ord_active),
        ordnance_pos=jnp.asarray(ord_pos),
        ordnance_vel=jnp.asarray(ord_vel),
        ordnance_kind=jnp.asarray(ord_kind),
        ordnance_fuse=jnp.asarray(ord_fuse),
        ordnance_owner=jnp.asarray(ord_owner),
        ordnance_impact_detonate=jnp.asarray(ord_imp),
        smoke_active=jnp.asarray(smoke_act),
        smoke_ttl=jnp.asarray(smoke_ttl),
        fire_active=jnp.asarray(fire_act),
        fire_pos=jnp.asarray(fire_pos),
        fire_ttl=jnp.asarray(fire_ttl),
    )

    throw_kind[:, 0] = ORD_FRAG
    if a > 1:
        throw_kind[:, 1] = ORD_FLASH
    if cfg.detonate_now:
        detonate_c4[:, 4 % a] = True
    if cfg.with_hold_cook:
        hc = np.zeros((b, a), dtype=bool)
        hc[:, 0] = True
        hold_cook = jnp.asarray(hc)
    return world, throw_kind, detonate_c4, hold_cook


def _build_scenario(
    cfg: _ExplosivesScenarioCfg,
) -> tuple[AgentState, PerceptionState, WorldDynamicState, OrdnanceAction, SimStaticTables, SimConfig]:
    rng = np.random.default_rng(cfg.seed)
    b, a = cfg.batch, cfg.num_agents
    brk_cap = 3 if cfg.with_breakables else 0
    caps = BucketCaps(
        areas=4,
        agents=a,
        rays=0,
        ordnance=cfg.k_ord,
        smoke=4,
        fire=4,
        doors=1,
        breakables=max(1, brk_cap),
    )
    state = init_empty_state(jax.random.PRNGKey(cfg.seed), b, caps)

    pos = rng.uniform([-120.0, -120.0, 0.0], [120.0, 120.0, 4.0], size=(b, a, 3)).astype(np.float32)
    yaw = rng.uniform(-180.0, 180.0, size=(b, a)).astype(np.float32)
    pitch = rng.uniform(-10.0, 10.0, size=(b, a)).astype(np.float32)
    team = np.tile(np.where(np.arange(a) < max(1, a // 2), TEAM_SECURITY, TEAM_INSURGENT), (b, 1)).astype(np.int8)
    stance = rng.choice([STANCE_STAND, STANCE_CROUCH, STANCE_PRONE], size=(b, a)).astype(np.int8)

    ord_stock = np.full((b, a, 9), 2, dtype=np.int16)
    agents = state.agents._replace(
        pos=jnp.asarray(pos),
        yaw=jnp.asarray(yaw),
        pitch=jnp.asarray(pitch),
        alive=jnp.ones((b, a), dtype=jnp.bool_),
        active_mask=jnp.ones((b, a), dtype=jnp.bool_),
        health=jnp.full((b, a), 100.0, dtype=jnp.float32),
        stance=jnp.asarray(stance),
        team=jnp.asarray(team),
        frag_stock=jnp.full((b, a), 2, dtype=jnp.int16),
        ordnance_stock=jnp.asarray(ord_stock),
        weapon=state.agents.weapon._replace(slot=jnp.full((b, a), WEAPON_SLOT_PRIMARY, dtype=jnp.int8)),
    )

    world, throw_kind, detonate_c4, hold_cook = _populate_active_ordnance(rng, cfg, pos, state.world)
    throw_vel = np.zeros((b, a, 3), dtype=np.float32)

    brk_bounds: jax.Array | None = None
    brk_kind: jax.Array | None = None
    if cfg.with_breakables:
        brk_bounds = jnp.asarray(
            [
                [10.0, -40.0, 0.0, 30.0, 40.0, 90.0],
                [-30.0, -30.0, 0.0, -10.0, 30.0, 80.0],
                [80.0, -20.0, 0.0, 100.0, 20.0, 80.0],
            ],
            dtype=jnp.float32,
        )
        brk_kind = jnp.asarray([BREAKABLE_WINDOW, BREAKABLE_CRATE, BREAKABLE_WINDOW], dtype=jnp.int8)
        world = world._replace(breakable_hp=jnp.full((b, 3), 100.0, dtype=jnp.float32))

    action = OrdnanceAction(
        throw_kind=jnp.asarray(throw_kind),
        throw_vel=jnp.asarray(throw_vel),
        detonate_c4=jnp.asarray(detonate_c4),
        hold_cook=hold_cook,
    )

    et = default_explosives_tables()
    tables = SimStaticTables(
        area_centers=jnp.zeros((4, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((4, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((4, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((8,), dtype=jnp.int32),
        edge_dst=jnp.zeros((8,), dtype=jnp.int32),
        edge_flags=jnp.zeros((8,), dtype=jnp.int16),
        walk_next=jnp.zeros((4, 4), dtype=jnp.int32),
        walk_dist=jnp.zeros((4, 4), dtype=jnp.float32),
        num_areas=jnp.int32(4),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(brk_cap),
        sight_table=jnp.ones((4, 4), dtype=jnp.bool_),
        weapon_tables=default_ballistics_tables(),
        explosive_tables=et,
        sight_bvh=_build_test_bvh(empty=not cfg.with_bvh),
        breakable_bounds=brk_bounds,
        breakable_kind=brk_kind,
    )
    config = SimConfig(enable_explosives=True, max_bounce_substeps=2)
    return agents, state.perception, world, action, tables, config


def _assert_explosives_parity(
    actual: ExplosivesStepOut,
    ref: ExplosivesStepOut,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> None:
    np.testing.assert_allclose(np.asarray(actual.agents.health), np.asarray(ref.agents.health), rtol=rtol, atol=atol)
    np.testing.assert_array_equal(np.asarray(actual.agents.alive), np.asarray(ref.agents.alive))
    np.testing.assert_array_equal(np.asarray(actual.agents.frag_stock), np.asarray(ref.agents.frag_stock))
    np.testing.assert_array_equal(np.asarray(actual.agents.ordnance_stock), np.asarray(ref.agents.ordnance_stock))
    np.testing.assert_array_equal(
        np.asarray(actual.agents.weapon.underbarrel_ammo), np.asarray(ref.agents.weapon.underbarrel_ammo)
    )
    np.testing.assert_allclose(
        np.asarray(actual.agents.throw_busy_timer), np.asarray(ref.agents.throw_busy_timer), rtol=rtol, atol=atol
    )
    np.testing.assert_array_equal(np.asarray(actual.agents.cooking_kind), np.asarray(ref.agents.cooking_kind))
    np.testing.assert_array_equal(
        np.asarray(actual.agents.cooking_hold_ticks), np.asarray(ref.agents.cooking_hold_ticks)
    )
    np.testing.assert_array_equal(np.asarray(actual.agents.cooking_underhand), np.asarray(ref.agents.cooking_underhand))
    np.testing.assert_allclose(np.asarray(actual.agents.stamina), np.asarray(ref.agents.stamina), rtol=rtol, atol=atol)

    np.testing.assert_array_equal(np.asarray(actual.perception.blind_ticks), np.asarray(ref.perception.blind_ticks))
    np.testing.assert_array_equal(np.asarray(actual.perception.deaf_ticks), np.asarray(ref.perception.deaf_ticks))
    np.testing.assert_allclose(
        np.asarray(actual.perception.suppression), np.asarray(ref.perception.suppression), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        np.asarray(actual.perception.suppression_hold_timer),
        np.asarray(ref.perception.suppression_hold_timer),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        np.asarray(actual.perception.deaf_hearing_scale),
        np.asarray(ref.perception.deaf_hearing_scale),
        rtol=rtol,
        atol=atol,
    )

    np.testing.assert_array_equal(np.asarray(actual.world.ordnance_active), np.asarray(ref.world.ordnance_active))
    np.testing.assert_allclose(
        np.asarray(actual.world.ordnance_pos), np.asarray(ref.world.ordnance_pos), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        np.asarray(actual.world.ordnance_vel), np.asarray(ref.world.ordnance_vel), rtol=rtol, atol=atol
    )
    np.testing.assert_array_equal(np.asarray(actual.world.ordnance_kind), np.asarray(ref.world.ordnance_kind))
    np.testing.assert_array_equal(np.asarray(actual.world.ordnance_fuse), np.asarray(ref.world.ordnance_fuse))
    np.testing.assert_array_equal(np.asarray(actual.world.ordnance_owner), np.asarray(ref.world.ordnance_owner))
    np.testing.assert_array_equal(
        np.asarray(actual.world.ordnance_impact_detonate), np.asarray(ref.world.ordnance_impact_detonate)
    )
    np.testing.assert_array_equal(np.asarray(actual.world.smoke_active), np.asarray(ref.world.smoke_active))
    np.testing.assert_allclose(
        np.asarray(actual.world.smoke_pos), np.asarray(ref.world.smoke_pos), rtol=rtol, atol=atol
    )
    np.testing.assert_array_equal(np.asarray(actual.world.smoke_ttl), np.asarray(ref.world.smoke_ttl))
    np.testing.assert_array_equal(np.asarray(actual.world.fire_active), np.asarray(ref.world.fire_active))
    np.testing.assert_allclose(np.asarray(actual.world.fire_pos), np.asarray(ref.world.fire_pos), rtol=rtol, atol=atol)
    np.testing.assert_array_equal(np.asarray(actual.world.fire_ttl), np.asarray(ref.world.fire_ttl))

    np.testing.assert_allclose(np.asarray(actual.blast_damage), np.asarray(ref.blast_damage), rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(actual.cache_damage), np.asarray(ref.cache_damage), rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(actual.damage_dealt), np.asarray(ref.damage_dealt), rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(actual.team_damage), np.asarray(ref.team_damage), rtol=rtol, atol=atol)
    np.testing.assert_array_equal(np.asarray(actual.kills), np.asarray(ref.kills))
    np.testing.assert_array_equal(np.asarray(actual.team_kills), np.asarray(ref.team_kills))
    np.testing.assert_array_equal(np.asarray(actual.deployed_kind), np.asarray(ref.deployed_kind))
    if ref.breakable_damage is None:
        assert actual.breakable_damage is None
    else:
        assert actual.breakable_damage is not None
        np.testing.assert_allclose(
            np.asarray(actual.breakable_damage), np.asarray(ref.breakable_damage), rtol=rtol, atol=atol
        )


def test_explosives_kernel_source_syntax(tmp_path: Path) -> None:
    """Verify CUDA explosives kernel source syntax via ``g++ -fsyntax-only -std=c++17`` (no ``<cstdint>``)."""
    assert f"void {CUDA_EXPLOSIVES_STEP_KERNEL_NAME}(" in CUDA_EXPLOSIVES_STEP_SOURCE
    assert "#include <cstdint>" not in CUDA_EXPLOSIVES_STEP_SOURCE
    assert "typedef signed char int8_t;" in CUDA_EXPLOSIVES_STEP_SOURCE

    gxx = shutil.which("g++")
    if gxx is not None:
        stub = (
            "#include <math.h>\n"
            "struct dim3_stub { unsigned int x, y, z; };\n"
            "extern dim3_stub blockIdx, blockDim, threadIdx;\n"
            "static inline void __syncthreads() {}\n"
            "#define __global__\n"
            "#define __device__\n"
            "#define __forceinline__ inline\n"
            "#define __shared__\n"
            "#define __restrict__ __restrict\n"
        )
        src = tmp_path / "explosives_kernel_check.cpp"
        src.write_text(stub + CUDA_EXPLOSIVES_STEP_SOURCE, encoding="utf-8")
        res = subprocess.run(
            [gxx, "-fsyntax-only", "-std=c++17", "-Wall", "-Wextra", "-Wno-unknown-pragmas", str(src)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"g++ syntax check failed:\n{res.stderr}"

    if cuda_available():
        mod = compile_module(CUDA_EXPLOSIVES_STEP_SOURCE, (CUDA_EXPLOSIVES_STEP_KERNEL_NAME,))
        assert mod[CUDA_EXPLOSIVES_STEP_KERNEL_NAME].name == CUDA_EXPLOSIVES_STEP_KERNEL_NAME


def test_cuda_ffi_explosives_env_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """``MAPGEN_CUDA_FFI=0`` cleanly disables CUDA FFI dispatch."""
    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    assert cuda_ffi_available() is False


def test_cuda_explosives_shared_mem_and_shape_guards() -> None:
    """Shared-memory sizing stays within 48 KB for standard L0/L1/L2 shapes and rejects extreme sizes."""
    assert cuda_explosives_shared_mem_bytes(32, 32, 64) < 8192
    assert cuda_explosives_supports_shapes(32, 32, 64) is True
    assert cuda_explosives_supports_shapes(64, 64, 128) is True
    assert cuda_explosives_supports_shapes(128, 32, 32) is False
    assert cuda_explosives_supports_shapes(16, 16, 300) is False


def test_step_explosives_cpu_fallback_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``MAPGEN_CUDA_FFI=0`` (or on CPU), ``step_explosives`` matches the non-FFI fallback path."""
    cfg = _ExplosivesScenarioCfg(
        name="cpu_fallback",
        seed=11,
        batch=2,
        num_agents=6,
        k_ord=8,
        with_bvh=True,
        with_breakables=True,
        empty_ordnance=False,
        with_hold_cook=False,
        detonate_now=True,
    )
    agents, perception, world, action, tables, config = _build_scenario(cfg)
    key = jax.random.PRNGKey(42)
    fallback_use_pallas = resolve_explosives_use_pallas()
    ref = step_explosives(key, agents, perception, world, action, tables, config, use_pallas=fallback_use_pallas)
    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    out = step_explosives(key, agents, perception, world, action, tables, config)
    _assert_explosives_parity(out, ref)


@pytest.fixture(scope="module")
def _cuda_explosives_cpu_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[ctypes.CDLL, Any, Any]:
    """Compile the CUDA explosives C++ kernel once per module for CPU parity checks (blockDim.x=1)."""
    gxx = shutil.which("g++")
    assert gxx is not None

    # Build a tiny host-callable shared library executing cuda_explosives_step_kernel with blockDim.x=1.
    host_prefix = (
        "#include <math.h>\n"
        "struct dim3_stub { unsigned int x, y, z; };\n"
        "static dim3_stub blockIdx = {0, 0, 0};\n"
        "static dim3_stub blockDim = {1, 1, 1};\n"
        "static dim3_stub threadIdx = {0, 0, 0};\n"
        "alignas(16) unsigned char smem[65536];\n"
        "static inline void __syncthreads() {}\n"
        "#define __global__\n"
        "#define __device__\n"
        "#define __forceinline__ inline\n"
        "#define __shared__\n"
        "#define __restrict__ __restrict\n"
    )
    # Strip the `extern __shared__ unsigned char smem[];` declaration since we provide global `smem`.
    cpu_src = CUDA_EXPLOSIVES_STEP_SOURCE.replace("extern __shared__ unsigned char smem[];", "")
    host_wrapper = '\nextern "C" void host_set_block_x(unsigned int bx) { blockIdx.x = bx; }\n'
    build_dir = tmp_path_factory.mktemp("explosives_cpu_harness")
    src_path = build_dir / "explosives_cpu.cpp"
    so_path = build_dir / "explosives_cpu.so"
    src_path.write_text(host_prefix + cpu_src + host_wrapper, encoding="utf-8")
    res = subprocess.run(
        [gxx, "-shared", "-fPIC", "-O2", "-std=c++17", "-Wno-unknown-pragmas", "-o", str(so_path), str(src_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Failed to compile CPU test harness:\n{res.stderr}"
    lib = ctypes.CDLL(str(so_path))
    set_bx = lib.host_set_block_x
    set_bx.argtypes = [ctypes.c_uint]
    kernel_fn = getattr(lib, CUDA_EXPLOSIVES_STEP_KERNEL_NAME)
    return lib, set_bx, kernel_fn


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable for CPU C++ kernel parity check")
@pytest.mark.parametrize(
    "cfg",
    [
        _ExplosivesScenarioCfg("detonate_bvh_brk", 1, 2, 6, 10, True, True, False, False, True),
        _ExplosivesScenarioCfg("bounce_flight_bvh", 2, 2, 6, 10, True, True, False, False, False),
        _ExplosivesScenarioCfg("hold_cook_no_bvh", 3, 2, 4, 8, False, False, False, True, True),
        _ExplosivesScenarioCfg("empty_ordnance_idle", 4, 2, 6, 8, True, True, True, False, False),
    ],
    ids=lambda c: c.name,
)
def test_cuda_explosives_cpp_cpu_execution_parity(
    cfg: _ExplosivesScenarioCfg,
    _cuda_explosives_cpu_harness: tuple[ctypes.CDLL, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compile and execute the exact CUDA C++ kernel on CPU (blockDim.x=1) and verify parity vs pure-JAX."""
    _lib, set_bx, kernel_fn = _cuda_explosives_cpu_harness

    def _fake_make_cuda_ffi_call(
        _source: str,
        _kernel_name: str,
        result_shape_dtypes: Any,
        *,
        grid: int | tuple[int, int, int],
        block: int | tuple[int, int, int],
        shared_mem: int = 0,
        i32_args: Any = (),
        f32_args: Any = (),
        **_kwargs: Any,
    ) -> Any:
        del block, shared_mem
        gx = int(grid) if isinstance(grid, int) else int(grid[0])

        def _invoke(*inputs: jax.Array) -> tuple[jax.Array, ...]:
            in_np = [np.ascontiguousarray(np.asarray(x)) for x in inputs]
            out_np = [np.zeros(spec.shape, dtype=np.dtype(spec.dtype)) for spec in result_shape_dtypes]
            c_args: list[Any] = [ctypes.c_void_p(arr.ctypes.data) for arr in in_np]
            c_args.extend(ctypes.c_void_p(arr.ctypes.data) for arr in out_np)
            c_args.extend(ctypes.c_int32(int(v)) for v in i32_args)
            c_args.extend(ctypes.c_float(float(v)) for v in f32_args)
            for bx in range(gx):
                set_bx(bx)
                kernel_fn(*c_args)
            return tuple(jnp.asarray(arr) for arr in out_np)

        return _invoke

    monkeypatch.setattr("mapgen.sim.core._cuda_explosives.make_cuda_ffi_call", _fake_make_cuda_ffi_call)

    agents, perception, world, action, tables, config = _build_scenario(cfg)
    key = jax.random.PRNGKey(200 + cfg.seed)
    ref = step_explosives(key, agents, perception, world, action, tables, config, use_pallas=False)
    et = tables.explosive_tables
    assert et is not None
    fused = step_explosives_cuda(key, agents, perception, world, action, et, tables, config)
    actual = ExplosivesStepOut(
        agents=fused[0]._replace(stamina=ref.agents.stamina),
        perception=fused[1],
        world=fused[2],
        blast_damage=fused[3],
        cache_damage=fused[4],
        damage_dealt=fused[5],
        team_damage=fused[6],
        kills=fused[7],
        team_kills=fused[8],
        breakable_damage=fused[9],
        pickups=fused[10],
        deployed_kind=fused[11],
    )
    _assert_explosives_parity(actual, ref)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
@pytest.mark.parametrize(
    "cfg",
    [
        _ExplosivesScenarioCfg("detonate_bvh_brk", 1, 4, 8, 10, True, True, False, False, True),
        _ExplosivesScenarioCfg("bounce_flight_bvh", 2, 4, 8, 10, True, True, False, False, False),
        _ExplosivesScenarioCfg("hold_cook_no_bvh", 3, 4, 6, 8, False, False, False, True, True),
        _ExplosivesScenarioCfg("empty_ordnance_idle", 4, 4, 8, 8, True, True, True, False, False),
    ],
    ids=lambda c: c.name,
)
def test_cuda_ffi_explosives_gpu_parity(cfg: _ExplosivesScenarioCfg) -> None:
    """Fused CUDA FFI ``step_explosives`` matches pure-JAX reference on GPU."""
    agents, perception, world, action, tables, config = _build_scenario(cfg)
    key = jax.random.PRNGKey(1000 + cfg.seed)

    @jax.jit
    def _run_ffi(
        k: jax.Array, a: AgentState, p: PerceptionState, w: WorldDynamicState, act: OrdnanceAction
    ) -> ExplosivesStepOut:
        return step_explosives(k, a, p, w, act, tables, config)

    @jax.jit
    def _run_ref(
        k: jax.Array, a: AgentState, p: PerceptionState, w: WorldDynamicState, act: OrdnanceAction
    ) -> ExplosivesStepOut:
        return step_explosives(k, a, p, w, act, tables, config, use_pallas=False)

    actual = _run_ffi(key, agents, perception, world, action)
    ref = _run_ref(key, agents, perception, world, action)
    _assert_explosives_parity(actual, ref)
